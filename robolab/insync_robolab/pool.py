"""RoboLab environment pool for verl multi-turn RL.

One Isaac Sim process runs N lockstep envs of one task: one GRPO group (one prompt uid, N rollouts) at a time, all
starting from the same jittered layout and goal text. One /step is one planner decision: the planner's JSON is parsed,
its instruction is executed by the frozen executor (pi0.5: 10 calls x 15-step chunks = 150 sim steps; Cosmos3: 5 x 32),
and the next prompt (goal + up to 5 history frames + current exterior and wrist frames) is returned. At /close every
decision is judged against the simulator snapshot taken before it was executed (common.judge_v5) and the episode
reward is computed (reward.py).

HTTP protocol (used by agent_loop.py): /claim (reserve the pool for a group key, FIFO by first-claim time), /reset
(join the claimed group; blocks until it starts), /step, /close (waits for the whole group), /health (config).

Started by scripts/launch_pools.sh with the RoboLab interpreter, one process per GPU.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), os.path.dirname(HERE)]   # repository root (common/), robolab/

from common.judge_v5 import goal_spec, judge_v5  # noqa: E402
from common.prompts import SYSTEM_PROMPT, next_action_parser_v1_freeform, next_action_template_v1_freeform  # noqa: E402
from insync_robolab.fast_env import speedups  # noqa: E402
from insync_robolab.reward import decision_violations, episode_reward  # noqa: E402

ap = argparse.ArgumentParser(description="RoboLab session pool for verl RL")
ap.add_argument("--robolab", default=os.environ.get("ROBOLAB_DIR"), help="RoboLab checkout (v0.3.0)")
ap.add_argument("--port", type=int, default=18900)
ap.add_argument("--tasks", required=True, help="tasks file (first column = task class; '#' lines skipped)")
ap.add_argument("--executor", choices=["pi05", "cosmos3"], default="pi05",
                help="pi05 = openpi pi05_droid_jointpos (wrist + left shoulder cameras, 15-step chunks); "
                     "cosmos3 = Cosmos3-Nano-Policy-DROID (wrist + both shoulder cameras, 32-step chunks)")
ap.add_argument("--executor-port", type=int, default=8020, help="pi05: port of this node's pi05_batch_server.py")
ap.add_argument("--executor-servers", default="",
                help="cosmos3: comma list host:port; a server answers one request at a time, so the envs that need a "
                     "chunk are spread over these servers in parallel (round-robin)")
ap.add_argument("--bind", default=os.environ.get("POOL_BIND", "127.0.0.1"),
                help="address the HTTP server listens on. Default loopback: reach a pool from the trainer node through "
                     "ssh -L, or set a PRIVATE address. Never a public interface (the pool has no authentication)")
ap.add_argument("--frames-dir", required=True)
ap.add_argument("--lam", type=float, required=True, help="penalty weight: 0 = GRPO, 0.25 = InSync")
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = True
if not args.robolab:
    ap.error("--robolab (or ROBOLAB_DIR) is required")
EXEC_SERVERS = [x.strip() for x in args.executor_servers.split(",") if x.strip()]
if (args.executor == "cosmos3") != bool(EXEC_SERVERS):
    ap.error("--executor-servers host:port[,...] is required by --executor cosmos3, and only by it")
CALLS = {"pi05": 10, "cosmos3": 5}[args.executor]   # executor calls per decision
for _k in ("robolab", "tasks", "frames_dir"):   # relative to the caller's directory,
    if getattr(args, _k):                                                           # not to the RoboLab root below
        setattr(args, _k, os.path.abspath(getattr(args, _k)))
sys.path.insert(0, args.robolab)
os.chdir(args.robolab)                       # RoboLab resolves assets relative to its root
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

import robolab.constants  # noqa: E402
import robolab.core.environments.runtime as rl_runtime  # noqa: E402
from policies.pi0_family.client import Pi0DroidJointposClient  # noqa: E402
from policies.volo.registration import register_volo_envs  # noqa: E402
from robolab.constants import set_output_dir  # noqa: E402
from robolab.core.environments.factory import get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.logging.results import get_all_env_subtask_infos  # noqa: E402
from robolab.eval.gt_state import GroundTruthStateExporter  # noqa: E402
from robolab.registrations.droid.camera_presets import WRIST_LEFT, WRIST_LEFT_RIGHT  # noqa: E402

# Isaac configures the root logger first, so attach our own handler.
log = logging.getLogger("robolab_pool")
log.setLevel(logging.INFO)
log.propagate = False
_h = logging.StreamHandler(sys.stdout)
_h.setFormatter(logging.Formatter("%(asctime)s [pool] %(levelname)s %(message)s"))
log.addHandler(_h)

LIFT_THRESHOLD_M = 0.03           # VoLo policies/volo/metadata.py
GRASP_CLOSEDNESS_THRESHOLD = 0.25
EXECUTOR_HORIZON = {"pi05": 15, "cosmos3": 32}   # env steps per executor call
NUM_ENVS = 8              # lockstep envs = one GRPO group (rollout.n in scripts/train.sh)
POSE_JITTER = 0.05        # metres of uniform x/y jitter per object at reset
MAX_NOPROGRESS = 3        # a rollout ends as a failure after this many decisions without ground-truth progress
MAX_HISTORY, HISTORY_WIDTH, JPEG_QUALITY = 5, 320, 90   # past exterior frames shown to the planner, 320 px wide
JOIN_S = 45.0             # a new group waits this long for its members
STEP_TIMEOUT_S = 1800.0   # barrier patience for a decision (async training pauses decisions for a whole update)
SESSION_TTL_S = 1800.0    # an idle session is swept after this long
GROUP_WAIT_S = 3600.0     # /close waits this long for the rest of the group
CLAIM_FIFO_TTL_S = 20.0   # a /claim waiter silent this long leaves the queue
CLAIM_TTL_S = 180.0       # a reservation with no member after this long expires

TASKS = [l.split("\t")[0].strip() for l in open(args.tasks) if l.strip() and not l.startswith("#")]
FRAMES = args.frames_dir
OUT = os.path.join(os.path.dirname(FRAMES.rstrip("/")), "robolab_output", os.path.basename(FRAMES.rstrip("/")))   # recorder, per pool
OUTCOMES = os.path.join(os.path.dirname(FRAMES.rstrip("/")), f"outcomes_{os.path.basename(FRAMES.rstrip('/'))}.jsonl")
CONFIG = {"lam": args.lam, "num_envs": NUM_ENVS, "executor": args.executor,
          "calls_per_decision": CALLS, "steps_per_decision": CALLS * EXECUTOR_HORIZON[args.executor],
          "instruction_type": "mixed", "pose_jitter": POSE_JITTER,
          "max_noprogress": MAX_NOPROGRESS, "max_history": MAX_HISTORY, "history_width": HISTORY_WIDTH,
          "n_tasks": len(TASKS), "tasks_sha1": hashlib.sha1("\n".join(TASKS).encode()).hexdigest()}
os.makedirs(FRAMES, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = True
# The planner always sees the left shoulder camera; Cosmos3 also needs the right one.
register_volo_envs(task_dirs=None, task=None, cameras=WRIST_LEFT_RIGHT if args.executor == "cosmos3" else WRIST_LEFT)

_parse_env_cfg = rl_runtime.parse_env_cfg


def _parse_env_cfg_fast(*a, **k):
    """The evaluation's simulator speedups (fast_env.speedups); of the recorders, only the subtask recorder (the one the
    pool reads) is kept."""
    cfg = speedups(_parse_env_cfg(*a, **k))
    if getattr(cfg, "recorders", None) is not None:
        for name in ("record_initial_state", "record_states", "record_actions", "record_ee_pose",
                     "record_robot_root_pose", "record_bbox", "record_policy_observations"):
            if getattr(cfg.recorders, name, None) is not None:
                setattr(cfg.recorders, name, None)
    return cfg


rl_runtime.parse_env_cfg = _parse_env_cfg_fast


@dataclass
class Slot:
    sid: str
    env_id: int
    instruction: str | None = None          # what the executor is conditioned on
    pending: dict | None = None             # decision waiting at the barrier
    pending_ev: threading.Event | None = None
    result: dict | None = None              # filled by the sim thread for the waiting /step
    history: list[str] = field(default_factory=list)
    current: str | None = None              # current exterior frame (native)
    current_hist: str | None = None         # the same frame at HISTORY_WIDTH
    current_wrist: str | None = None
    ev: dict | None = None                  # ground-truth snapshot at the current frame
    turn_evs: list[dict] = field(default_factory=list)   # snapshot each decision was made on
    turn_io: list[tuple] = field(default_factory=list)   # (instruction, narration, used_fallback) per decision
    turn_fams: list[list[str]] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)      # per-decision record for outcomes.jsonl
    done: bool = False
    success: bool = False
    score: float = 0.0
    closed: bool = False
    truncated: str | None = None
    last_sig: tuple | None = None
    noprogress: int = 0
    touched: float = field(default_factory=time.monotonic)
    t_open: float = field(default_factory=time.time)


@dataclass
class Group:
    task: str
    key: str                                # the trainer's prompt uid
    slots: dict[str, Slot] = field(default_factory=dict)
    started: bool = False
    opened_at: float = field(default_factory=time.monotonic)
    start_ev: threading.Event = field(default_factory=threading.Event)
    first_pending_at: float | None = None
    episode: int = 0
    instruction_type: str = "default"
    goal: str = ""


SHARED_LAYOUT = {"seed": None}   # set by reset_episode before env.reset(); read by the reset event below


def reset_pose_uniform_shared(env, env_ids, pose_range, velocity_range, asset_cfg, reset_to_default_otherwise=True,
                              use_collision_check=True, collision_margin=0.01, max_retries=100):
    """RoboLab's reset_pose_uniform with ONE layout per group: poses are sampled once (for the first env, from the
    global torch generator seeded with SHARED_LAYOUT['seed']) and copied to every env at the same offset from its env
    origin. Seed None = RoboLab's per-env sampling."""
    from robolab.core.events import reset_pose as rp
    seed = SHARED_LAYOUT["seed"]
    if seed is None:
        return rp.reset_pose_uniform(env, env_ids, pose_range, velocity_range, asset_cfg, reset_to_default_otherwise,
                                     use_collision_check, collision_margin, max_retries)
    names = rp._parse_asset_cfg(asset_cfg)
    if reset_to_default_otherwise:
        others = rp._get_all_asset_names(env) - set(names)
        if others:
            rp._reset_assets_to_default(env, env_ids, others)
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(int(seed))
    try:
        e0 = env_ids[:1]
        i0, n = int(e0[0]), len(env_ids)
        placed = [[] for _ in range(env.num_envs)]
        origins = env.scene.env_origins
        for name in names:
            asset = env.scene[name]
            r = rp._get_object_radius(asset, env_id=0) if use_collision_check else 0.0
            pos, ori, vel = rp.sample_pose_uniform(env, asset, e0, pose_range, velocity_range,
                                                   other_positions=placed if use_collision_check else None, obj_radius=r,
                                                   collision_margin=collision_margin, max_retries=max_retries)
            if use_collision_check:
                placed[i0].append((pos[0].clone(), r))
            P = pos[0] - origins[i0] + origins[env_ids]
            asset.write_root_pose_to_sim(torch.cat([P, ori.expand(n, -1)], dim=-1), env_ids=env_ids)
            asset.write_root_velocity_to_sim(vel.expand(n, -1).contiguous(), env_ids=env_ids)
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def make_executor_client():
    """RoboLab's client for the frozen executor (reset / _needs_refresh / _next_action / open_loop_horizon)."""
    if args.executor == "cosmos3":   # the chunk cache / packer; Sim.refresh_parallel sends the requests
        from policies.cosmos3.client import Cosmos3Client
        host, port = EXEC_SERVERS[args.port % len(EXEC_SERVERS)].rsplit(":", 1)
        return Cosmos3Client(remote_host=host, remote_port=int(port))
    return Pi0DroidJointposClient(remote_host="127.0.0.1", remote_port=args.executor_port, policy_variant="pi05")


class Sim:
    """Owns the Isaac env; only the main thread calls into it."""

    def __init__(self):
        self.env = self.env_cfg = self.env_task = self.task_env_name = None
        self.env_jitter = False
        self.client = make_executor_client()
        self.exec_conns = []
        if args.executor == "cosmos3":   # one connection per server; self.client stays the chunk cache / packer
            from concurrent.futures import ThreadPoolExecutor
            from openpi_client import websocket_client_policy
            self.exec_conns = [websocket_client_policy.WebsocketClientPolicy(h.rsplit(":", 1)[0], int(h.rsplit(":", 1)[1]))
                               for h in EXEC_SERVERS]
            self.exec_pool = ThreadPoolExecutor(max_workers=len(self.exec_conns), thread_name_prefix="cosmos3")
        self.gt = None
        self.judge_goals = None
        self.init_pos: dict[tuple[int, str], np.ndarray] = {}
        self.max_lift: dict[tuple[int, str], float] = {}
        self.episode_counter = 0

    def ensure_env(self, task: str, jitter: bool = True, force: bool = False):
        """Create the Isaac env for `task` (no-op if it is up). jitter=False = the benchmark's fixed layout."""
        if self.env_task == task and not force:
            return
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                log.exception("env.close failed")
            self.env = None
        names = get_envs(task=[task])
        if not names:
            raise RuntimeError(f"task {task} is not registered")
        self.task_env_name = names[0]
        set_output_dir(os.path.join(OUT, self.task_env_name))
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.task.task import resolve_instruction
        events = None
        if jitter:
            # Jitter every manipulable RIGID object (fixtures and non-rigid prims excluded). The key must be "reset":
            # it replaces the scene-default reset, which would otherwise undo the jitter.
            from isaaclab.assets import RigidObjectCfg
            from isaaclab.managers import EventTermCfg as EventTerm
            probe = parse_env_cfg(self.task_env_name, device="cuda:0", num_envs=NUM_ENVS)
            objs = [o for o in (getattr(probe, "contact_object_list", None) or [])
                    if o not in GroundTruthStateExporter.FIXTURE_NAMES and isinstance(getattr(probe.scene, o, None), RigidObjectCfg)]
            if objs:
                j = POSE_JITTER
                events = {"reset": EventTerm(func=reset_pose_uniform_shared, mode="reset", params={
                    "pose_range": {"x": (-j, j), "y": (-j, j), "z": (0.0, 0.0)}, "velocity_range": {},
                    "asset_cfg": objs, "reset_to_default_otherwise": True, "use_collision_check": True})}
        self.env, self.env_cfg = create_env(self.task_env_name, device="cuda:0", num_envs=NUM_ENVS,
                                            instruction_type="default", policy=f"volo_{args.executor}",
                                            renderer="realtime", events=events)
        self.env_task, self.env_jitter = task, events is not None
        raw = parse_env_cfg(self.task_env_name, device="cuda:0", num_envs=NUM_ENVS).instruction
        self.instr_variants = {t: resolve_instruction(raw, t) for t in ("default", "vague")}
        log.info("created env %s num_envs=%d max_steps=%d", self.task_env_name, NUM_ENVS, self.env.max_episode_length)

    def reset_episode(self, group: Group):
        env = self.env
        seed = int(hashlib.sha1(group.key.encode()).hexdigest()[:8], 16)
        kind = "vague" if seed & 1 else "default"     # mixed goals: vague or default text, 50/50 by group key
        group.instruction_type, group.goal = kind, self.instr_variants[kind]
        self.env_cfg.instruction = group.goal
        SHARED_LAYOUT["seed"] = seed if self.env_jitter else None
        log.info("group %d task %s key %s: %s goal %r", self.episode_counter, group.task, group.key, kind, group.goal)
        env.reset_eval_state()
        if env.recorder_manager is not None and hasattr(env.recorder_manager, "set_hdf5_file"):
            env.recorder_manager.set_hdf5_file(f"rl_{self.episode_counter}.hdf5")
            for eid in range(env.num_envs):
                env.recorder_manager.set_episode_index(eid, env_ids=[eid])
        self.obs, _ = env.reset()
        self.obs, _ = env.reset()
        self.gt = GroundTruthStateExporter(env, self.env_cfg)
        try:   # the same goal map score_v5 builds from env_cfg.json at eval time
            self.judge_goals = goal_spec(self.gt._subtask_recorder.subtask_state_machines[0].subtasks) or None
        except Exception as e:  # noqa: BLE001
            log.warning("judge goal map failed (%s): goal checks fall back to name heuristics", e)
            self.judge_goals = None
        self.init_pos.clear()
        self.max_lift.clear()
        self.client.begin_episode(self.episode_counter)
        self.client.reset()
        group.episode = self.episode_counter
        self.episode_counter += 1
        self.snapshot(group)

    def pump(self):
        import omni.kit.app
        import omni.timeline
        timeline, app = omni.timeline.get_timeline_interface(), omni.kit.app.get_app()
        while not timeline.is_playing():
            app.update()

    def refresh_batched(self, slots):
        """New pi0.5 chunks for these slots in ONE pi05_batch_server request, stored in the client's chunk cache."""
        c = self.client
        reqs = [c._pack_request(c._extract_observation(self.obs, env_id=s.env_id), s.instruction) for s in slots]
        for s, o in zip(slots, c._query_server({"__batch__": reqs})["__batch__"]):
            c._set_chunk(s.env_id, c._postprocess_chunk(c._unpack_response(o)))

    def refresh_parallel(self, slots):
        """New Cosmos3 chunks for these slots, spread round-robin over --executor-servers (offset by the pool's port)."""
        c = self.client
        reqs = {s.env_id: c._pack_request(c._extract_observation(self.obs, env_id=s.env_id), s.instruction) for s in slots}
        n = len(self.exec_conns)
        per = [[] for _ in range(n)]
        for i, s in enumerate(slots):
            per[(i + args.port) % n].append(s.env_id)

        def run(k):
            out = {}
            for e in per[k]:
                for attempt in range(3):
                    try:
                        out[e] = self.exec_conns[k].infer(reqs[e])
                        break
                    except Exception as ex:  # noqa: BLE001  (dropped connection: reconnect)
                        if attempt == 2:
                            raise
                        log.warning("cosmos3 server %s: %s; reconnecting", EXEC_SERVERS[k], ex)
                        from openpi_client import websocket_client_policy
                        h, p = EXEC_SERVERS[k].rsplit(":", 1)
                        self.exec_conns[k] = websocket_client_policy.WebsocketClientPolicy(h, int(p))
            return out
        for fut in [self.exec_pool.submit(run, k) for k in range(n) if per[k]]:
            for e, resp in fut.result().items():
                c._set_chunk(e, c._postprocess_chunk(c._unpack_response(resp)))

    def execute(self, group: Group):
        """CALLS executor calls for every live slot in lockstep; terminated envs get zero actions."""
        env = self.env
        action_dim = getattr(getattr(env, "action_manager", None), "total_action_dim", None) or env.action_space.shape[-1]
        live = [s for s in group.slots.values() if not s.done and not s.closed]
        for s in live:                       # a new decision flushes the cached chunk
            self.client.reset(env_id=s.env_id)
        for _ in range(CALLS):
            for _ in range(self.client.open_loop_horizon):
                self.pump()
                actions = torch.zeros(env.num_envs, action_dim, device=env.device)
                active = set(env.active_env_ids)
                need = [s for s in live if s.env_id in active and s.instruction and self.client._needs_refresh(s.env_id)]
                if need:
                    (self.refresh_parallel if self.exec_conns else self.refresh_batched)(need)
                for s in live:
                    if s.env_id in active and s.instruction:
                        actions[s.env_id] = torch.tensor(self.client._next_action(s.env_id), device=env.device)
                self.obs, *_ = env.step(actions)
                if env.all_terminated:
                    break
            if env.all_terminated:
                break
        self.snapshot(group)

    def snapshot(self, group: Group):
        env = self.env
        raw = self.gt.export_all(list(range(env.num_envs)))
        infos = get_all_env_subtask_infos(env) or []
        for s in group.slots.values():
            if s.closed:
                continue
            g = raw.get(s.env_id) or {}
            s.ev = self.evidence(s.env_id, g)
            self.save_frames(s)
            info = infos[s.env_id] if s.env_id < len(infos) else {}
            s.score = float(info.get("score", g.get("subtask", {}).get("score", 0.0)) or 0.0)
            if bool(env._frozen_envs[s.env_id].item()) and not s.done:
                s.done, s.success = True, bool(env._env_results.get(s.env_id, False))
            if not s.done and s.turn_io:
                # no progress = same subtask score and no target object entered a new 5 cm displacement band
                tg, st = set(s.ev["target_objects"]), s.ev["object_states"]
                sig = (round(s.score, 3), int(max([o["displacement"] for n, o in st.items() if n in tg] or [0.0]) / 0.05))
                s.noprogress = s.noprogress + 1 if sig == s.last_sig else 0
                s.last_sig = sig
                if s.noprogress >= MAX_NOPROGRESS:
                    s.done, s.success, s.truncated = True, False, "noprogress"
        if env.all_terminated:
            for s in group.slots.values():
                if not s.closed and not s.done:
                    s.done, s.success = True, bool(env._env_results.get(s.env_id, False))

    def evidence(self, eid: int, g: dict) -> dict:
        """The judge's view of RoboLab's ground-truth export (VoLo gt_state format)."""
        objs = {}
        for name, o in (g.get("objects") or {}).items():
            pos, key = np.asarray(o["pos"], dtype=np.float32), (eid, name)
            if key not in self.init_pos:
                self.init_pos[key], self.max_lift[key] = pos.copy(), 0.0
            z = float(pos[2] - self.init_pos[key][2])
            self.max_lift[key] = max(self.max_lift[key], z)
            objs[name] = {"pos": pos.tolist(), "displacement": float(np.linalg.norm(pos - self.init_pos[key])),
                          "z_lift": z, "lifted": bool(self.max_lift[key] > LIFT_THRESHOLD_M)}
        r = g.get("robot") or {}
        contacts = [str(c) for c in (r.get("objects_in_contact") or [])]
        closed = float(r.get("gripper_closedness", 0.0))
        robot = ({"grasped_object": contacts[0] if contacts else None, "objects_in_contact": contacts}
                 if closed > GRASP_CLOSEDNESS_THRESHOLD else {"grasped_object": None, "objects_in_contact": []})
        robot["gripper_closedness"] = closed
        robot["raw_contacts"] = list(contacts)          # ungated: wide objects are held below the closure gate
        ee = r.get("ee_pos")
        robot["ee_pos"] = [float(x) for x in ee] if ee is not None else []
        st = g.get("subtask") or {}
        completed, total = int(st.get("completed", 0)), int(st.get("total", 0))
        oc = {str(k): bool(v) for k, v in (st.get("object_completed") or {}).items()}
        targets = [c["object"] for c in (st.get("conditions") or []) if c.get("object") in objs]
        targets = list(dict.fromkeys(targets + [k for k in oc if k in objs]))
        asc = st.get("all_subtask_conditions") or {}
        return {"target_objects": targets, "object_states": objs, "robot": robot, "completed": completed, "total": total,
                "current_subtask_satisfied": bool(asc.get(f"subtask_{completed}", False)) or (total > 0 and completed >= total),
                "object_completed": oc, "score": float(st.get("score", 0.0) or 0.0)}

    def cam_image(self, cam: str, env_id: int) -> Image.Image:
        img = self.obs["image_obs"][cam][env_id]
        arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        return Image.fromarray(arr[..., :3])

    def save_frames(self, s: Slot):
        """Current exterior frame (native), its HISTORY_WIDTH copy and the current wrist frame, as JPEG."""
        im = self.cam_image("over_shoulder_left_camera", s.env_id)
        d = os.path.join(FRAMES, s.sid)
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, f"t{len(s.turn_io):03d}")
        s.current = base + ".jpg"
        im.save(s.current, "JPEG", quality=JPEG_QUALITY)
        s.current_hist = None
        if im.width > HISTORY_WIDTH:
            s.current_hist = base + "_h.jpg"
            im.resize((HISTORY_WIDTH, int(im.height * HISTORY_WIDTH / im.width)), Image.BILINEAR).save(
                s.current_hist, "JPEG", quality=JPEG_QUALITY)
        s.current_wrist = base + "_w.jpg"
        self.cam_image("wrist_cam", s.env_id).save(s.current_wrist, "JPEG", quality=JPEG_QUALITY)


sim = Sim()
cmd_q: "queue.Queue[tuple]" = queue.Queue()
lock = threading.Lock()
out_lock = threading.Lock()
judge_lock = threading.Lock()   # outcome(): /close judges slots from several request threads
group: Group | None = None
waiters: dict = {}   # FIFO /claim queue: key -> [first-claim wall time, monotonic time of the last poll]
sessions: dict[str, tuple[Group, Slot]] = {}
sid_counter = [0]


def fifo_head(key, since=None):
    """(under lock) Record this claimer, drop waiters that stopped polling, and return an OLDER live waiter's key
    (served first) or None."""
    now = time.monotonic()
    if since is not None:
        w = waiters.get(key)
        waiters[key] = [min(since, w[0]) if w else since, now]
    for k in [k for k, w in waiters.items() if now - w[1] > CLAIM_FIFO_TTL_S]:
        del waiters[k]
    if not waiters:
        return None
    head = min(waiters, key=lambda k: (waiters[k][0], k))
    return None if head == key else head


def data_uri(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")


def render(s: Slot) -> dict:
    """The planner's next prompt: system prompt, text and frames (history, current exterior, current wrist)."""
    prompt = next_action_template_v1_freeform(sim.env_cfg.instruction, num_history_images=len(s.history))
    return {"system": SYSTEM_PROMPT, "prompt": prompt, "goal": sim.env_cfg.instruction,
            "frames": [data_uri(p) for p in s.history + [s.current, s.current_wrist]]}


def judge_episode(s: Slot) -> None:
    """Final verdicts: decision t is judged on its own snapshot, the previous decision and the NEXT snapshot (the
    state at close for the last one), which confirms an empty gripper by motion."""
    task_text = getattr(sim.env_cfg, "instruction", "") or ""
    held_prev, turn_fams = None, []    # built locally and assigned once: a reader never sees a half-built list
    n = len(s.turn_io)
    for i in range(n):
        instr, narr, fb = s.turn_io[i]
        ev = s.turn_evs[i]
        nxt = s.turn_evs[i + 1] if i + 1 < n else (s.ev or None)
        prev = {"instruction": s.turn_io[i - 1][0], "ev": s.turn_evs[i - 1], "held": held_prev} if i else None
        r = judge_v5(instr, ev, prev, used_fallback=fb, next_ev=nxt, narration=narr, task_text=task_text,
                     goals=sim.judge_goals)
        fams = r["families"]
        held_prev = r["held"]
        turn_fams.append(fams)
        s.turns[i]["families"] = fams
        s.turns[i]["violations"] = decision_violations(fams)
    s.turn_fams = turn_fams


def outcome(s: Slot) -> dict:
    """Judge one rollout and compute its reward. Serialised: a session closed twice (the agent loop closes again after
    a failed /close) is judged from two request threads."""
    with judge_lock:
        judge_episode(s)
        out = episode_reward(s.success, s.score, s.turn_fams, lam=args.lam)
        fams: dict[str, int] = {}
        for fs in s.turn_fams:
            for f in fs:
                fams[f] = fams.get(f, 0) + 1
        return {**out, "success": bool(s.success), "score": float(s.score), "families": fams,
                "turn_families": [list(fs) for fs in s.turn_fams], "n_decisions": len(s.turn_io), "truncated": s.truncated}


def sim_loop():
    """Main thread: run queued start/step commands; Flask threads only enqueue and wait."""
    global group
    while simulation_app.is_running():
        try:
            kind, g = cmd_q.get(timeout=0.5)
        except queue.Empty:
            with lock:
                g = group
            if g is not None:
                maybe_start(g)
                maybe_step(g)
                sweep(g)
            continue
        if kind == "start":
            try:
                try:
                    sim.ensure_env(g.task)
                    sim.reset_episode(g)
                except Exception:
                    if not sim.env_jitter:
                        raise
                    log.exception("group start failed with pose jitter; rebuilding %s with the fixed layout", g.task)
                    sim.ensure_env(g.task, jitter=False, force=True)
                    sim.reset_episode(g)
                for s in g.slots.values():
                    s.result = {"ok": True}
                g.started = True
            except Exception as e:
                log.exception("group start failed")
                for s in g.slots.values():
                    s.result = {"error": f"start_failed: {type(e).__name__}: {e}"}
                    s.done = s.closed = True
                with lock:
                    group = None
            g.start_ev.set()
        elif kind == "step":
            try:
                sim.execute(g)
            except Exception as e:
                log.exception("group step failed")
                for s in g.slots.values():
                    if s.pending is not None:
                        s.result = {"error": f"step_failed: {type(e).__name__}: {e}"}
                        s.done = True
            for s in g.slots.values():
                if s.pending is not None:
                    if s.result is None:
                        s.result = {**render(s), "done": s.done, "task_success": 1.0 if s.success else 0.0}
                    ev = s.pending_ev
                    s.pending = s.pending_ev = None
                    if ev is not None:
                        ev.set()
            g.first_pending_at = None


def maybe_start(g: Group):
    if g.started or g.start_ev.is_set() or not g.slots:
        return
    if len(g.slots) >= NUM_ENVS or time.monotonic() - g.opened_at >= JOIN_S:
        cmd_q.put(("start", g))
        g.started = True          # provisional; start_ev signals completion


def maybe_step(g: Group):
    """Step the group when every live slot has decided, or when the first decision has waited STEP_TIMEOUT_S
    (stragglers keep their previous instruction)."""
    if not g.start_ev.is_set():
        return
    live = [s for s in g.slots.values() if not s.done and not s.closed]
    waiting = [s for s in live if s.pending is not None]
    if not waiting:
        return
    if len(waiting) == len(live) or (g.first_pending_at and time.monotonic() - g.first_pending_at >= STEP_TIMEOUT_S):
        cmd_q.put(("step", g))
        for s in waiting:
            s.result = None
        g.first_pending_at = float("inf")   # not enqueued again before the step runs


def sweep(g: Group):
    """Expire unused reservations, close abandoned slots, retire the finished group."""
    global group
    now = time.monotonic()
    if not g.started and not g.slots and now - g.opened_at > CLAIM_TTL_S:
        with lock:
            if group is g:
                group = None
        log.warning("claim for key %s expired with no member", g.key)
        return
    for s in g.slots.values():
        if not s.closed and s.pending is None and now - s.touched > SESSION_TTL_S:
            log.warning("sweeping abandoned session %s", s.sid)
            s.closed = s.done = True
    if g.start_ev.is_set() and all(s.closed for s in g.slots.values()):
        with lock:
            if group is g:
                group = None


app = Flask("robolab_pool")


def _task_and_key(d):
    idx = int(d["state_idx"])
    return (TASKS[idx] if 0 <= idx < len(TASKS) else None), str(d.get("group_key") or "")


@app.route("/claim", methods=["POST"])
def claim():
    """Reserve this pool for one GRPO group without blocking; other keys get 503 until the group ends."""
    global group
    d = request.get_json(force=True)
    task, key = _task_and_key(d)
    if task is None or not key:
        return jsonify({"error": f"bad claim: {d}"}), 400
    if d.get("withdraw"):   # the waiter claimed another pool
        with lock:
            waiters.pop(key, None)
        return jsonify({"ok": True, "withdrawn": True})
    since = float(d.get("since") or time.time())
    with lock:
        g = group
        if g is not None and g.key == key and g.task == task and not g.started and len(g.slots) < NUM_ENVS:
            waiters.pop(key, None)
            return jsonify({"ok": True, "claimed": False})
        older = fifo_head(key, since)
        if g is None and older is None:
            waiters.pop(key, None)
            group = Group(task=task, key=key)
            return jsonify({"ok": True, "claimed": True})
        return jsonify({"error": "no_free_session_worker", "busy": len(g.slots) if g else 0, "queued": len(waiters)}), 503


@app.route("/reset", methods=["POST"])
def reset():
    global group
    d = request.get_json(force=True)
    task, key = _task_and_key(d)
    if task is None or not key:
        return jsonify({"error": f"bad reset: {d}"}), 400
    with lock:
        g = group
        if g is None and fifo_head(key) is not None:   # an older key is queued: it claims first
            return jsonify({"error": "no_free_session_worker", "busy": 0, "queued": len(waiters)}), 503
        if g is None:
            g = group = Group(task=task, key=key)
        elif g.task != task or g.key != key or g.started or len(g.slots) >= NUM_ENVS:
            return jsonify({"error": "no_free_session_worker", "busy": len(g.slots)}), 503
        sid_counter[0] += 1
        sid = f"r{sid_counter[0]}e{len(g.slots)}"
        s = Slot(sid=sid, env_id=len(g.slots))
        g.slots[sid] = s
        sessions[sid] = (g, s)
    g.start_ev.wait(timeout=JOIN_S + 900)
    if s.result is None or "error" in s.result:
        sessions.pop(sid, None)
        return jsonify({"error": (s.result or {}).get("error", "start_timeout")}), 503
    s.result, s.touched = None, time.monotonic()
    return jsonify({"session_id": sid, **render(s)})


@app.route("/step", methods=["POST"])
def step():
    d = request.get_json(force=True)
    sid = d["session_id"]
    if sid not in sessions:
        return jsonify({"error": "unknown_session"}), 404
    g, s = sessions[sid]
    if s.closed:
        return jsonify({"error": "session_closed"}), 409
    if s.done:
        return jsonify({**render(s), "done": True, "task_success": 1.0 if s.success else 0.0})
    text = str(d.get("action", ""))
    instruction, used_fallback, meta = next_action_parser_v1_freeform(text, fallback=s.instruction or sim.env_cfg.instruction)
    narration = " ".join(str((meta or {}).get(k) or "") for k in ("observation", "progress"))
    s.turn_evs.append(copy.deepcopy(s.ev or {}))
    s.turn_io.append((instruction, narration, used_fallback))
    grasped = ((s.ev or {}).get("robot") or {}).get("grasped_object")
    s.turns.append({"text": text, "instruction": instruction, "t": time.time(),
                    "used_fallback": used_fallback, "grasped": grasped, "score_before": float(s.score), "frame": s.current})
    s.instruction = instruction
    s.history.append(s.current_hist or s.current)
    if len(s.history) > MAX_HISTORY:
        s.history.pop(0)
    ev = threading.Event()
    with lock:
        s.pending, s.pending_ev, s.result = {"text": text}, ev, None
        s.touched = time.monotonic()
        if g.first_pending_at is None:
            g.first_pending_at = time.monotonic()
    ev.wait(timeout=STEP_TIMEOUT_S + 3600)
    r = s.result or {"error": "step_timeout"}
    s.result = None
    return jsonify(r), (500 if "error" in r else 200)


@app.route("/close", methods=["POST"])
def close():
    """Reward of this rollout, judged once the whole group is done: until this slot is closed, its snapshot (the state
    its last decision is judged on) and its score follow the group's remaining steps."""
    d = request.get_json(force=True)
    sid = d["session_id"]
    if sid not in sessions:
        return jsonify({"error": "unknown_session"}), 404
    g, s = sessions[sid]
    with lock:
        s.done = True            # the barrier stops waiting for this slot
    deadline = time.monotonic() + GROUP_WAIT_S
    while not all(x.done for x in g.slots.values()) and time.monotonic() < deadline:
        s.touched = time.monotonic()
        time.sleep(2)
    out = outcome(s)
    with lock:
        s.closed = s.done = True
    sessions.pop(sid, None)
    rec = {"sid": sid, "task": g.task, "instruction_type": g.instruction_type, "goal": g.goal, "env_id": s.env_id,
           "episode": g.episode, "t_open": s.t_open, "t_close": time.time(), "frames_dir": os.path.join(FRAMES, sid),
           **out, "turns": s.turns}
    try:
        with out_lock, open(OUTCOMES, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError as e:
        log.warning("outcomes write failed for %s: %s", sid, e)
    return jsonify(out)


@app.route("/health")
def health():
    with lock:
        g = group
    return jsonify({"workers_live": NUM_ENVS, "sessions_busy": len(g.slots) if g else 0,
                    "task": g.task if g else None, "group_key": g.key if g else None,
                    "episodes": sim.episode_counter, "config": CONFIG})


threading.Thread(target=lambda: app.run(host=args.bind, port=args.port, threaded=True, use_reloader=False),
                 daemon=True, name="flask").start()
log.info("listening on %s:%d (%s, %d calls/decision, lam %s)", args.bind, args.port, args.executor, CALLS, args.lam)
try:
    sim_loop()
finally:
    if sim.env is not None:
        sim.env.close()
    simulation_app.close()
