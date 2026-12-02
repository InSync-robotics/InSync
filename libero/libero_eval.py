#!/usr/bin/env python3
"""Parallel LIBERO-PRO evaluation of pi0.5 (openpi websocket server) alone or under a VLM planner (python 3.8 sim venv).

pi0.5 alone: the task instruction goes straight to pi0.5, as in openpi/examples/libero/main.py (256 px renders rotated
180 deg, resize-with-pad to 224, 8-d state, 5 of the 10 predicted actions executed per call, 10 settle steps, per-suite
step limits). The episode protocol is adapted from openpi examples/libero/main.py (Copyright The openpi authors,
Apache-2.0); quat2axisangle is adapted from robosuite (MIT), see the comment above it.

Planner (--planner-url): a VLM behind an OpenAI-compatible server writes pi0.5's prompt with the next-goal template of
common/prompts.py. It decides before the first action and then after every --decision-calls pi0.5 calls. It sees the goal,
up to --max-history earlier third-person frames, the current third-person frame and the wrist frame (256 px). Each
decision is written to <out>/decisions.jsonl with the simulator ground truth at that instant (gt_snapshot) for the judge.
A planner answer that cannot be parsed keeps the previous instruction (the goal at the first decision), as in VoLo. A
planner that cannot be reached is an error: the run does not start, or the episode is recorded with "error".

Output: <out>/episodes.jsonl (one line per episode; finished episodes are skipped on restart, episodes that ended with an
error are run again), <out>/decisions.jsonl, <out>/args.json (the arguments and the planner's model path). A rerun into
an existing <out> stops unless the planner and the settings in SAME_RUN equal those in args.json. Exit status: 0 only
when every episode ran without an error.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pathlib
import signal
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))    # repo root, for `common`
from common import prompts  # noqa: E402

SUITES = ("libero_spatial_task,libero_spatial_swap,libero_object_task,libero_object_swap,"
          "libero_goal_task,libero_goal_swap,libero_10_task,libero_10_swap")
BASE_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
DUMMY = [0.0] * 6 + [-1.0]
SETTLE = 10
# settings that change what an episode is; "planner" = the model path the planner server loaded (None: pi0.5 alone)
SAME_RUN = ("planner", "init_offset", "seed", "replan", "decision_calls", "max_history", "planner_temperature")


def max_steps(suite):
    for base in sorted(BASE_STEPS, key=len, reverse=True):
        if suite == base or suite.startswith(base + "_"):
            return BASE_STEPS[base]
    raise ValueError("no step limit for suite " + suite)


# Adapted from robosuite transform_utils.quat2axisangle (MIT License, Copyright (c) 2022 Stanford Vision and Learning Lab
# and UT Robot Perception and Learning Lab), via openpi examples/libero/main.py.
def quat2axisangle(quat):
    import numpy as np
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(1.0, max(-1.0, quat[3]))
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def gt_snapshot(env, obs):
    """Simulator ground truth in the fields judge_v5 reads (robot / object_states / conditions).

    raw_contacts: objects with both finger pads in contact (robosuite _check_grasp). touching: objects touched by any
    other gripper geom; the two-pad test can drop out for an instant on a held object, so the judge treats a touch with a
    non-open gripper as an uncertain hold (judge_libero.held_now_libero). If a contact test raises, raw_contacts is None
    (unknown, not "no contact") and the judge falls back to its position test instead of reading the gripper as empty.
    """
    e = env.env
    grip = e.robots[0].gripper
    q = [float(v) for v in obs["robot0_gripper_qpos"]]
    closed = 1.0 - min(1.0, (abs(q[0]) + abs(q[1])) / 0.0775)      # both fingers at +-0.0387 when fully open
    objs, contacts, touching, contact_ok = {}, [], [], True
    for n, o in e.objects_dict.items():
        objs[n] = {"pos": [round(float(v), 4) for v in e.sim.data.body_xpos[e.obj_body_id[n]]]}
        try:
            if e._check_grasp(gripper=grip, object_geoms=o):
                contacts.append(n)
            elif e.check_contact(grip, o):
                touching.append(n)
        except Exception:
            contact_ok = False
    for n in e.fixtures_dict:
        try:
            objs[n] = {"pos": [round(float(v), 4) for v in e.sim.data.body_xpos[e.obj_body_id[n]]]}
        except Exception:
            pass
    conds = []
    for g in e.parsed_problem["goal_state"]:
        try:
            ok = bool(e._eval_predicate(g))
        except Exception:
            ok = None
        conds.append({"predicate": [str(x) for x in g], "object": str(g[1]) if len(g) > 1 else None, "satisfied": ok})
    return {"robot": {"ee_pos": [round(float(v), 4) for v in obs["robot0_eef_pos"]], "gripper_qpos": [round(v, 5) for v in q],
                      "gripper_closedness": round(closed, 3), "raw_contacts": contacts if contact_ok else None,
                      "touching": touching},
            "object_states": objs, "conditions": conds, "total": len(conds),
            "completed": sum(1 for c in conds if c["satisfied"]),
            "target_objects": [str(x) for x in (e.parsed_problem.get("obj_of_interest") or []) if x in e.objects_dict]}


def check_planner(url, model, timeout=10):
    """Stop before the first episode when the planner server cannot be reached or does not serve `model`. Returns the
    model path the server loaded (vLLM lists it as "root"), or `model` when the server does not say."""
    import urllib.request
    models = url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(models, timeout=timeout) as r:
            served = {str(m.get("id")): m for m in json.loads(r.read().decode()).get("data") or []}
    except Exception as e:
        raise SystemExit("planner: GET %s failed (%s: %s). Start the server (serve_planner.sh) and pass its base url "
                         "(.../v1) as --planner-url." % (models, type(e).__name__, e))
    if model not in served:
        raise SystemExit("planner: %s does not serve --planner-model %r (served: %s)" % (url, model, ", ".join(served) or "none"))
    return str(served[model].get("root") or model)


def ask_planner(args, session, goal, history, cur, wrist):
    """One planner call. Returns (raw text, latency s). Raises when the server gives no answer in 3 attempts, so the
    episode is recorded with an error and run again on restart instead of continuing without the planner."""
    import base64
    import io
    from PIL import Image

    def b64(im):
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    frames = list(history) + [cur, wrist]
    text = prompts.next_action_template_v1_freeform(goal, num_history_images=len(history))
    content = [{"type": "image_url", "image_url": {"url": b64(f)}} for f in frames] + [{"type": "text", "text": text}]
    body = {"model": args.planner_model, "temperature": args.planner_temperature, "max_tokens": 512,
            "messages": [{"role": "system", "content": prompts.SYSTEM_PROMPT}, {"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    for attempt in range(3):
        try:
            r = session.post(args.planner_url.rstrip("/") + "/chat/completions", json=body, timeout=180)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"], time.time() - t0
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def worker(wid, args, units, results):
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.egl_gpu is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_gpu)
    import numpy as np
    import imageio
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy

    ports = [int(x) for x in str(args.port).split(",")]
    port = ports[wid % len(ports)]                       # several pi0.5 servers: workers are spread round-robin
    client = [websocket_client_policy.WebsocketClientPolicy(args.host, port)]

    def infer(element):
        """pi0.5 call that reconnects and retries when the server drops the websocket."""
        for attempt in range(4):
            try:
                return client[0].infer(element)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
                client[0] = websocket_client_policy.WebsocketClientPolicy(args.host, port)

    session = None
    if args.planner_url:
        import requests
        session = requests.Session()
    bdict = benchmark.get_benchmark_dict()
    suites = {}

    def prep(im):
        im = np.ascontiguousarray(im[::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(im, 224, 224))

    while True:
        unit = units.get()
        if unit is None:
            return
        suite, task_id, episodes = unit
        try:
            if suite not in suites:
                suites[suite] = bdict[suite]()
            ts = suites[suite]
            task = ts.get_task(task_id)
            inits = ts.get_task_init_states(task_id)
            bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
            env.seed(args.seed)
            # benchmark.Task.language is derived from the file name, and the perturbed suites keep the original file
            # names, so for *_task it is the unperturbed sentence. The BDDL (:language ...) text matches the goal.
            goal_text = str(getattr(env, "language_instruction", "") or task.language)
        except Exception:
            for ep in episodes:
                results.put(dict(suite=suite, task_id=task_id, episode=ep, success=False, error=traceback.format_exc()[-1500:]))
            continue
        limit = max_steps(suite)
        for ep in episodes:
            parent = mp.parent_process()         # None when not started by multiprocessing
            if parent is not None and not parent.is_alive():     # the parent was killed: do not run on as an orphan
                return
            rec = dict(suite=suite, task_id=task_id, task=task.name, language=goal_text, file_language=task.language, episode=ep,
                       n_init=int(len(inits)), init_idx=int(args.init_offset + ep), worker=wid)
            t0 = time.time()
            done, t, calls, err = False, 0, 0, None
            instruction, history, decisions, since = (None if args.planner_url else goal_text), [], [], 0
            try:
                if args.init_offset + ep >= len(inits):
                    raise ValueError("initial state %d outside the %d stored states" % (args.init_offset + ep, len(inits)))
                env.reset()
                obs = env.set_init_state(inits[args.init_offset + ep])
                plan = []
                while t < limit + SETTLE:
                    if t < SETTLE:
                        obs, _, done, _ = env.step(DUMMY)
                        t += 1
                        continue
                    img, wrist = prep(obs["agentview_image"]), prep(obs["robot0_eye_in_hand_image"])
                    if args.planner_url and not plan and (instruction is None or since >= args.decision_calls):
                        # the planner gets the upright 256 px renders; pi0.5 gets the 224 px resize
                        pimg = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        pwrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        past = history[-args.max_history:] if args.max_history > 0 else []
                        raw, lat = ask_planner(args, session, goal_text, past, pimg, pwrist)
                        prev = instruction or goal_text
                        instruction, fb, meta = prompts.next_action_parser_v1_freeform(raw or "", fallback=prev)
                        decisions.append(dict(suite=suite, task_id=task_id, episode=ep, turn=len(decisions), t=int(t - SETTLE),
                                              goal=goal_text, raw=raw, instruction=instruction, used_fallback=bool(fb),
                                              meta=meta, latency_s=round(lat, 2), gt=gt_snapshot(env, obs)))
                        history.append(pimg)
                        since = 0
                        if args.decision_frames:
                            fd = pathlib.Path(args.out) / "frames" / suite
                            fd.mkdir(parents=True, exist_ok=True)
                            stem = "%02d_ep%d_d%02d" % (task_id, ep, len(decisions) - 1)
                            imageio.imwrite(str(fd / (stem + "_agent.png")), pimg)
                            imageio.imwrite(str(fd / (stem + "_wrist.png")), pwrist)
                    if not plan:
                        state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                        chunk = infer({"observation/image": img, "observation/wrist_image": wrist,
                                       "observation/state": state, "prompt": instruction})["actions"]
                        calls += 1
                        since += 1
                        plan = list(chunk[: args.replan])
                    obs, _, done, _ = env.step(plan.pop(0).tolist())
                    if done:
                        break
                    t += 1
            except Exception:
                err = traceback.format_exc()[-1500:]
            rec.update(success=bool(done), steps=int(t - SETTLE), pi05_calls=calls, wall_s=round(time.time() - t0, 1))
            if args.planner_url:
                try:
                    final = gt_snapshot(env, obs)
                except Exception:
                    final = None
                rec.update(n_decisions=len(decisions), n_fallback=sum(d["used_fallback"] for d in decisions),
                           decisions=decisions, final_gt=final)
            if err:
                rec["error"] = err
            results.put(rec)
        try:
            env.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--suites", default=SUITES, help="comma-separated suites (default: the 8 task / position suites)")
    ap.add_argument("--trials", type=int, default=10, help="episodes per task")
    ap.add_argument("--init-offset", type=int, default=1, help="episode e starts from stored initial state init_offset + e")
    ap.add_argument("--tasks", default="", help="comma-separated task ids within each suite (default: all)")
    ap.add_argument("--workers", type=int, default=8, help="sim processes")
    ap.add_argument("--host", default="127.0.0.1", help="pi0.5 server host")
    ap.add_argument("--port", default="8000", help="pi0.5 server port, or a comma list (one server per port, same host)")
    ap.add_argument("--replan", type=int, default=5, help="actions executed per pi0.5 call")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--egl-gpu", type=int, default=None, help="GPU for MuJoCo EGL rendering")
    ap.add_argument("--planner-url", default="", help="OpenAI-compatible base url (.../v1); empty = pi0.5 alone")
    ap.add_argument("--planner-model", default="planner", help="served model name")
    ap.add_argument("--planner-temperature", type=float, default=0.0)
    ap.add_argument("--decision-calls", type=int, default=10, help="pi0.5 calls between planner decisions")
    ap.add_argument("--max-history", type=int, default=5,
                    help="earlier frames shown to the planner (0: none). A request carries this many frames plus the current "
                         "frame and the wrist frame; serve_planner.sh accepts 8 images per request")
    ap.add_argument("--decision-frames", type=int, default=0, help="1: save the planner's agent/wrist frames (PNG) at every decision")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    epf = out / "episodes.jsonl"
    done = set()
    if epf.exists():
        for line in epf.open():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["suite"], r["task_id"], r["episode"]))

    from libero.libero import benchmark
    bdict = benchmark.get_benchmark_dict()
    want = [int(x) for x in args.tasks.split(",") if x != ""]
    units_list = []
    for suite in args.suites.split(","):
        n = bdict[suite]().n_tasks
        for tid in (want or range(n)):
            eps = [e for e in range(args.trials) if (suite, tid, e) not in done]
            if eps:
                units_list.append((suite, tid, eps))
    total = sum(len(u[2]) for u in units_list)
    print("episodes to run: %d (already done: %d) in %d task units" % (total, len(done), len(units_list)), flush=True)
    if not total:
        return
    record = dict(vars(args), planner=check_planner(args.planner_url, args.planner_model) if args.planner_url else None)
    if epf.exists() and (out / "args.json").exists():
        old = json.loads((out / "args.json").read_text())
        diff = ["%s %r, now %r" % (k, old.get(k), record[k]) for k in SAME_RUN if old.get(k) != record[k]]
        if diff:
            raise SystemExit("%s holds episodes of another run (%s): use a new --out" % (out, "; ".join(diff)))
    (out / "args.json").write_text(json.dumps(record, indent=1))
    ctx = mp.get_context("spawn")
    units, results = ctx.Queue(), ctx.Queue()
    for u in units_list:
        units.put(u)
    nw = min(args.workers, len(units_list))
    for _ in range(nw):
        units.put(None)
    procs = [ctx.Process(target=worker, args=(i, args, units, results), daemon=True) for i in range(nw)]
    for p in procs:
        p.start()

    def stop(signum, frame):
        for p in procs:
            p.terminate()
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    got, succ, errors, t0 = 0, 0, 0, time.time()
    with epf.open("a") as f:
        while got < total:
            try:
                r = results.get(timeout=30)
            except Exception:
                if not any(p.is_alive() for p in procs):
                    print("all workers exited with %d/%d episodes" % (got, total), flush=True)
                    break
                continue
            dec = r.pop("decisions", None)
            if dec is not None:
                with (out / "decisions.jsonl").open("a") as fd:
                    for d in dec:
                        fd.write(json.dumps(d) + "\n")
            f.write(json.dumps(r) + "\n")
            f.flush()
            got += 1
            succ += bool(r.get("success"))
            errors += "error" in r
            if got % 10 == 0 or got == total:
                print("%d/%d  success %d  %.0f s  last %s/%s" % (got, total, succ, time.time() - t0, r["suite"], r.get("task", "?")), flush=True)
    print("EVAL_DONE %d/%d" % (got, total), flush=True)
    if got < total or errors:
        raise SystemExit("incomplete: %d of %d episodes did not run and %d ended with an error (see \"error\" in %s); "
                         "run the same command again to resume" % (total - got, total, errors, epf))


if __name__ == "__main__":
    main()
