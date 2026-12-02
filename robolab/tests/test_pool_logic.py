"""Logic of insync_robolab/pool.py that does not need the simulator: judging at /close and the executor client.

pool.py starts Isaac Sim when it is imported, so these tests compile the named top-level definitions from its source
and run them against stand-ins for the module globals they read (the judge and the reward are the real ones)."""
import __future__

import ast
import copy
import os
import random
import sys
import threading
import types

import pytest

ROBOLAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROBOLAB, ".."), ROBOLAB]   # repository root (common/), robolab/

from common.judge_v5 import judge_v5  # noqa: E402
from insync_robolab.reward import decision_violations, episode_reward  # noqa: E402

POOL = os.path.join(ROBOLAB, "insync_robolab", "pool.py")


def pool_defs(*names, **namespace):
    """Execute the top-level functions and simple assignments called `names` from pool.py in `namespace`."""
    def name_of(node):
        if isinstance(node, ast.FunctionDef):
            return node.name
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            return node.targets[0].id
        return None
    body = [n for n in ast.parse(open(POOL).read()).body if name_of(n) in names]
    assert sorted(name_of(n) for n in body) == sorted(names), "pool.py no longer defines one of %s" % (names,)
    code = compile(ast.Module(body=body, type_ignores=[]), POOL, "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)
    return types.SimpleNamespace(**namespace)


OBJECTS = {"left_bin": (0.61, 0.38, 0.0), "right_bin": (0.60, -0.31, 0.0), "red_hammer": (0.27, 0.12, 0.02),
           "husky_hammer": (0.48, -0.17, 0.11), "cordless_drill": (0.40, -0.03, 0.03), "spring_clamp": (0.61, 0.12, 0.18)}
INSTRUCTIONS = ["pick up the red hammer and place it in the blue bin", "put the drill in the grey bin",
                "pick up the yellow hammer", "place the hammer in the bin"]


def snapshot(held=None):
    """A ground-truth snapshot in the format of pool.py's Sim.evidence()."""
    states = {k: {"pos": list(v), "z_lift": 0.0, "displacement": 0.0, "lifted": False} for k, v in OBJECTS.items()}
    robot = {"grasped_object": held, "objects_in_contact": [held] if held else [], "ee_pos": [0.5, 0.0, 0.4],
             "gripper_closedness": 0.6 if held else 0.0, "raw_contacts": [held] if held else []}
    targets = ["red_hammer", "husky_hammer"]
    return {"object_states": states, "robot": robot, "target_objects": targets, "completed": 0, "total": 2,
            "current_subtask_satisfied": False, "object_completed": {t: False for t in targets}, "score": 0.0}


def rollout(n, rng):
    """The fields of a finished pool Slot that the judging reads."""
    s = types.SimpleNamespace(turn_io=[], turn_evs=[], turns=[], turn_fams=[], ev=snapshot(), success=False, score=0.0,
                              truncated=None, done=True)
    for _ in range(n):
        s.turn_io.append((rng.choice(INSTRUCTIONS), "The robot arm is above the table. One hammer is in the bin.", False))
        s.turn_evs.append(snapshot(rng.choice([None, "cordless_drill", "red_hammer"])))
        s.turns.append({})
    return s


def judging(**override):
    ns = dict(judge_v5=judge_v5, decision_violations=decision_violations,
              episode_reward=episode_reward, threading=threading, args=types.SimpleNamespace(lam=0.25),
              sim=types.SimpleNamespace(env_cfg=types.SimpleNamespace(instruction="Put the hammers in the bin"),
                                        judge_goals=None))
    ns.update(override)
    return pool_defs("judge_lock", "judge_episode", "outcome", **ns)


def test_outcome_is_the_reward_of_the_judged_decisions():
    pool, s = judging(), rollout(8, random.Random(0))
    out = pool.outcome(s)
    assert out["n_decisions"] == len(out["turn_families"]) == len(out["turn_penalty"]) == 8
    assert any(out["turn_families"]), "the synthetic rollout should carry judge flags"
    assert out["reward"] == episode_reward(False, 0.0, out["turn_families"], lam=0.25)["reward"]
    assert [t["families"] for t in s.turns] == out["turn_families"]
    assert pool.outcome(s) == out                                  # judging again changes nothing


def test_a_second_closer_cannot_corrupt_a_rollout_being_judged():
    """A session closed twice (the agent loop closes again after a failed /close): thread B judges the rollout that
    thread A is in the middle of judging. Both must get the single-threaded result, and B must wait for A."""
    s = rollout(8, random.Random(1))
    truth = judging().outcome(copy.deepcopy(s))
    second, waited = [], []

    def judge_v5_then_second_closer(*a, **k):
        r = judge_v5(*a, **k)
        if not second:
            t = threading.Thread(target=lambda: second.append(pool.outcome(s)))
            second.append(t)
            t.start()
            t.join(timeout=0.2)
            waited.append(t.is_alive())
        return r

    pool = judging(judge_v5=judge_v5_then_second_closer)
    first = pool.outcome(s)
    second[0].join(timeout=30)
    assert first == truth
    assert second[1] == truth
    assert waited == [True], "outcome() calls are not serialised"
    assert len(s.turn_fams) == len(s.turn_io)


class _FakeCosmos3Client:
    def __init__(self, remote_host="localhost", remote_port=8000):
        self.remote_host, self.remote_port = remote_host, remote_port


@pytest.mark.parametrize("servers, pool_port, want", [
    (["10.0.0.5:28001"], 18900, ("10.0.0.5", 28001)),
    (["a:28001", "b:28002", "c:28003"], 18900, ("a", 28001)),           # 18900 % 3 == 0
    (["a:28001", "b:28002", "c:28003"], 18901, ("b", 28002)),
    (["a:28001", "b:28002", "c:28003"], 18902, ("c", 28003)),
])
def test_cosmos3_base_client_connects_to_a_listed_server(monkeypatch, servers, pool_port, want):
    """The base client (chunk cache / packer) connects to one of --executor-servers, chosen by the pool's port."""
    fake = types.ModuleType("policies.cosmos3.client")
    fake.Cosmos3Client = _FakeCosmos3Client
    for name, mod in (("policies", types.ModuleType("policies")), ("policies.cosmos3", types.ModuleType("policies.cosmos3")),
                      ("policies.cosmos3.client", fake)):
        monkeypatch.setitem(sys.modules, name, mod)
    args = types.SimpleNamespace(executor="cosmos3", executor_port=8020, port=pool_port)
    pool = pool_defs("make_executor_client", args=args, EXEC_SERVERS=servers)
    client = pool.make_executor_client()
    assert (client.remote_host, client.remote_port) == want
    assert isinstance(client.remote_port, int)


def test_agent_loop_logs_every_judge_family():
    """agent_loop.py imports verl, so its V5_FAMILIES is read from the source. The families the judge can emit are the
    names its fams.add(...) calls write in common/judge_v5.py."""
    from common.judge_v5 import ACTION

    def names(e):
        if isinstance(e, ast.Constant) and isinstance(e.value, str):
            return {e.value}
        return names(e.body) | names(e.orelse) if isinstance(e, ast.IfExp) else set()
    judge = ast.parse(open(os.path.join(ROBOLAB, "..", "common", "judge_v5.py")).read())
    emitted = {n for c in ast.walk(judge) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
               and c.func.attr == "add" and getattr(c.func.value, "id", None) == "fams" for a in c.args for n in names(a)}
    src = open(os.path.join(ROBOLAB, "insync_robolab", "agent_loop.py")).read()
    node = next(n for n in ast.parse(src).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "V5_FAMILIES")
    logged = ast.literal_eval(node.value)
    assert len(set(logged)) == len(logged)
    assert set(logged) == emitted == set(ACTION) | {"format_failure"}
