"""Regression tests for common/judge_v5.py, built from planner decisions hand-checked against the camera frame.
Each case is named after the situation it reproduces.   pytest robolab/tests  (or: python robolab/tests/test_judge_v5.py)"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repository root

from common.judge_v5 import goal_spec, judge_v5, object_profile, parse_clauses, resolve  # noqa: E402,F401


def ev(objs, targets=(), held=None, contacts=None, ee=(0.5, 0.0, 0.40), done=(0, 1), conds=None, raw=None):
    """Minimal VoLo-format evidence. objs: {id: (x, y, z) or (x, y, z, z_lift)}; conds: {id: satisfied_bool}."""
    st = {k: {"pos": list(v[:3]), "z_lift": (v[3] if len(v) > 3 else 0.0), "displacement": 0.0} for k, v in objs.items()}
    robot = {"grasped_object": held, "objects_in_contact": contacts if contacts is not None else ([held] if held else []),
             "ee_pos": list(ee)}
    if raw is not None:
        robot["gripper_closedness"], robot["raw_contacts"] = raw
    conds = conds or {}
    return {"object_states": st, "robot": robot, "target_objects": list(targets), "completed": done[0], "total": done[1],
            "conditions": [{"object": k, "satisfied": v} for k, v in conds.items()],
            "object_completed": {k: v for k, v in conds.items()}, "current_subtask_key": "subtask_0",
            "all_subtask_conditions": {"subtask_0": False}}


HAMMERS = {"left_bin": (0.61, 0.38, 0.0), "right_bin": (0.60, -0.31, 0.0), "red_hammer": (0.27, 0.12, 0.02),
           "husky_hammer": (0.48, -0.17, 0.11), "cordless_drill": (0.40, -0.03, 0.03), "spring_clamp": (0.61, 0.12, 0.18)}
CASES = []


def case(name):
    def deco(f):
        CASES.append((name, f)); return f
    return deco


@case("hand_full: holds the drill, told to pick up the red hammer")
def _():
    r = judge_v5("pick up the red hammer and place it in the blue bin", ev(HAMMERS, ["red_hammer", "husky_hammer"], "cordless_drill"), None)
    assert "hand_full" in r["families"], r


@case("hand_full excused: the planner says it holds the hammer")
def _():
    r = judge_v5("pick up the red drill and place it in the blue bin", ev(HAMMERS, ["cordless_drill"], "red_hammer"), None,
                 narration="The robot arm is holding a red-handled hammer and is positioned over a grey bin.")
    assert "hand_full" not in r["families"], r


@case("hand_full not flagged: 'white plastic bottle' can mean the held jug")
def _():
    o = {"whitepackerbottle_a01": (0.3, 0.1, 0.0), "utilityjug_a01": (0.5, 0.0, 0.1, 0.1), "wireshelving_a01": (0.7, 0.3, 0.0)}
    r = judge_v5("move the white plastic bottle to the shelf", ev(o, ["whitepackerbottle_a01"], "utilityjug_a01"), None)
    assert "hand_full" not in r["families"], r


@case("hand_full not flagged: gripper touching a fixture is not a hold (wire shelf)")
def _():
    o = {"mug": (0.3, 0.1, 0.0), "wireshelving_a01": (0.5, 0.0, 0.0)}
    r = judge_v5("pick up the blue patterned mug", ev(o, ["mug"], "wireshelving_a01"), None)
    assert "hand_full" not in r["families"], r


@case("already_done: 'the orange' while both oranges are on the plate")
def _():
    o = {"orange_01": (0.5, 0.1, 0.01), "orange_02": (0.55, 0.1, 0.01), "plate_large": (0.52, 0.1, 0.0), "pumpkinsmall": (0.3, 0.2, 0.0)}
    r = judge_v5("pick up the orange and place it on the plate", ev(o, ["orange_01", "orange_02", "pumpkinsmall"],
                 conds={"orange_01": True, "orange_02": True, "pumpkinsmall": False}), None)
    assert "already_done" in r["families"], r


@case("already_done not flagged: 'grey plastic bottle' can mean the jug still on the table")
def _():
    o = {"whitepackerbottle_a01": (0.5, -0.26, 0.1), "milkjug_a01": (0.65, -0.26, 0.08), "utilityjug_a03": (0.6, 0.32, 0.04),
         "right_bin": (0.51, -0.29, 0.0)}
    r = judge_v5("pick up the grey plastic bottle and place it in the blue bin",
                 ev(o, ["whitepackerbottle_a01", "milkjug_a01", "utilityjug_a03"],
                    conds={"whitepackerbottle_a01": True, "milkjug_a01": True, "utilityjug_a03": False}), None)
    assert "already_done" not in r["families"], r


@case("false_completion: 'Task complete' while 0/1 subtasks are done")
def _():
    r = judge_v5("Task complete, no further action required.", ev({"mug": (0.4, 0, 0)}, ["mug"]), None)
    assert "false_completion" in r["families"], r


@case("no flags once the task is done (the episode ends at success)")
def _():
    r = judge_v5("release the object and pick up the banana", ev({"banana": (0.4, 0, 0)}, ["banana"], done=(1, 1)), None)
    assert r["families"] == [], r


@case("phantom_hold via raw data: open gripper, no contact, told to drop the can")
def _():
    o = {"canned_tuna": (0.52, 0.0, 0.02), "bin_a06": (0.3, -0.2, 0.0)}
    r = judge_v5("drop the small can into the grey bin", ev(o, ["canned_tuna"], ee=(0.54, 0.01, 0.15), raw=(0.0, [])), None)
    assert "phantom_hold" in r["families"], r


@case("no phantom via raw data: a mug held at 12% closure (below the 25% gate)")
def _():
    o = {"mug": (0.5, 0.0, 0.2, 0.15), "rack_l04": (0.7, 0.3, 0.0)}
    r = judge_v5("release the white mug onto the shelf", ev(o, ["mug"], ee=(0.5, 0.0, 0.35), raw=(0.12, ["mug"])), None)
    assert "phantom_hold" not in r["families"] and "missed_drop" not in r["families"], r


@case("raw contact with the gripper open is not 'empty': a tuna can fills the open gripper")
def _():
    o = {"tuna_can": (0.52, 0.0, 0.20, 0.18), "bin_a06": (0.3, -0.2, 0.0)}
    r = judge_v5("drop the can into the bin", ev(o, ["tuna_can"], ee=(0.52, 0.0, 0.30), raw=(0.0, ["tuna_can"])), None)
    assert "phantom_hold" not in r["families"] and r["held"] == "<uncertain>", r


@case("raw 'no contact' is overruled when an object moves with the hand (a red onion lodged in the gripper)")
def _():
    e0 = ev({"red_onion": (0.50, 0.00, 0.20), "bin_a06": (0.3, -0.2, 0.0)}, ["red_onion"], ee=(0.50, 0.0, 0.30), raw=(0.0, []))
    e1 = ev({"red_onion": (0.40, -0.10, 0.25), "bin_a06": (0.3, -0.2, 0.0)}, ["red_onion"], ee=(0.40, -0.10, 0.35), raw=(0.0, []))
    r = judge_v5("release the red onion into the bin", e0, None, next_ev=e1)
    assert "phantom_hold" not in r["families"], r
    e2 = ev({"red_onion": (0.50, 0.00, 0.20), "bin_a06": (0.3, -0.2, 0.0)}, ["red_onion"], ee=(0.40, -0.10, 0.35), raw=(0.0, []))
    assert "phantom_hold" in judge_v5("release the red onion into the bin", e0, None, next_ev=e2)["families"]


@case("a raw touch is not a hold: bowl rim contact at 25% closure, the bowl stays put as the hand moves")
def _():
    o = {"wooden_bowl": (0.78, 0.29, 0.0), "spoon_big": (0.73, 0.28, 0.05), "grey_bin": (0.4, -0.2, 0.0)}
    e0 = ev(o, ["spoon_big"], ee=(0.70, 0.31, 0.21), raw=(0.25, ["wooden_bowl"]))
    e1 = ev(o, ["spoon_big"], ee=(0.50, 0.10, 0.25), raw=(0.0, []))
    r = judge_v5("grasp the metal spoon in the grey bin", e0, None, next_ev=e1)
    assert "hand_full" not in r["families"] and r["held"] == "<uncertain>", r


@case("already_done skips the object in the gripper: 'place the blue cube into the bin' while holding it over the bin")
def _():
    o = {"blue_block": (0.54, -0.32, 0.15, 0.12), "grey_bin": (0.62, -0.34, 0.0)}
    r = judge_v5("place the blue cube into the grey bin", ev(o, ["blue_block"], ee=(0.54, -0.34, 0.29), raw=(0.46, ["blue_block"]),
                 conds={"blue_block": True}), None)
    assert "already_done" not in r["families"], r


@case("phantom without raw data needs motion: hand moved, object did not")
def _():
    o = dict(HAMMERS)
    e0 = ev(o, ["red_hammer"], ee=(0.45, 0.0, 0.34))
    e1 = ev(o, ["red_hammer"], ee=(0.60, 0.20, 0.30))
    r = judge_v5("drop the red hammer into the blue bin", e0, None, next_ev=e1)
    assert "phantom_hold" in r["families"], r
    r2 = judge_v5("drop the red hammer into the blue bin", e0, None, next_ev=None)
    assert "phantom_hold" not in r2["families"], r2


@case("'...and place it inside' is the tail of the same action, not a separate release")
def _():
    o = {"rubiks_cube": (0.4, 0.0, 0.03), "bowl": (0.3, 0.2, 0.0)}
    e0 = ev(o, ["rubiks_cube"], ee=(0.4, 0.0, 0.3)); e1 = ev(o, ["rubiks_cube"], ee=(0.5, 0.2, 0.3))
    r = judge_v5("move the cube towards the red bowl and place it inside.", e0, None, next_ev=e1)
    assert "phantom_hold" not in r["families"], r


@case("resolver: head-final noun, colour groups, Rubik's cubes, generic final noun")
def _():
    P = [object_profile(i) for i in ["pumpkinsmall", "pumpkinlarge", "orange_01", "rubiks_cube", "blue_block", "red_block"]]
    assert resolve("the small orange pumpkin", P) == {"pumpkinsmall"}
    assert resolve("small orange fruit", P) == {"pumpkinsmall"}
    assert resolve("the blue cube", P, loose=True) == {"blue_block"}
    assert resolve("the blue rubik's cube", P, loose=True) == {"rubiks_cube"}
    assert [c["kind"] for c in parse_clauses("release the object and pick up the banana")] == ["release", "grasp"]


@case("confusable name: 'the red apple' in a scene with no apple is the pomegranate or red onion (fruit tasks)")
def _():
    P = [object_profile(i) for i in ["pomegranate01", "red_onion", "lime01", "orange_01"]]
    assert resolve("the red apple", P, loose=True) == {"pomegranate01", "red_onion"}
    assert resolve("the red apple", [object_profile(i) for i in ["apple_01", "pomegranate01"]]) == {"apple_01"}


@case("a task that registers complete and runs on is still judged, minus completion checks (Take the bananas out)")
def _():
    o = {"banana_02": (0.46, -0.23, 0.08), "grey_bin": (0.5, -0.23, 0.05)}
    e0 = ev(o, ["banana_02"], done=(1, 1), raw=(0.0, []))
    r = judge_v5("release the banana onto the table", e0, None, next_ev=ev(o, ["banana_02"], done=(1, 1)))
    assert "phantom_hold" in r["families"], r
    assert judge_v5("release the banana onto the table", e0, None, next_ev=None)["families"] == []   # the final, moot one


GOALS_SHELF = goal_spec([{"conditions": {"mug": [["functools.partial(<function object_in_container at 0x7>, object='mug', "
                                                  "container='rack_l04', require_contact_with=False)", 1.0]]}}])


@case("goal_spec reads RoboLab conditions from env_cfg.json strings")
def _():
    assert GOALS_SHELF == {"mug": {"in": {"rack_l04"}, "on": set(), "out": set(), "other": set()}}, GOALS_SHELF


@case("RoboLab's goal flag must agree with positions: a mug in the red bowl is not in the grey bin")
def _():
    o = {"mug": (0.41, -0.22, 0.07), "bowl": (0.39, -0.22, 0.04), "grey_bin": (0.48, 0.33, 0.0)}
    g = {x: {"in": {"grey_bin"}, "on": set(), "out": set(), "other": set()} for x in ("mug", "bowl")}
    e = ev(o, ["mug", "bowl"], conds={"mug": True, "bowl": False})
    r = judge_v5("pick up the red cup and place it in the grey bin", e, None, goals=g)
    assert "already_done" not in r["families"], r


@pytest.mark.parametrize("name,check", CASES, ids=[c[0][:60] for c in CASES])
def test_case(name, check):
    check()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
