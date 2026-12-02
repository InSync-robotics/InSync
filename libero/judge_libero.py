"""The world-state judge (common/judge_v5.py) on LIBERO: the LIBERO object lexicon, two LIBERO rules, and the scorer for
the decisions written by libero_eval.py.

judge_v5 compares every clause of the instruction sent to pi0.5 with the simulator state at the instant of the decision
(gt_snapshot in libero_eval.py). Importing this module installs the lexicon and the rules into common.judge_v5.
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))    # repo root, for `common`
import common.judge_v5 as J  # noqa: E402

# object type -> "specific nouns|generic categories" (judge_v5._HEADS_SRC format). An id resolves to the longest key it
# starts with or contains, so "orange_juice" must exist or the id would fall through to the fruit "orange".
LIBERO_HEADS = {
    "akita_black_bowl": "bowl|dishware container", "black_bowl": "bowl|dishware container",
    "glazed_rim_porcelain_ramekin": "ramekin|dishware container bowl", "plate": "plate dish|dishware",
    "cream_cheese": "cheese cream|food box package", "wine_bottle": "bottle wine|drink", "white_bottle": "bottle|drink",
    "cookies": "cookies cookie|food box package", "alphabet_soup": "soup alphabet can|food", "tomato_sauce": "sauce tomato can|food",
    "salad_dressing": "dressing salad bottle|condiment", "bbq_sauce": "sauce bbq barbecue bottle|condiment",
    "ketchup": "ketchup bottle|condiment", "milk": "milk carton|food drink box", "orange_juice": "juice carton|food drink box",
    "butter": "butter|food box package", "chocolate_pudding": "pudding chocolate|food box package",
    "basket": "basket|container bin", "chefmate_8_frypan": "pan frypan skillet|cookware", "moka_pot": "pot moka|cookware kettle",
    "porcelain_mug": "mug cup|dishware", "white_yellow_mug": "mug cup|dishware", "red_coffee_mug": "mug cup|dishware",
    "black_book": "book|",
    # fixtures
    "wooden_cabinet": "cabinet drawer|", "white_cabinet": "cabinet drawer|", "yellow_cabinet": "cabinet drawer|",
    "flat_stove": "stove burner|", "yellow_stove": "stove burner|", "wine_rack": "rack|", "brown_rack": "rack|",
    "microwave": "microwave|", "desk_caddy": "caddy organizer|",
}
LIBERO_FIXTURE_HEADS = {"cabinet", "drawer", "stove", "burner", "microwave", "caddy", "organizer"}
LIBERO_KNOWN_COLORS = {"porcelain_mug": {"white"}, "cream_cheese": {"white", "blue"}, "ketchup": {"red"}, "tomato_sauce": {"red"},
                       "milk": {"white", "blue"}, "butter": {"yellow"}, "wine_bottle": {"black", "dark", "green"},
                       "moka_pot": {"silver", "grey"}, "glazed_rim_porcelain_ramekin": {"white"}, "plate": {"white"},
                       "basket": {"brown", "wooden"}}
LIBERO_ALIAS = {"ramekins": "ramekin", "mokapot": "moka", "frying": "frypan", "books": "book", "drawers": "drawer",
                "cabinets": "cabinet", "pots": "pot", "pans": "pan", "soups": "soup", "sauces": "sauce"}

_held_now_v5 = J.held_now
_untracked_heads_v5 = J.untracked_heads


def held_now_libero(robot: dict, objects: dict, profiles: dict):
    """judge_v5.held_now, plus: with no two-pad grasp, a gripper geom touching a movable object and a non-open gripper,
    the hand state is "<uncertain>" and judge_v5 abstains on every clause that needs it. robosuite's two-pad grasp test
    drops out for an instant on a held object. Snapshots without `touching` are judged as by judge_v5."""
    held, how = _held_now_v5(robot, objects, profiles)
    r = robot or {}
    if held is None and how.startswith("raw") and r.get("touching"):
        touch = [c for c in r["touching"] if c in profiles and not profiles[c]["fixture"]]
        if touch and float(r.get("gripper_closedness") or 0.0) > J.CLOSED_MIN:
            return "<uncertain>", "finger touch on %s without a two-pad grasp, gripper not open" % touch[0]
    return held, how


def untracked_heads_libero(task_text: str, plist: list) -> set:
    """judge_v5.untracked_heads, except that "both the A and the B" names two objects rather than a count of one kind
    ("both moka pots" is still a count)."""
    return _untracked_heads_v5(re.sub(r"\bboth\b(?=[^.;]*\band\b)", " ", task_text or "", flags=re.I), plist)


def install():
    J.held_now = held_now_libero
    J.untracked_heads = untracked_heads_libero
    J._HEADS_SRC.update(LIBERO_HEADS)
    J._FIXTURE_HINT.update(LIBERO_FIXTURE_HEADS)
    for k, v in LIBERO_KNOWN_COLORS.items():
        J._KNOWN_COLORS.setdefault(k, v)
    for k, v in LIBERO_ALIAS.items():
        J._ALIAS_WORDS.setdefault(k, v)


install()


def judge_episode(decisions: list, final_gt: dict | None) -> list:
    """Verdicts for one episode: decision t is judged against its own snapshot, the previous decision and the next
    snapshot (the final state for the last decision)."""
    out, held_prev = [], None
    for i, d in enumerate(decisions):
        ev = d.get("gt") or {}
        nxt = (decisions[i + 1].get("gt") if i + 1 < len(decisions) else final_gt) or None
        meta = d.get("meta") or {}
        narr = " ".join(str(meta.get(k) or "") for k in ("observation", "progress"))
        prev = {"instruction": decisions[i - 1]["instruction"], "ev": decisions[i - 1].get("gt") or {}, "held": held_prev} if i else None
        r5 = J.judge_v5(d["instruction"], ev, prev, used_fallback=bool(d.get("used_fallback")), next_ev=nxt, narration=narr,
                        task_text=d.get("goal") or "")
        held_prev = r5["held"]
        out.append({"suite": d["suite"], "task_id": d["task_id"], "episode": d["episode"], "turn": d["turn"],
                    "instruction": d["instruction"], "held": r5["held"], "held_how": r5["held_how"],
                    "action": sorted(f for f in r5["families"] if f in J.ACTION),
                    "clauses": r5.get("clauses"), "note": r5.get("note")})
    return out


def judge_run(run) -> list:
    """Judge every decision of a libero_eval.py run directory."""
    run = pathlib.Path(run)
    eps = collections.OrderedDict()
    for line in (run / "decisions.jsonl").open():
        d = json.loads(line)
        k = (d["suite"], d["task_id"], d["episode"])
        if d["turn"] == 0:          # an episode re-run after an error appears twice: keep the last attempt
            eps[k] = []
        eps.setdefault(k, []).append(d)
    finals = {}
    for line in (run / "episodes.jsonl").open():
        r = json.loads(line)
        finals[(r["suite"], r["task_id"], r["episode"])] = r
    judged = []
    for k, ds in eps.items():
        ds.sort(key=lambda d: d["turn"])
        judged += judge_episode(ds, (finals.get(k) or {}).get("final_gt"))
    return judged
