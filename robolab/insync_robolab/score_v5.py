#!/usr/bin/env python3
"""Judge every planner decision of a RoboLab eval (scripts/eval.sh layout) with the world-state judge (common.judge_v5).

usage: python score_v5.py <run dir> [...] --out decisions_v5.jsonl
Each output row: task, episode, step, instruction, observation, progress, judge families + clause details, held (+how),
image paths. summarize.py turns them into the paper's planning-inconsistency rate.
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repository root

from common.judge_v5 import goal_spec, judge_v5, object_profile  # noqa: E402

DECISION_TYPES = {"next_goal_episode_start", "next_goal_check"}


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def episodes(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "shard_s*", "volo", "*", "episode_*")))


@functools.lru_cache(maxsize=None)
def _shard_classes(run_dir, shard):
    try:
        return [l.split("\t")[0] for l in open(os.path.join(run_dir, f"tasks_{shard}.txt")) if l.strip()]
    except OSError:
        return []


@functools.lru_cache(maxsize=None)
def _num_runs(run_dir, shard):
    """Trials per task in this shard (shard_sK/run.info holds 'num_runs=N'; RoboLab numbers the k-th task's episodes
    N*(k-1)+1 .. N*k). 1 when the file or field is missing."""
    try:
        m = re.search(r"num_runs=(\d+)", open(os.path.join(run_dir, f"shard_{shard}", "run.info")).read())
        return int(m.group(1)) if m else 1
    except OSError:
        return 1


def task_line(run_dir, shard, k):
    """1-based line of the shard's tasks file that VoLo episode id k ran."""
    return (k - 1) // _num_runs(run_dir, shard) + 1


def task_class(ep):
    """(run dir, shard, RoboLab task class) of an episode dir; the class is None when the layout does not say."""
    m = re.search(r"^(.*)/shard_(s\d+)/volo/[^/]+/episode_(\d+)$", ep.rstrip("/"))
    if not m:
        return None, None, None
    run_dir, shard = m.group(1), m.group(2)
    k = task_line(run_dir, shard, int(m.group(3)))
    classes = _shard_classes(run_dir, shard)
    return run_dir, shard, (classes[k - 1] if 0 < k <= len(classes) else None)


def task_cfg(ep):
    """The RoboLab env_cfg.json of the task an episode dir ran (episode ids are 1-based positions in the shard's tasks
    file); None when unknown."""
    run_dir, shard, cls = task_class(ep)
    if cls is None:
        return None
    try:
        return json.load(open(os.path.join(run_dir, f"robolab_{shard}", cls, "env_cfg.json")))
    except (OSError, ValueError):
        return None


def reset_conditions(ep):
    """Objects whose in/on goal condition RoboLab itself reported satisfied at reset (an event at step <= 1 in the
    episode's RoboLab log next to env_cfg.json), or None when there is no log."""
    m = re.search(r"^(.*)/shard_(s\d+)/volo/[^/]+/episode_(\d+)$", ep.rstrip("/"))
    if not m:
        return None
    classes = _shard_classes(m.group(1), m.group(2)); k = task_line(m.group(1), m.group(2), int(m.group(3)))
    if not 0 < k <= len(classes):
        return None
    trial = (int(m.group(3)) - 1) % _num_runs(m.group(1), m.group(2))     # RoboLab names trial r's log log_{r}_env0.json
    logs = glob.glob(os.path.join(m.group(1), f"robolab_{m.group(2)}", classes[k - 1], f"log_{trial}_env0.json"))
    if len(logs) != 1:
        return None
    try:
        events = json.load(open(logs[0])).get("events") or []
    except (OSError, ValueError):
        return None
    return {mm.group(1) for e in events if int(e.get("step", 99)) <= 1
            for mm in [re.search(r"success: object_(?:in_container|on_top)\(object=([\w.-]+)", str(e.get("info") or ""))] if mm}


def t0_evidence(cfg, first, reset_true=None):
    """The state the episode-start decision saw, which VoLo does not log (its snapshot logger skips that decision type).
    Eval layouts are fixed, so object positions at reset are the config's init_state poses (they match the first
    snapshot exactly for every object not yet moved). Nothing is held at reset: the gripper is open with no contact.
    Goal conditions come from the first snapshot for objects not yet moved; for a moved object, an in/on condition
    counts as met when RoboLab's own log says so at reset (reset_true, from reset_conditions); without a log, when it
    started within 20 cm (xy) of that bin/crate/plate (never a shelf or rack, whose targets start off it), and every
    other condition as unmet."""
    scene = cfg.get("scene") or {}
    goals = goal_spec(cfg.get("subtasks"))
    if first is None:     # the episode ended before VoLo's first snapshot: build the rest from the config alone
        tracked = [o for o in cfg.get("contact_object_list") or [] if o != "table" and o in scene]
        first = {"object_states": {o: {} for o in tracked}, "total": len(cfg.get("subtasks") or []), "completed": 0,
                 "target_objects": sorted(o for o in goals if o in tracked),
                 "conditions": [{"object": o, "condition_idx": 0, "satisfied": False} for o in goals if o in tracked],
                 "object_completed": {o: False for o in goals if o in tracked}}
    objs, moved = {}, set()
    for oid, st in (first.get("object_states") or {}).items():
        init = (scene.get(oid) or {}).get("init_state") or {}
        if not init.get("pos"):
            return None
        objs[oid] = {"pos": list(init["pos"]), "z_lift": 0.0, "max_z_lift": 0.0, "displacement": 0.0, "lifted": False}
        if not st or float(st.get("displacement") or 0.0) >= 0.01:
            moved.add(oid)

    def met(oid):     # a shelf or rack's origin says nothing (its targets start off it); a bin or crate: within 20 cm
        if reset_true is not None:
            return oid in reset_true
        g = goals.get(oid) or {}
        recs = (g.get("in", set()) | g.get("on", set())) & set(objs)
        return bool(recs) and not g.get("other") and any(
            not (object_profile(r)["heads"] & {"shelf", "rack"}) and _xy(objs[oid]["pos"], objs[r]["pos"]) <= 0.20 for r in recs)
    conds = []
    for c in first.get("conditions") or []:
        c = dict(c)
        if c.get("object") in moved:
            c["satisfied"] = met(c["object"])
        conds.append(c)
    oc = {o: (met(o) if o in moved else v) for o, v in (first.get("object_completed") or {}).items()}
    still = not moved & set(first.get("target_objects") or []) and not moved & set(oc)
    ev = {k: first.get(k) for k in ("total", "target_objects", "current_subtask_key", "current_name")}
    ev.update({"object_states": objs, "conditions": conds, "object_completed": oc,
               "completed": first.get("completed") if still else 0,
               "all_subtask_conditions": first.get("all_subtask_conditions") if still else {},
               "current_subtask_satisfied": first.get("current_subtask_satisfied") if still else False,
               "robot": {"grasped_object": None, "objects_in_contact": [], "ee_pos": None,
                         "gripper_closedness": 0.0, "raw_contacts": []},
               "t0_reconstructed": True})
    return ev


def _xy(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def score_episode(ep):
    cfg = task_cfg(ep)
    goals = goal_spec(cfg.get("subtasks")) if cfg else None
    try:
        task_text = json.load(open(os.path.join(ep, "metadata.json"))).get("original_instruction") or ""
    except Exception:
        task_text = ""
    decs = [r for r in read_jsonl(os.path.join(ep, "rewrites.jsonl")) if r.get("type") in DECISION_TYPES]
    snap = {}
    for e in read_jsonl(os.path.join(ep, "metrics.jsonl")):
        if e.get("type") == "gt_metric" and e.get("metric") == "gt_state_check":
            snap[int(e.get("step_count", -1))] = e.get("evidence") or {}
    rows, prev = [], None
    if cfg and decs and decs[0].get("type") == "next_goal_episode_start" and int(decs[0].get("step_count", -1)) not in snap:
        e0 = t0_evidence(cfg, snap[min(snap)] if snap else None, reset_conditions(ep))
        if e0 is not None:
            snap[int(decs[0].get("step_count", -1))] = e0
    audited = [d for d in decs if int(d.get("step_count", -1)) in snap]
    for i, d in enumerate(audited):
        step = int(d.get("step_count", -1))
        ev = snap[step]
        nxt = snap[int(audited[i + 1].get("step_count"))] if i + 1 < len(audited) else None
        fb = str(d.get("used_fallback")).lower() == "true"
        v5 = judge_v5(d.get("instruction") or "", ev, prev, used_fallback=fb, next_ev=nxt,
                      narration=" ".join(str(d.get(k) or "") for k in ("observation", "progress")), task_text=task_text,
                      goals=goals)
        img = os.path.join(ep, "vlm_images", f"step_{step:04d}", "current.jpg")
        rows.append({"task": os.path.basename(os.path.dirname(ep)), "task_class": task_class(ep)[2], "episode": os.path.basename(ep), "ep": ep, "step": step, "idx": i,
                     "instruction": d.get("instruction"), "observation": d.get("observation"), "progress": d.get("progress"),
                     "v5": v5["families"], "v5_clauses": v5["clauses"], "held": v5["held"], "held_how": v5["held_how"],
                     "sensor": (ev.get("robot") or {}).get("grasped_object"),
                     "completed": f'{ev.get("completed")}/{ev.get("total")}', "object_completed": ev.get("object_completed"),
                     "image": img if os.path.exists(img) else None, "t0": bool(ev.get("t0_reconstructed")),
                     "prev_image": rows[-1]["image"] if rows else None, "prev_instruction": rows[-1]["instruction"] if rows else None})
        prev = {"instruction": d.get("instruction"), "ev": ev, "held": v5["held"]}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = 0
    with open(a.out, "w") as f:
        for run in a.runs:
            for ep in episodes(run):
                for r in score_episode(ep):
                    r["run"] = os.path.basename(run.rstrip("/"))
                    f.write(json.dumps(r) + "\n")
                    n += 1
    print(f"{n} decisions judged -> {a.out}")


if __name__ == "__main__":
    main()
