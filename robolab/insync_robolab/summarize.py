"""Paper metrics of one RoboLab eval run (scripts/eval.sh layout): success rate, RoboLab Score (its own get_avg_score)
and planning inconsistency (share of planner decisions with an action-family judge flag, from decisions_v5.jsonl).
With --train-tasks, also split into the training tasks and the held-out rest.

usage (RoboLab interpreter, ROBOLAB_DIR set or cwd = RoboLab): python summarize.py <run dir> [--train-tasks configs/tasks_train23.txt]
"""
import argparse
import glob
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),   # repository root
                os.environ.get("ROBOLAB_DIR", os.getcwd())]
from common.judge_v5 import ACTION  # noqa: E402


def metrics(eps, rows):
    from robolab.core.logging.results import get_avg_score
    out = {"episodes": len(eps), "success_rate": round(100 * sum(bool(e["success"]) for e in eps) / max(1, len(eps)), 1),
           "score": round(100 * (get_avg_score(eps) or 0.0), 1) if eps else None}
    if rows is not None:
        flagged = sum(bool(set(r["v5"]) & set(ACTION)) for r in rows)
        out.update({"decisions": len(rows), "inconsistency": round(100 * flagged / max(1, len(rows)), 1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--train-tasks", help="tasks file of the RL training tasks: also report train / held-out")
    a = ap.parse_args()
    eps = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.run, "robolab_s*", "episode_results.jsonl")))
           for l in open(f) if l.strip()]
    dec = os.path.join(a.run, "decisions_v5.jsonl")
    rows = [json.loads(l) for l in open(dec)] if os.path.exists(dec) else None
    out = {"all": metrics(eps, rows)}
    if a.train_tasks:
        train = {l.split("\t")[0].strip() for l in open(a.train_tasks) if l.strip() and not l.startswith("#")}
        for name, keep in (("train", lambda t: t in train), ("held_out", lambda t: t not in train)):
            out[name] = metrics([e for e in eps if keep(e["env_name"])],
                                None if rows is None else [r for r in rows if keep(r["task_class"])])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
