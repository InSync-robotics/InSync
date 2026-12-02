#!/usr/bin/env python3
"""Success rate (SR) and inconsistency rate (Inc.) of libero_eval.py runs, as in the paper's LIBERO-PRO table.

SR: successful episodes / episodes. Inc.: planner decisions with at least one of the six action error types / planner
decisions (pooled over the decisions of the group). Position = the *_swap suites, Task = the *_task suites. Rates are
rounded half up to one decimal (81 of 400 is 20.3). Below the table: the number of episodes (and decisions) behind each
row; the default protocol has 800 episodes.

usage: summarize.py NAME=RUN_DIR [NAME=RUN_DIR ...] [--by-suite] [--write]
"""
import argparse
import collections
import json
import pathlib

import judge_libero

GROUPS = (("Position", ("_swap",)), ("Task", ("_task",)), ("Overall", ("_swap", "_task")))


def load_episodes(run):
    """Last record per episode; an errored re-run never replaces a finished one."""
    seen = {}
    for line in (pathlib.Path(run) / "episodes.jsonl").open():
        r = json.loads(line)
        k = (r["suite"], r["task_id"], r["episode"])
        if "error" in r and k in seen:
            continue
        seen[k] = r
    return list(seen.values())


def pct(k, n):
    """100 k / n with one decimal, rounded half up in integer arithmetic ("%.1f" rounds 81 of 400 to 20.2)."""
    return "%.1f" % ((2000 * k + n) // (2 * n) / 10.0)


def rates(eps, judged):
    sr = pct(sum(bool(r.get("success")) for r in eps), len(eps)) if eps else "-"
    inc = pct(sum(bool(j["action"]) for j in judged), len(judged)) if judged else "-"
    return sr, inc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    ap.add_argument("--by-suite", action="store_true", help="one column pair per suite instead of Position / Task / Overall")
    ap.add_argument("--write", action="store_true", help="write the per-decision verdicts to <RUN_DIR>/judged.jsonl")
    a = ap.parse_args()

    rows = []
    for spec in a.runs:
        name, run = spec.split("=", 1)
        eps = load_episodes(run)
        judged = []
        if (pathlib.Path(run) / "decisions.jsonl").exists():
            judged = judge_libero.judge_run(run)
            if a.write:
                with (pathlib.Path(run) / "judged.jsonl").open("w") as f:
                    for j in judged:
                        f.write(json.dumps(j) + "\n")
        errors = sum("error" in r for r in eps)
        if errors:
            print("%s: %d episodes ended with an error (counted as failures)" % (name, errors))
        fallback = sum(r.get("n_fallback") or 0 for r in eps)
        if fallback:
            print("%s: %d of %d planner decisions used the fallback instruction (no parseable planner answer)"
                  % (name, fallback, sum(r.get("n_decisions") or 0 for r in eps)))
        other = sorted({r["suite"] for r in eps if not r["suite"].endswith(("_swap", "_task"))})
        if other and not a.by_suite:
            print("%s: %d episodes of %s are in no column of this table (use --by-suite)"
                  % (name, sum(r["suite"] in other for r in eps), ", ".join(other)))
        rows.append((name, eps, judged))

    if a.by_suite:
        order = ["libero_%s%s" % (b, p) for p in ("_swap", "_task") for b in ("spatial", "object", "goal", "10")]
        suites = sorted({r["suite"] for _, eps, _ in rows for r in eps}, key=lambda x: (order.index(x) if x in order else len(order), x))
        cols = [(s, lambda x, s=s: x == s) for s in suites]
    else:
        cols = [(g, lambda x, sufs=sufs: x.endswith(sufs)) for g, sufs in GROUPS]
    print("| Method | " + " | ".join("%s SR | %s Inc." % (c, c) for c, _ in cols) + " |")
    print("|---" * (1 + 2 * len(cols)) + "|")
    for name, eps, judged in rows:
        cells = []
        for _, keep in cols:
            cells += rates([r for r in eps if keep(r["suite"])], [j for j in judged if keep(j["suite"])])
        print("| %s | %s |" % (name, " | ".join(cells)))
    for name, eps, judged in rows:
        line = "%s: %d episodes" % (name, len(eps))
        if judged:
            fam = collections.Counter(f for j in judged for f in j["action"])
            line += ", %d decisions; %s" % (len(judged), ", ".join("%s %d" % kv for kv in fam.most_common()) or "no flags")
        print(line)


if __name__ == "__main__":
    main()
