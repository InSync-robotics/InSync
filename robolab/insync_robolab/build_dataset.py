"""verl parquet for the RoboLab planner: one row per task, repeated. The agent loop ignores the prompt column (the pool
renders the real prompt) and reads extra_info.state_idx = the task's row in the tasks file the pools load.

usage: python build_dataset.py <tasks file> <out dir> [repeat]   -> train.parquet + val.parquet
"""
import os
import sys

import pandas as pd


def main(tasks_file, out, repeat=1):
    rows = [l.rstrip("\n").split("\t") for l in open(tasks_file) if l.strip() and not l.startswith("#")]
    recs = [{"data_source": "robolab_nextgoal",
             "prompt": [{"role": "user", "content": f"Task {r[0]}: rendered by the pool at rollout time."}],
             "ability": "embodied",
             "reward_model": {"ground_truth": "", "style": "custom"},
             "extra_info": {"kind": "nextgoal", "state_idx": i, "task": r[0], "scene": r[1] if len(r) > 1 else "",
                            "difficulty": r[2] if len(r) > 2 else ""}} for i, r in enumerate(rows)]
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(recs * repeat).to_parquet(os.path.join(out, "train.parquet"), index=False)
    pd.DataFrame(recs[:4]).to_parquet(os.path.join(out, "val.parquet"), index=False)
    print(f"{len(recs)} tasks x {repeat} -> {out}/train.parquet")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
