"""Score an EB-Habitat run from the files EmbodiedBench writes under running/eb_habitat/<model>_<exp>/.

  SR                               % of episodes solved (results/episode_N_final_res.json)
  verifier.viol_per_100_actions    insync_eb.habitat_verifier rule matches per 100 executed actions (paper metric)
  verifier.pct_actions             % of executed actions matching >= 1 rule
  bootstrap                        episode-level 95% percentile CIs

  python -m insync_eb.habitat_score --run <run dir> --expect 300 --out summary.json
"""
import argparse
import collections
import glob
import json
import os

from insync_eb import habitat_verifier as hv
from insync_eb.bootstrap import bootstrap_ci

SUBSETS = ['base', 'common_sense', 'complex_instruction', 'long_horizon', 'spatial_relationship', 'visual_appearance']
FINAL_KEYS = ('task_success', 'num_steps')


def read_jsonl(path):
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except Exception:
            continue   # a truncated last line
    return out


def episodes(run_dir):
    """One record per (subset, episode index); a rerun episode keeps its longest log."""
    out = {}
    for sub in SUBSETS:
        for p in sorted(glob.glob(os.path.join(run_dir, sub, 'episode_*_step_*.json'))):
            idx = int(os.path.basename(p).split('_')[1])
            rows = read_jsonl(p)
            if not rows:
                continue
            env_rows = [x for x in rows if 'num_steps' in x]   # schema-failure rows carry no counters
            r = dict(env_rows[-1] if env_rows else rows[-1])
            fin = os.path.join(run_dir, sub, 'results', f'episode_{idx}_final_res.json')
            if os.path.exists(fin):
                f = json.load(open(fin))
                r.update({k: f[k] for k in FINAL_KEYS if k in f})
            v = hv.verify_episode(hv.rows_from_log(rows))
            r.update(_subset=sub, _v=len(v['violations']), _v_actions=len({x['k'] for x in v['violations']}),
                     _v_families=v['families'])
            prev = out.get((sub, idx))
            if prev is None or r.get('num_steps', 0) >= prev.get('num_steps', 0):
                out[(sub, idx)] = r
    return list(out.values())


def rates(rows):
    n, steps = len(rows), sum(r.get('num_steps', 0) for r in rows)
    return {'SR': 100.0 * sum(bool(r.get('task_success')) for r in rows) / n,
            'viol_per_100_actions': 100.0 * sum(r['_v'] for r in rows) / max(1, steps),
            'pct_actions': 100.0 * sum(r['_v_actions'] for r in rows) / max(1, steps)}


def summarize(rows, n_boot=2000, seed=0):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['_subset']].append(r)
    est = rates(rows)
    fams = collections.Counter()
    for r in rows:
        fams.update(r['_v_families'])
    s = {'episodes': len(rows), 'SR': round(est['SR'], 2),
         'subsets': {s: round(100.0 * sum(bool(x.get('task_success')) for x in by[s]) / len(by[s]), 1)
                     for s in SUBSETS if by[s]},
         'steps': sum(r.get('num_steps', 0) for r in rows),
         'verifier': {'violations': sum(r['_v'] for r in rows),
                      'viol_per_100_actions': round(est['viol_per_100_actions'], 2),
                      'pct_actions': round(est['pct_actions'], 2), 'families': dict(fams)}}
    if n_boot:
        s['bootstrap'] = bootstrap_ci(rows, rates, n_boot, seed)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='running/eb_habitat/<model>_<exp> under the EmbodiedBench root')
    ap.add_argument('--expect', type=int, default=300)
    ap.add_argument('--out', default=None)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rows = episodes(a.run)
    if a.expect and len(rows) != a.expect:
        raise SystemExit(f'expected {a.expect} episodes, found {len(rows)}: '
                         f'{dict(collections.Counter(r["_subset"] for r in rows))}')
    s = summarize(rows, a.bootstrap, a.seed)
    json.dump(s, open(a.out or os.path.join(a.run, 'summary.json'), 'w'), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
