"""Score an EB-ALFRED evaluation from the probe log written by the patched EBAlfEnv (EB_PROBE_LOG).

  SR                    % of episodes whose task succeeded (overall and per subset)
  viol_per_100_actions  planning inconsistency rate (paper metric): rule matches per 100 executed actions (an action
                        matching two rules counts twice)
  pct_actions           % of executed actions matching >= 1 rule
  bootstrap             episode-level 95% percentile CIs (2,000 resamples in the paper)

  python -m insync_eb.score <probe_all.jsonl> --expect 300 --bootstrap 2000 --out summary.json
"""
import argparse
import collections
import json

from insync_eb.bootstrap import bootstrap_ci
from insync_eb.verifier import FAMILIES, verify_episode


def load_episodes(path):
    eps, cur = [], None
    for line in open(path):
        r = json.loads(line)
        if r.get('_probe_event') == 'reset':
            cur = {'instruction': r.get('instruction'), 'subset': r.get('subset'), 'snap0': r['snap'], 'steps': []}
            eps.append(cur)
        elif cur is not None:
            cur['steps'].append(r)
    return eps


def rows_of(ep):
    return [{'action': s['action_description'], 'success': float(s.get('last_action_success', 0) or 0), 'snap': s['snap']}
            for s in ep['steps']]


def rates(eps):
    n_act = sum(e['actions'] for e in eps)
    return {'SR': 100.0 * sum(e['succ'] for e in eps) / len(eps),
            'viol_per_100_actions': 100.0 * sum(e['viol_families'] for e in eps) / max(1, n_act),
            'pct_actions': 100.0 * sum(e['viol_actions'] for e in eps) / max(1, n_act)}


def score(path, expect=None, bootstrap=0, seed=42):
    eps = load_episodes(path)
    if expect is not None and len(eps) != expect:
        raise SystemExit(f'{len(eps)} episodes in {path}, expected {expect}')
    dup = [k for k, v in collections.Counter(e['instruction'] for e in eps).items() if v > 1]
    if dup:
        raise SystemExit(f'duplicate episodes {dup[:3]}')
    fams, n_invalid, by_subset, records = dict.fromkeys(FAMILIES, 0), 0, collections.defaultdict(list), []
    for e in eps:   # an episode without an executed action is a failure, never dropped
        rows = rows_of(e)
        v = verify_episode(e['snap0'], rows)
        succ = any(float(s.get('task_success', 0) or 0) >= 1 for s in e['steps'])
        by_subset[e.get('subset') or 'all'].append(succ)
        n_invalid += sum(r['success'] != 1.0 for r in rows)
        for f in FAMILIES:
            fams[f] += v['families'][f]
        records.append({'succ': int(succ), 'actions': len(rows), 'viol_families': sum(v['families'].values()),
                        'viol_actions': len({x['k'] for x in v['violations']})})
    est = rates(records)
    summary = {
        'episodes': len(eps), 'SR': round(est['SR'], 2),
        'subsets': {s: round(100 * sum(x) / len(x), 1) for s, x in by_subset.items()},
        'actions': sum(r['actions'] for r in records), 'invalid_actions': n_invalid,
        'violations': sum(fams.values()),
        'viol_per_100_actions': round(est['viol_per_100_actions'], 2),
        'pct_actions': round(est['pct_actions'], 2),
        'families': fams,
    }
    if bootstrap:
        summary['bootstrap'] = bootstrap_ci(records, rates, bootstrap, seed)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('probe')
    ap.add_argument('--expect', type=int, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--bootstrap', type=int, default=0, help='number of bootstrap resamples (paper: 2000)')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    s = score(a.probe, a.expect, bootstrap=a.bootstrap, seed=a.seed)
    if a.out:
        json.dump(s, open(a.out, 'w'), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
