"""RL start states from the verified expert replays (the same episodes insync_eb.traces accepts).

A state is an episode prefix the policy continues from: (shard, episode_num) into splits_replay.json, plus the executed
history (action, action_id, feedback, success) its prompt is built from. Per sampled episode: the first step (turn0),
prefixes ending in each of the first two rejected actions (failcut), and `--cuts` short prefixes of at most
`--max-cut-depth` actions (cut, preferring one right after a pick-up / open / close / put / rejection). Episodes are
sampled per ALFRED task type (`--per-type`, scaled by `--type-weights`). The defaults rebuild the paper's buffer
(3,618 states from 1,577 episodes) when `--keep-states` is the released keep_states.jsonl (65 states carried over).
  python -m insync_eb.buffer --frames-a frames_a --frames-b frames_b --keep-states keep_states.jsonl --out buffer.jsonl
"""
import argparse
import collections
import json
import random

from insync_eb.replay import replay_split_path
from insync_eb.traces import informative, verified_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames-a', required=True)
    ap.add_argument('--frames-b', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-type', type=int, default=260, help='episodes per ALFRED task type')
    ap.add_argument('--type-weights', default='pick_and_place_simple=0.45,look_at_obj_in_light=0.45')
    ap.add_argument('--cuts', type=int, default=1)
    ap.add_argument('--max-cut-depth', type=int, default=3)
    ap.add_argument('--keep-states', default='', help='jsonl of states to carry over verbatim')
    ap.add_argument('--seed', type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    where = {(e['task'], e['instruction']): (shard, i)
             for shard, eps in json.load(open(replay_split_path())).items() for i, e in enumerate(eps)}
    by_type, counts = collections.defaultdict(list), collections.Counter()
    for d, _ in verified_episodes(a.frames_a, a.frames_b, counts):
        key = (d['task'], d['goal'])
        if key in where:
            by_type[d['task'].split('/')[1].split('-')[0]].append((d, where[key]))
    weights = {k: float(v) for k, v in (p.split('=') for p in a.type_weights.split(',') if p)}
    states = []
    for ttype in sorted(by_type):
        eps = by_type[ttype]
        rng.shuffle(eps)
        for d, (shard, idx) in eps[:int(round(a.per_type * weights.get(ttype, 1.0)))]:
            rows, T = d['rows'], len(d['rows'])
            hist = lambda k: [{'action': r['action'], 'action_id': int(r['action_id']), 'feedback': r['feedback'],  # noqa: E731
                               'success': float(r['success'])} for r in rows[:k]]
            base = dict(shard=shard, episode_num=idx, task=d['task'], task_type=ttype, skills=d['skills'],
                        instruction=d['goal'])
            states.append(dict(base, kind='turn0', k=0, hist=[]))
            fails = [k for k in range(1, T) if rows[k - 1]['success'] != 1.0]
            for k in fails[:2]:
                states.append(dict(base, kind='failcut', k=k, hist=hist(k)))
            pool = [k for k in range(1, T) if k not in fails and k <= a.max_cut_depth]
            pref = [k for k in pool if informative(rows, k)]
            take = rng.sample(pref, min(1, len(pref))) if pref else []
            rest = [k for k in pool if k not in take]
            take += rng.sample(rest, min(a.cuts - len(take), len(rest)))
            for k in sorted(take):
                states.append(dict(base, kind='cut', k=k, hist=hist(k)))
    if a.keep_states:
        seen = {(st['task'], st['k']) for st in states}
        for line in open(a.keep_states):
            st = json.loads(line)
            if (st['task'], st['k']) not in seen:
                states.append(st)
                seen.add((st['task'], st['k']))
    rng.shuffle(states)
    with open(a.out, 'w') as out:
        for st in states:
            out.write(json.dumps(st) + '\n')
    print(f'{len(states)} states from {len({s["task"] for s in states})} episodes: '
          f'{dict(collections.Counter(s["kind"] for s in states))} -> {a.out}')


if __name__ == '__main__':
    main()
