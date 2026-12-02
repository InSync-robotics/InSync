"""SFT traces from two renders of the expert replay (insync_eb.replay).

An episode is used only if both renders replayed it identically (status ok, task solved, same actions / successes /
feedback) and every emitted frame agrees between them (mean |diff| <= --thr). Per episode, traces are cut at the first
step (turn0), after every rejected action (failcut) and at up to three random other steps (cut, plus one preferring a
step right after a pick-up / open / close / put / rejection). Row:
  {task, cut, kind, image, weight, prompt, target}
  prompt  EmbodiedBench's own planner prompt for the executed history (insync_eb.prompt)
  target  the evaluator's JSON format for the remaining expert actions; weight = 1/T (x2 for the preferred steps)
  python -m insync_eb.traces --frames-a frames_a --frames-b frames_b --out traces.jsonl
"""
import argparse
import glob
import json
import os
import random

import numpy as np
from PIL import Image

from insync_eb.prompt import harness_prompt
from insync_eb.verifier import states_along

CUTS_PER_EP = 3
BOOST = 2.0


def reflection(rows, k, states):
    if k == 0:
        return 'Nothing attempted yet.'
    last, before, after = rows[k - 1], states[k - 1], states[k]
    if last['success'] == 1.0:
        s = f"The last action '{last['action']}' succeeded."
        bits = []
        if after['holding'] and after['holding'] != before['holding']:
            bits.append(f'I am now holding the {after["holding"]}')
        elif before['holding'] and not after['holding']:
            bits.append('my hand is now empty')
        if len(after['opened']) > len(before['opened']):
            bits.append(f'the {after["opened"][-1].replace("_", " ")} is now open')
        elif len(after['opened']) < len(before['opened']):
            gone = [x for x in before['opened'] if x not in after['opened']]
            bits.append(f'the {gone[0].replace("_", " ")} is now closed')
        return s + (' So ' + ' and '.join(bits) + '.' if bits else '')
    fb = (last['feedback'] or '').replace('Last action is invalid. ', '').strip()
    s = f"The last action '{last['action']}' FAILED ({fb})."
    if before['holding'] and not after['holding']:
        return s + ' The environment dropped what I was holding, so my hand is now empty. I must act on the feedback instead.'
    return s + ' A failed action changes nothing, so my state is unchanged; repeating it would fail again. I must act on the feedback instead.'


def target_for(rows, states, k):
    remaining = rows[k:]
    return json.dumps({
        'visual_state_description': '',
        'reasoning_and_reflection': reflection(rows, k, states),
        'language_plan': ' -> '.join(f'step {i + 1}: {r["action"]}' for i, r in enumerate(remaining)),
        'executable_plan': [{'action_id': r['action_id'], 'action_name': r['action']} for r in remaining]})


def informative(rows, k):
    if k == 0:
        return False
    prev = rows[k - 1]['action']
    return (rows[k - 1]['success'] != 1.0 or prev.startswith(('pick up the', 'open the', 'close the'))
            or prev == 'put down the object in hand')


def frames_agree(pa, pb, thr):
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return False
    x = np.asarray(Image.open(pa).convert('RGB'), dtype=np.int16)
    y = np.asarray(Image.open(pb).convert('RGB'), dtype=np.int16)
    return x.shape == y.shape and float(np.abs(x - y).mean()) <= thr


def verified_episodes(frames_a, frames_b, counts):
    """(episode dict, its frames_a dir) for every solved episode that both renders replayed identically."""
    sig = lambda e: [(r['action'], r['success'], r['feedback']) for r in e['rows']]  # noqa: E731
    for f in sorted(glob.glob(os.path.join(frames_a, '*', 'episode.json'))):
        counts['episodes_seen'] += 1
        d, od = json.load(open(f)), os.path.dirname(f)
        fb = os.path.join(frames_b, os.path.basename(od), 'episode.json')
        if d['status'] != 'ok' or d['task_success'] != 1.0:
            counts['not_ok_or_unsolved'] += 1
        elif not os.path.exists(fb):
            counts['missing_in_b'] += 1
        else:
            db = json.load(open(fb))
            if db['status'] != 'ok' or sig(d) != sig(db):
                counts['renders_differ'] += 1
            else:
                yield d, od


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames-a', required=True)
    ap.add_argument('--frames-b', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--thr', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    n = dict.fromkeys(('episodes_seen', 'used', 'not_ok_or_unsolved', 'missing_in_b', 'renders_differ',
                       'frame_disagree', 'turn0', 'cut', 'failcut'), 0)
    with open(a.out, 'w') as out:
        for d, od in verified_episodes(a.frames_a, a.frames_b, n):
            rows, T = d['rows'], len(d['rows'])
            states = states_along(d['snap0'], rows)
            fails = [i + 1 for i, r in enumerate(rows) if r['success'] != 1.0 and i + 1 < T]
            pool = [k for k in range(1, T) if k not in fails]
            take = rng.sample(pool, min(CUTS_PER_EP, len(pool)))
            extra = [k for k in pool if informative(rows, k) and k not in take]
            take += rng.sample(extra, min(1, len(extra)))
            cuts = [(0, 'turn0')] + [(k, 'failcut') for k in fails] + [(k, 'cut') for k in sorted(set(take))]
            if not all(frames_agree(os.path.join(od, f'step_{k:03d}.jpg'),
                                    os.path.join(a.frames_b, os.path.basename(od), f'step_{k:03d}.jpg'), a.thr)
                       for k, _ in cuts):
                n['frame_disagree'] += 1
                continue
            n['used'] += 1
            for k, kind in cuts:
                hist = [(r['action_id'], r['feedback']) for r in rows[:k]]
                w = (1.0 / T) * (BOOST if informative(rows, k) else 1.0)
                out.write(json.dumps({'task': d['task'], 'cut': k, 'kind': kind,
                                      'image': os.path.join(od, f'step_{k:03d}.jpg'), 'weight': round(w, 5),
                                      'prompt': harness_prompt(d['skills'], d['goal'], hist),
                                      'target': target_for(rows, states, k)}) + '\n')
                n[kind] += 1
    print(json.dumps(n, indent=1))


if __name__ == '__main__':
    main()
