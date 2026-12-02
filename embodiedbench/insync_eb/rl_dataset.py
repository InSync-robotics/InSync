"""Buffer states -> verl parquet. The prompt is the planner prompt for the state's history; the image
is rendered by a running pool (/frame: start that pool with --session-workers 0). The multi-turn loop only reads
extra_info.state_idx and renders its own prompts; the single-turn loop uses the prompt and image stored here.
<out>_val.parquet holds the first 5 % of the states out of training: verl needs a val file, the runs never evaluate it.
  python -m insync_eb.rl_dataset --buffer buffer.jsonl --out train.parquet --port 18765
"""
import argparse
import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from insync_eb.prompt import harness_prompt


def render_frames(n_states, port):
    """state_idx -> frame path; retries with fewer requests in flight, drops states whose replay never reproduces."""
    def one(i):
        try:
            return i, requests.post(f'http://localhost:{port}/frame', json={'state_idx': i}, timeout=1800).json()
        except Exception as e:
            return i, {'error': str(e)[:120]}

    paths, todo, missing, dropped = {}, list(range(n_states)), [], []
    for inflight in (32, 8, 4):
        missing = []
        with ThreadPoolExecutor(max_workers=inflight) as ex:
            for i, r in ex.map(one, todo):
                if 'path' in r and os.path.exists(r['path']):
                    paths[i] = r['path']
                else:
                    missing.append((i, r.get('error')))
        print(f'{len(paths)} frames, {len(missing)} missing {collections.Counter(e for _, e in missing)}', flush=True)
        dropped += [(i, e) for i, e in missing if e == 'replay_failed']
        todo = [i for i, e in missing if e != 'replay_failed']
        if not todo:
            break
    dropped += [(i, e) for i, e in missing if e != 'replay_failed']
    if len(dropped) > 0.05 * n_states:
        raise SystemExit(f'{len(dropped)} states without a frame (> 5 %): {dropped[:10]}')
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--buffer', required=True)
    ap.add_argument('--out', required=True, help='train parquet; the val split goes to <out>_val.parquet')
    ap.add_argument('--port', type=int, default=18765)
    ap.add_argument('--val-frac', type=float, default=0.05)
    a = ap.parse_args()
    states = [json.loads(line) for line in open(a.buffer)]
    frames = render_frames(len(states), a.port)
    rows = []
    for i, st in enumerate(states):
        if i not in frames:
            continue
        hist = [(h['action_id'], h.get('feedback')) for h in st['hist']]
        rows.append({'data_source': 'eb_alfred_train',
                     'prompt': [{'role': 'user', 'content': '<image>' + harness_prompt(st['skills'], st['instruction'], hist)}],
                     'images': [{'image': 'file://' + frames[i]}],
                     'reward_model': {'style': 'custom', 'ground_truth': ''}, 'extra_info': {'state_idx': i}})
    nval = max(4, int(len(rows) * a.val_frac))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    pd.DataFrame(rows[nval:]).to_parquet(a.out)
    pd.DataFrame(rows[:nval]).to_parquet(a.out.replace('.parquet', '_val.parquet'))
    print(f'train {len(rows) - nval}, val {nval} -> {a.out}')


if __name__ == '__main__':
    main()
