"""verl custom reward for single-turn rollouts: the pool executes the generated plan from the buffer state (/score).
  reward.custom_reward_function.path=insync_eb/reward.py  reward.custom_reward_function.name=compute_score
Pool errors (timeout, replay failure) are retried, then scored 0 with pool_error=1."""
import os
import time

import requests

POOL = os.environ.get('MT_POOL_URL', 'http://localhost:18765')
RETRIES = 8
TIMEOUT = 1800


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    payload = {'state_idx': int(extra_info['state_idx']), 'response': solution_str}
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(min(60, 10 * attempt))
        try:
            out = requests.post(f'{POOL}/score', json=payload, timeout=TIMEOUT).json()
        except Exception as e:
            out = {'error': str(e)[:120]}
        if 'error' not in out:
            break
    ok = 'error' not in out
    reward = float(out['reward']) if ok else 0.0
    return {'score': reward,
            'seq_final_reward': reward,   # dynamic-sampling (filter_groups) metric
            'success': float(bool(out.get('success', False))),
            'violations': float(out.get('violations', 0) or 0),
            'parse_ok': float(bool(out.get('parse_ok', False))),
            'n_actions': float(out.get('n_actions', 0) or 0),
            'pool_error': float(not ok)}
