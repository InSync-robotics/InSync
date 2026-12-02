"""Pool helpers that need no simulator: plan parsing, the reward, the pool split. Pure Python."""
import json

import pytest

from insync_eb.pool import outcome_reward, parse_response, write_pool_split

PLAN = json.dumps({'visual_state_description': '', 'reasoning_and_reflection': 'x', 'language_plan': 'step 1: ...',
                   'executable_plan': [{'action_id': 5, 'action_name': 'put down the object in hand'},
                                       {'action_id': 7, 'action_name': 'find a Fridge'}]})


def test_parse_plain_fenced_and_prefixed():
    names = ['put down the object in hand', 'find a Fridge']
    assert parse_response(PLAN) == names
    assert parse_response('```json\n' + PLAN + '\n```') == names
    assert parse_response('Sure: ' + PLAN) == names
    assert parse_response(json.dumps({'executable_plan': json.dumps([{'action_name': 'find a Fridge'}])})) == ['find a Fridge']


def test_reward_floor_keeps_successes_above_failures():
    assert outcome_reward(True, 0, 0.5, 0.2) == 1.0
    assert outcome_reward(True, 1, 0.5, 0.2) == 0.5
    assert outcome_reward(True, 3, 0.5, 0.2) == 0.2          # floored
    assert outcome_reward(False, 0, 0.5, 0.2) == 0.0
    assert outcome_reward(False, 2, 0.5, 0.2) == -1.0        # failures keep the full penalty
    assert outcome_reward(True, 3, 0.0, 0.2) == 1.0 and outcome_reward(False, 3, 0.0, 0.2) == 0.0   # GRPO (lam = 0)


def test_pool_split_dedups_episodes(tmp_path):
    states = [{'shard': 'replay_000', 'episode_num': 3}, {'shard': 'replay_001', 'episode_num': 0},
              {'shard': 'replay_000', 'episode_num': 3}]
    buf, rep, out = tmp_path / 'b.jsonl', tmp_path / 'r.json', tmp_path / 'p.json'
    buf.write_text(''.join(json.dumps(s) + '\n' for s in states))
    rep.write_text(json.dumps({'replay_000': [{'task': f't{i}'} for i in range(5)], 'replay_001': [{'task': 'u0'}]}))
    pool_map = write_pool_split(str(buf), str(rep), str(out))
    assert pool_map == {0: 0, 1: 1, 2: 0}
    assert json.load(open(out)) == {'replay_pool': [{'task': 't3'}, {'task': 'u0'}]}


def test_pool_split_rejects_a_split_from_another_release(tmp_path):
    buf, rep, out = tmp_path / 'b.jsonl', tmp_path / 'r.json', tmp_path / 'p.json'
    rep.write_text(json.dumps({'replay_000': [{'task': 'train/a'}, {'task': 'train/b'}]}))
    buf.write_text(json.dumps({'shard': 'replay_000', 'episode_num': 1, 'task': 'train/b'}) + '\n')
    assert write_pool_split(str(buf), str(rep), str(out)) == {0: 0}
    buf.write_text(json.dumps({'shard': 'replay_000', 'episode_num': 1, 'task': 'train/a'}) + '\n')
    with pytest.raises(ValueError, match='prepare_alfred'):
        write_pool_split(str(buf), str(rep), str(out))
