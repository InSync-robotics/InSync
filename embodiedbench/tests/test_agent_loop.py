"""The multi-turn agent loop against a stubbed pool and model: run in the train env (needs verl; no simulator, no GPU).
A trajectory is one row per turn with the pool's /close reward on the last row; a pool fault drops the trajectory."""
import asyncio
import json
import types

import pytest

pytest.importorskip('verl.experimental.agent_loop.agent_loop')
from insync_eb import agent_loop as al  # noqa: E402

SKILLS = ['find a Fridge', 'open the Fridge', 'pick up the Apple']
RESET = {'ok': True, 'session_id': 's1w0', 'skills': SKILLS, 'prompt': 'p0', 'frame': 'f0.jpg'}
CLOSE = {'ok': True, 'reward': 0.5, 'success': True, 'violations': 1, 'per_turn_violations': [[0, 0], [1, 1]],
         'per_turn_ok': True}


def plan(*names):
    return json.dumps({'executable_plan': [{'action_id': 0, 'action_name': n} for n in names]})


def step(success=1.0, task_success=0.0, done=False):
    return {'ok': True, 'success': success, 'task_success': task_success, 'done': done, 'prompt': 'p', 'frame': 'f.jpg'}


def run(replies, texts, monkeypatch):
    """replies: endpoint -> list of pool answers, consumed in order; texts: the model's response per turn."""
    loop = object.__new__(al.EBAlfredMultiTurnAgentLoop)
    loop.response_length = 64
    loop.rollout_config = types.SimpleNamespace(full_determinism=False)
    texts, calls, detached = iter(texts), [], []

    async def generate(**kwargs):
        return types.SimpleNamespace(token_ids=[1, 2, 3], log_probs=[-0.1, -0.2, -0.3], extra_fields={})

    async def multi_modal(msgs):
        return {}

    async def tokens(msgs, **kwargs):
        return [0]

    async def post(endpoint, payload):
        calls.append(endpoint)
        return replies[endpoint].pop(0)

    loop.server_manager = types.SimpleNamespace(generate=generate)
    loop.tokenizer = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=True: next(texts))
    loop.process_multi_modal_info, loop.ct_build_initial_tokens, loop._post = multi_modal, tokens, post
    loop._get_mm_processor_kwargs = lambda audios: {}
    monkeypatch.setattr(al, '_close_detached', detached.append)
    outs = asyncio.run(loop.run({}, extra_info={'state_idx': 7}))
    return outs, calls, detached


def test_two_turn_trajectory(monkeypatch):
    replies = {'reset': [dict(RESET)], 'step': [step(), step(success=0.0), step(task_success=1.0, done=True)],
               'close': [dict(CLOSE)]}
    outs, calls, detached = run(replies, [plan(SKILLS[0], SKILLS[1], SKILLS[2]), plan(SKILLS[2])], monkeypatch)
    assert calls == ['reset', 'step', 'step', 'step', 'close'] and not detached   # the rejection ends turn 0
    assert [o.extra_fields['mt_turn'] for o in outs] == [0, 1]
    assert outs[-1].reward_score == 0.5
    assert [o.extra_fields['turn_violations'] for o in outs] == [0, 1]
    assert all(o.extra_fields['traj_success'] == 1.0 and o.extra_fields['traj_p_eff'] == 0.5 for o in outs)
    assert outs[-1].extra_fields['reward_extra_info'] == {
        'score': 0.5, 'seq_final_reward': 0.5, 'success': 1.0, 'violations': 1.0, 'n_actions': 3.0, 'mt_turns': 2.0,
        'parse_fail': 0.0, 'per_turn_ok': 1.0}


def test_unparseable_first_turn_is_a_scored_failure(monkeypatch):
    replies = {'reset': [dict(RESET)], 'close': [{'ok': True, 'reward': 0.0, 'success': False, 'violations': 0,
                                                  'per_turn_violations': [], 'per_turn_ok': False}]}
    outs, calls, _ = run(replies, ['no plan here'], monkeypatch)
    assert calls == ['reset', 'close'] and len(outs) == 1
    assert outs[0].reward_score == 0.0 and outs[0].extra_fields['turn_violations'] == -1
    assert outs[0].extra_fields['reward_extra_info']['parse_fail'] == 1.0


@pytest.mark.parametrize('step_reply, close_reply', [
    ({'error': 'RuntimeError: X tile 3 is in use'}, {'error': 'no_session'}),   # worker fault: the session is gone
    ({'error': 'TimeoutError: timed out'}, dict(CLOSE)),      # the step may still have run: a clean close is not enough
    (step(task_success=1.0, done=True), {'error': 'unknown_session'}),          # session expired before /close
])
def test_pool_fault_drops_the_trajectory(monkeypatch, step_reply, close_reply):
    replies = {'reset': [dict(RESET)], 'step': [step_reply], 'close': [close_reply]}
    outs, calls, detached = run(replies, [plan(SKILLS[0])], monkeypatch)
    assert outs == []                                          # not a reward-0 trajectory
    assert calls == ['reset', 'step', 'close'] and not detached   # the session was still released through /close


def test_failed_reset_drops_the_trajectory(monkeypatch):
    monkeypatch.setattr(al, 'RESET_TRIES', 1)
    outs, calls, _ = run({'reset': [{'error': 'replay_failed'}]}, [], monkeypatch)
    assert outs == [] and calls == ['reset']


def test_exception_releases_the_session(monkeypatch):
    replies = {'reset': [dict(RESET)], 'step': []}             # /step raises (IndexError) inside the loop
    outs, calls, detached = run(replies, [plan(SKILLS[0])], monkeypatch)
    assert outs == [] and detached == ['s1w0']
