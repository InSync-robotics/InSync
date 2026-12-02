"""The two credit modes of the patched verl (patches/verl) on RoboLab rewards: run with the trainer venv's python after
patches/apply.sh. INSYNC_CREDIT=episode spreads a rollout's advantage evenly over its decisions;
INSYNC_CREDIT=turn (default) charges each decision its own share of the penalty. Both keep the rollout total."""
import inspect
import os
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
utils = pytest.importorskip("verl.trainer.ppo.v1.utils")
if "INSYNC_CREDIT" not in inspect.getsource(utils.compute_advantage_for_multi_trajectories):
    pytest.skip("verl is not patched (patches/apply.sh --verl-python ...)", allow_module_level=True)
from verl.protocol import DataProto  # noqa: E402
from verl.trainer.ppo import core_algos  # noqa: E402

ROBOLAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROBOLAB, ".."), ROBOLAB]   # repository root (common/), robolab/
from insync_robolab.reward import episode_reward  # noqa: E402

UID = "a" * 32
# one group: (success, RoboLab score, judge families per decision)
ROLLOUTS = [(True, 1.0, [[], [], []]),
            (True, 1.0, [[], ["phantom_hold"], [], []]),
            (False, 0.5, [["phantom_hold"], [], ["format_failure"]]),
            (False, 0.0, [[], ["already_done"]])]


def advantages(monkeypatch, credit=None):
    if credit is None:
        monkeypatch.delenv("INSYNC_CREDIT", raising=False)
    else:
        monkeypatch.setenv("INSYNC_CREDIT", credit)
    keys, tv, ts, tpe, rew, outs = [], [], [], [], [], []
    for s, (success, score, fams) in enumerate(ROLLOUTS):
        o = episode_reward(success, score, fams, lam=0.25)
        outs.append(o)
        for i in range(len(fams)):                      # the fields insync_robolab/agent_loop.py writes per decision
            keys.append(f"{UID}_{s}_{i}")
            ts.append(o["positive"]); tpe.append(o["positive"] - o["reward"])
            tv.append(int(round(1000 * o["turn_penalty"][i])))
            rew.append(o["reward"] if i == len(fams) - 1 else 0.0)
    n = len(keys)
    tlr = torch.zeros(n, 4)
    tlr[:, -1] = torch.tensor(rew)
    data = DataProto.from_dict(tensors={"response_mask": torch.ones(n, 4, dtype=torch.int64),
                                        "token_level_rewards": tlr, "token_level_scores": tlr.clone()})
    data.non_tensor_batch["uid"] = np.array([UID] * n, dtype=object)
    for name, col in (("turn_violations", tv), ("traj_success", ts), ("traj_p_eff", tpe)):
        data.non_tensor_batch[name] = np.array(col, dtype=object)
    adv = utils.compute_advantage_for_multi_trajectories(
        data, batch_keys=keys, adv_estimator=core_algos.AdvantageEstimator.GRPO, num_repeat=1,
        norm_adv_by_std_in_grpo=False, config=None).batch["advantages"][:, 0].tolist()
    by = {}
    for key, a in zip(keys, adv):
        by.setdefault(int(key.rsplit("_", 2)[1]), []).append(a)
    return by, outs


def test_turn_is_the_default(monkeypatch):
    default, _ = advantages(monkeypatch)
    turn, _ = advantages(monkeypatch, "turn")
    assert default == turn


def test_episode_credit(monkeypatch):
    episode, outs = advantages(monkeypatch, "episode")
    kbar = sum(len(f) for _, _, f in ROLLOUTS) / len(ROLLOUTS)
    rbar = np.mean([o["reward"] for o in outs])
    for s, o in enumerate(outs):
        assert np.allclose(episode[s], kbar * (o["reward"] - rbar) / len(ROLLOUTS[s][2]), atol=1e-6)


def test_turn_credit(monkeypatch):
    turn, outs = advantages(monkeypatch, "turn")
    episode, _ = advantages(monkeypatch, "episode")
    for s in turn:
        assert abs(sum(turn[s]) - sum(episode[s])) < 1e-5            # same rollout total
    assert max(turn[0]) - min(turn[0]) < 1e-6 and turn[0][0] > 0      # clean success: equal positive credit
    assert turn[1][1] < 0 < turn[1][0] and turn[1][0] == pytest.approx(turn[1][2])   # a success keeps credit on clean decisions
    assert turn[2][0] == pytest.approx(turn[2][2]) and turn[2][0] < turn[2][1]       # lam and the format cost are both 0.25
    assert turn[3][1] < turn[3][0]
