"""Multi-turn advantage in the patched verl (patches/verl-0.9.1.patch): run in the train env after patches/apply.sh.
Each turn is its own row. INSYNC_CREDIT=episode gives turn t of trajectory i  K_bar * (R_i - Rbar) / K_i;
INSYNC_CREDIT=turn (default) gives turn-level credit, which moves the trajectory's penalty onto the turns that
violated. In a group of two or more trajectories both keep the trajectory total K_bar * (R_i - Rbar), and single-turn
rollouts (K_i = 1) are unchanged."""
import inspect

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
utils = pytest.importorskip('verl.trainer.ppo.v1.utils')
if 'INSYNC_CREDIT' not in inspect.getsource(utils.compute_advantage_for_multi_trajectories):
    pytest.skip('verl is not patched (patches/apply.sh --venv ...)', allow_module_level=True)
from verl.protocol import DataProto  # noqa: E402
from verl.trainer.ppo import core_algos  # noqa: E402

A, B = 'a' * 32, 'b' * 32
# group uid -> [(success S_i, reward R_i, violations per turn)]; lam = 0.5 with a success floor of 0.2
GROUPS = {A: [(1.0, 1.0, [0, 0, 0]), (0.0, -0.5, [0, 1, 0]), (0.0, -1.0, [1, 1])],
          B: [(1.0, 0.2, [2]), (0.0, 0.0, [0, 0, 0, 0]), (1.0, 1.0, [0]), (0.0, -0.5, [0, 1])]}
# the worked example of the paper: two successful two-turn rollouts, the second with one violation in its first turn
PAPER = {A: [(1.0, 1.0, [0, 0]), (1.0, 0.5, [1, 0])]}


def advantages(groups, monkeypatch, credit=None, fields=True, std=False, meta=None):
    if credit is None:
        monkeypatch.delenv('INSYNC_CREDIT', raising=False)
    else:
        monkeypatch.setenv('INSYNC_CREDIT', credit)
    keys, tv, ts, tpe, rew = [], [], [], [], []
    for uid, trajs in groups.items():
        for s, (succ, r, v) in enumerate(trajs):
            for i in range(len(v)):
                keys.append(f'{uid}_{s}_{i}')
                tv.append(v[i]); ts.append(succ); tpe.append(succ - r)
                rew.append(r if i == len(v) - 1 else 0.0)   # the trajectory reward sits on the last turn
    n = len(keys)
    tlr = torch.zeros(n, 4)
    tlr[:, -1] = torch.tensor(rew)
    data = DataProto.from_dict(tensors={'response_mask': torch.ones(n, 4, dtype=torch.int64),
                                        'token_level_rewards': tlr, 'token_level_scores': tlr.clone()})
    data.non_tensor_batch['uid'] = np.array([k.rsplit('_', 2)[0] for k in keys], dtype=object)
    if fields:
        for name, col in (('turn_violations', tv), ('traj_success', ts), ('traj_p_eff', tpe)):
            data.non_tensor_batch[name] = np.array(col, dtype=object)
    out = utils.compute_advantage_for_multi_trajectories(
        data, batch_keys=keys, adv_estimator=core_algos.AdvantageEstimator.GRPO, num_repeat=1,
        norm_adv_by_std_in_grpo=std, config=None)
    if meta is not None:
        meta.update(out.meta_info)
    adv = out.batch['advantages']
    assert torch.equal(adv, adv[:, :1].expand_as(adv))   # one value per row, on every response token
    by = {}
    for key, a in zip(keys, adv[:, 0].tolist()):
        uid, s, _ = key.rsplit('_', 2)
        by.setdefault((uid, int(s)), []).append(a)
    return by


def kbar(groups):
    return sum(len(v) for trajs in groups.values() for _, _, v in trajs) / sum(len(t) for t in groups.values())


@pytest.mark.parametrize('credit', ['episode'])
@pytest.mark.parametrize('fields', [True, False])
def test_episode_credit(monkeypatch, credit, fields):
    by = advantages(GROUPS, monkeypatch, credit=credit, fields=fields)
    for uid, trajs in GROUPS.items():
        rbar = np.mean([r for _, r, _ in trajs])
        for s, (_, r, v) in enumerate(trajs):
            assert np.allclose(by[(uid, s)], kbar(GROUPS) * (r - rbar) / len(v), atol=1e-6)   # the same on every turn
        assert abs(sum(sum(by[(uid, s)]) for s in range(len(trajs)))) < 1e-5                # centred within the group


def test_turn_credit(monkeypatch):
    turn, episode = advantages(GROUPS, monkeypatch, credit=None), advantages(GROUPS, monkeypatch, credit='episode')
    for uid, trajs in GROUPS.items():
        sbar, pbar = np.mean([s for s, _, _ in trajs]), np.mean([s - r for s, r, _ in trajs])
        for s, (succ, r, v) in enumerate(trajs):
            k, tot = len(v), sum(v)
            # turn-level credit: A_it = K_bar [ (S_i - Sbar)/K_i - (S_i - R_i) w_it + (Sbar - Rbar)/K_i ]
            want = [kbar(GROUPS) * ((succ - sbar) / k - (succ - r) * (v[i] / tot if tot else 1 / k) + pbar / k)
                    for i in range(k)]
            assert np.allclose(turn[(uid, s)], want, atol=1e-5)
            assert abs(sum(turn[(uid, s)]) - sum(episode[(uid, s)])) < 1e-5   # same trajectory total as episode credit
    assert turn[(A, 1)][1] < turn[(A, 1)][0] == pytest.approx(turn[(A, 1)][2])    # the violating turn carries the penalty


def test_paper_example(monkeypatch):
    turn, episode = advantages(PAPER, monkeypatch, credit='turn'), advantages(PAPER, monkeypatch, credit='episode')
    assert turn[(A, 0)] == pytest.approx([0.25, 0.25]) and turn[(A, 1)] == pytest.approx([-0.75, 0.25])
    assert episode[(A, 0)] == pytest.approx([0.25, 0.25]) and episode[(A, 1)] == pytest.approx([-0.25, -0.25])


def test_unattributable_trajectory_falls_back(monkeypatch):
    groups = {A: [(1.0, 1.0, [0, 0, 0]), (0.0, -0.5, [-1, -1, -1]), (0.0, -1.0, [1, 1])]}
    turn = advantages(groups, monkeypatch, credit='turn')
    assert max(turn[(A, 1)]) - min(turn[(A, 1)]) < 1e-6      # turn_violations = -1: an even split for that trajectory


@pytest.mark.parametrize('credit', [None, 'turn', 'episode'])
def test_single_turn_unchanged(monkeypatch, credit):
    groups = {A: [(1.0, 1.0, [0]), (0.0, 0.0, [0]), (0.0, -0.5, [1])]}
    by = advantages(groups, monkeypatch, credit=credit)
    rbar = np.mean([r for _, r, _ in groups[A]])
    for s, (_, r, _) in enumerate(groups[A]):
        assert by[(A, s)] == pytest.approx([r - rbar], abs=1e-6)


def test_std_normalisation_passes_through(monkeypatch):
    raw, std = advantages(GROUPS, monkeypatch, credit='episode'), advantages(GROUPS, monkeypatch, credit='episode', std=True)
    for uid, trajs in GROUPS.items():
        sd = np.std([r for _, r, _ in trajs], ddof=1)
        for s in range(len(trajs)):
            assert np.allclose(std[(uid, s)], np.array(raw[(uid, s)]) / (sd + 1e-6), atol=1e-4)


def test_credit_telemetry(monkeypatch):
    meta = {}
    advantages(GROUPS, monkeypatch, credit='turn', meta=meta)
    assert meta['insync_per_turn_credit'] == 1.0
    assert meta['insync_adv_violating_turn'] < 0 and meta['insync_adv_violating_turn'] < meta['insync_adv_clean_turn']
    meta = {}
    advantages(GROUPS, monkeypatch, credit='episode', meta=meta)
    assert meta['insync_per_turn_credit'] == 0.0 and 'insync_adv_violating_turn' not in meta


@pytest.mark.parametrize('credit', [None, 'turn'])
def test_turn_credit_without_fields_fails_loudly(monkeypatch, credit):
    with pytest.raises(RuntimeError, match='INSYNC_CREDIT=turn'):
        advantages(GROUPS, monkeypatch, credit=credit, fields=False)


@pytest.mark.parametrize('credit', ['Turn', 'trajectory', ''])
def test_bad_setting_rejected(monkeypatch, credit):
    with pytest.raises(ValueError):
        advantages(GROUPS, monkeypatch, credit=credit)
