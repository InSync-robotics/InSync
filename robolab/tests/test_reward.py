"""The pool reward (insync_robolab/reward.py) on hand-computed cases and against a direct transcription of the formula."""
import os
import random
import sys

import pytest

ROBOLAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROBOLAB, ".."), ROBOLAB]   # repository root (common/), robolab/

from common.judge_v5 import ACTION  # noqa: E402
from insync_robolab.reward import decision_violations, episode_reward  # noqa: E402

FAMS = list(ACTION) + ["format_failure"]   # every family the judge emits


def reference(success, score, turn_fams, lam, pw=0.5, cap=1, fmt_w=0.25, floor=0.6, band=(0.05, 0.499)):
    h_t = [sum(f in ACTION for f in fs) for fs in turn_fams]
    fmt_t = [int("format_failure" in fs) for fs in turn_fams]
    pen_t = [lam * min(h, cap) + fmt_w * f for h, f in zip(h_t, fmt_t)]
    P, S = sum(pen_t), (1.0 if success else pw * score)
    if success:
        r = max(S - P, floor)
    elif score > 0:
        S, r = min(max(S, band[0]), band[1]), min(max(pw * score - P, band[0]), band[1])
    else:
        r = S - P
    return r, S, sum(min(h + f, cap) for h, f in zip(h_t, fmt_t))


def test_cases():
    clean = [[], []]
    assert episode_reward(True, 1.0, clean, lam=0.25)["reward"] == 1.0
    assert episode_reward(True, 1.0, [["phantom_hold"]] * 2, lam=0.25)["reward"] == 0.6   # floor
    assert episode_reward(False, 0.0, [["phantom_hold"], ["format_failure"]], lam=0.25)["reward"] == -0.5
    assert episode_reward(False, 0.5, [["phantom_hold"]], lam=0.25)["reward"] == 0.05   # band floor
    assert episode_reward(False, 0.0, [["phantom_hold", "hand_full"]], lam=0.0)["reward"] == 0.0  # GRPO
    assert decision_violations(["phantom_hold", "already_done", "format_failure"]) == 3


@pytest.mark.parametrize("seed", range(200))
def test_matches_reference(seed):
    rng = random.Random(seed)
    turns = [rng.sample(FAMS, rng.randint(0, 3)) for _ in range(rng.randint(0, 8))]
    success, score = rng.random() < 0.3, rng.choice([0.0, 0.25, 0.5, 1.0])
    lam = rng.choice([0.0, 0.25, 0.5])
    got = episode_reward(success, score, turns, lam=lam)
    assert (got["reward"], got["positive"], got["violations"]) == reference(success, score, turns, lam)


def test_turn_penalty_shares():
    turns = [[], ["phantom_hold"], ["format_failure"], ["format_failure", "hand_full"], ["phantom_hold", "already_done"]]
    out = episode_reward(False, 0.0, turns, lam=0.25)
    assert out["turn_penalty"] == [0.0, 0.25, 0.25, 0.5, 0.25]      # one lambda per decision at most, plus the format cost
    assert out["reward"] == -sum(out["turn_penalty"])               # the shares add up to P
    assert episode_reward(False, 0.0, turns, lam=0.0)["turn_penalty"] == [0.0, 0.0, 0.25, 0.25, 0.0]
