"""Episode-level bootstrap: percentile 95% CIs of rates over resampled episodes, attached to the observed rates.
Episodes are resampled, not actions: actions inside an episode are dependent."""
import collections
import random


def percentile(xs, p):
    """Hyndman-Fan type 7 (numpy's default): linear interpolation at (n-1)*p/100."""
    ys = sorted(xs)
    k = (len(ys) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ys) - 1)
    t = k - lo
    return ys[lo] * (1.0 - t) + ys[hi] * t


def bootstrap_ci(episodes, rates, n_boot, seed):
    """{'n_boot', 'seed', <rate>: {'estimate', 'ci_95'}} for every rate that `rates(episodes)` returns."""
    rng, reps = random.Random(seed), collections.defaultdict(list)
    for _ in range(n_boot):
        for k, v in rates(rng.choices(episodes, k=len(episodes))).items():
            reps[k].append(v)
    out = {'n_boot': n_boot, 'seed': seed}
    for k, v in rates(episodes).items():
        out[k] = {'estimate': round(v, 2), 'ci_95': [round(percentile(reps[k], 2.5), 2), round(percentile(reps[k], 97.5), 2)]}
    return out
