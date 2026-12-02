"""Bootstrap CIs and the EB-ALFRED probe-log scorer. Pure Python."""
import json

from insync_eb.bootstrap import bootstrap_ci, percentile
from insync_eb.score import rates, score


def test_percentile_type7():
    xs = list(range(100))
    assert abs(percentile(xs, 2.5) - 2.475) < 1e-9 and abs(percentile(xs, 97.5) - 96.525) < 1e-9
    assert percentile([7], 2.5) == 7.0


def test_ci_covers_observed_rates():
    recs = [{'succ': int(i < 60), 'actions': 10, 'viol_families': 2 * int(i < 6), 'viol_actions': int(i < 6)}
            for i in range(100)]
    b = bootstrap_ci(recs, rates, n_boot=2000, seed=42)
    assert b['SR']['estimate'] == 60.0 and b['SR']['ci_95'][0] < 60.0 < b['SR']['ci_95'][1]
    assert b['pct_actions']['estimate'] == 0.6 and b['pct_actions']['ci_95'][0] < 0.6 < b['pct_actions']['ci_95'][1]
    assert b['viol_per_100_actions']['estimate'] == 1.2   # an action matching two rules counts twice here only


def _snap(held=None):
    return {'held': held, 'pos': [0, 0], 'rot': 0, 'horizon': 30, 'open_ids': [], 'sliced_ids': []}


def test_score_probe_log(tmp_path):
    lines = []
    for i in range(8):
        lines.append({'_probe_event': 'reset', 'instruction': f'task {i}', 'subset': 'base', 'snap': _snap()})
        lines.append({'action_description': 'pick up the Apple', 'action_id': 1, 'last_action_success': 1.0,
                      'env_feedback': '', 'snap': _snap('Apple'), 'task_success': 0.0})
        if i < 2:   # pick while holding: one inconsistent action
            lines.append({'action_description': 'pick up the Knife', 'action_id': 2, 'last_action_success': 0.0,
                          'env_feedback': 'Robot is currently holding Apple', 'snap': _snap('Apple'),
                          'task_success': 0.0})
        lines[-1]['task_success'] = float(i >= 4)
    path = tmp_path / 'probe.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in lines))
    s = score(str(path), expect=8, bootstrap=400, seed=1)
    assert s['SR'] == 50.0 and s['actions'] == 10 and s['pct_actions'] == 20.0
    assert s['families']['hand-full'] == 2
    assert s['bootstrap']['SR']['estimate'] == s['SR'] and s['bootstrap']['pct_actions']['estimate'] == 20.0
