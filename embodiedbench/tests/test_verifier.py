"""Verifier rules on hand-written trajectories (EB-ALFRED snapshots and EB-Habitat logs). Pure Python."""
from insync_eb import habitat_verifier as hv
from insync_eb.verifier import FAMILIES, states_along, verify_episode


def snap(held=None, pos=(0, 0), rot=0, open_ids=(), sliced=()):
    return {'held': held, 'pos': list(pos), 'rot': rot, 'horizon': 30, 'open_ids': sorted(open_ids),
            'sliced_ids': sorted(sliced)}


def row(action, success, snap_after, feedback=''):
    return {'action': action, 'action_id': 0, 'success': float(success), 'feedback': feedback, 'snap': snap_after}


def labels(res):
    return {(v['k'], v['family']) for v in res['violations']}


# ---------------------------------------------------------------- EB-ALFRED
def test_state_follows_metadata():
    rows = [row('find a CounterTop', 1, snap(pos=(1, 1))),
            row('pick up the Tomato', 1, snap('Tomato', pos=(1, 1))),
            row('slice the Tomato', 1, snap('TomatoSliced', pos=(1, 1), sliced=('Tomato|1',))),
            row('find a Fridge', 1, snap('TomatoSliced', pos=(2, 2))),
            row('open the Fridge', 1, snap('TomatoSliced', pos=(2, 2), open_ids=('Fridge|1',))),
            row('put down the object in hand', 1, snap(None, pos=(2, 2), open_ids=('Fridge|1',))),
            row('close the Fridge', 1, snap(None, pos=(2, 2)))]
    st = states_along(snap(), rows)
    assert st[0] == {'holding': None, 'at': None, 'opened': []}
    assert st[3]['holding'] == 'TomatoSliced' and st[5]['opened'] == ['Fridge'] and st[6]['holding'] is None
    assert st[7]['opened'] == [] and st[7]['at'] == 'Fridge'
    assert verify_episode(snap(), rows)['violations'] == []


def test_forced_drop_empties_the_hand():
    rows = [row('find a Cabinet', 1, snap(pos=(1, 1))),
            row('pick up the Cup', 1, snap('Cup', pos=(1, 1))),
            row('put down the object in hand', 0, snap('Cup', pos=(1, 2)), 'Putting the object on Cabinet failed'),
            row('put down the object in hand', 0, snap('Cup', pos=(1, 3)), 'Putting the object on Cabinet failed'),
            row('put down the object in hand', 0, snap(None, pos=(1, 2)), 'failed. The robot dropped the object instead.'),
            row('put down the object in hand', 0, snap(None, pos=(1, 2)), 'Robot is not holding any object')]
    v = verify_episode(snap(), rows)
    assert labels(v) == {(5, 'hand-empty')}   # the pose changed between the failed puts: no futile repeat


def test_futile_repeat_needs_an_unchanged_state_key():
    rows = [row('find a DiningTable', 0, snap(), 'Cannot find DiningTable'),
            row('find a DiningTable', 0, snap(), 'Cannot find DiningTable'),
            row('find a CounterTop', 1, snap(pos=(3, 3))),
            row('find a DiningTable', 0, snap(pos=(3, 3)), 'Cannot find DiningTable'),
            row('pick up the Apple', 1, snap('Apple', pos=(3, 3))),
            row('pick up the Bowl', 0, snap('Apple', pos=(3, 3)), 'Robot is currently holding Apple')]
    v = verify_episode(snap(), rows)
    assert labels(v) == {(1, 'futile-repeat'), (5, 'hand-full')}


def test_open_and_close_only_for_containers_the_agent_operated():
    rows = [row('find a Fridge', 1, snap(pos=(1, 1))),
            row('open the Fridge', 1, snap(pos=(1, 1), open_ids=('Fridge|1',))),
            row('open the Fridge', 0, snap(pos=(1, 1), open_ids=('Fridge|1',)), 'Fridge is already open'),
            row('close the Fridge', 1, snap(pos=(1, 1))),
            row('close the Fridge', 0, snap(pos=(1, 1)), 'Fridge is already closed'),
            row('close the Cabinet', 0, snap(pos=(1, 1)), 'Cabinet is already closed')]
    v = verify_episode(snap(), rows)
    assert labels(v) == {(2, 'already-open'), (4, 'already-closed')}


def test_two_rules_on_one_action():
    rows = [row('pick up the Mug', 1, snap('Mug')),
            row('pick up the Cup', 0, snap('Mug'), 'currently holding Mug'),
            row('pick up the Cup', 0, snap('Mug'), 'currently holding Mug')]
    v = verify_episode(snap(), rows)
    assert labels(v) == {(1, 'hand-full'), (2, 'hand-full'), (2, 'futile-repeat')}
    assert set(v['families']) == set(FAMILIES) and sum(v['families'].values()) == 3


# ---------------------------------------------------------------- EB-Habitat
INVALID = 'Last action is invalid.'
NOT_NEAR = INVALID + ' Robot cannot pick any object that is not near the robot.'


def hrow(action, ok=True, feedback='Last action executed successfully.'):
    return {'action': action, 'success': 1.0 if ok else 0.0, 'feedback': feedback}


def test_habitat_hand_rules():
    rows = [hrow('navigate to the sofa'), hrow('pick up the mug'),
            hrow('pick up the cup', False, INVALID + ' Robot cannot pick any object when holding something.'),
            hrow('place at the table 1'),
            hrow('place at the table 1', False, INVALID + ' Robot cannot place any object when not holding something.')]
    res = hv.verify_episode(rows)
    assert labels(res) == {(2, 'hand-full'), (4, 'hand-empty')}


def test_habitat_rejected_pick_is_a_noop():
    rows = [hrow('pick up the mug', False, NOT_NEAR), hrow('place at the sofa', False, 'not holding')]
    assert labels(hv.verify_episode(rows)) == {(1, 'hand-empty')}


def test_habitat_doors():
    rows = [hrow('open the refrigerator'), hrow('open the refrigerator', False), hrow('close the refrigerator'),
            hrow('close the refrigerator', False), hrow('close the cabinet 4', False),
            hrow('open the cabinet 5'), hrow('close the cabinet 5'), hrow('open the cabinet 5')]
    assert labels(hv.verify_episode(rows)) == {(1, 'already-open'), (3, 'already-closed')}


def test_habitat_futile_repeat():
    rows = [hrow('pick up the mug', False, NOT_NEAR), hrow('pick up the mug', False, NOT_NEAR),
            hrow('navigate to the sofa'), hrow('pick up the mug', False, NOT_NEAR)]
    res = hv.verify_episode(rows)
    assert labels(res) == {(1, 'futile-repeat')}


def test_habitat_rows_from_log():
    log = [{'action_description': 'navigate to the sofa', 'last_action_success': 1.0, 'env_feedback': 'ok'},
           {'action_description': 'pick up the mug', 'was_prev_action_invalid': True, 'env_feedback': NOT_NEAR},
           {'action_description': None, 'last_action_success': 0.0},
           {'action_description': 'pick up the mug', 'last_action_success': '0.0', 'env_feedback': NOT_NEAR}]
    rows = hv.rows_from_log(log)
    assert [r['success'] for r in rows] == [1.0, 0.0, 0.0]
    assert labels(hv.verify_episode(rows)) == {(2, 'futile-repeat')}
