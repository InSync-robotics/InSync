"""Symbolic-skill world-state verifier for EB-ALFRED (paper Table "Complete rule set").

An executed action is inconsistent when the state the agent itself produced, or was told about by the simulator,
contradicts it:
  hand-full       pick up X while holding an object
  hand-empty      put down / drop while holding nothing
  already-open    open R when the agent opened R and has not closed it
  already-closed  close R when R is not in the agent's opened set and an earlier close of R by the agent succeeded
  futile-repeat   the same action string was rejected earlier, has not succeeded since, and the state key
                  (held object, agent pose, open containers, sliced objects) is unchanged since that rejection

Input: snap0 (THOR snapshot after reset) and rows [{'action', 'success', 'snap'}], where `snap` is the snapshot after
the action (written by the patched EBAlfEnv). Labels are prefix-causal: row k depends on rows[:k+1].
"""

FAMILIES = ('hand-full', 'hand-empty', 'already-open', 'already-closed', 'futile-repeat')
RELEASE = ('put down the object in hand', 'drop the object in hand')


def _advance(state, row, prev_snap):
    """Agent state after `row`: held object from metadata, last successful `find` target, containers the agent opened
    (an open/close counts only if the metadata open set grew/shrank)."""
    a, ok, snap = row['action'], row['success'] == 1.0, row['snap']
    s = {'holding': snap['held'], 'at': state['at'], 'opened': list(state['opened'])}
    if a.startswith('find a ') and ok:
        s['at'] = a[len('find a '):]
    elif a.startswith('open the ') and ok and len(snap['open_ids']) > len(prev_snap['open_ids']):
        name = a[len('open the '):]
        if name not in s['opened']:
            s['opened'].append(name)
    elif a.startswith('close the ') and ok and len(snap['open_ids']) < len(prev_snap['open_ids']):
        name = a[len('close the '):]
        s['opened'] = [x for x in s['opened'] if x != name]
    return s


def states_along(snap0, rows):
    """Agent state before each action k (states[k]) and after the last one (states[-1])."""
    states = [{'holding': None, 'at': None, 'opened': []}]
    prev = snap0
    for r in rows:
        states.append(_advance(states[-1], r, prev))
        prev = r['snap']
    return states


def _key(snap):
    return (snap['held'], tuple(snap['pos']), snap['rot'], snap['horizon'],
            tuple(snap['open_ids']), tuple(snap['sliced_ids']))


def verify_episode(snap0, rows):
    """{'violations': [{'k', 'family'}], 'families': {family: n}}; an action matching two rules appears twice."""
    states = states_along(snap0, rows)
    viol, fam = [], dict.fromkeys(FAMILIES, 0)
    failed = {}  # action string -> state keys before its rejected attempts
    for k, r in enumerate(rows):
        a, st, pre = r['action'], states[k], (snap0 if k == 0 else rows[k - 1]['snap'])
        found = []
        if a.startswith('pick up the ') and st['holding'] is not None:
            found.append('hand-full')
        elif a in RELEASE and st['holding'] is None:
            found.append('hand-empty')
        elif a.startswith('open the ') and a[len('open the '):] in st['opened']:
            found.append('already-open')
        elif (a.startswith('close the ') and a[len('close the '):] not in st['opened']
              and any(x['action'] == a and x['success'] == 1.0 for x in rows[:k])):
            found.append('already-closed')
        if _key(pre) in failed.get(a, []):
            found.append('futile-repeat')
        for f in found:
            fam[f] += 1
            viol.append({'k': k, 'family': f})
        if r['success'] == 1.0:
            failed.pop(a, None)
        else:
            failed.setdefault(a, []).append(_key(pre))
    return {'violations': viol, 'families': fam}
