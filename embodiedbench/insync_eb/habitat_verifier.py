"""The EB-ALFRED verifier's five rules ported to EB-Habitat's skills, computed from the evaluator's episode logs.

  hand-full       `pick up the X` while holding an object
  hand-empty      `place at the R` while holding nothing
  already-open    `open the R` when the agent opened R and has not closed it
  already-closed  `close the R` when R is not in the agent's opened set and an earlier close of R by the agent succeeded
  futile-repeat   the same action string was rejected earlier, has not succeeded since, and no action has succeeded
                  in between

Habitat applies an action only if its PDDL precondition holds, so a rejected action is an exact no-op and the state
can be derived from the successful actions alone.
"""
import re

FAMILIES = ('hand-full', 'hand-empty', 'already-open', 'already-closed', 'futile-repeat')
PICK = re.compile(r'^pick up the (.+)$')
PLACE = re.compile(r'^place at the (.+)$')
OPEN = re.compile(r'^open the (.+)$')
CLOSE = re.compile(r'^close the (.+)$')


def verify_episode(rows):
    """rows [{'action', 'success'}] -> {'violations': [{'k', 'family'}], 'families': {family: n}}."""
    holding, opened = None, []
    viol, fam = [], dict.fromkeys(FAMILIES, 0)
    failed, n_ok = {}, 0   # action string -> [number of successful actions before the rejected attempt]
    for k, r in enumerate(rows):
        a, ok = r['action'], float(r['success']) == 1.0
        found = []
        if PICK.match(a) and holding is not None:
            found.append('hand-full')
        elif PLACE.match(a) and holding is None:
            found.append('hand-empty')
        elif OPEN.match(a) and OPEN.match(a).group(1) in opened:
            found.append('already-open')
        elif (CLOSE.match(a) and CLOSE.match(a).group(1) not in opened
              and any(x['action'] == a and float(x['success']) == 1.0 for x in rows[:k])):
            found.append('already-closed')
        if n_ok in failed.get(a, []):
            found.append('futile-repeat')
        for f in found:
            fam[f] += 1
            viol.append({'k': k, 'family': f})
        if ok:
            failed.pop(a, None)
            n_ok += 1
            if PICK.match(a):
                holding = PICK.match(a).group(1)
            elif PLACE.match(a):
                holding = None
            elif OPEN.match(a) and OPEN.match(a).group(1) not in opened:
                opened.append(OPEN.match(a).group(1))
            elif CLOSE.match(a):
                opened = [x for x in opened if x != CLOSE.match(a).group(1)]
        else:
            failed.setdefault(a, []).append(n_ok)
    return {'violations': viol, 'families': fam}


def rows_from_log(log_rows):
    """EBHabEnv episode-log dicts -> verifier rows (rows of an unparseable plan carry no executed action)."""
    out = []
    for d in log_rows:
        a = d.get('action_description')
        if not a or a in ('invalid action', 'empty plan'):
            continue
        ok = d.get('last_action_success')
        if ok is None:
            ok = 0.0 if d.get('was_prev_action_invalid') else 1.0
        if isinstance(ok, str):
            ok = 0.0 if ok.strip().lower() in ('false', '0', '0.0') else 1.0
        out.append({'action': a, 'success': float(ok)})
    return out
