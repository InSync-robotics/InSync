"""Replay the translated ALFRED-train expert plans in EB-ALFRED, saving every frame and metadata snapshot.

Per episode: <out>/<task>/episode.json {task, goal, plan, skills, snap0, rows: [{k, action, action_id, success,
feedback, task_success, snap}], status, task_success} and step_000.jpg .. step_T.jpg (frame after k actions).
A rejected expert action gets a fixed repair (open the receptacle, try another instance, re-pick after a forced
drop, ...); an episode whose action stays rejected is marked failed_action. Run twice (two output dirs): traces and
RL states use only episodes both renders agree on.
  python -m insync_eb.replay --plans plans.jsonl --out frames_a --workers 48 --displays 1.0,1.1,1.2,1.3
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import time

OPENABLE = ('Microwave', 'Fridge', 'Cabinet', 'Drawer', 'Safe', 'Box')


def eb_alfred_data():
    """EmbodiedBench's EB-ALFRED data directory (embodiedbench is a namespace package)."""
    import embodiedbench
    return os.path.join(list(embodiedbench.__path__)[0], 'envs/eb_alfred/data')


def replay_split_path():
    return os.path.join(eb_alfred_data(), 'splits/splits_replay.json')


def task_dir(task):
    return task[len('train/'):].replace('/', '__') if task.startswith('train/') else task.replace('/', '__')


def load_plans(path):
    return {r['task']: (r['goal'], r['plan']) for r in map(json.loads, open(path))}


def replay_episode(env, ep_index, goal, plan, od):
    from PIL import Image
    from insync_eb.verifier import states_along

    env._current_episode_num = ep_index
    obs = env.reset()
    snap0 = obs['snap']
    Image.fromarray(obs['head_rgb']).save(os.path.join(od, 'step_000.jpg'), quality=90)
    skills = list(env.language_skill_set)
    rows, status, done = [], 'ok', False

    def state():
        return states_along(snap0, rows)[-1]

    def exec_a(a):
        nonlocal done
        o, r, d, info = env.step(skills.index(a))
        done = done or d
        Image.fromarray(o['head_rgb']).save(os.path.join(od, f'step_{len(rows) + 1:03d}.jpg'), quality=90)
        rows.append({'k': len(rows), 'action': a, 'action_id': skills.index(a),
                     'feedback': info.get('env_feedback'),
                     'success': float(info.get('last_action_success', 0) or 0),
                     'task_success': float(info.get('task_success', 0) or 0),
                     'snap': info['snap']})
        return rows[-1]

    def instances_of(cls):
        base = cls.split('_')[0]
        return [s for s in skills if s == f'find a {base}' or s.startswith(f'find a {base}_')]

    def pre_put():
        """Open a closed openable receptacle before putting into it (a failed put can force-drop the object)."""
        st = state()
        at = (st['at'] or '').split('_')[0]
        if at in OPENABLE and st['at'] not in st['opened'] and at not in st['opened']:
            for op in (f"open the {st['at']}", f'open the {at}'):
                if op in skills:
                    if exec_a(op)['success'] == 1.0:
                        return op[len('open the '):]
                    return None
        return None

    def post_put(rec):
        at = (rec or '').split('_')[0]
        for cl in (f'close the {rec}', f'close the {at}'):
            if cl in skills:
                exec_a(cl)
                return

    def repair(a, fb):
        fb = fb or ''
        m = re.search(r'not visible because it is in (\w+)', fb)
        if m and 'dropped the object' not in fb:
            tried = {r_['action'] for r_ in rows[-6:] if r_['action'].startswith('find a ')}
            for cand in instances_of(m.group(1)):
                if cand in tried:
                    continue
                tried.add(cand)
                if len(tried) > 5:
                    break
                if exec_a(cand)['success'] == 1.0:
                    if exec_a(a)['success'] == 1.0:
                        return True
                    if 'not visible because it is in' not in (rows[-1]['feedback'] or ''):
                        return False
            return False
        if 'inside a receptacle' in fb:
            at = state()['at']
            if at:
                for op in (f'open the {at}', f"open the {at.split('_')[0]}"):
                    if op in skills and exec_a(op)['success'] == 1.0:
                        return exec_a(a)['success'] == 1.0
            return False
        m = re.search(r'Putting the object (?:on|in) (\w+) failed', fb)
        if m and 'open' in fb.lower():
            rec = m.group(1)
            held = state()['holding']
            op = f'open the {rec}'
            if op in skills and exec_a(op)['success'] == 1.0:
                if exec_a(a)['success'] == 1.0:
                    post_put(rec)
                    return True
                if held and state()['holding'] is None:          # EB force-dropped it
                    pk = f'pick up the {held}'
                    if pk in skills and exec_a(pk)['success'] == 1.0 and exec_a(a)['success'] == 1.0:
                        post_put(rec)
                        return True
            return False
        if 'dropped the object instead' in fb:
            for r_ in reversed(rows):
                if r_['action'].startswith('pick up the ') and r_['success'] == 1.0:
                    if exec_a(r_['action'])['success'] == 1.0:
                        return exec_a(a)['success'] == 1.0
                    return False
            return False
        return False

    for a in plan:
        if a not in skills:
            status = f'not_in_skillset::{a}'
            break
        opened_pre = pre_put() if a == 'put down the object in hand' else None
        row = exec_a(a)
        if row['success'] == 1.0 and opened_pre:
            post_put(opened_pre)
        if row['success'] != 1.0:
            if not repair(a, row['feedback']):
                status = f'failed_action::{row["k"]}::{a}'
                break
        if done and a != plan[-1]:
            status = 'early_done'
            break
    return {'task': None, 'goal': goal, 'plan': plan, 'skills': skills, 'snap0': snap0, 'rows': rows,
            'status': status, 'task_success': rows[-1]['task_success'] if rows else 0.0}


def worker(wid, displays, jobs, plans_path, out, res_q):
    """One THOR per worker on its own X tile; a new THOR per split (EBAlfEnv loads one split)."""
    displays = displays.split(',')
    os.environ['EB_X_DISPLAY'] = displays[wid % len(displays)]
    os.environ['EB_X_SLOT'] = str(wid // len(displays))
    os.environ['ALFRED_SPLIT_PATH'] = replay_split_path()
    from embodiedbench.envs.eb_alfred.EBAlfEnv import EBAlfEnv
    plans = load_plans(plans_path)
    env, cur_split = None, None

    def stop_env():
        nonlocal env
        if env is not None:
            try:
                env.env.stop()
            except Exception:
                pass
            env = None

    try:
        for split, idx, task in jobs:
            od = os.path.join(out, task_dir(task))
            os.makedirs(od, exist_ok=True)
            try:
                if env is None or cur_split != split:
                    stop_env()
                    for attempt in range(4):   # a just-killed THOR's window can linger a few seconds
                        try:
                            env = EBAlfEnv(eval_set=split, exp_name=f'replay{wid}')
                            break
                        except RuntimeError as e:
                            if 'in use by pids' not in str(e) or attempt == 3:
                                raise
                            time.sleep(20)
                    cur_split = split
                goal, plan = plans[task[len('train/'):]]
                ep = replay_episode(env, idx, goal, plan, od)
                ep['task'] = task
                json.dump(ep, open(os.path.join(od, 'episode.json'), 'w'))
                res_q.put((task, ep['status']))
            except Exception as e:
                json.dump({'task': task, 'error': f'{type(e).__name__}: {str(e)[:300]}'},
                          open(os.path.join(od, 'error.json'), 'w'))
                res_q.put((task, f'exception::{type(e).__name__}'))
                stop_env()
    finally:
        stop_env()
        res_q.put((None, 'done'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plans', required=True, help='output of insync_eb.prepare_alfred')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--displays', default='1.0', help='X screens, comma-separated')
    a = ap.parse_args()
    os.environ.pop('EB_DETERMINISTIC_PHYSICS', None)   # the workers inherit this: the released frames had stock physics
    splits, plans = json.load(open(replay_split_path())), load_plans(a.plans)
    jobs = sorted((split, idx, e['task']) for split, lst in splits.items() for idx, e in enumerate(lst)
                  if e['task'][len('train/'):] in plans
                  and not os.path.exists(os.path.join(a.out, task_dir(e['task']), 'episode.json')))
    per = -(-len(jobs) // a.workers)
    os.makedirs(a.out, exist_ok=True)
    print(f'{len(jobs)} episodes on {a.workers} workers over {a.displays}', flush=True)
    ctx = mp.get_context('spawn')
    res_q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(i, a.displays, jobs[i * per:(i + 1) * per], a.plans, a.out, res_q))
             for i in range(a.workers)]
    for p in procs:
        p.start()
    finished, done, census = 0, 0, {}
    while finished < a.workers:
        task, status = res_q.get()
        if task is None:
            finished += 1
            continue
        done += 1
        census[status.split('::')[0]] = census.get(status.split('::')[0], 0) + 1
        if done % 100 == 0:
            print(f'[{done}/{len(jobs)}] {census}', flush=True)
    for p in procs:
        p.join()
    print(f'DONE {census}', flush=True)


if __name__ == '__main__':
    main()
