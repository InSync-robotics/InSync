"""THOR environment pool for RL: N EBAlfEnv workers behind an HTTP API (run in the `embench` env).

A buffer state is an ALFRED-train episode prefix; a worker restores it by replaying the prefix (the replay is accepted
only if every action's success matches the recorded history). Violations already in the prefix are not charged.

Multi-turn sessions (one worker per live session):
  POST /reset {state_idx}                  -> {session_id, skills, prompt, frame}
  POST /step  {session_id, action, mt_turn} -> {success, task_success, done, prompt, frame}
  POST /close {session_id}                 -> {reward, success, violations, per_turn_violations, per_turn_ok}
Single-turn (shared queue): POST /score {state_idx, response} executes a whole plan and scores it.
POST /frame {state_idx} renders a buffer state (used to build the RL parquet).
GET /health -> worker counts and the reward settings (lam, success_floor, fmt_penalty). `workers_live` counts worker
processes, which are alive before THOR has loaded; requests queue until then.

Reward: R = S - lam * V over the NEW violations V, floored at `success_floor` when S = 1. /score additionally
subtracts `fmt_penalty` when the plan does not parse.
"""
import argparse
import json
import multiprocessing as mp
import os
import threading
import time

MAX_PLAN = 25            # plan items executed per generation
SESSION_TTL_S = 1800     # an abandoned session is closed after this long
ACQUIRE_S = 20           # /reset waits this long for a free session worker, then answers 503 (the client retries)
WAIT_S = 1800            # longest a request waits for its worker


def outcome_reward(succ, violations, lam, success_floor):
    pen = lam * violations
    if not succ:
        return -pen
    return max(1.0 - pen, success_floor)


def parse_response(text):
    """Plan JSON -> list of action names (items without a dict are skipped). Raises if the text is not JSON."""
    txt = text.strip()
    if txt.startswith('```'):
        txt = txt.split('\n', 1)[-1].rsplit('```', 1)[0]
    if not txt.lstrip().startswith('{') and '{' in txt:
        txt = txt[txt.index('{'):txt.rindex('}') + 1]
    plan = json.loads(txt).get('executable_plan', [])
    if isinstance(plan, str):
        plan = json.loads(plan)
    return [s.get('action_name', '') for s in plan if isinstance(s, dict)]


def write_pool_split(buffer_path, replay_split, out_split):
    """One EB split ('replay_pool') holding every episode the buffer uses; returns {state_idx: episode index}.
    A state that names its ALFRED task must index that task in `replay_split`: a split written from another ALFRED
    release would otherwise start the state in the wrong episode."""
    states = [json.loads(line) for line in open(buffer_path)]
    replay = json.load(open(replay_split))
    episodes, seen, pool_map = [], {}, {}
    for i, st in enumerate(states):
        key = (st['shard'], st['episode_num'])
        if key not in seen:
            ep = replay[st['shard']][st['episode_num']]
            if 'task' in st and ep['task'] != st['task']:
                raise ValueError(f"buffer state {i} is {st['task']} but {replay_split} has {ep['task']} at "
                                 f"{st['shard']}[{st['episode_num']}]: regenerate the split with "
                                 f"insync_eb.prepare_alfred on the ALFRED release the buffer was built from")
            seen[key] = len(episodes)
            episodes.append(ep)
        pool_map[i] = seen[key]
    json.dump({'replay_pool': episodes}, open(out_split, 'w'))
    return pool_map


class Worker:
    """One EBAlfEnv on its own X tile."""

    def __init__(self, wid, cfg):
        displays = cfg['displays'].split(',')
        os.environ['ALFRED_SPLIT_PATH'] = cfg['split']
        os.environ['EB_X_DISPLAY'] = displays[wid % len(displays)]
        os.environ['EB_X_SLOT'] = str(wid // len(displays))
        from embodiedbench.envs.eb_alfred.EBAlfEnv import EBAlfEnv
        self.wid, self.cfg = wid, cfg
        self.sess = f"sess{cfg['port']}_{wid}"   # session frames: the port keeps two pools that share --frames apart
        self.states = [json.loads(line) for line in open(cfg['buffer'])]
        self.pool_map = cfg['pool_map']
        self.env = EBAlfEnv(eval_set='replay_pool', exp_name=f'pool{wid}')
        os.makedirs(cfg['frames'], exist_ok=True)

    def row(self, a, skills, info):
        return {'action': a, 'action_id': skills.index(a), 'success': float(info.get('last_action_success', 0) or 0),
                'feedback': info.get('env_feedback'), 'snap': info['snap'],
                'task_success': float(info.get('task_success', 0) or 0)}

    def reset_to(self, state_idx):
        """Replay the state's history (two attempts). Returns (obs, snap0, skills, rows) or None."""
        hist = self.states[state_idx]['hist']
        for _ in range(2):
            self.env._current_episode_num = self.pool_map[state_idx]
            obs = self.env.reset()
            snap0, skills, rows = obs['snap'], list(self.env.language_skill_set), []
            for h in hist:
                if h['action'] not in skills:
                    break
                o, _, _, info = self.env.step(skills.index(h['action']))
                rows.append(self.row(h['action'], skills, info))
                if rows[-1]['success'] != float(h.get('success', 1.0)):
                    break
                obs = o
            else:
                return obs, snap0, skills, rows
        return None

    def save_frame(self, obs, name):
        from PIL import Image
        path = os.path.join(self.cfg['frames'], name)
        Image.fromarray(obs['head_rgb']).save(path, quality=90)
        return path

    def new_violations(self, snap0, rows, n_hist):
        """Violations in rows[n_hist:]: the replayed prefix of the start state is not charged."""
        from insync_eb.verifier import verify_episode
        before = sum(verify_episode(snap0, rows[:n_hist])['families'].values()) if n_hist else 0
        return max(0, sum(verify_episode(snap0, rows)['families'].values()) - before)

    def reward(self, succ, violations):
        return outcome_reward(succ, violations, self.cfg['lam'], self.cfg['success_floor'])

    def score(self, state_idx, response):
        """Single-turn: execute a whole plan (up to MAX_PLAN items, through rejections) and score it."""
        r = self.reset_to(state_idx)
        if r is None:
            return {'error': 'replay_failed'}
        _, snap0, skills, rows = r
        n_hist = len(rows)
        try:
            names = parse_response(response)
        except Exception:
            names = []
        parse_ok, succ = len(names) > 0, False
        for a in names[:MAX_PLAN]:
            if a not in skills:
                break
            _, _, done, info = self.env.step(skills.index(a))
            rows.append(self.row(a, skills, info))
            if rows[-1]['task_success'] == 1.0:
                succ = True
                break
            if done:
                break
        v = self.new_violations(snap0, rows, n_hist)
        reward = self.reward(succ, v) - self.cfg['fmt_penalty'] * (not parse_ok)
        return {'reward': round(reward, 4), 'success': succ, 'violations': v, 'parse_ok': parse_ok,
                'n_actions': len(rows) - n_hist}

    def frame(self, state_idx):
        r = self.reset_to(state_idx)
        if r is None:
            return {'error': 'replay_failed'}
        return {'path': self.save_frame(r[0], f's{state_idx:05d}.jpg')}

    def serve_shared(self, req_q, res_q):
        while True:
            rid, kind, state_idx, payload = req_q.get()
            try:
                out = self.score(state_idx, payload) if kind == 'score' else self.frame(state_idx)
            except Exception as e:
                out = {'error': f'{type(e).__name__}: {e}'}
            res_q.put((rid, out))

    def serve_sessions(self, req_q, res_q):
        """One live session at a time: reset replays the prefix once, step executes one action, close scores."""
        from insync_eb.prompt import harness_prompt
        cur = None
        while True:
            rid, kind, state_idx, payload = req_q.get()
            try:
                if kind == 'reset':
                    r = self.reset_to(state_idx)
                    if r is None:
                        cur, out = None, {'error': 'replay_failed'}
                    else:
                        obs, snap0, skills, rows = r
                        st = self.states[state_idx]
                        cur = {'snap0': snap0, 'skills': skills, 'rows': rows, 'n_hist': len(rows), 'turn_of': [],
                               'steps': 0, 'instruction': st.get('instruction', '')}
                        hist = [[x['action_id'], x['feedback']] for x in rows]
                        out = {'ok': True, 'skills': skills, 'frame': self.save_frame(obs, f'{self.sess}_reset.jpg'),
                               'prompt': harness_prompt(skills, cur['instruction'], hist)}
                elif cur is None:
                    out = {'error': 'no_session'}
                elif kind == 'step':
                    a = payload['action']
                    if a not in cur['skills']:
                        out = {'error': 'unknown_skill', 'action': a}
                    else:
                        o, _, done, info = self.env.step(cur['skills'].index(a))
                        cur['rows'].append(self.row(a, cur['skills'], info))
                        cur['turn_of'].append(int(payload.get('mt_turn', -1)))
                        cur['steps'] += 1
                        last = cur['rows'][-1]
                        hist = [[x['action_id'], x['feedback']] for x in cur['rows']]
                        out = {'ok': True, 'frame': self.save_frame(o, f"{self.sess}_t{cur['steps']}.jpg"),
                               'success': last['success'], 'task_success': last['task_success'], 'done': bool(done),
                               'prompt': harness_prompt(cur['skills'], cur['instruction'], hist)}
                else:  # close
                    out = self.close(cur)
                    cur = None
            except Exception as e:
                cur, out = None, {'error': f'{type(e).__name__}: {e}'}
            res_q.put((rid, out))

    def close(self, cur):
        """Score the session; per-turn violations come from differencing the verifier at turn boundaries."""
        from insync_eb.verifier import verify_episode
        rows, h, snap0 = cur['rows'], cur['n_hist'], cur['snap0']
        v = self.new_violations(snap0, rows, h)
        per_turn, per_turn_ok, turn_of = [], False, cur['turn_of']
        if turn_of and all(t >= 0 for t in turn_of):
            prev = sum(verify_episode(snap0, rows[:h])['families'].values()) if h else 0
            for t in sorted(set(turn_of)):
                end = h + max(i for i, x in enumerate(turn_of) if x == t) + 1
                tot = sum(verify_episode(snap0, rows[:end])['families'].values())
                per_turn.append([t, tot - prev])
                prev = tot
            per_turn_ok = all(x >= 0 for _, x in per_turn) and sum(x for _, x in per_turn) == v
        succ = any(x['task_success'] == 1.0 for x in rows[h:])
        return {'ok': True, 'reward': round(self.reward(succ, v), 4), 'success': succ, 'violations': v,
                'per_turn_violations': per_turn, 'per_turn_ok': per_turn_ok}


def run_worker(wid, cfg, req_q, res_q, sessions):
    w = Worker(wid, cfg)
    (w.serve_sessions if sessions else w.serve_shared)(req_q, res_q)


def main():
    from flask import Flask, jsonify, request
    ap = argparse.ArgumentParser()
    ap.add_argument('--buffer', required=True, help='RL state buffer (jsonl)')
    ap.add_argument('--frames', required=True, help='directory for rendered frames')
    ap.add_argument('--workers', type=int, default=45)
    ap.add_argument('--session-workers', type=int, default=None,
                    help='workers serving multi-turn sessions (default: all); the rest serve /score and /frame')
    ap.add_argument('--displays', default='1.0', help='X screens, comma-separated; workers are tiled over them')
    ap.add_argument('--lam', type=float, default=0.5, help='violation penalty (0 = GRPO baseline)')
    ap.add_argument('--success-floor', type=float, default=0.2)
    ap.add_argument('--fmt-penalty', type=float, default=0.5, help='single-turn /score: penalty for an unparseable plan')
    ap.add_argument('--port', type=int, default=18765)
    a = ap.parse_args()
    if not 0.0 <= a.success_floor < 1.0:
        raise SystemExit('--success-floor must be in [0, 1)')
    from insync_eb.replay import replay_split_path
    a.frames = os.path.abspath(a.frames)   # frame paths go to the trainer and into the parquet: never cwd-relative
    os.makedirs(a.frames, exist_ok=True)
    split = os.path.join(a.frames, 'splits_envpool.json')
    cfg = dict(buffer=a.buffer, split=split, frames=a.frames, displays=a.displays, lam=a.lam, port=a.port,
               success_floor=a.success_floor, fmt_penalty=a.fmt_penalty,
               pool_map=write_pool_split(a.buffer, replay_split_path(), split))
    n_sess = a.workers if a.session_workers is None else a.session_workers
    n_shared = a.workers - n_sess
    os.environ['EB_DETERMINISTIC_PHYSICS'] = '1'   # the THOR workers inherit it: the world of the evaluation
    ctx = mp.get_context('spawn')
    shared_q, res_q = ctx.Queue(), ctx.Queue()
    sess_q = {i: ctx.Queue() for i in range(n_shared, a.workers)}
    procs = [ctx.Process(target=run_worker, args=(i, cfg, shared_q, res_q, False), daemon=True) for i in range(n_shared)]
    procs += [ctx.Process(target=run_worker, args=(i, cfg, sess_q[i], res_q, True), daemon=True) for i in sess_q]
    for p in procs:
        p.start()
    print(f'[pool] {n_shared} shared workers, {len(sess_q)} session workers, lam={a.lam} '
          f'success_floor={a.success_floor}', flush=True)

    pending, lock, counter = {}, threading.Lock(), [0]

    def collector():
        while True:
            rid, out = res_q.get()
            with lock:
                ev, box = pending.get(rid, (None, None))
            if ev is not None:
                box.append(out)
                ev.set()
    threading.Thread(target=collector, daemon=True).start()

    def submit(q, kind, state_idx, payload):
        ev, box = threading.Event(), []
        with lock:
            counter[0] += 1
            rid = counter[0]
            pending[rid] = (ev, box)
        q.put((rid, kind, state_idx, payload))
        ev.wait(timeout=WAIT_S)
        with lock:
            pending.pop(rid, None)
        return box[0] if box else {'error': 'timeout'}

    free, owner, touched = list(sess_q), {}, {}
    cv = threading.Condition()
    n_sid = [0]

    def release(sid):
        with cv:
            wid = owner.pop(sid, None)
            touched.pop(sid, None)
            if wid is not None and wid not in free:
                free.append(wid)
                cv.notify()

    def sweeper():
        while True:
            time.sleep(60)
            now = time.monotonic()
            with cv:
                stale = [s for s, t in touched.items() if now - t > SESSION_TTL_S]
            for sid in stale:
                wid = owner.get(sid)
                if wid is not None:
                    submit(sess_q[wid], 'close', 0, None)
                release(sid)
    threading.Thread(target=sweeper, daemon=True).start()

    app = Flask('insync_pool')

    # A request for a kind of worker this pool does not have is answered at once: it would otherwise wait WAIT_S
    # in a queue nobody reads (or, for /reset, be retried by the client as if the pool were merely busy).
    no_shared = {'error': 'no_shared_workers (/score and /frame need a pool started with --session-workers < --workers)'}
    no_sessions = {'error': 'no_session_workers (/reset needs a pool started with --session-workers > 0)'}

    @app.route('/score', methods=['POST'])
    def score():
        d = request.get_json(force=True)
        if not n_shared:
            return jsonify(no_shared), 503
        return jsonify(submit(shared_q, 'score', int(d['state_idx']), d.get('response', '')))

    @app.route('/frame', methods=['POST'])
    def frame():
        if not n_shared:
            return jsonify(no_shared), 503
        return jsonify(submit(shared_q, 'frame', int(request.get_json(force=True)['state_idx']), None))

    @app.route('/reset', methods=['POST'])
    def reset():
        d = request.get_json(force=True)
        if not sess_q:
            return jsonify(no_sessions), 503
        deadline = time.monotonic() + ACQUIRE_S
        with cv:
            while True:
                while free and not procs[free[-1]].is_alive():   # never hand out a dead worker
                    free.pop()
                if free:
                    wid = free.pop()
                    break
                if not cv.wait(timeout=max(0.0, deadline - time.monotonic())) and not free:
                    return jsonify({'error': 'no_free_session_worker', 'busy': len(owner)}), 503
            n_sid[0] += 1
            sid = f's{n_sid[0]}w{wid}'
            owner[sid], touched[sid] = wid, time.monotonic()
        out = submit(sess_q[wid], 'reset', int(d['state_idx']), None)
        if 'error' in out:
            release(sid)
            return jsonify(out)
        out['session_id'] = sid
        return jsonify(out)

    @app.route('/step', methods=['POST'])
    def step():
        d = request.get_json(force=True)
        with cv:
            wid = owner.get(d['session_id'])
            if wid is None:
                return jsonify({'error': 'unknown_session'}), 404
            touched[d['session_id']] = time.monotonic()
        return jsonify(submit(sess_q[wid], 'step', 0, {'action': d['action'], 'mt_turn': int(d.get('mt_turn', -1))}))

    @app.route('/close', methods=['POST'])
    def close():
        sid = request.get_json(force=True)['session_id']
        with cv:
            wid = owner.get(sid)
        if wid is None:
            return jsonify({'error': 'unknown_session'}), 404
        out = submit(sess_q[wid], 'close', 0, None)
        release(sid)
        return jsonify(out)

    @app.route('/health')
    def health():
        with cv:
            busy, n_free = len(owner), len(free)
        return jsonify({'workers': a.workers, 'workers_live': sum(p.is_alive() for p in procs),
                        'session_workers': len(sess_q), 'sessions_busy': busy, 'sessions_free': n_free,
                        'lam': a.lam, 'success_floor': a.success_floor, 'fmt_penalty': a.fmt_penalty})

    app.run(host='127.0.0.1', port=a.port, threaded=True)


if __name__ == '__main__':
    main()
