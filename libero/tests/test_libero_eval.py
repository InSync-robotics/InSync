"""libero_eval.py end to end with a stub simulator, a stub pi0.5 client and a stub planner server (no LIBERO, no GPU):
pytest libero/tests"""
import json
import pathlib
import queue
import socket
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
pytest.importorskip("requests")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import libero_eval as E  # noqa: E402
import summarize  # noqa: E402

GOAL = "pick up the book and place it in the back compartment of the caddy"
ANSWER = '```json\n{"observation": "o", "progress": "p", "reasoning": "r", "instruction": "pick up the book"}\n```'
EPISODE_STEPS = E.SETTLE + 120          # the stub task succeeds here: 3 planner decisions (pi0.5 calls 0, 10, 20)


class Inner:
    """What gt_snapshot reads of the robosuite environment."""

    def __init__(self):
        self.objects_dict = {"black_book_1": "book geoms"}
        self.fixtures_dict = {"desk_caddy_1": "caddy geoms"}
        self.obj_body_id = {"black_book_1": 0, "desk_caddy_1": 1}
        self.sim = types.SimpleNamespace(data=types.SimpleNamespace(body_xpos=[[0.1, 0.0, 0.95], [0.0, -0.2, 0.9]]))
        self.robots = [types.SimpleNamespace(gripper="gripper")]
        self.parsed_problem = {"goal_state": [["in", "black_book_1", "desk_caddy_1_back_contain_region"]],
                               "obj_of_interest": ["black_book_1"]}
        self.grasp_raises = False

    def _check_grasp(self, gripper, object_geoms):
        if self.grasp_raises:
            raise RuntimeError("contact test failed")
        return False

    def check_contact(self, geoms_1, geoms_2):
        return False

    def _eval_predicate(self, goal):
        return False


class Env:
    def __init__(self, bddl_file_name=None, camera_heights=256, camera_widths=256):
        self.env, self.language_instruction, self.steps = Inner(), GOAL, 0

    def obs(self):
        im = np.zeros((16, 16, 3), dtype=np.uint8)
        return {"agentview_image": im, "robot0_eye_in_hand_image": im, "robot0_eef_pos": np.array([0.1, 0.0, 1.0]),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]), "robot0_gripper_qpos": np.array([0.0387, -0.0387])}

    def seed(self, seed):
        pass

    def reset(self):
        self.steps = 0

    def set_init_state(self, state):
        return self.obs()

    def step(self, action):
        self.steps += 1
        return self.obs(), 0.0, self.steps >= EPISODE_STEPS, {}

    def close(self):
        pass


class Suite:
    n_tasks = 2

    def get_task(self, i):
        return types.SimpleNamespace(name="task%d" % i, language="file name sentence", problem_folder="f", bddl_file="t.bddl")

    def get_task_init_states(self, i):
        return list(range(50))


class Planner:
    """OpenAI-compatible stub: GET /v1/models, POST /v1/chat/completions."""

    def __init__(self, served="insync", answer=ANSWER, chat_status=200, root=None):
        self.served, self.answer, self.chat_status, self.images = served, answer, chat_status, []
        model = {"id": served, **({"root": root} if root else {})}
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, status, obj):
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply(200, {"data": [model]}) if self.path == "/v1/models" else self.reply(404, {})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if stub.chat_status != 200 or req["model"] != stub.served:
                    return self.reply(stub.chat_status if stub.chat_status != 200 else 404, {"error": "stub"})
                stub.images.append(sum(c["type"] == "image_url" for c in req["messages"][1]["content"]))
                self.reply(200, {"choices": [{"message": {"content": stub.answer}}]})

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d/v1" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Q(queue.Queue):
    def get(self, block=True, timeout=None):
        return queue.Queue.get(self, block=timeout is None)      # main() polls with a timeout: answer at once


class Ctx:
    """multiprocessing context whose "processes" run the worker in this process, or not at all (a crashed worker)."""

    def __init__(self, run):
        self.run = run

    def Queue(self):
        return Q()

    def Process(self, target, args, daemon):
        run = self.run
        return types.SimpleNamespace(start=lambda: target(*args) if run else None, is_alive=lambda: False, terminate=lambda: None)


@pytest.fixture
def sim(monkeypatch, tmp_path):
    """Stub LIBERO, openpi_client and imageio; returns run(*args) -> (run dir, prompts pi0.5 received)."""
    prompts = []

    class Policy:
        def __init__(self, host, port):
            pass

        def infer(self, element):
            prompts.append(element["prompt"])
            return {"actions": np.zeros((10, 7))}

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    bench = module("libero.libero.benchmark", get_benchmark_dict=lambda: {"libero_spatial_swap": Suite, "libero_goal_task": Suite})
    module("libero.libero.envs", OffScreenRenderEnv=Env)
    module("libero.libero", benchmark=bench, get_libero_path=lambda key: "/nowhere", __path__=[])
    module("libero", __path__=[])
    tools = module("openpi_client.image_tools", resize_with_pad=lambda im, h, w: im, convert_to_uint8=lambda im: im)
    ws = module("openpi_client.websocket_client_policy", WebsocketClientPolicy=Policy)
    module("openpi_client", image_tools=tools, websocket_client_policy=ws, __path__=[])
    module("imageio", imwrite=lambda *a, **k: None)
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MUJOCO_GL", "egl")                  # worker() sets it; restored after the test
    monkeypatch.setattr(E.signal, "signal", lambda *a: None)
    monkeypatch.setattr(E.time, "sleep", lambda s: None)
    out = tmp_path / "run"

    def run(*args, workers_alive=True):
        monkeypatch.setattr(E.mp, "get_context", lambda kind: Ctx(workers_alive))
        monkeypatch.setattr(sys, "argv", ["libero_eval.py", "--out", str(out), "--suites", "libero_spatial_swap",
                                          "--trials", "2", "--workers", "2"] + list(args))
        E.main()
        return out, prompts

    run.out, run.prompts = out, prompts
    return run


@pytest.fixture
def planner():
    made = []

    def make(**kw):
        made.append(Planner(**kw))
        return made[-1]

    yield make
    for p in made:
        p.close()


def episodes(out):
    f = out / "episodes.jsonl"
    return [json.loads(x) for x in f.open()] if f.exists() else []


def decisions(out):
    return [json.loads(x) for x in (out / "decisions.jsonl").open()]


def test_pi05_alone(sim, capsys):
    out, prompts = sim()
    eps = episodes(out)
    assert len(eps) == 4 and all(r["success"] and "error" not in r for r in eps)
    assert set(prompts) == {GOAL} and not (out / "decisions.jsonl").exists()
    sim()                                                   # finished episodes are skipped
    assert len(episodes(out)) == 4 and "episodes to run: 0 (already done: 4)" in capsys.readouterr().out


def test_planner_instruction_goes_to_pi05(sim, planner):
    p = planner()
    out, prompts = sim("--planner-url", p.url, "--planner-model", "insync")
    eps = episodes(out)
    assert len(eps) == 4 and all(r["n_decisions"] == 3 and r["n_fallback"] == 0 and "error" not in r for r in eps)
    assert set(prompts) == {"pick up the book"}
    assert p.images == [2, 3, 4] * 4                        # current + wrist, plus the earlier frames
    d = decisions(out)
    assert len(d) == 12 and d[0]["gt"]["robot"]["raw_contacts"] == [] and d[0]["goal"] == GOAL


def test_unparseable_answer_keeps_the_goal_and_is_reported(sim, planner, capsys, monkeypatch):
    p = planner(answer="I would pick up the book.")
    out, prompts = sim("--planner-url", p.url, "--planner-model", "insync")
    eps = episodes(out)
    assert set(prompts) == {GOAL} and all(r["n_fallback"] == 3 and "error" not in r for r in eps)
    monkeypatch.setattr(sys, "argv", ["summarize.py", "x=%s" % out])
    summarize.main()
    assert "x: 12 of 12 planner decisions used the fallback instruction" in capsys.readouterr().out


def test_wrong_model_name_stops_before_the_first_episode(sim, planner):
    p = planner(served="insync")
    with pytest.raises(SystemExit) as e:
        sim("--planner-url", p.url)                         # --planner-model defaults to "planner"
    assert "does not serve --planner-model 'planner' (served: insync)" in str(e.value)
    assert not episodes(sim.out) and not sim.prompts


def test_unreachable_planner_stops_before_the_first_episode(sim):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(SystemExit) as e:
        sim("--planner-url", "http://127.0.0.1:%d/v1" % port, "--planner-model", "insync")
    assert "/v1/models failed" in str(e.value) and not episodes(sim.out) and not sim.prompts


def test_planner_lost_during_the_run_is_an_episode_error(sim, planner):
    p = planner(chat_status=500)
    with pytest.raises(SystemExit) as e:
        sim("--planner-url", p.url, "--planner-model", "insync")
    assert "4 ended with an error" in str(e.value) and e.value.code != 0
    eps = episodes(sim.out)
    assert len(eps) == 4 and all("error" in r and not r["success"] and r["n_decisions"] == 0 for r in eps)
    assert not sim.prompts                                  # pi0.5 never ran on the goal text instead
    p.chat_status = 200                                     # the planner is back: the same command reruns the episodes
    sim("--planner-url", p.url, "--planner-model", "insync")
    last = summarize.load_episodes(sim.out)
    assert len(last) == 4 and all(r["success"] and "error" not in r for r in last) and set(sim.prompts) == {"pick up the book"}


def test_rerun_into_an_out_of_another_planner_stops(sim, planner):
    a = planner(served="planner", root="/ckpt/insync")
    sim("--planner-url", a.url, "--trials", "1")
    assert json.loads((sim.out / "args.json").read_text())["planner"] == "/ckpt/insync"
    b = planner(served="planner", root="/ckpt/grpo")              # same served name, other weights
    with pytest.raises(SystemExit) as e:
        sim("--planner-url", b.url)
    assert "planner '/ckpt/insync', now '/ckpt/grpo'" in str(e.value) and "use a new --out" in str(e.value)
    with pytest.raises(SystemExit) as e:
        sim()                                                       # pi0.5 alone into the planner's --out
    assert "planner '/ckpt/insync', now None" in str(e.value)
    with pytest.raises(SystemExit) as e:
        sim("--planner-url", a.url, "--init-offset", "0")
    assert "init_offset 1, now 0" in str(e.value)
    assert len(episodes(sim.out)) == 2 and not b.images
    sim("--planner-url", a.url)                                     # the same planner and settings resume
    assert len(episodes(sim.out)) == 4


def test_dead_workers_exit_nonzero(sim, capsys):
    with pytest.raises(SystemExit) as e:
        sim(workers_alive=False)
    assert "4 of 4 episodes did not run" in str(e.value) and e.value.code != 0
    assert "all workers exited with 0/4 episodes" in capsys.readouterr().out


@pytest.mark.parametrize("n,images", [(0, [2, 2, 2]), (1, [2, 3, 3])])
def test_max_history(sim, planner, n, images):
    p = planner()
    sim("--planner-url", p.url, "--planner-model", "insync", "--max-history", str(n), "--trials", "1", "--tasks", "0")
    assert p.images == images


def test_failed_contact_test_is_unknown_not_empty():
    env = Env()
    assert E.gt_snapshot(env, env.obs())["robot"]["raw_contacts"] == []
    env.env.grasp_raises = True
    snap = E.gt_snapshot(env, env.obs())
    assert snap["robot"]["raw_contacts"] is None and snap["robot"]["touching"] == []
