"""`scripts/launch_pools.sh --stop` returns when the recorded process groups have exited, or names the ones that are
left. No simulator: the "pools" are shell loops in process groups of their own, recorded the way the launcher records
them. Needs bash and ps (Linux)."""
import os
import pathlib
import shutil
import signal
import subprocess
import time

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "launch_pools.sh"
pytestmark = pytest.mark.skipif(not (shutil.which("bash") and shutil.which("ps") and hasattr(os, "killpg")),
                                reason="needs bash, ps and process groups")


@pytest.fixture
def pools(tmp_path):
    """spawn(name, trap) starts a recorded process group that loops until it is signalled (`trap` is its bash handling of
    SIGTERM, "" for the default) and returns once the loop runs; stop(wait_s) runs --stop -> (exit code, output, seconds)."""
    host = subprocess.run(["hostname", "-s"], capture_output=True, text=True, check=True).stdout.strip()
    state = tmp_path / "pools" / "run" / host
    state.mkdir(parents=True)
    procs = []

    def spawn(name, trap=""):
        ready = tmp_path / ("ready_" + name)
        body = '%s : > "$1"; while :; do sleep 0.1; done' % trap
        p = subprocess.Popen(["bash", "-c", body, "pool", str(ready)], start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        with open(state / "pids", "a") as f:
            f.write("%d %s\n" % (p.pid, name))
        deadline = time.monotonic() + 30
        while not ready.exists():                 # the trap is installed before the pool is signalled
            assert time.monotonic() < deadline and p.poll() is None, "the stand-in pool did not start"
            time.sleep(0.02)
        return p

    def stop(wait_s):
        env = {k: v for k, v in os.environ.items() if k != "INSYNC_ENV"}
        env.update(RUN="run", WORK_DIR=str(tmp_path), STOP_WAIT_S=str(wait_s))
        t0 = time.monotonic()
        r = subprocess.run(["bash", str(SCRIPT), "--stop"], env=env, capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout + r.stderr, time.monotonic() - t0

    yield spawn, stop
    for p in procs:                       # nothing started here outlives the test
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait(timeout=10)


def test_stop_returns_only_after_a_slow_pool_has_exited(pools):
    spawn, stop = pools
    fast = spawn("pi05_8020")
    slow = spawn("pool_18900", 'trap "sleep 1.5; exit 0" TERM;')              # keeps running 1.5 s after the signal
    code, out, seconds = stop(wait_s=30)
    assert code == 0, out
    assert "stopping pi05_8020" in out and "stopping pool_18900" in out and "still running" not in out
    assert seconds >= 1.0                                                     # it waited for the slow one
    assert slow.poll() is not None and fast.poll() is not None                # both had exited when it returned


def test_stop_names_what_is_left_and_exits_1(pools):
    spawn, stop = pools
    spawn("cleaner")
    stuck = spawn("pool_18900", 'trap "" TERM;')                              # ignores the signal
    code, out, seconds = stop(wait_s=1)
    assert code == 1
    assert "still running 1 s after the signal" in out
    assert "pool_18900 (kill -9 -- -%d)" % stuck.pid in out
    assert "cleaner (kill" not in out                                         # the one that exited is not listed
    assert stuck.poll() is None


def test_an_exited_pool_that_nobody_reaped_does_not_count_as_running(pools):
    """The recorded process is this test's child and is not waited for, so after the signal it stays a zombie, as an
    orphaned pool does where nothing reaps orphans. --stop must not wait for it."""
    spawn, stop = pools
    spawn("pool_18900")
    code, out, seconds = stop(wait_s=30)
    assert code == 0, out
    assert seconds < 15


def test_stop_without_a_recorded_launch_says_so(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "INSYNC_ENV"}
    env.update(RUN="never_launched", WORK_DIR=str(tmp_path))
    r = subprocess.run(["bash", str(SCRIPT), "--stop"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "no launch of RUN=never_launched is recorded" in r.stdout
