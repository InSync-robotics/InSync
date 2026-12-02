"""summarize.py on hand-written run directories (no simulator): pytest libero/tests"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import summarize  # noqa: E402


def write_run(d, rows):
    d.mkdir()
    with (d / "episodes.jsonl").open("w") as f:
        for suite, task_id, episode, success, extra in rows:
            f.write(json.dumps(dict(suite=suite, task_id=task_id, episode=episode, success=success, **extra)) + "\n")
    return d


def table(capsys, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["summarize.py"] + [str(a) for a in args])
    summarize.main()
    return capsys.readouterr().out


def test_rates_round_half_up():
    # ties with 400 episodes per group (cells of the README table), then cells that are not ties
    assert [summarize.pct(k, 400) for k in (81, 93, 121, 97)] == ["20.3", "23.3", "30.3", "24.3"]
    assert [summarize.pct(k, 400) for k in (104, 99, 126)] == ["26.0", "24.8", "31.5"]
    assert summarize.pct(0, 7) == "0.0" and summarize.pct(7, 7) == "100.0" and summarize.pct(1, 3) == "33.3"


def test_episode_count_is_printed_for_a_run_without_decisions(tmp_path, capsys, monkeypatch):
    run = write_run(tmp_path / "pi05", [("libero_goal_swap", 0, e, e < 2, {}) for e in range(6)])
    out = table(capsys, monkeypatch, "pi05=%s" % run)
    assert "| pi05 | 33.3 | - | - | - | 33.3 | - |" in out and "pi05: 6 episodes\n" in out


def test_errors_and_last_record(tmp_path, capsys, monkeypatch):
    rows = [("libero_goal_task", 0, 0, False, {"error": "planner"}), ("libero_goal_task", 0, 0, True, {}),
            ("libero_goal_task", 0, 1, True, {}), ("libero_goal_task", 0, 1, False, {"error": "late"}),
            ("libero_goal_task", 0, 2, False, {"error": "only"})]
    out = table(capsys, monkeypatch, "r=%s" % write_run(tmp_path / "r", rows))
    assert "r: 1 episodes ended with an error (counted as failures)" in out and "r: 3 episodes\n" in out
    assert "| r | - | - | 66.7 | - | 66.7 | - |" in out


def test_suites_outside_the_table_are_named(tmp_path, capsys, monkeypatch):
    rows = [("libero_goal_swap", 0, 0, True, {}), ("libero_goal_lan", 0, 0, True, {}), ("libero_goal", 0, 0, False, {})]
    run = write_run(tmp_path / "r", rows)
    out = table(capsys, monkeypatch, "r=%s" % run)
    assert "r: 2 episodes of libero_goal, libero_goal_lan are in no column of this table (use --by-suite)" in out
    out = table(capsys, monkeypatch, "r=%s" % run, "--by-suite")
    assert "in no column" not in out and "libero_goal_lan SR" in out
