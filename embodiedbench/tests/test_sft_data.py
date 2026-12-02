"""Where insync_eb.sft looks for the frame of a trace row (resolve_images). No model, no GPU; importing insync_eb.sft
needs torch and Pillow (the serve env), and the file is skipped without them."""
import copy
import json
import os
import sys

import pytest

pytest.importorskip('torch')
pytest.importorskip('PIL')
from insync_eb import sft  # noqa: E402

FRAME = os.path.join('frames_a', 'ep0', 'step_000.jpg')


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'wb').close()
    return str(path)


def write_traces(directory, images):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(str(directory), 'traces.jsonl')
    with open(path, 'w') as f:
        for im in images:
            f.write(json.dumps({'task': 't', 'image': im}) + '\n')
    return path


def test_paths_that_exist_as_given_stay_as_they_are(tmp_path, monkeypatch):
    """An existing absolute path and a path that exists from the working directory are not rewritten, even when the
    same relative path also exists next to the trace file."""
    work, data = tmp_path / 'work', tmp_path / 'data'
    absolute = touch(tmp_path / 'elsewhere' / 'a.jpg')
    touch(work / FRAME)
    touch(data / FRAME)
    traces = write_traces(data, [absolute, FRAME])
    monkeypatch.chdir(work)
    rows = [json.loads(line) for line in open(traces)]
    before = copy.deepcopy(rows)
    sft.resolve_images(rows, traces)
    assert rows == before


def test_released_layout_is_found_next_to_the_trace_file(tmp_path, monkeypatch):
    """traces.jsonl with frames_a/ extracted next to it, read from another working directory."""
    data = tmp_path / 'insync_data'
    touch(data / FRAME)
    traces = write_traces(data, [FRAME, FRAME])
    (tmp_path / 'work').mkdir()
    monkeypatch.chdir(tmp_path / 'work')
    rows = [json.loads(line) for line in open(traces)]
    sft.resolve_images(rows, traces)
    assert [r['image'] for r in rows] == [str(data / FRAME)] * 2
    assert all(os.path.isabs(r['image']) and os.path.exists(r['image']) for r in rows)
    assert rows[0]['task'] == 't'                      # nothing else is touched


def test_data_given_as_a_relative_path(tmp_path, monkeypatch):
    data = tmp_path / 'insync_data'
    touch(data / FRAME)
    write_traces(data, [FRAME])
    monkeypatch.chdir(tmp_path)
    rows = [{'image': FRAME}]
    sft.resolve_images(rows, os.path.join('insync_data', 'traces.jsonl'))
    assert rows[0]['image'] == str(data / FRAME)


def test_a_missing_frame_stops_the_run(tmp_path, monkeypatch):
    """Missing frames are counted and named; an absolute path is not looked for next to the trace file."""
    data = tmp_path / 'data'
    touch(data / FRAME)
    gone = os.path.join('frames_a', 'ep1', 'step_003.jpg')
    absolute = os.path.join(os.sep, 'no', 'such', 'machine', FRAME)
    traces = write_traces(data, [FRAME, gone, absolute])
    monkeypatch.chdir(tmp_path)
    rows = [json.loads(line) for line in open(traces)]
    with pytest.raises(SystemExit) as e:
        sft.resolve_images(rows, traces)
    assert '2 of 3 rows' in str(e.value) and str(data / gone) in str(e.value) and 'frames_a.tar' in str(e.value)
    assert rows[2]['image'] == absolute


def test_main_checks_the_frames_before_it_loads_anything(tmp_path, monkeypatch):
    """A trace file with a missing frame ends the run at start-up: the check comes before the model libraries are
    imported (peft is made unimportable here, so reaching its import would raise ImportError instead)."""
    traces = write_traces(tmp_path / 'data', [FRAME])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, 'peft', None)
    monkeypatch.setattr(sys, 'argv', ['sft', '--data', traces, '--base', 'unused', '--out', str(tmp_path / 'out'),
                                      '--bs', '2', '--accum', '11'])
    with pytest.raises(SystemExit, match='not found'):
        sft.main()
    assert not (tmp_path / 'out').exists()


def test_accum_is_required(tmp_path, monkeypatch, capsys):
    """--accum has no default: every SFT command states its effective batch (processes x --bs x --accum)."""
    traces = write_traces(tmp_path / 'data', [FRAME])
    monkeypatch.setattr(sys, 'argv', ['sft', '--data', traces, '--base', 'unused', '--out', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as e:
        sft.main()
    assert e.value.code == 2 and '--accum' in capsys.readouterr().err
