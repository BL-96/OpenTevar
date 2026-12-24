"""
Tests of the GUI worker plumbing, without opening a window.

``pipeline/stdout_router`` has no Qt dependency and is always tested. The
``WorkerThread`` / ``run_in_thread`` tests need PyQt5 + pyvistaqt and run on the
offscreen platform (skipped when they are not installed): they use the real
classes but stub the tab, because building a tab opens an OpenGL viewport.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from pipeline import stdout_router  # noqa: E402


def test_capture_emits_complete_lines_and_flushes_tail():
    got = []
    with stdout_router.capture(got.append):
        print("first")
        sys.stdout.write("par")
        sys.stdout.write("tial\nsecond\r\nno newline")
    assert got == ["first", "partial", "second", "no newline"]
    assert stdout_router.active_captures() == []


def test_capture_restores_streams_even_on_error():
    before = sys.stdout
    with pytest.raises(ValueError):
        with stdout_router.capture(lambda _l: None):
            assert sys.stdout is not before
            raise ValueError("boom")
    assert sys.stdout is before


def test_other_threads_are_not_captured(capsys):
    got = []
    with stdout_router.capture(got.append):
        t = threading.Thread(target=lambda: print("from other thread"))
        t.start()
        t.join()
        print("mine")
    assert got == ["mine"]
    assert "from other thread" in capsys.readouterr().out


def test_two_concurrent_captures_do_not_mix():
    """The defect of redirect_stdout: each worker got the other's output."""
    results = {"a": [], "b": []}
    barrier = threading.Barrier(2)

    def worker(name):
        with stdout_router.capture(results[name].append):
            barrier.wait()
            for i in range(50):
                print(f"{name}{i}")
            barrier.wait()

    ts = [threading.Thread(target=worker, args=(n,)) for n in "ab"]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert results["a"] == [f"a{i}" for i in range(50)]
    assert results["b"] == [f"b{i}" for i in range(50)]


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    pytest.importorskip("pyvistaqt")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def _wait(qapp, cond, timeout=10.0):
    import time
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.01)
    return cond()


def test_worker_streams_log_while_running(qapp):
    """A line printed by the task reaches the log before the task returns."""
    import tevar_gui
    release = threading.Event()
    lines, done = [], []

    def task():
        print("progress 1")
        assert release.wait(10)
        print("progress 2")

    w = tevar_gui.WorkerThread(task)
    w.log_signal.connect(lines.append)
    w.done_signal.connect(lambda ok, _p: done.append(ok))
    w.start()
    assert _wait(qapp, lambda: "progress 1" in lines)
    assert not done, "log arrived live, task still running"
    release.set()
    assert _wait(qapp, lambda: done)
    assert done == [True] and lines[-1] == "progress 2"
    w.wait()


def test_worker_reports_exception(qapp):
    import tevar_gui
    lines, done = [], []

    def task():
        raise RuntimeError("bad input")

    w = tevar_gui.WorkerThread(task)
    w.log_signal.connect(lines.append)
    w.done_signal.connect(lambda ok, _p: done.append(ok))
    w.start()
    assert _wait(qapp, lambda: done)
    assert done == [False]
    assert any("ERROR: bad input" in ln for ln in lines)
    w.wait()


def test_run_in_thread_refuses_second_task(qapp):
    """One worker per tab; a refusal still calls on_done(False) so the
    callers' disabled buttons are re-enabled."""
    import tevar_gui

    class Stub:
        def __init__(self):
            self._workers, self.messages = [], []
        log = lambda self, m: self.messages.append(m)  # noqa: E731
        is_busy = tevar_gui.TabBase.is_busy
        run_in_thread = tevar_gui.TabBase.run_in_thread

    stub = Stub()
    gate = threading.Event()
    first_done, second_done = [], []
    assert stub.run_in_thread(lambda: gate.wait(10),
                              on_done=lambda ok, _p: first_done.append(ok))
    assert stub.is_busy()
    assert stub.run_in_thread(lambda: None,
                              on_done=lambda ok, _p: second_done.append(ok)) is False
    assert second_done == [False]
    assert any("still running" in m for m in stub.messages)
    gate.set()
    assert _wait(qapp, lambda: first_done and not stub.is_busy())
    assert first_done == [True]
