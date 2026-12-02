import contextlib
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from basal_ui import processes
from basal_ui.jobs import Job, Jobs, LogBuffer, run_tool
from basal_ui.processes import child_environment, terminate


def wait_done(jobs, kind, timeout=3):
    deadline = time.monotonic() + timeout
    while jobs.states()[kind]["running"] and time.monotonic() < deadline:
        time.sleep(0.01)
    return jobs.states()[kind]


def test_one_job_per_kind_cancel_error_and_result():
    logs, events = {}, []
    jobs = Jobs(logs, lambda level, message: events.append((level, message)))
    release = threading.Event()

    def waits(job):
        job.progress("waiting", 1, 2)
        while not release.is_set():
            job.check()
            time.sleep(0.01)
        job.log.append("finished")
        return {"value": 1}

    assert jobs.start("bench", "m", "label", waits)["running"] is True
    with pytest.raises(RuntimeError, match="a bench job is already running"):
        jobs.start("bench", "m", "label", waits)
    jobs.start("other", None, "other", lambda job: {"ok": True})  # another kind runs alongside
    assert wait_done(jobs, "other")["result"] == {"ok": True}
    release.set()
    state = wait_done(jobs, "bench")
    assert (state["phase"], state["result"], state["error"]) == ("done", {"value": 1}, None)
    assert logs["job:bench"].last() == "finished"

    release.clear()
    jobs.start("bench", "m", "again", waits)
    assert jobs.cancel("bench")["running"] is True
    assert wait_done(jobs, "bench")["phase"] == "cancelled"
    assert jobs.cancel("missing") is None

    def fails(job):
        raise ValueError("bad input")

    jobs.start("bench", "m", "fails", fails)
    state = wait_done(jobs, "bench")
    assert (state["phase"], state["error"], state["running"]) == ("error", "bad input", False)
    assert logs["job:bench"].last() == "error: bad input" and ("error", "bench failed: fails: bad input") in events


def test_job_phase_codes_preserve_english_phase_and_capture_parameters():
    from basal_ui.jobs import PHASE_TEMPLATES, Job, phase_fields

    assert phase_fields("restoring model/example") == ("phase_restoring", {"model": "model/example"})
    job = Job("backend-test", "m", "label", LogBuffer())
    job.progress("checking selected models")
    state = job.state()
    assert state["phase"] == "checking selected models"
    assert state["phase_code"] == "phase_checking"
    assert state["phase_params"] == {}
    assert PHASE_TEMPLATES[state["phase_code"]].format(**state["phase_params"]) == state["phase"]


def test_log_buffer_generation_changes_when_sequence_restarts():
    old = LogBuffer()
    old.append("old")
    new = LogBuffer()
    new.append("new")
    assert old.generation != new.generation
    assert [line["seq"] for line in new.since(0)] == [1]


def test_child_environment_never_inherits_admin_key(monkeypatch):
    monkeypatch.setenv("BASAL_UI_ADMIN_KEY", "secret")
    environment = child_environment({"BASAL_UI_ADMIN_KEY": "override", "OTHER": "value"})
    assert "BASAL_UI_ADMIN_KEY" not in environment
    assert environment["OTHER"] == "value"


def test_join_waits_for_worker_startup_and_execution_without_leaking_threads(monkeypatch):
    jobs = Jobs({})
    pending_start, allow_start, target_started, release_target = (threading.Event() for _ in range(4))
    startup_wait_entered, join_entered, join_done = (threading.Event() for _ in range(3))
    original_start = threading.Thread.start
    starter = threading.Thread(
        target=lambda: jobs.start(
            "join-race", None, "join race", lambda job: (target_started.set(), release_target.wait())
        ),
        name="starter",
    )
    job = joiner = None
    result = []

    def delayed_start(thread):
        if thread.name == "basal-ui-join-race":
            pending_start.set()
            allow_start.wait()
        original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", delayed_start)
    try:
        original_start(starter)
        assert pending_start.wait(2)
        job = jobs.get("join-race")
        assert job is not None and job.thread is not None
        original_startup_wait = job.thread_started.wait

        def observed_startup_wait(timeout=None):
            startup_wait_entered.set()
            return original_startup_wait(timeout)

        monkeypatch.setattr(job.thread_started, "wait", observed_startup_wait)
        assert jobs.join(0) == ["join-race"]

        original_join = job.thread.join

        def observed_join(timeout=None):
            join_entered.set()
            return original_join(timeout)

        monkeypatch.setattr(job.thread, "join", observed_join)

        def join_jobs():
            result.extend(jobs.join(2))
            join_done.set()

        joiner = threading.Thread(target=join_jobs, name="joiner")
        original_start(joiner)
        assert startup_wait_entered.wait(2)
        allow_start.set()
        assert target_started.wait(2)
        assert join_entered.wait(2)
        assert not join_done.is_set()
        release_target.set()
        assert join_done.wait(2)
        assert result == []
    finally:
        release_target.set()
        allow_start.set()
        for thread in (starter, joiner, job.thread if job is not None else None):
            if thread is not None and thread.ident is not None:
                thread.join(2)
    assert not starter.is_alive()
    assert joiner is not None and not joiner.is_alive()
    assert job is not None and job.thread is not None and not job.thread.is_alive()


def test_shutdown_join_waits_for_a_cancelled_job_and_reports_the_stuck_one():
    jobs = Jobs({})
    stuck_release = threading.Event()

    def polite(job):
        while True:
            job.check()
            time.sleep(0.01)

    def stuck(job):  # ignores cancel, like an in-process calibration
        stuck_release.wait(5)

    jobs.start("bench", "m", "polite", polite)
    jobs.start("calibrate", "m", "stuck", stuck)
    jobs.cancel_all()
    try:
        assert jobs.join(0.5) == ["calibrate"]
        assert jobs.states()["bench"]["phase"] == "cancelled"
    finally:
        stuck_release.set()
    assert jobs.join(2) == []


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_terminate_kills_a_group_member_that_survives_sigterm():
    grandchild = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
    )
    leader = (
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', {grandchild!r}], stdout=subprocess.PIPE, text=True)\n"
        "p.stdout.readline()\n"
        "print(p.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", leader], stdout=subprocess.PIPE, text=True, start_new_session=True)
    pid = int(proc.stdout.readline())
    try:
        terminate(proc)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail("the SIGTERM-ignoring group member survived terminate()")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
        proc.stdout.close()


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_terminate_reaps_an_exited_child_and_ignores_a_group_it_cannot_signal(monkeypatch):
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(0.1)",
        ],
        start_new_session=True,
    )
    time.sleep(0.5)  # exited on its own but not reaped yet: macOS refuses killpg() on a group of zombies only
    terminate(proc)
    assert proc.poll() is not None

    class Foreign:
        pid = 12345

        def wait(self, timeout=None):
            return 0

    def refused(pid, sig):
        raise PermissionError  # a process group that exists but is not ours

    monkeypatch.setattr(os, "killpg", refused)
    started = time.monotonic()
    terminate(Foreign())  # neither raises nor waits for a group it cannot signal
    assert time.monotonic() - started < 1


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_run_tool_stops_helper_after_leader_exits(tmp_path):
    package = tmp_path / "basal"
    package.mkdir()
    (package / "__init__.py").write_text("")
    ready, stopped = tmp_path / "ready", tmp_path / "stopped"
    helper = (
        "import os,pathlib,signal,time; "
        f"ready=pathlib.Path({str(ready)!r}); stopped=pathlib.Path({str(stopped)!r}); "
        "signal.signal(signal.SIGTERM,lambda *args:(stopped.write_text('stopped'),exit(0))); "
        "ready.write_text(str(os.getpid())); time.sleep(60)"
    )
    (package / "detached.py").write_text(
        "import pathlib,subprocess,sys,time\n"
        f"subprocess.Popen([sys.executable,'-c',{helper!r}],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
        f"ready=pathlib.Path({str(ready)!r})\n"
        "while not ready.exists(): time.sleep(0.01)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    try:
        run_tool(Job("detached", "model", "test", LogBuffer()), "detached", [], env=env)
        assert stopped.read_text() == "stopped"
    finally:
        if ready.exists() and not stopped.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(ready.read_text()), signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_run_tool_reaps_before_pipe_close_and_preserves_callback_error(tmp_path, monkeypatch):
    package = tmp_path / "basal"
    package.mkdir()
    (package / "__init__.py").write_text("")
    pid_file = tmp_path / "pid"
    (package / "callback_failure.py").write_text(
        "import json, os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "print(json.dumps({'ready': True}), flush=True)\n"
        "time.sleep(60)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    terminated, pipe_closed = threading.Event(), threading.Event()
    original_terminate = processes.terminate
    original_close = processes.CancellableProcess.close_pipe

    def terminate_and_mark(proc):
        assert proc.poll() is None
        original_terminate(proc)
        terminated.set()

    def close_and_fail(process):
        assert terminated.is_set()
        original_close(process)
        pipe_closed.set()
        raise OSError("pipe close failed")

    monkeypatch.setattr(processes, "terminate", terminate_and_mark)

    def fail_callback(_value):
        raise ValueError("callback failed")

    monkeypatch.setattr(processes.CancellableProcess, "close_pipe", close_and_fail)

    with pytest.raises(ValueError, match="callback failed") as raised:
        run_tool(
            Job("callback-failure", "model", "test", LogBuffer()),
            "callback_failure",
            [],
            on_json=fail_callback,
            env=env,
        )

    assert isinstance(raised.value.__cause__, OSError)
    assert terminated.is_set() and pipe_closed.is_set()
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
