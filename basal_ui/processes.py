"""Shared subprocess-group creation, cancellation watching, and cleanup."""

import os
import signal
import subprocess
import threading
import time


def _child_process_group():
    """Start a dedicated POSIX session or Windows process group."""
    if os.name == "posix":
        return {"start_new_session": True}
    return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}


def child_environment(overrides=None, *, inherit=True):
    """Build a subprocess environment without the parent process's admin credential."""
    environment = os.environ.copy() if inherit else dict(overrides or {})
    if inherit and overrides:
        environment.update(overrides)
    environment.pop("BASAL_UI_ADMIN_KEY", None)
    return environment


def group_alive(pgid) -> bool:
    """Whether a live process of the group is left (signal 0 only probes). A group macOS refuses to signal holds
    only zombies or other users' processes: nothing this process can or should wait for."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    return True


def terminate(proc):
    """Stop a child process and everything it started (its own process group / session), then reap it."""
    if not proc:
        return

    def signal_group(kill):
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL if kill else signal.SIGTERM)
            else:
                proc.kill() if kill else proc.terminate()
        except ProcessLookupError:
            pass
        except PermissionError:  # a group of zombies only (the child already exited, not reaped yet)
            pass

    signal_group(kill=False)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        signal_group(kill=True)
        proc.wait()
        return
    if os.name == "posix":  # the leader is reaped; a member that ignored SIGTERM keeps the group alive
        deadline = time.monotonic() + 5
        while group_alive(proc.pid):
            if time.monotonic() >= deadline:
                signal_group(kill=True)
                break
            time.sleep(0.1)


class CancellableProcess:
    """A spawned child and optional cancellation watcher, with explicit pipe and watcher cleanup."""

    def __init__(self, proc, cancel=None, *, interval=0.2, reap_group_on_exit=False, watcher_name=None):
        self.proc = proc
        self._finished = threading.Event()
        self.watcher = None
        if cancel is not None:

            def stop_on_cancel():
                while not self._finished.wait(interval):
                    if cancel.is_set() or (
                        reap_group_on_exit and os.name == "posix" and proc.poll() is not None and group_alive(proc.pid)
                    ):
                        terminate(proc)
                        return

            self.watcher = threading.Thread(target=stop_on_cancel, name=watcher_name, daemon=True)
            self.watcher.start()

    def close_pipe(self):
        """Close the merged output pipe when the caller's log reader has finished."""
        stdout = self.proc.stdout
        close_stdout = getattr(stdout, "close", None)
        if close_stdout is not None:
            close_stdout()

    def finish(self, *, close_before_reap=True):
        """Join the watcher and clean up in caller order: AddonManager closes first; run_tool reaps first."""
        self._finished.set()
        if self.watcher is not None:
            self.watcher.join()
        if close_before_reap:
            self.close_pipe()
        try:
            if self.proc.poll() is None or (os.name == "posix" and group_alive(self.proc.pid)):
                terminate(self.proc)
        finally:
            if not close_before_reap:
                self.close_pipe()


def start_cancellable_process(
    command,
    *,
    env,
    cancel=None,
    interval=0.2,
    reap_group_on_exit=False,
    watcher_name=None,
):
    """Start a UTF-8 replacement-decoding process with cancellable group cleanup.

    Runner and CascadeRunner pass no cancellation event: their generation checks own cancellation and their log reader
    closes stdout. ``run_tool`` passes the job event and joins its watcher on finish. AddonManager also asks the watcher
    to reap descendants after the leader exits, independently of stdout EOF (issue #186). All callers pass sanitized
    environments through ``child_environment``; the helper standardizes process-group selection, stream settings and
    pipe cleanup.
    """
    proc = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        **_child_process_group(),
    )
    return CancellableProcess(
        proc, cancel, interval=interval, reap_group_on_exit=reap_group_on_exit, watcher_name=watcher_name
    )
