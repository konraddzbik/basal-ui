"""Safe Engine add-on inventory, provenance, and maintenance behavior."""

import os
import threading
import time
from types import SimpleNamespace

import pytest

from basal_ui import addons, processes
from basal_ui.fleet import ComparisonRunner
from basal_ui.jobs import Jobs

SOURCE = "git+https://github.com/example/basal.git@" + "a" * 40


@pytest.fixture(autouse=True)
def isolate_fake_process_groups(monkeypatch):
    monkeypatch.setattr(processes, "group_alive", lambda _pid: False)
    monkeypatch.setattr(processes, "terminate", lambda _process: None)


class Downloads:
    def any_alive(self):
        return False


class Fleet:
    def __init__(self):
        self.lock = threading.RLock()
        self.stopping = False
        self.runners = {}
        self.temporary = {}
        self.downloads = Downloads()
        self.inflight = {}
        self.reserved = {}
        self.retiring = {}
        self.leases = {}
        self.finetune_deleting = False
        self.engine_addon_installing = False
        self._engine_addon_job_target = None
        self.jobs = Jobs({}, lambda *args: None, start_lock=self.lock, start_guard=self._guard_job_start)

    def maintenance_blockers(self, *, include_comparison=True, include_transient=False):
        blockers = {
            "runners": any(
                include_comparison or not isinstance(runner, ComparisonRunner) for runner in self.runners.values()
            ),
            "temporary": bool(self.temporary),
            "downloads": self.downloads.any_alive(),
            "reserved": bool(self.reserved),
            "finetune_deleting": self.finetune_deleting,
            "jobs": self.jobs.running(),
        }
        if include_transient:
            blockers.update(
                stopping=self.stopping,
                retiring=bool(self.retiring),
                inflight=bool(self.inflight),
                leases=bool(self.leases),
            )
        return blockers

    def _guard_job_start(self, kind, target):
        if self.engine_addon_installing and (kind != "engine-addon" or target != self._engine_addon_job_target):
            raise RuntimeError("jobs are unavailable during Engine add-on installation")


def manager(hw=None, extras=frozenset({"media", "gguf"})):
    fleet = Fleet()
    hardware = hw or SimpleNamespace(platform="cpu", engines=frozenset())
    engine_info = lambda: ("2.4.1", SOURCE, extras)
    requirements = lambda extra: ("pillow>=10",) if extra == "media" else ("llama-cpp-python>=0.3",)
    return addons.AddonManager(fleet, lambda: hardware, engine_info, lambda: ["uv"], requirements)


def test_git_engine_source_uses_installed_commit_for_display():
    direct = {
        "url": "https://github.com/a-fork/basal.git",
        "vcs_info": {"vcs": "git", "commit_id": "b" * 40, "requested_revision": "feature"},
    }
    source = addons._recorded_source(direct)
    assert source.startswith("git+https://github.com/a-fork/basal.git@" + "b" * 40)
    assert "PEP 610 identity sha256:" in source


def test_unhashed_engine_archive_source_is_safe_because_it_is_never_reinstalled():
    direct = {"url": "https://example.test/basal.whl", "archive_info": {}}
    assert addons._recorded_source(direct).startswith(direct["url"] + " ")
    with pytest.raises(RuntimeError, match="query parameters"):
        addons._recorded_source({"url": "https://example.test/basal.whl?token=secret"})


def test_archive_source_preserves_its_recorded_hash_for_display():
    direct = {
        "url": "https://example.test/basal.whl",
        "archive_info": {"hashes": {"sha256": "c" * 64}},
    }
    assert addons._recorded_source(direct).startswith("https://example.test/basal.whl#sha256=" + "c" * 64)


@pytest.mark.parametrize("project_url", [None, "https://github.com/rkinas/basal"])
def test_engine_info_accepts_installed_unhashed_rkinas_archive_without_reinstalling(monkeypatch, project_url):
    class Metadata(dict):
        def get_all(self, name, default=None):
            return {"Provides-Extra": ["media", "gguf"], "Project-URL": []}.get(name, default)

    distribution = SimpleNamespace(
        metadata=Metadata({"Home-page": project_url} if project_url else {}),
        files=["basal/server.py"],
        version="2.4.1",
        read_text=lambda name: '{"url":"https://download.example/basal.whl","archive_info":{}}',
    )
    monkeypatch.setattr(addons.importlib.metadata, "distribution", lambda name: distribution)

    version, source, extras = addons._engine_info()
    assert version == "2.4.1"
    assert source.startswith("https://download.example/basal.whl")
    assert "PEP 610 identity sha256:" in source
    assert extras == {"media", "gguf"}


def test_only_selected_extra_requirements_are_extracted_from_engine_metadata(monkeypatch):
    class Metadata:
        def get_all(self, name, default=None):
            return ["media", "gguf"] if name == "Provides-Extra" else default

    distribution = SimpleNamespace(
        metadata=Metadata(),
        requires=[
            "core-lib>=1",
            "conditional-core>=1; python_version >= '3.10'",
            "Pillow>=10; extra == 'media'",
            "llama-cpp-python>=0.3; extra == 'gguf'",
            "bad @ https://packages.example/bad.whl ; extra == 'media'",
        ],
    )
    monkeypatch.setattr(addons.importlib.metadata, "distribution", lambda name: distribution)
    with pytest.raises(RuntimeError):
        addons._engine_requirements("media")
    distribution.requires.pop()
    assert addons._engine_requirements("media") == ("Pillow>=10",)
    assert addons._engine_requirements("gguf") == ("llama-cpp-python>=0.3",)


def test_system_python_is_refused(monkeypatch):
    monkeypatch.setattr(addons.sys, "prefix", "/usr")
    monkeypatch.setattr(addons.sys, "base_prefix", "/usr")
    with pytest.raises(RuntimeError, match="isolated virtual environment"):
        addons._environment()


def test_fresh_extra_probe_failure_includes_restart_and_log_guidance(monkeypatch):
    monkeypatch.setattr(
        addons.subprocess,
        "run",
        lambda *args, **kwargs: addons.subprocess.CompletedProcess(
            args[0],
            1,
            stdout='{"ok": false, "error": "llama_cpp: ImportError: missing symbol"}\n',
            stderr="",
        ),
    )
    with pytest.raises(RuntimeError, match="llama_cpp"):
        addons._verify_install("gguf", "2.4.1", SOURCE)


def test_inventory_lists_only_declared_and_machine_supported_extras(monkeypatch):
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    subject = manager(SimpleNamespace(platform="rocm", engines=frozenset({"rocm"})), {"media", "gguf"})
    data = subject.inventory()
    media, gguf, finetune = data["extras"]
    assert media["compatible"] is True
    assert gguf["compatible"] is False
    assert gguf["installed"] is False
    assert finetune["compatible"] is False
    assert finetune["reason_code"] == "addon_missing_extra"
    assert data["environment"]["python"] == addons.sys.executable


def test_finetune_inventory_uses_declared_requirements_and_peft_probe(monkeypatch):
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: extra == "finetune")
    subject = manager(extras={"finetune"})
    subject.requirements_fn = lambda extra: ("peft>=0.17",)
    item = next(item for item in subject.inventory()["extras"] if item["id"] == "finetune")
    assert item["installed"] and item["requirements"] == ["peft>=0.17"]


def test_install_requires_explicit_confirmation_and_refuses_active_models(monkeypatch):
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    subject = manager()
    with pytest.raises(ValueError, match="confirmation"):
        subject.install({"extra": "media"})
    subject.fleet.runners["model"] = object()
    with pytest.raises(RuntimeError, match="Unload all models"):
        subject.install({"extra": "media", "confirmed": True})
    assert subject.fleet.engine_addon_installing is False


def test_install_uses_only_declared_extra_requirements_and_preserves_installed_constraints(monkeypatch):
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    monkeypatch.setattr(addons, "_verify_install", lambda *args: None)
    monkeypatch.setattr(addons, "_installed_constraints", lambda: "torch==2.5.1\nbasal==2.4.1\n")
    called = {}

    class Process:
        stdout = []
        returncode = 0
        pid = 100

        def wait(self):
            return 0

        def poll(self):
            return self.returncode

    def popen(command, **kwargs):
        called["command"], called["env"] = command, kwargs["env"]
        return Process()

    monkeypatch.setattr(addons.subprocess, "Popen", popen)
    subject = manager()
    result = subject.install({"extra": "media", "confirmed": True})
    deadline = time.monotonic() + 2
    while subject.busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    job = subject.fleet.jobs.get(addons.ADDON_JOB)
    assert job.state()["phase"] == "done"
    assert result["kind"] == addons.ADDON_JOB
    assert called["command"][-1] == "pillow>=10"
    assert not any(str(arg).startswith("basal[") for arg in called["command"])
    assert called["command"][called["command"].index("--python") + 1] == addons.sys.executable
    assert called["command"][called["command"].index("--constraint") + 1].endswith("constraints.txt")
    assert f"Installed Engine 2.4.1 source (not reinstalled): {SOURCE}" in job.log.text()
    assert "2.4.1" in job.log.text()
    assert subject.fleet.engine_addon_installing is False


def test_gguf_uses_existing_platform_build_policy(monkeypatch):
    monkeypatch.setenv("CMAKE_ARGS", "-DGGML_CUDA=on")
    monkeypatch.setattr(addons, "_installed_constraints", lambda: "")
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    monkeypatch.setattr(addons, "_verify_install", lambda *args: None)
    environments, commands = [], []

    class Process:
        stdout = []
        returncode = 0
        pid = 100

        def wait(self):
            return 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(
        addons.subprocess,
        "Popen",
        lambda command, **kwargs: commands.append(command) or environments.append(kwargs["env"]) or Process(),
    )
    apple = manager(SimpleNamespace(platform="apple", engines=frozenset({"mps"})))
    apple.install({"extra": "gguf", "confirmed": True})
    deadline = time.monotonic() + 2
    while apple.busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert environments[-1]["CMAKE_ARGS"] == "-DGGML_METAL=on"
    assert commands[-1][commands[-1].index("--no-binary") : commands[-1].index("--no-binary") + 2] == [
        "--no-binary",
        "llama-cpp-python",
    ]
    assert "--no-cache" in commands[-1]

    cuda = manager(SimpleNamespace(platform="cuda", engines=frozenset({"cuda"})))
    cuda.install({"extra": "gguf", "confirmed": True})
    deadline = time.monotonic() + 2
    while cuda.busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert environments[-1]["CMAKE_ARGS"] == "-DGGML_CUDA=on"
    assert commands[-1][commands[-1].index("--no-binary") : commands[-1].index("--no-binary") + 2] == [
        "--no-binary",
        "llama-cpp-python",
    ]
    assert "--no-cache" in commands[-1]

    rocm = manager(SimpleNamespace(platform="cuda", engines=frozenset({"rocm"})))
    rocm.install({"extra": "gguf", "confirmed": True})
    deadline = time.monotonic() + 2
    while rocm.busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "CMAKE_ARGS" not in environments[-1]
    assert commands[-1][commands[-1].index("--no-binary") : commands[-1].index("--no-binary") + 2] == [
        "--no-binary",
        "llama-cpp-python",
    ]
    assert "--no-cache" in commands[-1]
    for command in commands:
        assert command[command.index("--reinstall-package") + 1] == "llama-cpp-python"


def test_install_failure_releases_fleet_maintenance(monkeypatch):
    monkeypatch.setattr(addons, "_installed_constraints", lambda: "")
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)

    class Process:
        stdout = []
        returncode = 2
        pid = 100

        def wait(self):
            return 2

        def poll(self):
            return self.returncode

    monkeypatch.setattr(addons.subprocess, "Popen", lambda *args, **kwargs: Process())
    subject = manager()
    subject.install({"extra": "media", "confirmed": True})
    deadline = time.monotonic() + 2
    while subject.busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert subject.fleet.jobs.get(addons.ADDON_JOB).state()["phase"] == "error"
    assert subject.fleet.engine_addon_installing is False


def test_cancel_terminates_installer_process_group_and_releases_maintenance(monkeypatch):
    monkeypatch.setattr(addons, "_installed_constraints", lambda: "")
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    monkeypatch.setattr(addons, "_verify_install", lambda *args: None)
    started, released = threading.Event(), threading.Event()

    class Output:
        def __iter__(self):
            started.set()
            released.wait(2)
            return iter(())

    class Process:
        stdout = Output()
        returncode = None
        pid = 100

        def wait(self):
            self.returncode = -15
            return self.returncode

        def poll(self):
            return self.returncode

    proc = Process()

    def stop(process):
        released.set()
        process.returncode = -15

    popen_kwargs = {}

    def popen(*args, **kwargs):
        popen_kwargs.update(kwargs)
        return proc

    monkeypatch.setattr(addons.subprocess, "Popen", popen)
    monkeypatch.setattr(processes, "terminate", stop)
    subject = manager()
    subject.install({"extra": "media", "confirmed": True})
    assert started.wait(2)
    with pytest.raises(RuntimeError, match="already running"):
        subject.install({"extra": "gguf", "confirmed": True})
    subject.cancel()
    deadline = time.monotonic() + 2
    while subject.busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert subject.fleet.jobs.get(addons.ADDON_JOB).state()["phase"] == "cancelled"
    assert released.is_set()
    assert subject.fleet.engine_addon_installing is False
    assert popen_kwargs["stdin"] is addons.subprocess.DEVNULL
    assert not any(thread.name == "basal-ui-engine-addon-cancel" for thread in threading.enumerate())


def test_comparison_runner_does_not_block_addon_install(monkeypatch):

    subject = manager()
    subject.fleet.runners["comparison:remote/model"] = ComparisonRunner(
        {"id": "remote", "base_url": "http://127.0.0.1:1"}, {"id": "model"}, None
    )
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    monkeypatch.setattr(subject, "_run", lambda *args: {})
    subject.fleet._engine_addon_job_target = subject._run
    subject.install({"extra": "media", "confirmed": True})
    job = subject.fleet.jobs.get(addons.ADDON_JOB)
    job.thread.join(2)
    assert not job.thread.is_alive()
    assert job.state()["phase"] == "done"


def test_comparison_runner_does_not_block_directory_maintenance():
    """A Comparison model owns no local process, so it never kept models-directory maintenance waiting."""
    subject = manager()
    subject.fleet.runners["comparison:remote/model"] = ComparisonRunner(
        {"id": "remote", "base_url": "http://127.0.0.1:1"}, {"id": "model"}, None
    )
    assert subject.fleet.while_idle(lambda: "changed") == "changed"


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_fake_installer_pid_never_reaches_real_group_signals(monkeypatch):
    monkeypatch.setattr(addons, "_installed_constraints", lambda: "")
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    monkeypatch.setattr(addons, "_verify_install", lambda *args: None)

    class Process:
        stdout = ()
        returncode = 0
        pid = 100

        def wait(self):
            return self.returncode

        def poll(self):
            return self.returncode

    monkeypatch.setattr(addons.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(processes.os, "killpg", lambda *_args: pytest.fail("fake process reached os.killpg"))
    subject = manager()
    subject.install({"extra": "media", "confirmed": True})
    job = subject.fleet.jobs.get(addons.ADDON_JOB)
    job.thread.join(2)
    assert not job.thread.is_alive()
    assert job.state()["phase"] == "done"


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_addon_reaps_live_group_and_joins_cancel_watcher(monkeypatch):
    monkeypatch.setattr(addons, "_installed_constraints", lambda: "")
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    reaped, closed, popen_kwargs = threading.Event(), threading.Event(), {}

    class Stdout:
        def __iter__(self):
            assert reaped.wait(2)
            yield "descendant output"

        def close(self):
            closed.set()

    class Process:
        stdout = Stdout()
        returncode = 0
        pid = 1234

        def wait(self):
            return self.returncode

        def poll(self):
            return self.returncode

    proc = Process()

    def popen(*args, **kwargs):
        popen_kwargs.update(kwargs)
        return proc

    def verify(*args):
        assert reaped.is_set() and closed.is_set()

    monkeypatch.setattr(processes.subprocess, "Popen", popen)
    monkeypatch.setattr(processes, "group_alive", lambda _pid: not reaped.is_set())
    monkeypatch.setattr(processes, "terminate", lambda _process: reaped.set())
    monkeypatch.setattr(addons, "_verify_install", verify)
    subject = manager()
    subject.install({"extra": "media", "confirmed": True})
    job = subject.fleet.jobs.get(addons.ADDON_JOB)
    job.thread.join(2)
    assert not job.thread.is_alive()
    assert job.state()["phase"] == "done"
    assert popen_kwargs["stdin"] is addons.subprocess.DEVNULL
    assert reaped.is_set() and closed.is_set()
    assert not any(thread.name == "basal-ui-engine-addon-cancel" for thread in threading.enumerate())


def test_fleet_blocks_model_mutation_and_inference_during_environment_write(tmp_path, monkeypatch):
    from tests.test_ui_app import HW, make_fleet

    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    fleet = make_fleet(tmp_path, HW)
    fleet.engine_addon_installing = True
    with pytest.raises(RuntimeError, match="Engine add-on installation"):
        fleet.load(SimpleNamespace(variant=SimpleNamespace(id="model")))
    with pytest.raises(RuntimeError, match="Engine add-on installation"):
        fleet.reserve("benchmark", 1)
    with pytest.raises(RuntimeError, match="Engine add-on installation"), fleet.lease("model"):
        pass
    with pytest.raises(RuntimeError, match="Engine add-on installation"):
        fleet.while_idle(lambda: None)
    with pytest.raises(RuntimeError, match="Engine add-on installation"):
        fleet.stop_temporary("calibration")
    with pytest.raises(RuntimeError, match="jobs are unavailable"):
        fleet.jobs.start("calibrate", "model", "calibrate", lambda job: None)
    fleet.stopping = True
    fleet.shutdown()


def test_unavailable_engine_inventory_returns_a_coded_explanation():
    subject = manager()

    def unavailable():
        raise RuntimeError("Engine distribution is missing")

    subject.engine_info_fn = unavailable
    data = subject.inventory()
    assert data["extras"] == []
    assert data["error_code"] == "addon_inventory_error"
    assert data["error_params"]["message"] == "Engine distribution is missing"
    assert not subject.fleet.jobs.running()


@pytest.mark.parametrize("extra", [None, [], {}, 1, "not-an-addon"])
def test_invalid_extra_never_starts_a_package_mutation(extra):
    subject = manager()
    with pytest.raises(ValueError):
        subject.install({"extra": extra, "confirmed": True})
    assert not subject.fleet.jobs.running()
    assert subject.fleet.engine_addon_installing is False


@pytest.mark.parametrize("boundary", ["constraints", "verification"])
def test_cancellation_during_installer_preparation_or_verification_is_not_success(monkeypatch, boundary):
    entered, released = threading.Event(), threading.Event()
    spawned = []

    def checkpoint():
        entered.set()
        assert released.wait(5)

    def constraints():
        if boundary == "constraints":
            checkpoint()
        return "basal==2.4.1\n"

    def verify(*args):
        if boundary == "verification":
            checkpoint()

    process = SimpleNamespace(stdout=[], returncode=0, pid=1234, wait=lambda: 0, poll=lambda: 0)
    monkeypatch.setattr(addons, "_extra_installed", lambda extra: False)
    monkeypatch.setattr(addons, "_installed_constraints", constraints)
    monkeypatch.setattr(addons, "_verify_install", verify)
    monkeypatch.setattr(addons.subprocess, "Popen", lambda *args, **kwargs: spawned.append(True) or process)
    subject = manager()
    subject.install({"extra": "media", "confirmed": True})
    try:
        assert entered.wait(2)
        subject.cancel()
    finally:
        released.set()
        assert subject.fleet.jobs.join(2) == []
    state = subject.fleet.jobs.get(addons.ADDON_JOB).state()
    assert state["phase"] == "cancelled"
    assert state["result"] is None
    assert subject.fleet.engine_addon_installing is False
    if boundary == "constraints":
        assert spawned == []  # Cancellation before installation must not start a package-mutating command.


def test_addon_busy_guard_covers_attach_cascade_and_manual_schedule_run(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from basal_ui.app import create_app
    from tests.test_ui_app import HW, make_fleet

    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    fleet = make_fleet(tmp_path)
    gateway = SimpleNamespace(start=lambda: None, stop=lambda: True)
    app = create_app(
        catalog_fn=lambda **_: ([], "test"),
        hardware_fn=lambda: HW,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
        addons=SimpleNamespace(busy=lambda: True),
        gateway=gateway,
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            for path, body in (
                ("/api/attach", {"base": "Qwen/Qwen3-4B"}),
                ("/api/cascades/demo/start", {}),
                ("/api/cascades/demo/stop", {}),
                ("/api/schedules/demo/run", {}),
            ):
                response = client.post(path, json=body)
                assert response.status_code == 409
                assert response.json()["code"] == "addon_busy"
            creation = client.post("/api/cascades", json={"name": "demo"})
            assert creation.json().get("code") != "addon_busy"
    finally:
        fleet.shutdown()
