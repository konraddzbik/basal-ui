"""Backend lifecycle checks use fake children; hardware inference lives in e2e."""

import dataclasses
import threading
import time

import httpx
import pytest

from basal_ui import backends, catalog, settings
from basal_ui.catalog import is_downloaded
from basal_ui.fleet import Runner
from tests.test_ui_app import HW, MINI, SMALL, make_fleet, wait_for


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    hw = dataclasses.replace(HW, engines=frozenset({"torch"}), available_bytes=HW.memory_bytes)
    fleet = make_fleet(tmp_path, hw)
    monkeypatch.setattr(backends, "probe", lambda *a: {"versions": {"torch": "test"}, "missing": [], "error": None})
    monkeypatch.setattr(catalog, "is_downloaded", lambda *a, **kw: tmp_path / ("a" * 40))

    def start(
        self,
        assessment,
        gen,
        media=False,
        cache_dir=None,
        serve=None,
        options=None,
        model_path=None,
        local_only=False,
        temporary=False,
        extra_args=(),
        calibration=None,
        remember=True,
    ):
        with self.lock:
            self.state, self.ready_at = "ready", time.time()
            self.loaded_path = str(tmp_path / ("a" * 40))
            self.base_url = "http://127.0.0.1:1"
            self.serve_snapshot = self.snapshot_override or {"log_decisions": "", "max_len": 4096, "calibration": None}

    monkeypatch.setattr(Runner, "_start", start)
    monkeypatch.setattr(
        Runner,
        "decide",
        lambda *a, **kw: httpx.Response(
            200, json={"answers": {"check": {"choice": "blue"}}}, request=httpx.Request("POST", "http://test")
        ),
    )
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *a, **kw: httpx.Response(
            200, json={"status": "ok", "running": 0, "queued": 0}, request=httpx.Request("GET", "http://test")
        ),
    )
    result = backends.Manager(fleet, lambda: [MINI, SMALL], lambda: hw, settings)
    yield result
    fleet.shutdown()


def request(unload=None):
    return {"backend": "torch", "model": MINI.id, "mode": "eager", "unload": unload or []}


def finish(manager, kind="backend-test"):
    wait_for(lambda: not manager.fleet.jobs.get(kind).running)
    return manager.fleet.jobs.get(kind)


def loaded(manager, variant=SMALL):
    manager.fleet.load(catalog.assess(variant, manager.current_hardware()))
    wait_for(lambda: manager.fleet.runners[variant.id].state == "ready")
    runner = manager.fleet.runners[variant.id]
    return runner, {"id": variant.id, "generation": runner.generation}


def test_inventory_missing_packages_still_shows_compatible_models(manager, monkeypatch):
    monkeypatch.setattr(backends, "probe", lambda *a: {"versions": {}, "missing": ["torch"], "error": None})
    data = manager.inventory()
    torch = next(b for b in data["backends"] if b["id"] == "torch")
    assert torch["status"] == "not_installed" and torch["models"]
    assert torch["status_code"] == "backend_status_not_installed" and torch["status_params"] == {}
    mlx = next(b for b in data["backends"] if b["id"] == "mlx")
    assert mlx["status"] == "unavailable" and mlx["status_code"] == "backend_status_unavailable"
    assert "basal[sglang]" not in backends.setup("sglang", manager.current_hardware())["command"]


def test_inventory_codes_machine_reasons_and_setup_notes(manager):
    data = manager.inventory()
    mlx = next(b for b in data["backends"] if b["id"] == "mlx")
    assert mlx["reason_code"] == "backend_mlx_device" and mlx["reason_params"] == {}
    assert mlx["reason"] == backends.BACKEND_TEMPLATES[mlx["reason_code"]].format(**mlx["reason_params"])
    assert mlx["setup"]["note_code"] == "backend_setup_default"
    assert mlx["setup"]["note"] == backends.BACKEND_TEMPLATES[mlx["setup"]["note_code"]].format(
        **mlx["setup"]["note_params"]
    )


def test_inventory_generated_reasons_have_matching_message_codes(manager, monkeypatch):
    for probe_result, code in (
        ({"versions": {}, "missing": ["torch", "triton"], "error": None}, "backend_reason_missing"),
        ({"versions": {}, "missing": [], "error": None}, "backend_reason_unverified"),
    ):
        monkeypatch.setattr(backends, "probe", lambda *a, result=probe_result: result)
        manager.cached = None
        torch = next(b for b in manager.inventory()["backends"] if b["id"] == "torch")
        assert torch["reason_code"] == code
        assert torch["reason"] == backends.BACKEND_TEMPLATES[code].format(**torch["reason_params"])


@pytest.mark.parametrize("active", [True, False])
def test_inventory_and_start_pin_the_selected_cache_commit(manager, monkeypatch, tmp_path, active):
    cache = tmp_path / "models"
    repo = cache / "models--Remek--basal-2.0-mini"
    snapshots = repo / "snapshots"
    commit_a, commit_b = "a" * 40, "b" * 40
    for commit, data in ((commit_a, b"A" * 13), (commit_b, b"B" * 29)):
        snapshot = snapshots / commit
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(data)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit_b)
    monkeypatch.setattr(settings, "models_dir", lambda: cache)
    monkeypatch.setattr(catalog, "is_downloaded", is_downloaded)
    manager.variants = lambda: [MINI]
    if active:
        runner, _ = loaded(manager, MINI)
        runner.loaded_path = str(snapshots / commit_a)
    monkeypatch.setattr(settings, "load_options", lambda _: {"revision": commit_b if active else commit_a})
    inventory = manager.inventory()
    torch = next(item for item in inventory["backends"] if item["id"] == "torch")
    model = next(item for item in torch["models"] if item["id"] == MINI.id)
    assert model["downloaded"] and model["revision"] == commit_a
    expected_a = backends.estimate(dataclasses.replace(MINI, weights_bytes=13), manager.hardware_fn(), "eager")
    expected_b = backends.estimate(dataclasses.replace(MINI, weights_bytes=29), manager.hardware_fn(), "eager")
    assert model["estimated_memory_bytes"] == expected_a.est_memory_bytes
    assert model["estimated_memory_bytes"] != expected_b.est_memory_bytes

    manager.start(request())
    job = finish(manager)
    assert job.phase == "done"
    record = manager.records()[0]
    assert record["status"] == "passed"
    assert record["result"]["revision"] == commit_a


@pytest.mark.parametrize(
    ("backend", "family", "port", "expected"),
    [
        ("strix", "basal-2.0", "bf16", True),
        ("tpu", "basal-1.5", "bf16", True),
        ("strix", "basal-omni-1.0", "bf16", False),
        ("tpu", "basal-omni", "bf16", False),
        ("strix", "basal-2.0", "FP8", False),
        ("tpu", "basal-2.0", "GGUF", False),
    ],
)
def test_matching_modes_excludes_unsupported_strix_and_tpu_models(manager, backend, family, port, expected):
    hw = dataclasses.replace(
        manager.hardware_fn(), engines=frozenset({"cuda", "rocm", "strix", "tpu"}), platform="cuda"
    )
    variant = dataclasses.replace(MINI, family=family, port=port, recurrent=family == "basal-omni")
    modes = backends.matching_modes(backend, variant, hw)
    assert bool(modes) is expected


def test_private_test_does_not_change_settings_history_or_stats(manager, tmp_path):
    # Read-only Stats access may create a lock sidecar; only user data must remain unchanged.
    paths = [tmp_path / name for name in ("settings.json", "history.jsonl", "stats.json")]
    before = {p.name: p.read_bytes() if p.exists() else None for p in paths}
    manager.start(request())
    assert finish(manager).phase == "done"
    assert manager.records()[0]["status"] == "passed"
    assert manager.records()[0]["status_code"] == "backend_test_status_passed"
    assert not manager.fleet.temporary and not manager.fleet.reserved
    assert manager.fleet.stats.snapshot()["models"] == {}
    manager.fleet.stats.flush()
    assert before == {p.name: p.read_bytes() if p.exists() else None for p in paths}


def test_unload_and_restore_preserves_active_snapshot(manager):
    runner, selected = loaded(manager)
    runner.serve_snapshot = {"log_decisions": "/tmp/old.jsonl", "max_len": 1234, "calibration": None}
    manager.start(request([selected]))
    assert finish(manager).phase == "done"
    record = manager.records()[0]
    assert SMALL.id not in manager.fleet.runners and record["stopped_models"]
    manager.restore(record["id"])
    assert finish(manager, "backend-restore").phase == "done"
    restored = manager.fleet.runners[SMALL.id]
    assert restored.serve_snapshot["max_len"] == 1234
    assert restored.options["revision"] == "a" * 40
    assert restored.local_only and not restored.remember
    assert not manager.records()[0]["stopped_models"]


@pytest.mark.parametrize(
    "health",
    [{"status": "ok"}, {"status": "ok", "running": 1, "queued": 0}, {"status": "ok", "running": 0, "queued": True}],
)
def test_unknown_or_busy_health_never_unloads(manager, monkeypatch, health):
    runner, selected = loaded(manager)
    monkeypatch.setattr(
        httpx, "get", lambda *a, **kw: httpx.Response(200, json=health, request=httpx.Request("GET", "http://test"))
    )
    manager.start(request([selected]))
    assert finish(manager).phase == "error"
    assert manager.fleet.runners[SMALL.id] is runner and runner.state == "ready"
    assert not manager.fleet.draining and not manager.fleet.reserved


def test_active_lease_and_stale_generation_refused(manager):
    runner, selected = loaded(manager)
    with manager.fleet.lease(SMALL.id), pytest.raises(RuntimeError, match="busy"):
        manager.start(request([selected]))
    with pytest.raises(RuntimeError, match="changed"):
        manager.start(request([{**selected, "generation": "old"}]))
    assert not manager.fleet.leases


def test_whole_job_lease_blocks_test_between_requests(manager):
    runner, selected = loaded(manager)
    release = threading.Event()
    manager.fleet.start_model_job("batch", SMALL.id, "test", lambda job: release.wait(2))
    try:
        with pytest.raises(RuntimeError, match="busy"):
            manager.start(request([selected]))
    finally:
        release.set()
    finish(manager, "batch")
    assert not manager.fleet.leases


def test_cancel_inference_cleans_temporary_and_reservation(manager, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(Runner, "decide", lambda *a: release.wait(2))
    manager.start(request())
    wait_for(lambda: manager.fleet.jobs.get("backend-test").phase == "testing inference")
    manager.fleet.jobs.cancel("backend-test")
    assert finish(manager).phase == "cancelled"
    release.set()
    assert not manager.fleet.temporary and not manager.fleet.reserved and not manager.fleet.draining


def test_restore_does_not_replace_new_model(manager):
    _, selected = loaded(manager)
    token = manager.start(request([selected]))["id"]
    finish(manager)
    replacement, _ = loaded(manager)
    manager.restore(token)
    finish(manager, "backend-restore")
    assert manager.fleet.runners[SMALL.id] is replacement
    assert "already present" in manager.records()[0]["stopped_models"][0]["error"]


def test_local_only_missing_files_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "is_downloaded", lambda *a, **kw: None)
    runner = Runner(models_dir_fn=lambda: tmp_path)
    monkeypatch.setattr(runner, "_download", lambda *a: pytest.fail("must not download"))
    runner.load(catalog.assess(MINI, HW), local_only=True, temporary=True)
    wait_for(lambda: runner.state == "error")
    assert "never downloads" in runner.error


def test_probe_timeout_is_attention(monkeypatch):
    def timeout(*a, **kw):
        raise backends.subprocess.TimeoutExpired("probe", 20)

    monkeypatch.setattr(backends.subprocess, "run", timeout)
    assert "Probe failed" in backends.probe("torch", ("torch",), HW)["error"]


@pytest.mark.parametrize(
    "platform,engines,expected",
    [
        ("cpu", {"torch"}, {"torch", "gguf"}),
        ("apple", {"torch", "mps", "mlx"}, {"torch", "mlx", "gguf"}),
        ("cuda", {"torch"}, {"torch", "gguf", "vllm", "sglang"}),
        ("cuda", {"torch", "rocm", "strix"}, {"torch", "gguf", "strix"}),
        ("tpu", {"tpu"}, {"torch", "gguf", "tpu"}),
    ],
)
def test_platform_inventory_rules(monkeypatch, platform, engines, expected):
    monkeypatch.setattr(backends.sys, "platform", "linux")
    hw = dataclasses.replace(HW, platform=platform, engines=frozenset(engines))
    assert {key for key in backends.BACKENDS if backends.machine_reason(key, hw) is None} == expected


def test_admission_gate_covers_health_check_and_reserves_capacity(manager, monkeypatch):
    runner, selected = loaded(manager)
    checking, release = threading.Event(), threading.Event()

    def health(*a, **kw):
        checking.set()
        release.wait(2)
        return httpx.Response(
            200, json={"status": "ok", "running": 0, "queued": 0}, request=httpx.Request("GET", "http://test")
        )

    monkeypatch.setattr(httpx, "get", health)
    manager.start(request([selected]))
    assert checking.wait(1)
    try:
        with pytest.raises(RuntimeError), manager.fleet.lease(SMALL.id):
            pytest.fail("admitted during drain")
        assert manager.fleet.reserved
        available = manager.fleet._memory()["budget_bytes"] - manager.fleet._memory()["reserve_bytes"]
        with pytest.raises(RuntimeError):
            manager.fleet.check_budget(available)
    finally:
        release.set()
    finish(manager)


def test_cancel_startup_preserves_restore_record(manager, monkeypatch):
    _, selected = loaded(manager)
    monkeypatch.setattr(Runner, "_start", lambda *a, **kw: None)
    manager.start(request([selected]))
    wait_for(lambda: manager.fleet.jobs.get("backend-test").phase == "starting model")
    manager.fleet.jobs.cancel("backend-test")
    assert finish(manager).phase == "cancelled"
    assert manager.records()[0]["stopped_models"][0]["id"] == SMALL.id
    assert not manager.fleet.temporary and not manager.fleet.reserved


def test_restore_missing_files_retains_snapshot(manager, monkeypatch):
    _, selected = loaded(manager)
    token = manager.start(request([selected]))["id"]
    finish(manager)
    monkeypatch.setattr(catalog, "is_downloaded", lambda *a, **kw: None)
    manager.restore(token)
    finish(manager, "backend-restore")
    assert "files are missing" in manager.records()[0]["stopped_models"][0]["error"]
    assert not manager.fleet.runners


def test_test_deadlines_cleanup(manager, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *a, **kw: None)
    monkeypatch.setattr(backends, "START_TIMEOUT", 0)
    manager.start(request())
    assert finish(manager).phase == "error"
    assert "timed out" in manager.records()[0]["error"]
    assert not manager.fleet.temporary and not manager.fleet.reserved


def test_failed_restore_unloads_without_holding_fleet_lock(manager, monkeypatch):
    snapshot = {
        "variant": SMALL,
        "mode": "eager",
        "options": {},
        "media": False,
        "serve": {"log_decisions": "", "max_len": 4096, "calibration": None},
        "generation": "old",
        "estimated_memory_bytes": 100,
    }
    record = {
        "id": "restore",
        "backend": "torch",
        "model": SMALL.id,
        "mode": "eager",
        "revision": None,
        "status": "passed",
        "result": None,
        "error": None,
        "snapshots": [snapshot],
        "restoring": False,
    }
    with manager.lock:
        manager.tests[record["id"]] = record

    def failed_start(self, *args, **kwargs):
        with self.lock:
            self.state, self.error = "error", "restore failed"

    monkeypatch.setattr(Runner, "_start", failed_start)
    original_unload = manager.fleet.unload
    lock_owned = []

    def unload(*args, **kwargs):
        lock_owned.append(manager.fleet.lock._is_owned())
        return original_unload(*args, **kwargs)

    monkeypatch.setattr(manager.fleet, "unload", unload)
    manager.restore(record["id"])
    assert finish(manager, "backend-restore").phase == "done"
    assert lock_owned == [False]
    assert "restore failed" in manager.records()[0]["stopped_models"][0]["error"]


@pytest.mark.parametrize(
    ("backend", "modules", "device", "expected_error"),
    [
        ("tpu", ("jax",), "cpu", "No TPU device accessible"),
        ("vllm", ("torch",), "cuda", "No CUDA device accessible"),
    ],
)
def test_probe_accelerator_checks_survive_optimized_execution(
    monkeypatch, capsys, backend, modules, device, expected_error
):
    import importlib.machinery
    import json
    import sys
    import types

    allocations = []
    if backend == "tpu":
        fake = types.ModuleType("jax")
        fake.devices = lambda: []
    else:
        fake = types.ModuleType("torch")
        fake.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake.ones = lambda *args, **kwargs: allocations.append(args) or types.SimpleNamespace(cpu=lambda: None)
    fake.__spec__ = importlib.machinery.ModuleSpec(modules[0], loader=None)
    monkeypatch.setitem(sys.modules, modules[0], fake)
    monkeypatch.setattr(sys, "argv", ["probe", json.dumps([backend, modules, device])])
    exec(compile(backends.PROBE, "<backend-probe>", "exec", optimize=1), {})
    payload = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("BASAL_PROBE="))
    result = json.loads(payload.partition("=")[2])
    assert result["missing"] == []
    assert result["error"] == expected_error
    assert allocations == []


def test_backend_test_records_are_bounded(manager):
    with manager.lock:
        manager.tests.update(
            {
                str(index): {
                    "status": "passed",
                    "restoring": False,
                    "snapshots": [],
                }
                for index in range(backends.MAX_TEST_RECORDS + 5)
            }
        )
        manager._prune_tests()
    assert len(manager.records()) == backends.MAX_TEST_RECORDS


def test_backend_test_cap_preserves_records_with_stopped_models(manager, monkeypatch):
    monkeypatch.setattr(backends, "MAX_TEST_RECORDS", 1)
    _, selected = loaded(manager, SMALL)
    token = manager.start(request([selected]))["id"]
    assert finish(manager).state()["phase"] == "done"
    record = manager.tests[token]
    assert [snapshot["variant"].id for snapshot in record["snapshots"]] == [SMALL.id]
    with pytest.raises(RuntimeError, match="Restore stopped models"):
        manager.start(request())
    assert manager.records()[0]["id"] == token


def test_inventory_probe_does_not_block_cancel_cleanup(manager, monkeypatch):
    import json

    hw = manager.current_hardware()
    probe_entered, release_probe, cleanup_done = (threading.Event() for _ in range(3))

    def detect():
        return hw

    monkeypatch.setattr(backends.hardware, "detect", detect)
    manager.hardware_fn = detect

    def run(*args, **kwargs):
        probe_entered.set()
        assert release_probe.wait(5)
        return backends.subprocess.CompletedProcess(args[0], 0, stdout="BASAL_HW=" + json.dumps(hw.to_dict()))

    monkeypatch.setattr(backends.subprocess, "run", run)
    inventory_errors = []

    def refresh():
        try:
            manager.inventory(refresh=True)
        except Exception as exc:
            inventory_errors.append(exc)

    def cancel_cleanup():
        with manager.lock:
            manager.tests["cancelled"] = {
                "id": "cancelled",
                "backend": "torch",
                "model": MINI.id,
                "mode": "eager",
                "revision": None,
                "status": "cancelled",
                "result": None,
                "error": None,
                "snapshots": [],
                "restoring": False,
            }
        manager.fleet.stop_temporary("backend-test")
        cleanup_done.set()

    inventory_thread = threading.Thread(target=refresh)
    cleanup_thread = threading.Thread(target=cancel_cleanup)
    try:
        inventory_thread.start()
        assert probe_entered.wait(2)
        cleanup_thread.start()
        assert cleanup_done.wait(2)
    finally:
        release_probe.set()
        inventory_thread.join(2)
        if cleanup_thread.ident is not None:
            cleanup_thread.join(2)
    assert not inventory_thread.is_alive() and not cleanup_thread.is_alive()
    assert inventory_errors == []


def test_backend_records_wait_for_atomic_record_mutations(manager):
    record = {"status": "passed", "restoring": False, "snapshots": []}
    manager.tests["session"] = record
    lock, mutation_started, release, reader_entering, reader_done = (
        manager.lock,
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread().name == "records-reader":
                reader_entering.set()
            lock.acquire()
            return self

        def __exit__(self, *_):
            lock.release()

    manager.lock = ObservedLock()

    def mutate():
        with manager.lock:
            del record["status"]
            mutation_started.set()
            release.wait()
            record["status"] = "passed"

    result = []

    def read_records():
        result.extend(manager.records())
        reader_done.set()

    writer = threading.Thread(target=mutate)
    reader = None
    writer.start()
    try:
        assert mutation_started.wait(2)
        reader = threading.Thread(target=read_records, name="records-reader")
        reader.start()
        assert reader_entering.wait(2)
        assert not reader_done.is_set()
    finally:
        release.set()
        writer.join(2)
        if reader is not None:
            reader.join(2)
    assert not writer.is_alive() and (reader is None or not reader.is_alive())
    assert result[0]["status"] == "passed"


def test_backend_api_contract(manager, tmp_path):
    from fastapi.testclient import TestClient

    from tests.test_ui_app import app_for

    app, _ = app_for(tmp_path, [MINI, SMALL], hw=manager.current_hardware(), fleet=manager.fleet)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/backends").status_code == 200
        _, selected = loaded(manager)
        manager.fleet.draining.add(SMALL.id)
        assert client.post("/api/unload", json={"id": SMALL.id}).status_code == 409
        manager.fleet.draining.clear()
        assert client.post("/api/backends/tests", json=request() | {"mode": "fake"}).status_code == 400
        assert client.delete("/api/backends/tests/unknown").status_code == 404
        response = client.post("/api/backends/tests", json=request())
        assert response.status_code == 202
        finish(manager)
        assert client.get("/api/backends/tests").json()["tests"][0]["status"] == "passed"


def test_backend_test_cap_evicts_record_when_snapshot_files_disappear(manager, monkeypatch, tmp_path):
    monkeypatch.setattr(backends, "MAX_TEST_RECORDS", 1)
    _, selected = loaded(manager, SMALL)
    old_token = manager.start(request([selected]))["id"]
    assert finish(manager).state()["phase"] == "done"

    def downloaded(variant, _cache_dir, revision=None):
        return None if variant.id == SMALL.id else tmp_path / ("a" * 40)

    monkeypatch.setattr(catalog, "is_downloaded", downloaded)
    new_token = manager.start(request())["id"]
    assert old_token not in manager.tests
    assert new_token in manager.tests
    assert finish(manager).state()["phase"] == "done"


def test_rejected_backend_test_keeps_eviction_candidate(manager, monkeypatch):
    monkeypatch.setattr(backends, "MAX_TEST_RECORDS", 1)
    manager.tests["previous"] = {
        "id": "previous",
        "backend": "torch",
        "model": MINI.id,
        "mode": "eager",
        "revision": None,
        "status": "passed",
        "result": None,
        "error": None,
        "snapshots": [],
        "restoring": False,
    }
    manager.fleet.engine_addon_installing = True
    try:
        with pytest.raises(RuntimeError, match="Engine add-on installation"):
            manager.start(request())
        assert list(manager.tests) == ["previous"]
    finally:
        manager.fleet.engine_addon_installing = False


def test_slow_inventory_hardware_sample_does_not_block_record_reads(manager):
    hw = manager.current_hardware()
    entered, release, records_read = threading.Event(), threading.Event(), threading.Event()
    calls, errors = [], []

    def slow_hardware():
        calls.append(True)
        entered.set()
        assert release.wait(5)
        return hw

    manager.hardware_fn = slow_hardware

    def refresh():
        try:
            manager.inventory(refresh=True)
        except Exception as exc:
            errors.append(exc)

    inventory_thread = threading.Thread(target=refresh)
    reader_thread = threading.Thread(target=lambda: (manager.records(), records_read.set()))
    try:
        inventory_thread.start()
        assert entered.wait(2)
        reader_thread.start()
        assert records_read.wait(2)
    finally:
        release.set()
        inventory_thread.join(2)
        if reader_thread.ident is not None:
            reader_thread.join(2)
    assert not inventory_thread.is_alive() and not reader_thread.is_alive()
    assert calls == [True] and errors == []
