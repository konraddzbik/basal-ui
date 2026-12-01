import asyncio
import threading
import time

import pytest
from fastapi.testclient import TestClient

from basal_ui import catalog, inspect, settings
from basal_ui.app import create_app
from basal_ui.catalog import Variant
from basal_ui.fleet import Fleet
from basal_ui.hardware import Hardware
from basal_ui.history import History
from basal_ui.jobs import Cancelled, Job, LogBuffer
from basal_ui.stats import Stats

HW = Hardware("cpu", "cpu", 1024**4, None, None, frozenset())
APPLE = Hardware("apple", "Apple M4 Max", 64 * 1024**3, None, None, frozenset({"mps", "mlx"}))
BF16 = Variant("mini", "Remek/basal-2.0-mini", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
MLX = Variant(
    "mini-mlx", "Remek/basal-2.0-mini-MLX-8bit", "basal-2.0", "mini", "MLX-8bit", "MLX 8-bit", None, 100, False
)

OMNI_BF16 = Variant("omni-mini", "Remek/basal-omni-1.0-mini", "basal-omni-1.0", "mini", "bf16", "bf16", None, 100, True)
OMNI_FP8 = Variant(
    "omni-mini-fp8", "Remek/basal-omni-1.0-mini-FP8", "basal-omni-1.0", "mini", "FP8", "FP8", None, 100, True
)
OMNI_GGUF = Variant(
    "omni-mini-gguf", "Remek/basal-omni-1.0-GGUF", "basal-omni-1.0", "mini", "GGUF", "GGUF", None, 100, True
)
OMNI_MLX = Variant(
    "omni-mini-mlx",
    "Remek/basal-omni-1.0-mini-MLX-8bit",
    "basal-omni-1.0",
    "mini",
    "MLX-8bit",
    "MLX 8-bit",
    None,
    100,
    True,
)

PICO = Variant("pico", "Remek/basal-omni-pico", "basal-omni", "pico", "bf16", "bf16", None, 100, True, recurrent=True)


@pytest.mark.parametrize("viz_gemma4", [True, False])
@pytest.mark.parametrize("viz_mlx", [True, False])
def test_inspect_eligibility_follows_the_engine_and_the_machine(monkeypatch, viz_gemma4, viz_mlx):
    monkeypatch.setattr(inspect, "feature", lambda name: {"viz_gemma4": viz_gemma4, "viz_mlx": viz_mlx}[name])
    for hw in (HW, APPLE):
        assert inspect.inspectable(BF16, hw) is None
        assert inspect.inspectable(OMNI_BF16, hw) == (None if viz_gemma4 else inspect.OMNI_NEEDS_ENGINE)
        assert inspect.inspectable(PICO, hw) == inspect.NOT_INSPECTABLE
        for variant in (OMNI_FP8, OMNI_GGUF, OMNI_MLX):  # basal-viz's MLX modes read Llama layers only
            assert inspect.inspectable(variant, hw) == inspect.NOT_INSPECTABLE
    # an MLX port of a Llama family: engine 2.5.0's basal-viz --mode mlx, on Apple Silicon with basal[mlx]
    assert inspect.inspectable(MLX, APPLE) == (None if viz_mlx else inspect.MLX_NEEDS_ENGINE)
    assert inspect.inspectable(MLX, HW) == (inspect.MLX_NEEDS_MAC if viz_mlx else inspect.MLX_NEEDS_ENGINE)
    no_mlx = Hardware("apple", "Apple M1", 16 * 1024**3, None, None, frozenset({"mps"}))
    assert inspect.inspectable(MLX, no_mlx) == (inspect.MLX_NEEDS_MAC if viz_mlx else inspect.MLX_NEEDS_ENGINE)


def test_models_api_reports_why_a_variant_cannot_be_inspected(client):
    models = {m["id"]: m for m in client.get("/api/models").json()["models"]}
    assert models["mini"]["inspect_reason"] is None
    assert models["pico"]["inspect_reason"] == inspect.NOT_INSPECTABLE
    assert models["mini-mlx"]["inspect_reason"] == inspect.inspectable(MLX, HW)  # the CPU: never None
    assert models["mini-mlx"]["inspect_reason"] in (inspect.MLX_NEEDS_MAC, inspect.MLX_NEEDS_ENGINE)
    assert models["pico"]["recurrent"] is True
    refused = client.post("/api/inspect", json={"id": "pico"})
    assert refused.status_code == 400
    assert refused.json()["detail"] == models["pico"]["inspect_reason"]


class StubExplainer:
    def __init__(self, a):
        self.a = a
        mlx = getattr(a, "mode", None) == "mlx"  # basal-viz: the MLX engine reports device "mlx", mode "mlx"
        self.info = {
            "model": "stub",
            "device": "mlx" if mlx else a.device,
            "layers": 2,
            "mode": "mlx" if mlx else "eager",
            "orders": 2,
            "temperatures": {"choice": 1.1},
            "temperature_per_bucket": {},
        }
        workers = self.workers = []

        class Srv:
            async def worker(self):
                workers.append("running")
                await asyncio.sleep(3600)

            async def decide(self, body):
                return {"answers": {}}

        self.srv = Srv()

    def explain(self, body):
        return {"questions": [], "state": body["state"]}


def make_client(tmp_path, monkeypatch, hw):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    monkeypatch.setattr(inspect, "Explainer", StubExplainer)
    monkeypatch.setattr(catalog, "is_downloaded", lambda variant, cache_dir, revision=None: tmp_path)
    fleet = Fleet(
        models_dir_fn=lambda: tmp_path,
        platform_fn=lambda: hw.platform,
        settings_mod=settings,
        hardware_fn=lambda: hw,
        stats=Stats(tmp_path / "s.json"),
        history=History(tmp_path / "h.jsonl"),
    )
    app = create_app(
        catalog_fn=lambda **_: ([BF16, MLX, PICO], "test"),
        hardware_fn=lambda: hw,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
    )
    c = TestClient(app, base_url="http://127.0.0.1")
    c.fleet = fleet
    return c


@pytest.fixture
def client(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch, HW) as c:
        yield c


def wait_ready(client):
    deadline = time.monotonic() + 5
    while client.get("/api/inspect").json()["state"] != "ready" and time.monotonic() < deadline:
        time.sleep(0.01)
    return client.get("/api/inspect").json()


def test_inspector_serves_basal_viz_for_a_bf16_model_and_stops(client):
    assert client.get("/viz/api/info").status_code == 503
    assert client.get("/viz/").status_code == 200  # the page itself
    refused = client.post("/api/inspect", json={"id": "pico"})
    assert refused.status_code == 400 and "bf16 PyTorch weights" in refused.json()["detail"]
    refused = client.post("/api/inspect", json={"id": "mini-mlx"})  # an MLX port on the CPU
    assert refused.status_code == 400 and refused.json()["detail"] == inspect.inspectable(MLX, HW)
    assert client.post("/api/inspect", json={"id": "mini"}).status_code == 202
    assert wait_ready(client) == {
        "model": "mini",
        "state": "ready",
        "error": None,
        "mode": "eager",
        "device": "cpu",
        "orders": 2,
        "calibration": None,
        "temperatures": {"choice": 1.1},
        "temperature_per_bucket": {},
    }
    assert client.get("/viz/api/info").json()["model"] == "mini"  # the variant's id
    explained = client.post("/viz/api/explain", json={"state": "s", "questions": {}})
    assert explained.json() == {"questions": [], "state": "s", "served": {}}
    assert sum(client.fleet.reserved.values()) == catalog.assess(BF16, HW).est_memory_bytes
    assert client.delete("/api/inspect").json()["state"] == "idle"
    assert client.get("/viz/api/info").status_code == 503 and client.fleet.reserved == {}


@pytest.mark.parametrize("viz_mlx", [True, False])
def test_an_mlx_port_is_inspected_with_basal_viz_mlx_mode_on_apple_silicon(tmp_path, monkeypatch, viz_mlx):
    monkeypatch.setattr(inspect, "feature", lambda name: viz_mlx if name == "viz_mlx" else True)
    created = []

    class Recording(StubExplainer):
        def __init__(self, a):
            created.append(a)
            super().__init__(a)

    with make_client(tmp_path, monkeypatch, APPLE) as c:
        monkeypatch.setattr(inspect, "Explainer", Recording)
        started = c.post("/api/inspect", json={"id": "mini-mlx"})
        if not viz_mlx:  # engine 2.4.1: refused before anything is loaded or reserved
            assert started.status_code == 400 and started.json()["detail"] == inspect.MLX_NEEDS_ENGINE
            assert created == [] and c.fleet.reserved == {}
            return
        assert started.status_code == 202
        state = wait_ready(c)
        assert (state["model"], state["state"], state["mode"], state["device"]) == ("mini-mlx", "ready", "mlx", "mlx")
        (a,) = created
        assert (a.mode, a.device, a.model) == ("mlx", None, str(tmp_path))  # basal-viz refuses --device with mlx
        assert sum(c.fleet.reserved.values()) == catalog.assess(MLX, APPLE).est_memory_bytes
        assert c.post("/api/inspect", json={"id": "mini"}).status_code == 202  # bf16: the PyTorch path on MPS
        state = wait_ready(c)
        assert (state["model"], state["mode"], state["device"]) == ("mini", "eager", "mps")
        assert (created[-1].mode, created[-1].device) == (None, "mps")
        assert c.delete("/api/inspect").json()["state"] == "idle"


def test_inspection_replacement_waits_for_old_worker_and_reserves_post_replacement_budget(tmp_path, monkeypatch):
    worker_entered, worker_draining, release_worker = threading.Event(), threading.Event(), threading.Event()
    created = []

    original_sleep = asyncio.sleep

    async def hold_worker_drain(delay, *args, **kwargs):
        if delay == 3600:
            worker_entered.set()
            try:
                await original_sleep(delay, *args, **kwargs)
            finally:
                worker_draining.set()
                await asyncio.to_thread(release_worker.wait)
        else:
            await original_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(inspect.asyncio, "sleep", hold_worker_drain)

    class Recording(StubExplainer):
        def __init__(self, args):
            super().__init__(args)
            created.append(self)

    monkeypatch.setattr(inspect, "Explainer", Recording)
    needed = catalog.assess(BF16, HW).est_memory_bytes
    with make_client(tmp_path, monkeypatch, HW) as c:
        settings.update_memory({"budget_bytes": max(1024**3, needed), "reserve_bytes": 0})
        monkeypatch.setattr(inspect, "Explainer", Recording)
        assert c.post("/api/inspect", json={"id": "mini"}).status_code == 202
        assert wait_ready(c)["state"] == "ready"
        old_job = c.fleet.jobs.get("inspect")
        old_job.thread.join(5)
        assert not old_job.thread.is_alive()
        assert worker_entered.wait(3)
        stop_entered = threading.Event()
        original_stop = inspect.Inspector.stop

        def stop_after_reserving(inspector_instance):
            stop_entered.set()
            return original_stop(inspector_instance)

        monkeypatch.setattr(inspect.Inspector, "stop", stop_after_reserving)
        responses = []
        replacement = threading.Thread(target=lambda: responses.append(c.post("/api/inspect", json={"id": "mini"})))
        try:
            replacement.start()
            assert stop_entered.wait(3)
            assert worker_draining.wait(3)
            with c.fleet.lock:
                assert len(c.fleet.reserved) == 2
                assert c.fleet._memory()["committed_bytes"] == needed
            assert len(created) == 1
        finally:
            release_worker.set()
            replacement.join(5)
        assert not replacement.is_alive()
        assert responses[0].status_code == 202
        assert wait_ready(c)["state"] == "ready"
        assert len(created) == 2
        assert sum(c.fleet.reserved.values()) == needed
        assert c.delete("/api/inspect").json()["state"] == "idle"


def test_inspection_stop_failure_cancels_the_accepted_replacement_before_it_starts(client, monkeypatch):
    created = []

    class Recording(StubExplainer):
        def __init__(self, args):
            created.append(self)
            super().__init__(args)

    monkeypatch.setattr(inspect, "Explainer", Recording)
    assert client.post("/api/inspect", json={"id": "mini"}).status_code == 202
    assert wait_ready(client)["state"] == "ready"
    old_job = client.fleet.jobs.get("inspect")
    old_job.thread.join(5)
    assert not old_job.thread.is_alive()
    old_reservation = next(iter(client.fleet.reserved))

    def fail_stop(_inspector):
        raise RuntimeError("inspector stop failed")

    with monkeypatch.context() as patch:
        patch.setattr(inspect.Inspector, "stop", fail_stop)
        refused = client.post("/api/inspect", json={"id": "mini"})
    assert refused.status_code == 409
    job = client.fleet.jobs.get("inspect")
    job.thread.join(5)
    assert not job.thread.is_alive()
    assert job.state()["phase"] == "cancelled", job.error
    assert len(created) == 1
    assert list(client.fleet.reserved) == [old_reservation]
    assert client.get("/api/inspect").json()["state"] == "ready"
    assert client.delete("/api/inspect").json()["state"] == "idle"


def test_inspection_replacement_waits_for_explain_and_forward_to_drain(tmp_path, monkeypatch):
    explain_entered, release_explain = threading.Event(), threading.Event()
    forward_entered, release_forward = threading.Event(), threading.Event()
    second_created = threading.Event()
    created = []

    class HeldExplainer(StubExplainer):
        def __init__(self, args):
            super().__init__(args)
            created.append(self)
            if len(created) == 2:
                second_created.set()

            if len(created) == 1:

                async def decide(_body):
                    forward_entered.set()
                    await asyncio.to_thread(release_forward.wait)
                    return {"answers": {}}

                self.srv.decide = decide

        def explain(self, body):
            if len(created) == 1:
                explain_entered.set()
                if not release_explain.wait(5):
                    raise TimeoutError("test explain was not released")
            return super().explain(body)

    needed = catalog.assess(BF16, HW).est_memory_bytes

    with make_client(tmp_path, monkeypatch, HW) as c:
        monkeypatch.setattr(inspect, "Explainer", HeldExplainer)
        settings.update_memory({"budget_bytes": max(1024**3, needed), "reserve_bytes": 0})

        assert c.post("/api/inspect", json={"id": "mini"}).status_code == 202
        assert wait_ready(c)["state"] == "ready"
        initial_job = c.fleet.jobs.get("inspect")
        initial_job.thread.join(5)
        assert not initial_job.thread.is_alive()

        assert c.get("/viz/api/info").status_code == 200
        explain_responses, replacement_responses, explain_errors = [], [], []
        request_finished = threading.Event()

        def explain_request_fn():
            try:
                explain_responses.append(c.post("/viz/api/explain", json={"state": "s", "questions": {}}))
            except BaseException as exc:
                explain_errors.append(exc)
            finally:
                request_finished.set()

        explain_request = threading.Thread(target=explain_request_fn)
        explain_request.start()
        assert explain_entered.wait(3), (
            f"explain did not enter: {explain_errors!r}, "
            f"responses={[(r.status_code, r.text) for r in explain_responses]!r}"
        )

        stop_entered = threading.Event()
        original_stop = inspect.Inspector.stop

        def observe_stop(inspector_instance, *args, **kwargs):
            stop_entered.set()
            return original_stop(inspector_instance, *args, **kwargs)

        monkeypatch.setattr(inspect.Inspector, "stop", observe_stop)
        replacement = threading.Thread(
            target=lambda: replacement_responses.append(c.post("/api/inspect", json={"id": "mini"}))
        )
        try:
            replacement.start()
            assert stop_entered.wait(3)
            assert not second_created.wait(0.1)
            with c.fleet.lock:
                assert len(c.fleet.reserved) == 2
                assert c.fleet._memory()["committed_bytes"] <= max(1024**3, needed)

            release_explain.set()
            assert forward_entered.wait(3)
            assert not second_created.wait(0.1)
            release_forward.set()
            explain_request.join(5)
            replacement.join(5)

            assert not explain_request.is_alive()
            assert not replacement.is_alive()
            assert explain_responses[0].status_code == 200
            assert replacement_responses[0].status_code == 202
            assert second_created.is_set()
            assert wait_ready(c)["state"] == "ready"
            assert sum(c.fleet.reserved.values()) == needed
            assert c.delete("/api/inspect").json()["state"] == "idle"
        finally:
            release_explain.set()
            release_forward.set()
            explain_request.join(5)
            replacement.join(5)


def test_inspection_over_budget_replacement_returns_conflict(tmp_path, monkeypatch):
    import dataclasses

    needed = catalog.assess(BF16, HW).est_memory_bytes
    budget = max(1024**3, needed * 2)

    with make_client(tmp_path, monkeypatch, HW) as c:
        settings.update_memory({"budget_bytes": budget, "reserve_bytes": 0})

        assert c.post("/api/inspect", json={"id": "mini"}).status_code == 202
        assert wait_ready(c)["state"] == "ready"
        initial_job = c.fleet.jobs.get("inspect")
        initial_job.thread.join(5)
        assert not initial_job.thread.is_alive()
        old_reservation = next(iter(c.fleet.reserved))

        original_assess = catalog.assess
        larger = budget + 1

        def over_budget(variant, current, *args, **kwargs):
            assessment = original_assess(variant, current, *args, **kwargs)
            return dataclasses.replace(assessment, est_memory_bytes=larger)

        monkeypatch.setattr(catalog, "assess", over_budget)
        refused = c.post("/api/inspect", json={"id": "mini"})

        assert refused.status_code == 409
        assert "over memory budget" in refused.json()["detail"]
        assert list(c.fleet.reserved) == [old_reservation]
        assert c.get("/api/inspect").json()["state"] == "ready"
        assert c.delete("/api/inspect").json()["state"] == "idle"


def test_inspection_job_reports_explainer_start_result(client):
    assert client.post("/api/inspect", json={"id": "mini"}).status_code == 202
    assert wait_ready(client)["state"] == "ready"
    job = client.fleet.jobs.get("inspect")
    job.thread.join(5)

    assert not job.thread.is_alive()
    result = client.get("/api/jobs").json()["jobs"]["inspect"]["result"]
    assert result["model"] == "mini"
    assert result["info"]["model"] == "mini"


def test_stopping_during_explainer_construction_never_publishes_ready(client, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    created = []

    class SlowExplainer(StubExplainer):
        def __init__(self, args):
            entered.set()
            release.wait(5)
            created.append(self)
            super().__init__(args)

    monkeypatch.setattr(inspect, "Explainer", SlowExplainer)
    assert client.post("/api/inspect", json={"id": "mini"}).status_code == 202
    assert entered.wait(3)
    stopped = client.delete("/api/inspect")
    assert stopped.json()["state"] == "idle"
    release.set()
    deadline = time.monotonic() + 5
    while client.get("/api/status").json()["jobs"]["inspect"]["running"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.get("/api/inspect").json()["state"] == "idle"
    assert client.fleet.reserved == {}
    assert created


def test_stopping_before_the_inspector_worker_is_scheduled_does_not_block_or_publish_ready(monkeypatch):
    monkeypatch.setattr(inspect, "Explainer", StubExplainer)
    monkeypatch.setattr(inspect.Inspector, "_free_engine_memory", staticmethod(lambda: None))

    async def scenario():
        inspector = inspect.Inspector()
        loop = asyncio.get_running_loop()
        inspector.bind(loop)
        queued = threading.Event()
        pending = []
        errors = []
        schedule = loop.call_soon_threadsafe

        def defer_loader_callback(callback, *args, **kwargs):
            if threading.current_thread().name == "inspection-loader":
                pending.append((callback, args, kwargs))
                queued.set()
                return None
            return schedule(callback, *args, **kwargs)

        monkeypatch.setattr(loop, "call_soon_threadsafe", defer_loader_callback)
        job = Job("inspect", BF16.id, BF16.id, LogBuffer())

        def load():
            try:
                inspector.start(job, BF16, "/unused", HW)
            except Cancelled:
                errors.append("cancelled")

        loader = threading.Thread(target=load, name="inspection-loader", daemon=True)
        loader.start()
        stopper = None
        try:
            assert await asyncio.to_thread(queued.wait, 2)
            stopper = loop.run_in_executor(None, inspector.stop)
            await asyncio.wait_for(asyncio.shield(stopper), 1)
            assert inspector.state()["state"] == "idle"
        finally:
            for callback, args, kwargs in pending:
                schedule(callback, *args, **kwargs)
            await asyncio.to_thread(loader.join, 2)
            if stopper is not None:
                await asyncio.wait_for(stopper, 2)
            await asyncio.to_thread(inspector.stop)
        assert not loader.is_alive()
        assert errors == ["cancelled"]
        assert inspector.state()["state"] == "idle"

    asyncio.run(scenario())


def test_app_shutdown_finishes_the_inspector_worker_before_closing_statistics(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(inspect.Inspector, "_free_engine_memory", staticmethod(lambda: None))
    running, stopped = threading.Event(), threading.Event()

    class Explainer(StubExplainer):
        def __init__(self, args):
            super().__init__(args)

            async def worker():
                running.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()

            self.srv.worker = worker

    monkeypatch.setattr(inspect, "Explainer", Explainer)
    stats = Stats(tmp_path / "stats.json")
    close = stats.close

    def close_stats():
        try:
            assert stopped.is_set(), "inspection must finish before persistence is closed"
        finally:
            close()

    monkeypatch.setattr(stats, "close", close_stats)
    app = create_app(catalog_fn=lambda **_: ([BF16], "test"), hardware_fn=lambda: HW, stats=stats)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/inspect", json={"id": BF16.id}).status_code == 202
        assert running.wait(3)
