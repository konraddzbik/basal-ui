import base64
import contextlib
import importlib.util
import json
import math
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from basal_ui import calibration, catalog, processes, settings
from basal_ui.app import create_app
from basal_ui.catalog import Variant
from basal_ui.errors import CodedError
from basal_ui.fleet import Fleet, Runner, rss_by_pgid
from basal_ui.hardware import Hardware
from basal_ui.history import History
from basal_ui.jobs import LogBuffer
from basal_ui.stats import Stats

HW = Hardware("cpu", "cpu", 1024**4, None, None, frozenset())
MINI = Variant("mini", "Remek/basal-2.0-mini", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
OMNI = Variant(
    "omni", "Remek/basal-omni-1.0-mini", "basal-omni-1.0", "mini", "bf16", "bf16", None, 100, True, ("image", "audio")
)
SMALL = Variant("small", "Remek/basal-2.0-small", "basal-2.0", "small", "bf16", "bf16", None, 100, False)


@pytest.fixture(autouse=True)
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    return tmp_path


@pytest.fixture
def instant_start(monkeypatch):
    """Runner._start reaches ready at once, without a download or a child process."""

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
        with self.lock:  # remembered before it is reported ready, as Runner._start does
            if gen == self.gen:
                if not temporary and remember:
                    settings.remember_loaded(assessment.variant.id, media)
                self.state, self.media, self.ready_at = "ready", (["image", "audio"] if media else []), time.time()
                self.last_used = time.monotonic()
                self.serve_snapshot = {"log_decisions": "", "max_len": 4096, "calibration": None}

    monkeypatch.setattr(Runner, "_start", start)


def wait_for(condition, timeout=3):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


def make_fleet(tmp_path, hw=HW):
    return Fleet(
        models_dir_fn=lambda: tmp_path,
        platform_fn=lambda: "cpu",
        settings_mod=settings,
        hardware_fn=lambda: hw,
        stats=Stats(tmp_path / "stats.json"),
        history=History(tmp_path / "history.jsonl"),
    )


def app_for(tmp_path, items, hw=HW, fleet=None, memory_providers=None, allowed_hosts=None, gateway=None):
    fleet = fleet or make_fleet(tmp_path, hw)
    app = create_app(
        catalog_fn=lambda **_: (items, "hub"),
        hardware_fn=lambda: hw,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
        memory_providers=memory_providers,
        allowed_hosts=allowed_hosts or ("127.0.0.1", "localhost", "::1"),
        gateway=gateway,
    )
    return app, fleet


def test_coded_error_handler_preserves_params(tmp_path):
    app, _ = app_for(tmp_path, [])

    def fail():
        raise CodedError(
            409, "test_error", "operation refused", params={"message": "operation refused", "item": "model"}
        )

    app.add_api_route("/_test/coded-error", fail, methods=["GET"])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/_test/coded-error")

    assert response.status_code == 409
    assert response.json() == {
        "detail": "operation refused",
        "code": "test_error",
        "params": {"message": "operation refused", "item": "model"},
    }


def states(client):
    return {m["id"]: m["state"] for m in client.get("/api/status").json()["models"]}


def test_create_app_uses_injected_inspector(tmp_path):
    class FakeInspector:
        def bind(self, _loop):
            pass

        def stop(self):
            pass

        def explainer(self):
            raise RuntimeError("injected inspector")

    app = create_app(inspector=FakeInspector())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/viz/api/info")
    assert response.status_code == 503
    assert response.json() == {"error": "injected inspector"}


def test_create_app_uses_injected_backends(tmp_path):
    class FakeBackends:
        def inventory(self, refresh=False):
            return {"source": "injected"}

    app = create_app(backends=FakeBackends())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/api/backends")
    assert response.json() == {"source": "injected"}


def test_examples_include_a_full_request_of_every_advanced_type(tmp_path):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        examples = client.get("/api/examples").json()
    types = {q["type"] for e in examples for q in e["request"]["questions"].values()}
    assert {"multi", "act", "tool", "classify", "verify", "compress", "extract"} <= types


def test_the_page_and_its_scripts_are_revalidated_so_an_update_is_never_served_from_cache(tmp_path):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for path in ("/", "/viz/", "/static/app.js", "/static/app.css", "/static/i18n.js"):
            response = client.get(path)
            assert response.status_code == 200 and response.headers["cache-control"] == "no-cache", path
        etag = client.get("/static/app.js").headers["etag"]
        again = client.get("/static/app.js", headers={"If-None-Match": etag})
        assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"  # unchanged: no download
        examples = client.get("/api/examples").headers
        assert "cache-control" not in examples  # the rule is for the page's files only
        for path in ("/", "/viz/"):  # the pages refuse framing by other sites
            headers = client.get(path).headers
            assert headers["x-frame-options"] == "SAMEORIGIN", path
            assert headers["content-security-policy"] == "frame-ancestors 'self'", path
        assert "x-frame-options" not in examples and "content-security-policy" not in examples


def test_calibrations_listing_survives_a_stale_saved_adapter_path(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    settings.set_load_options(MINI.id, {"adapter": str(tmp_path / "missing-adapter")})
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/api/calibrations", params={"id": MINI.id})
    assert response.status_code == 200
    assert response.json()["files"] == []
    assert "adapter" in response.json()["shipped"]["error"]


def test_media_examples_inline_their_files_and_carry_element_boxes(tmp_path):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        examples = client.get("/api/examples").json()
    media = [e for e in examples if e["request"].get("media")]
    assert [e["id"] for e in media] == [
        "media-01-checkout-elements",
        "media-02-invoice",
        "media-03-revenue-chart",
        "media-04-voice-complaint",
        "media-05-voice-appointment",
    ]
    for e in media:
        assert "elements" not in e["request"] and "media_files" not in e["request"]  # only server fields are sent
        assert len(e["media_files"]) == len(e["request"]["media"])
        for item in e["request"]["media"]:
            assert set(item) == {"type", "data"}
            head, payload = item["data"].split(",", 1)
            assert head == {"image": "data:image/png;base64", "audio": "data:audio/wav;base64"}[item["type"]]
            base64.b64decode(payload, validate=True)
    checkout = media[0]
    assert checkout["media_files"] == ["checkout.png"]
    elements = checkout["elements"]
    raw = base64.b64decode(checkout["request"]["media"][elements["image"]]["data"].split(",", 1)[1])
    w, h = struct.unpack(">II", raw[16:24])  # PNG IHDR
    assert [w, h] == elements["size"]
    assert all(x >= 0 and y >= 0 and x + bw <= w and y + bh <= h for x, y, bw, bh in elements["boxes"].values())
    assert set(elements["boxes"]) == set(checkout["request"]["questions"][elements["question"]]["criteria"])


def test_bundled_media_examples_decode():
    """The engine's media decoder accepts every bundled sample as the Playground sends it."""
    pytest.importorskip("PIL.Image")
    pytest.importorskip("soundfile")
    from basal import media

    from basal_ui.app import examples

    bundled = [e for e in examples() if e["request"].get("media")]
    assert len(bundled) == 5
    for e in bundled:
        entries = e["request"]["media"]
        assert len(e["media_files"]) == len(entries)
        images, audio, order = media.decode(entries, ("image", "audio"), 30.0)
        assert order == [m["type"] for m in entries] and all(im.mode == "RGB" for im in images)
        assert all(0 < len(a) <= 30 * media.SAMPLE_RATE for a in audio)


def test_model_api_sorting_load_validation_and_decide_requires_a_loaded_model(tmp_path):
    large = Variant("large", "Remek/basal-2.0-4.5B-FP8", "basal-2.0", "4.5B", "FP8", "FP8", None, 100, False)
    app, _ = app_for(tmp_path, [MINI, large])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        models = client.get("/api/models").json()
        assert models["source"] == "hub"
        assert [m["id"] for m in models["models"]] == ["mini", "large"]
        assert "suggestions" in models and all("fit_now" in model for model in models["models"])
        assert client.get("/api/hardware").json()["available_bytes"] is None
        assert client.post("/api/load", json={"id": "large"}).status_code == 400
        missing = client.post("/api/decide", json={"state": "x", "questions": {}})
        assert missing.status_code == 400 and missing.json()["detail"] == "model is required; loaded: []"
        assert client.post("/api/decide", json={"model": "mini", "state": "x", "questions": {}}).status_code == 404


def test_modes_listing_falls_back_for_invalid_saved_options_but_start_returns_400(tmp_path, monkeypatch):
    from basal_ui import engine

    lookups = []
    monkeypatch.setattr(
        catalog, "is_downloaded", lambda *args, revision=None, **kwargs: (lookups.append(revision), tmp_path)[1]
    )
    monkeypatch.setattr(settings, "load_options", lambda model_id: {"unsupported": True, "revision": "bad revision"})
    monkeypatch.setattr(engine, "feature", lambda name: name != "order_check")
    app, _ = app_for(tmp_path, [MINI])

    with TestClient(app, base_url="http://127.0.0.1") as client:
        listing = client.get("/api/modes", params={"id": MINI.id})
        options = client.get("/api/models/options", params={"id": MINI.id})
        availability = client.get("/api/benchmark/availability", params={"id": MINI.id})
        start = client.post("/api/benchmark", json={"id": MINI.id, "kind": "modes"})
        engine_check = client.post("/api/benchmark", json={"id": MINI.id, "kind": "identity", "dtype": "bf16"})
    assert listing.status_code == 200
    assert availability.status_code == 200
    assert start.status_code == 400
    assert start.json()["detail"] == "unknown load option: unsupported"
    assert engine_check.status_code == 400
    assert engine_check.json()["detail"] == "unknown load option: unsupported"
    assert options.status_code == 200
    assert lookups == [None, None]


def test_modes_apply_active_adapter_overrides_before_validating_saved_options(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(settings, "load_options", lambda _model_id: {"adapter": 3, "mlx_forward": True})

    app, fleet = app_for(tmp_path, [MINI])
    needed = catalog.assess(MINI, HW).est_memory_bytes
    active = SimpleNamespace(
        options={"adapter": None, "mlx_forward": "basal"},
        loaded_path=str(tmp_path),
        state="ready",
        lock=threading.RLock(),
        est_memory_bytes=needed,
        status=lambda: {"state": "ready"},
    )
    with fleet.lock:
        fleet.runners[MINI.id] = active
    started_options = []

    def start(*args):
        assert fleet.lock._is_owned()
        started_options.append(args[-1])
        return {"running": True}

    monkeypatch.setattr(fleet.jobs, "start", start)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        try:
            assert client.get("/api/modes", params={"id": MINI.id}).status_code == 200
            response = client.post("/api/benchmark", json={"id": MINI.id, "kind": "modes", "modes": ["eager"]})
            assert response.status_code == 202
            assert started_options[0]["adapter"] is None
            assert started_options[0]["mlx_forward"] == "basal"
            fleet.release("modes")

            def fail(*args):
                assert fleet.lock._is_owned()
                raise RuntimeError("start rejected")

            monkeypatch.setattr(fleet.jobs, "start", fail)
            refused = client.post("/api/benchmark", json={"id": MINI.id, "kind": "modes", "modes": ["eager"]})
            assert refused.status_code == 409
            assert "modes" not in fleet.reserved
        finally:
            fleet.release("modes")
            with fleet.lock:
                fleet.runners.pop(MINI.id)


def test_inspection_rejects_boolean_orders(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    app, fleet = app_for(tmp_path, [MINI])

    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            response = client.post("/api/inspect", json={"id": MINI.id, "orders": True})
        assert response.status_code == 400
        assert response.json()["detail"] == "orders must be 1, 2 or null (the model's own)"
    finally:
        fleet.shutdown()


@pytest.mark.parametrize("mode", [[], {}])
def test_inspection_rejects_non_string_saved_mode(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(settings, "load_options", lambda _model_id: {"mode": mode})
    app, fleet = app_for(tmp_path, [MINI])

    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            response = client.post("/api/inspect", json={"id": MINI.id})
        assert response.status_code == 400
        assert "load option mode" in response.json()["detail"]
    finally:
        fleet.shutdown()


def test_calibration_rejects_invalid_tilde_username_as_bad_request(tmp_path, monkeypatch):
    from pathlib import Path

    expanduser = Path.expanduser

    def expand(path):
        if str(path).startswith("~unknownuser"):
            raise RuntimeError("no such user")
        return expanduser(path)

    monkeypatch.setattr(Path, "expanduser", expand)
    app, fleet = app_for(tmp_path, [MINI])

    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            response = client.post("/api/calibrate", json={"id": MINI.id, "input": "~unknownuser/labels.jsonl"})
        assert response.status_code == 400
        assert "no such user" in response.json()["detail"]
    finally:
        fleet.shutdown()


def test_calibration_import_rejects_invalid_tilde_username_as_bad_request(tmp_path, monkeypatch):
    expanduser = Path.expanduser

    def expand(path):
        if str(path).startswith("~unknownuser"):
            raise RuntimeError("no such user")
        return expanduser(path)

    monkeypatch.setattr(Path, "expanduser", expand)
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    app, fleet = app_for(tmp_path, [MINI])

    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            response = client.post(
                "/api/calibrations/import", json={"id": MINI.id, "path": "~unknownuser/calibration.json"}
            )
        assert response.status_code == 400
        assert response.json()["detail"] == "no such user"
    finally:
        fleet.shutdown()


def test_batch_rejects_invalid_tilde_input_and_non_string_output(tmp_path, monkeypatch):
    from pathlib import Path

    expanduser = Path.expanduser

    def expand(path):
        if str(path).startswith("~unknownuser"):
            raise RuntimeError("no such user")
        return expanduser(path)

    monkeypatch.setattr(Path, "expanduser", expand)
    app, fleet = app_for(tmp_path, [MINI])
    source = tmp_path / "batch.jsonl"
    source.write_text('{"state":"x","questions":{}}\n')

    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            invalid_input = client.post("/api/batch", json={"id": MINI.id, "input": "~unknownuser/data.jsonl"})
            invalid_output = client.post("/api/batch", json={"id": MINI.id, "input": str(source), "output": 42})
        assert invalid_input.status_code == 400
        assert "no such user" in invalid_input.json()["detail"]
        assert invalid_output.status_code == 400
        assert invalid_output.json()["detail"] == "output must be a string"
    finally:
        fleet.shutdown()


def test_model_api_includes_reason_and_suggestion_codes(tmp_path):
    fp8 = Variant("fp8", "Remek/basal-2.0-4.5B-FP8", "basal-2.0", "4.5B", "FP8", "FP8", None, 100, False)
    app, _ = app_for(tmp_path, [MINI, fp8])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        payload = client.get("/api/models").json()
    unavailable = next(model for model in payload["models"] if model["id"] == "fp8")
    assert unavailable["reason_code"] == "fp8_hardware"
    assert unavailable["reason_params"] == {}
    assert unavailable["reason"] == catalog.ASSESSMENT_TEMPLATES[unavailable["reason_code"]].format(
        **unavailable["reason_params"]
    )
    for card in payload["suggestions"]:
        assert card["why"] == catalog.ASSESSMENT_TEMPLATES[card["why_code"]].format(**card["why_params"])


def test_model_api_separates_format_compatibility_from_missing_backend(tmp_path):
    gguf = Variant(
        "gguf",
        "Remek/basal-2.0-mini-GGUF",
        "basal-2.0",
        "mini",
        "GGUF",
        "GGUF Q4_K_M",
        "model-Q4_K_M.gguf",
        100,
        False,
    )
    app, _ = app_for(tmp_path, [gguf], hw=Hardware("cpu", "cpu", 1024**4, None, None, frozenset()))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        model = client.get("/api/models").json()["models"][0]
    assert model["model_compatible"] is True
    assert model["runnable"] is False and "basal[gguf]" in model["reason"]


def test_model_api_filters_installed_backends_and_rejects_unknown_choices(tmp_path):
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        payload = client.get("/api/models").json()
        unavailable = client.get("/api/models", params={"backend": "gguf"})
        unknown = client.get("/api/models", params={"backend": "made-up"})
    assert payload["recommendation_backend"] == "automatic"
    assert payload["recommendation_backends"] == [
        {"id": "automatic", "name": "Automatic"},
        {"id": "torch", "name": "PyTorch"},
    ]
    assert unavailable.status_code == unknown.status_code == 400


def test_backend_recommendations_recalculate_mode_memory_without_changing_global_models(tmp_path, monkeypatch):
    monkeypatch.setattr("basal_ui.backends.sys.platform", "linux")
    hw = Hardware(
        "cuda", "NVIDIA", 80 * 1024**3, 80 * 1024**3, (9, 0), frozenset({"cuda", "vllm"}), available_bytes=50 * 1024**3
    )
    app, _ = app_for(tmp_path, [MINI], hw=hw)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        automatic = client.get("/api/models").json()
        payload = client.get("/api/models", params={"backend": "vllm"}).json()
    baseline = payload["models"][0]
    assert automatic["recommendation_backend"] == "automatic"
    assert payload["recommendation_backend"] == "vllm"
    assert baseline["mode"] == "fast"
    suggestion = payload["suggestions"][0]
    assert suggestion["mode"] == "vllm" and suggestion["media"] is False
    assert suggestion["est_memory_bytes"] == int(hw.memory_bytes * 0.6)
    assert suggestion["fit"] == "fits" and suggestion["fit_now"] == "tight"


def test_torch_recommendations_do_not_claim_mlx_packed_acceleration(tmp_path):
    hw = Hardware("apple", "Apple Silicon", 64 * 1024**3, 64 * 1024**3, None, frozenset({"mlx", "mps"}))
    app, _ = app_for(tmp_path, [MINI], hw=hw)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        payload = client.get("/api/models", params={"backend": "torch"}).json()
    assert payload["suggestions"]
    assert payload["suggestions"][0]["mode"] == "eager"
    assert payload["suggestions"][0]["why_code"] != "suggest_packed"


@pytest.mark.parametrize("platform", ["cuda", "apple", "cpu"])
def test_model_api_keeps_multimodal_recommendation_when_media_extras_are_missing(tmp_path, platform):
    hw = Hardware(
        platform,
        "H100" if platform == "cuda" else platform,
        80 * 1024**3,
        70 * 1024**3,
        (9, 0) if platform == "cuda" else None,
        frozenset({platform}),
    )
    app, _ = app_for(tmp_path, [OMNI], hw=hw)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        payload = client.get("/api/models").json()
    suggestion = next(item for item in payload["suggestions"] if item["slot"] == "multimodal")
    assert suggestion["id"] == "omni"
    assert suggestion["mode"] == "eager" and suggestion["media"] is True
    assert suggestion["media_available"] is False
    assert suggestion["media_reason_code"] == "media_dependency"
    assert suggestion["media_setup"] == "#backends"
    assert suggestion["est_memory_bytes"] == int(OMNI.weights_bytes * 1.2) + catalog.GIB


def test_model_options_include_codes_for_packed_and_think_reasons(tmp_path):
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        payload = client.get("/api/models/options", params={"id": "mini"}).json()
    assert payload["mlx_packed_reason"] == "MLX packed needs Apple Silicon with basal[mlx]"
    assert payload["mlx_packed_reason_code"] == "mlx_packed_device"
    assert payload["mlx_packed_reason_params"] == {}
    assert payload["think"]["reason_code"] == "think_unavailable"
    assert payload["think"]["reason_params"] == {}


def test_load_with_media_requires_engine_and_echoes_status(tmp_path, monkeypatch, instant_start):
    app, _ = app_for(tmp_path, [OMNI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/load", json={"id": "omni", "media": True})
        assert response.status_code == 400
        assert "install basal[media]" in response.json()["detail"]

    media_hw = Hardware("cpu", "cpu", 1024**4, None, None, frozenset({"media"}))
    monkeypatch.setattr(catalog, "downloaded_bytes", lambda variant, cache_dir: None)
    app, _ = app_for(tmp_path, [OMNI], hw=media_hw)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        model = client.get("/api/models").json()["models"][0]
        assert model["media_mode"] == "eager" and model["media_reason"] is None
        response = client.post("/api/load", json={"id": "omni", "media": True})
        assert response.status_code == 202
        assert response.json()["models"][0]["media_requested"] is True
        wait_for(lambda: states(client) == {"omni": "ready"})
        assert client.get("/api/status").json()["models"][0]["media"] == ["image", "audio"]


def test_several_models_load_side_by_side_and_unload_one_or_all(tmp_path, instant_start):
    app, _ = app_for(tmp_path, [MINI, SMALL])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/load", json={"id": "mini"}).status_code == 202
        assert client.post("/api/load", json={"id": "small"}).status_code == 202
        wait_for(lambda: states(client) == {"mini": "ready", "small": "ready"})
        assert [m["id"] for m in client.get("/api/status").json()["models"]] == ["mini", "small"]
        again = client.post("/api/load", json={"id": "mini"})
        assert again.status_code == 409 and again.json()["detail"] == "model mini is already loaded"
        assert [e["id"] for e in settings.last_models()] == ["mini", "small"]

        assert client.post("/api/unload", json={"id": "nope"}).status_code == 404
        assert [m["id"] for m in client.post("/api/unload", json={"id": "mini"}).json()["models"]] == ["small"]
        assert [e["id"] for e in settings.last_models()] == ["small"]
        assert client.post("/api/unload", json={}).json()["models"] == []
        assert settings.last_models() == []


def test_directory_change_rejected_while_a_model_is_loaded(tmp_path, instant_start):
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.post("/api/load", json={"id": "mini"})
        response = client.put("/api/settings", json={"models_dir": str(tmp_path / "models")})
    assert response.status_code == 409
    assert response.json()["detail"] == "unload every model before changing the models directory"


def test_while_idle_refuses_loaded_runner_without_waiting_for_download_lock(tmp_path):
    fleet = make_fleet(tmp_path)
    fleet.runners["model"] = object()
    completed = threading.Event()
    errors = []

    def change_directory():
        try:
            fleet.while_idle(lambda: None)
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            completed.set()

    fleet.downloads.lock.acquire()
    thread = threading.Thread(target=change_directory)
    thread.start()
    try:
        assert completed.wait(1)
    finally:
        fleet.downloads.lock.release()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert errors == ["unload every model before changing the models directory"]


def test_delete_rejects_loaded_and_unknown_models(tmp_path, instant_start):
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.post("/api/load", json={"id": "mini"})
        loaded = client.post("/api/models/delete", json={"id": MINI.id})
        unknown = client.post("/api/models/delete", json={"id": "missing"})
    assert loaded.status_code == 409
    assert loaded.json()["detail"] == "unload the model first"
    assert unknown.status_code == 400


def test_hardware_endpoint_reads_available_memory_each_request(tmp_path):
    item1 = Hardware("cpu", "cpu", 1000, 2000, None, frozenset(), 100)
    item2 = Hardware("cpu", "cpu", 1000, 2000, None, frozenset(), 200)
    values = iter((item1, item2))
    app = create_app(catalog_fn=lambda **_: ([], "hub"), hardware_fn=lambda: next(values), fleet=make_fleet(tmp_path))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/hardware").json()["available_bytes"] == 100
        assert client.get("/api/hardware").json()["available_bytes"] == 200


def test_security_and_invalid_models_directory_type(tmp_path):
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 400
        rejected = client.post("/api/unload", headers={"origin": "http://evil.example"})
        assert rejected.status_code == 403
        assert rejected.json() == {"detail": "cross-origin request refused"}
        assert client.post("/api/unload", headers={"origin": "http://127.0.0.1:7860"}).status_code == 200
        invalid = client.put("/api/settings", json={"models_dir": 123})
        assert invalid.status_code == 400
        assert invalid.json()["detail"] == "models_dir must be a string or null"


def test_delete_is_refused_while_repository_download_is_alive(tmp_path):
    app, fleet = app_for(tmp_path, [MINI])
    release = threading.Event()
    worker = threading.Thread(target=release.wait, daemon=True)
    worker.start()
    fleet.downloads.records[MINI.repo] = {"thread": worker, "bar": SimpleNamespace(done=0), "total": 0, "error": None}
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/models/delete", json={"id": MINI.id})
    release.set()
    worker.join()
    assert response.status_code == 409
    assert response.json()["detail"] == "unload the model first"


def test_download_runs_without_a_model_and_reports_progress_then_errors(tmp_path, monkeypatch):
    on_disk = {}
    monkeypatch.setattr(catalog, "is_downloaded", lambda variant, cache_dir, revision=None: on_disk.get(variant.repo))
    release, outcome = threading.Event(), {}

    def download(variant, cache_dir, tqdm_class, revision=None):
        tqdm_class.done = 40
        release.wait()
        if outcome.get("error"):
            raise RuntimeError(outcome["error"])
        return str(tmp_path)

    monkeypatch.setattr(catalog, "download", download)
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/download", json={"id": "missing"}).status_code == 400
        status = client.post("/api/download", json={"id": "mini"})
        assert status.status_code == 202
        assert status.json()["models"] == []
        wait_for(lambda: client.get("/api/status").json()["downloads"][MINI.repo]["done_bytes"] == 40)
        assert client.get("/api/status").json()["downloads"][MINI.repo] == {
            "id": MINI.id,
            "done_bytes": 40,
            "total_bytes": 100,
            "error": None,
        }
        release.set()
        wait_for(lambda: client.get("/api/status").json()["downloads"] == {})
        on_disk[MINI.repo] = tmp_path
        already = client.post("/api/download", json={"id": "mini"})
        assert already.status_code == 409 and already.json()["detail"] == "already on disk"

        on_disk.clear()
        outcome["error"] = "disk full"
        client.post("/api/download", json={"id": "mini"})
        wait_for(lambda: (client.get("/api/status").json()["downloads"].get(MINI.repo) or {}).get("error"))
        assert client.get("/api/status").json()["downloads"][MINI.repo]["error"] == "disk full"


def _screenshot_script(monkeypatch):
    playwright = types.ModuleType("playwright")
    playwright.__path__ = []
    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = lambda: None
    monkeypatch.setitem(sys.modules, "playwright", playwright)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)
    script_path = Path(__file__).parents[1] / "scripts" / "screenshots.py"
    spec = importlib.util.spec_from_file_location("screenshots", script_path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_screenshot_main_reaches_capture_with_child_settings(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    script = _screenshot_script(monkeypatch)
    state = {
        "settings_reads": 0,
        "settings_seen": [],
        "events": [],
        "loaded": [],
        "serve": {},
        "restarts": 0,
        "captured": [],
    }
    default_models_dir = str((tmp_path / "default-models").resolve())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def body(self):
            return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

        def do_GET(self):
            if self.path == "/api/status":
                state["events"].append("status")
                self.respond({"models": [{"id": model, "state": "ready"} for model in state["loaded"]]})
            elif self.path == "/api/settings":
                state["settings_reads"] += 1
                saved = json.loads(state["settings_path"].read_text())
                actual = str(Path(saved["models_dir"]).resolve())
                state.setdefault("expected_marker", actual)
                marker = str(tmp_path / "another-server") if state["settings_reads"] == 1 else actual
                state["settings_seen"].append(marker)
                state["events"].append(("settings", marker))
                self.respond({"models_dir": marker, "default_models_dir": default_models_dir})
            elif self.path == "/api/models":
                self.respond(
                    {
                        "models": [
                            {"id": script.MODEL, "downloaded": True, "runnable": True, "weights_bytes": 100},
                            {"id": "fake-second", "downloaded": True, "runnable": True, "weights_bytes": 10},
                        ]
                    }
                )
            else:
                self.send_error(404)

        def do_PUT(self):
            body = self.body()
            if self.path == "/api/settings":
                saved = json.loads(state["settings_path"].read_text())
                saved.update(body)
                state["settings_path"].write_text(json.dumps(saved))
                state["events"].append(("settings-update", body))
                self.respond({"models_dir": str(Path(saved["models_dir"]).resolve())})
            elif self.path == "/api/serve":
                state["serve"] = body
                state["events"].append(("serve-update", body))
                self.respond({"settings": body})
            else:
                self.send_error(404)

        def do_POST(self):
            body = self.body() if int(self.headers.get("Content-Length", "0")) else {}
            if self.path == "/api/serve/restart":
                state["restarts"] += 1
                self.respond({"running": True, "port": state["serve"]["port"]})
            elif self.path == "/api/load":
                state["loaded"].append(body["id"])
                self.respond({})
            elif self.path == "/api/unload":
                state["loaded"].clear()
                self.respond({})
            else:
                self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    gateway_port = script.free_port()
    ports = iter([server.server_port, gateway_port])
    monkeypatch.setattr(script, "free_port", lambda: next(ports))
    process = SimpleNamespace(pid=987654321, poll=lambda: None, returncode=None, wait=lambda timeout=None: None)

    real_popen = script.subprocess.Popen

    def popen(args, **kwargs):
        if args[1:3] != ["-m", "basal_ui"]:
            return real_popen(args, **kwargs)
        state["settings_path"] = Path(kwargs["env"]["BASAL_UI_CONFIG"])
        state["initial_settings"] = json.loads(state["settings_path"].read_text())
        return process

    monkeypatch.setattr(script.subprocess, "Popen", popen)
    monkeypatch.setattr(script, "terminate", lambda proc: state.setdefault("terminated", []).append(proc.pid))
    monkeypatch.setattr(script, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _delay: None))
    monkeypatch.setattr(script.shutil, "which", lambda _name: "/bin/true")
    monkeypatch.setattr(script, "screenshots", lambda _browser, model: state["captured"].append(model))
    monkeypatch.setattr(script, "tour", lambda _browser, directory: Path(directory) / "tour.webm")
    monkeypatch.setattr(script, "gif", lambda _webm: None)

    class Browser:
        def close(self):
            pass

    class Playwright:
        def __enter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(launch=Browser))

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(script, "sync_playwright", Playwright)
    try:
        script.main()
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=3)

    assert set(state["initial_settings"]) == {"models_dir"}
    assert Path(state["initial_settings"]["models_dir"]).resolve() == Path(state["expected_marker"])
    assert state["settings_seen"] == [str(tmp_path / "another-server"), state["expected_marker"]]
    assert state["settings_seen"][0] != state["settings_seen"][1]
    assert state["serve"] == {"enabled": True, "port": gateway_port, "require_key": True}
    assert state["restarts"] == 1
    assert state["captured"] == ["fake-second"]
    assert state["events"].index(("serve-update", state["serve"])) > state["events"].index(
        ("settings", state["expected_marker"])
    )


def test_screenshot_start_timeout_cleans_process_groups(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("process-group lifecycle is POSIX-specific")

    script = _screenshot_script(monkeypatch)
    process = SimpleNamespace(pid=1234, poll=lambda: None, returncode=None, wait=lambda timeout=None: None)
    monkeypatch.setattr(script.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(script.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout=""))
    monotonic = iter([0.0, 61.0])
    monkeypatch.setattr(script, "time", SimpleNamespace(monotonic=lambda: next(monotonic, 62.0), sleep=lambda _: None))
    terminated = []
    monkeypatch.setattr(script, "terminate", lambda proc: terminated.append(proc))
    with pytest.raises(SystemExit, match="did not answer /api/status"):
        script.start(tmp_path)
    assert terminated == [process]

    script.stop(process)
    assert terminated == [process, process]


def test_screenshot_stop_kills_descendant_process_groups(monkeypatch):
    if os.name != "posix":
        pytest.skip("process-group lifecycle is POSIX-specific")

    import select

    script = _screenshot_script(monkeypatch)
    child = (
        "import os,signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(os.getpid(), flush=True); signal.pause()"
    )
    parent = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}], start_new_session=True); "
        "time.sleep(60)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", parent],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    ) as process:
        child_pid = None
        try:
            ready, _, _ = select.select([process.stdout], [], [], 5)
            assert ready, "descendant did not report its PID within 5 seconds"
            child_pid = int(process.stdout.readline())
            script.stop(process)
            assert not processes.group_alive(child_pid)
        finally:
            groups = set()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                groups.update(script._descendant_groups(process.pid))
            if child_pid is not None:
                groups.add(child_pid)
            for group in groups:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(group, signal.SIGKILL)
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)


def test_status_handles_failed_download_without_completion_timestamp(tmp_path):
    app, fleet = app_for(tmp_path, [MINI])
    release = threading.Event()
    worker = threading.Thread(target=release.wait, daemon=True)
    worker.start()
    fleet.downloads.records[MINI.repo] = {
        "thread": worker,
        "bar": SimpleNamespace(done=0),
        "total": 0,
        "error": RuntimeError("disk full"),
        "ended": None,
        "id": MINI.id,
    }
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            response = client.get("/api/status")
            assert response.status_code == 200
            assert response.json()["downloads"][MINI.repo]["error"] == "disk full"
    finally:
        release.set()
        worker.join()


def test_stale_runner_start_does_not_begin_download(tmp_path, monkeypatch):
    runner = Runner(models_dir_fn=lambda: tmp_path)
    assessment = catalog.assess(MINI, HW)
    lookups = []
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: lookups.append(args))
    runner.gen = 1
    runner._start(assessment, 0, cache_dir=tmp_path)
    assert not lookups
    runner.unload()


def test_unloading_during_cache_lookup_prevents_download(tmp_path, monkeypatch):
    runner = Runner(models_dir_fn=lambda: tmp_path)
    assessment = catalog.assess(MINI, HW)
    lookup_entered, release_lookup = threading.Event(), threading.Event()
    downloads, probes, errors, start_threads = [], [], [], []

    def lookup(*args, **kwargs):
        lookup_entered.set()
        assert release_lookup.wait(5)
        return None

    monkeypatch.setattr(catalog, "is_downloaded", lookup)
    monkeypatch.setattr(runner, "_download", lambda *args: downloads.append(args) or tmp_path)
    monkeypatch.setattr("basal_ui.fleet.httpx.get", lambda url, **kwargs: probes.append(url))
    runner.event = lambda level, message: errors.append(message) if level == "error" else None
    original_start = runner._start

    def tracked_start(*args):
        start_threads.append(threading.current_thread())
        original_start(*args)

    monkeypatch.setattr(runner, "_start", tracked_start)
    try:
        runner.load(assessment)
        assert lookup_entered.wait(2)
        runner.unload()
    finally:
        release_lookup.set()
        if start_threads:
            start_threads[0].join(2)
    assert start_threads and not start_threads[0].is_alive()
    assert downloads == [] and probes == [] and errors == []
    assert runner.state == "idle" and runner.error is None


def test_unloading_during_child_poll_stops_stale_start(tmp_path, monkeypatch):
    import io

    runner = Runner(models_dir_fn=lambda: tmp_path)
    assessment = catalog.assess(MINI, HW)
    health_entered, release_health = threading.Event(), threading.Event()
    urls, models_calls, errors, start_threads = [], [], [], []

    class Process:
        stdout = io.StringIO("")
        pid = 4321
        returncode = None

        def poll(self):
            return None

    proc = Process()
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(runner, "_build_command", lambda *args: ["fake-basal-serve"])
    monkeypatch.setattr("basal_ui.fleet.subprocess.Popen", lambda *args, **kwargs: proc)
    monkeypatch.setattr(runner, "_terminate", lambda process: None)

    def health_get(url, **kwargs):
        urls.append(url)
        health_entered.set()
        assert release_health.wait(5)
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr("basal_ui.fleet.httpx.get", health_get)

    def models_entry(media, base_url):
        models_calls.append(base_url)
        return {"id": MINI.id, "context": {}, "certified": []}, []

    monkeypatch.setattr(runner, "_models_entry", models_entry)
    runner.event = lambda level, message: errors.append(message) if level == "error" else None
    original_start = runner._start

    def tracked_start(*args):
        start_threads.append(threading.current_thread())
        original_start(*args)

    monkeypatch.setattr(runner, "_start", tracked_start)
    try:
        runner.load(assessment, model_path=tmp_path)
        assert health_entered.wait(2)
        old_url = runner.base_url
        runner.unload()
        assert runner.base_url is None
    finally:
        release_health.set()
        if start_threads:
            start_threads[0].join(2)
    assert start_threads and not start_threads[0].is_alive()
    assert urls == [old_url + "/health"] and models_calls == []
    assert errors == [] and runner.error is None and runner.state == "idle"


def test_shutdown_refuses_new_background_jobs(tmp_path):
    fleet = make_fleet(tmp_path, HW)
    fleet.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        fleet.jobs.start("after-shutdown", None, "test", lambda job: None)


def test_restart_refuses_replacement_that_exceeds_lowered_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *args: None)
    fleet = make_fleet(tmp_path, Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset()))

    def assessment(model_id, memory):
        variant = Variant(model_id, f"repo/{model_id}", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
        return SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=memory)

    try:
        fleet.load(assessment("a", 4 * 1024**3))
        fleet.runners["a"].state = "ready"
        settings.update_memory({"budget_bytes": 9 * 1024**3, "reserve_bytes": 0})
        with pytest.raises(RuntimeError, match="over memory budget"):
            fleet.restart(assessment("a", 10 * 1024**3))
        assert fleet.runners["a"].state == "ready"
    finally:
        fleet.shutdown()


def test_restart_holds_replacement_budget_while_old_runner_retires(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *args: None)
    fleet = make_fleet(tmp_path, Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset()))
    entered, release = threading.Event(), threading.Event()
    errors = []
    memory = settings.memory_settings()

    def assessment(model_id, gib):
        variant = Variant(model_id, f"repo/{model_id}", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
        return SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=gib * 1024**3)

    def block_termination(proc):
        if proc is not None:
            entered.set()
            assert release.wait(5)

    def restart():
        try:
            fleet.restart(assessment("old", 8))
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(Runner, "_terminate", staticmethod(block_termination))
    worker = None
    try:
        settings.update_memory({"budget_bytes": 10 * 1024**3, "reserve_bytes": 0})
        fleet.load(assessment("old", 4))
        fleet.runners["old"].state = "ready"
        fleet.runners["old"].process = SimpleNamespace(pid=1234, poll=lambda: None)
        worker = threading.Thread(target=restart)
        worker.start()
        assert entered.wait(2)
        assert fleet._memory()["committed_bytes"] == 8 * 1024**3
        with pytest.raises(RuntimeError, match="over memory budget"):
            fleet.load(assessment("other", 5))
        release.set()
        worker.join(2)
        assert not worker.is_alive()
        assert errors == []
        assert fleet._memory()["committed_bytes"] == 8 * 1024**3
    finally:
        release.set()
        if worker is not None:
            worker.join(2)
        fleet.shutdown()
        settings.update_memory(memory)


def test_startup_timeout_kills_child_process_group(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("process-group lifecycle is POSIX-specific")
    assessment = catalog.assess(MINI, Hardware("cpu", "cpu", 1000, 2000, None, frozenset()))
    pid_file = tmp_path / "grandchild.pid"
    code = (
        "import subprocess,sys,time; "
        f"p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        f"open({str(pid_file)!r},'w').write(str(p.pid)); time.sleep(60)"
    )
    runner = Runner(models_dir_fn=lambda: tmp_path)
    monkeypatch.setattr(catalog, "is_downloaded", lambda variant, cache_dir, revision=None: tmp_path)
    monkeypatch.setattr(runner, "_build_command", lambda *args: [sys.executable, "-c", code])
    monkeypatch.setattr("basal_ui.fleet.START_TIMEOUT_S", 0.5)
    runner.load(assessment)
    wait_for(lambda: runner.status()["state"] == "error", timeout=5)
    assert pid_file.exists()
    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("grandchild process survived startup timeout")


def test_runner_detached_stdin_and_fatal_startup_log(tmp_path):
    if os.name != "posix":
        pytest.skip("closing the launcher stdin requires POSIX")
    child = (
        "import sys; assert sys.stdin.read() == ''; "
        "print('Fatal Python error: init_sys_streams', file=sys.stderr); "
        "print('OSError: [Errno 9] Bad file descriptor', file=sys.stderr); "
        "print('<no Python frame>', file=sys.stderr); sys.exit(1)"
    )
    launcher = f"""
import json, os, sys, time
from types import SimpleNamespace
from basal_ui import catalog
from basal_ui.fleet import Runner
os.close(0)
catalog.is_downloaded = lambda *args, **kwargs: {str(tmp_path)!r}
runner = Runner(models_dir_fn=lambda: {str(tmp_path)!r})
runner._build_command = lambda *args: [sys.executable, '-c', {child!r}]
assessment = SimpleNamespace(variant=SimpleNamespace(id='synthetic', repo='synthetic', weights_bytes=0),
                             mode='eager', est_memory_bytes=0)
runner.load(assessment)
deadline = time.monotonic() + 5
while runner.status()['state'] != 'error' and time.monotonic() < deadline:
    time.sleep(0.01)
print(json.dumps({{'status': runner.status(), 'log': runner.log.text()}}))
"""
    result = subprocess.run([sys.executable, "-c", launcher], capture_output=True, text=True, timeout=30, check=True)
    data = json.loads(result.stdout)
    assert data["status"]["state"] == "error"
    assert "OSError: [Errno 9] Bad file descriptor" in data["status"]["error"]
    assert data["log"].endswith("<no Python frame>")


def test_runner_exit_excerpt_is_bounded_without_truncating_log():
    runner = Runner()
    runner.log.append("x" * 3000)
    runner.log.append("OSError: [Errno 9] Bad file descriptor")
    runner.log.append("<no Python frame>")
    error = runner._exit_error(SimpleNamespace(returncode=1), None)
    assert len(error) < 2100 and "OSError: [Errno 9] Bad file descriptor" in error
    assert runner.log.text().startswith("x" * 3000)


@pytest.mark.parametrize("later_exit", [False, True])
def test_runner_exit_waits_for_log_reader(tmp_path, monkeypatch, later_exit):
    runner = Runner(models_dir_fn=lambda: tmp_path)
    assessment = catalog.assess(MINI, HW)
    release = tmp_path / "exit"
    code = (
        "import pathlib,sys,time; "
        + (f"p=pathlib.Path({str(release)!r}); \nwhile not p.exists(): time.sleep(0.01)\n" if later_exit else "")
        + "print('OSError: [Errno 9] Bad file descriptor', file=sys.stderr); "
        "print('<no Python frame>', file=sys.stderr); sys.exit(1)"
    )
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(runner, "_build_command", lambda *args: [sys.executable, "-c", code])
    read = runner._read_logs
    entered, unblock = threading.Event(), threading.Event()

    def delayed_read(proc):
        entered.set()
        assert unblock.wait(5)
        read(proc)

    monkeypatch.setattr(runner, "_read_logs", delayed_read)
    if later_exit:
        monkeypatch.setattr(
            "basal_ui.fleet.httpx.get",
            lambda *args, **kwargs: httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", args[0])),
        )
        monkeypatch.setattr(runner, "_models_entry", lambda media, base_url=None: (None, []))
    try:
        runner.load(assessment)
        assert entered.wait(2)
        if later_exit:
            wait_for(lambda: runner.status()["state"] == "ready")
            release.touch()
        wait_for(lambda: runner.process is not None and runner.process.poll() is not None)
        timer = threading.Timer(0.1, unblock.set)
        timer.start()
        wait_for(lambda: runner.status()["state"] == "error")
        timer.join()
        error = runner.status()["error"]
        assert "OSError: [Errno 9] Bad file descriptor" in error
        assert "<no Python frame>" in runner.log.text()
        assert len(error) < 2100
    finally:
        unblock.set()
        runner.unload()


def test_api_serve_settings_and_key_routes(tmp_path):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/serve").json()["settings"]["enabled"] is False
        assert client.put("/api/serve", json={"enabled": True, "port": 8123}).json()["settings"]["port"] == 8123
        key = client.post("/api/serve/keys", json={"name": "laptop"})
        assert key.status_code == 201 and key.json()["key"].startswith("bsl_")
        assert client.delete("/api/serve/keys/laptop").json() == {"deleted": "laptop"}
        assert client.put("/api/serve", json={"port": 80}).status_code == 400


def test_runner_command_is_private_on_loopback_with_model_name(tmp_path):
    model = Variant("model-id", "Remek/basal-2.0-mini", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
    runner = Runner(settings_mod=settings, platform_fn=lambda: "cpu")
    assessment = SimpleNamespace(variant=model, mode="vllm")
    settings.update_serve(
        {
            "enabled": True,
            "host": "0.0.0.0",
            "port": 8123,
            "require_key": False,
            "cors_origins": ["https://example.com"],
            "max_len": 8192,
            "log_decisions": str(tmp_path / "decisions.jsonl"),
        }
    )
    command = runner._build_command(model, tmp_path, assessment, False, 43217, settings.serve_settings())
    assert command[command.index("--name") + 1] == model.id
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "43217"
    assert "--api-keys" not in command  # the API server checks keys; a stock basal-serve child takes none
    assert command[command.index("--log-decisions") + 1] == str(tmp_path / "decisions.jsonl")
    assert command[command.index("--max-len") + 1] == "8192"
    assert not {"--cors-origins", "--mcp"} & set(command)
    assessment.mode = "eager"
    assert "--max-len" not in runner._build_command(model, tmp_path, assessment, False, 1, settings.serve_settings())


def test_runner_keeps_the_thinking_vllm_log_out_of_the_working_directory(tmp_path):
    model = Variant("big", "Remek/basal-2.0-4.5B", "basal-2.0", "4.5B", "bf16", "bf16", None, 100, False)
    runner = Runner(settings_mod=settings, platform_fn=lambda: "cuda")
    assessment = SimpleNamespace(variant=model, mode="fast")

    def think_log(**options):
        command = runner._build_command(
            model, tmp_path, assessment, False, 1, settings.serve_settings(), options=options, temporary=False
        )
        flags = [command[i + 1] for i, flag in enumerate(command) if flag == "--think-log"]
        return flags[-1] if flags else None  # basal-serve's argparse keeps the last value

    assert think_log() is None
    default = think_log(think=True)
    assert default == str(settings.logs_dir() / "big-basal-think-vllm.log") and Path(default).parent.is_dir()
    assert think_log(think=True, think_log="mine.log") == str(settings.logs_dir() / "big-mine.log")
    assert think_log(think=True, think_log=str(tmp_path / "abs.log")) == str(tmp_path / "abs.log")


def test_real_subprocess_answers_through_the_playground_and_records_the_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "is_downloaded", lambda variant, cache_dir, revision=None: tmp_path)
    app, fleet = app_for(tmp_path, [MINI])
    code = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body=b''):
        self.send_response(status); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.reply(200, b'{"status":"ok"}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))  # read first: replying early resets
        answer = {'type': 'choice', 'choice': 'a', 'confidence': 0.75}
        self.reply(200, json.dumps({'received': body, 'answers': {'q': answer},
                                     'usage': {'input_tokens': 12}}).encode())
    def log_message(self, *args): pass
print('child up', flush=True)
HTTPServer(('127.0.0.1', int(__import__('sys').argv[1])), Handler).serve_forever()
"""
    monkeypatch.setattr(
        Runner,
        "_build_command",
        lambda self, v, path, assessment, media, port, serve, calibration, *args: [
            sys.executable,
            "-c",
            code,
            str(port),
        ],
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/load", json={"id": MINI.id}).status_code == 202
        deadline = time.monotonic() + 30  # a cold interpreter start on a CI runner
        while states(client)["mini"] not in ("ready", "error") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert states(client) == {"mini": "ready"}, (
            client.get("/api/status").json()["models"],
            client.get("/api/logs", params={"source": "mini"}).json(),
        )
        runner = fleet.runners["mini"]
        assert httpx.get(runner.base_url + "/health").status_code == 200
        body = {
            "state": "hello",
            "questions": {"q": {"type": "choice", "instructions": "?", "criteria": ["a", "b"]}},
            "media": [{"type": "image", "data": "aGVsbG8="}],
        }
        assert client.post("/api/decide", json={"model": "mini", **body}).json()["received"] == body

        items = client.get("/api/history").json()["items"]
        assert [(i["model"], i["source"], i["state_preview"]) for i in items] == [("mini", "playground", "hello")]
        assert items[0]["answers"] == {"q": {"type": "choice", "best": "a", "confidence": 0.75}}
        record = client.get(f"/api/history/{items[0]['id']}").json()
        assert record["request"] == {"model": "mini", **body, "media": [{"type": "image", "data": "<8 bytes>"}]}
        assert record["replay_error"] and record["replay_request"] is None
        assert client.get("/api/history/h_missing").status_code == 404
        stats = client.get("/api/stats").json()["models"]["mini"]
        assert (stats["requests"], stats["questions"], stats["input_tokens"], stats["avg_best_prob"]) == (
            1,
            1,
            12,
            0.75,
        )
        traffic_response = client.get("/api/traffic")
        assert traffic_response.status_code == 200
        traffic = traffic_response.json()
        assert traffic["scope"] == "process" and traffic["window_seconds"] == 900
        assert traffic["bucket_seconds"] == 60 and traffic["requests"] == 1
        assert [(row["endpoint"], row["method"], row["requests"]) for row in traffic["endpoints"]] == [
            ("/api/decide", "POST", 1)
        ]
        assert client.get("/api/traffic?minutes=5").status_code == 400

        logs = client.get("/api/logs", params={"source": "mini"}).json()
        assert "child up" in [line["text"] for line in logs["lines"]]
        client.post("/api/unload", json={"id": "mini"})
        assert {"id": "mini", "state": "gone"} in client.get("/api/logs").json()["sources"]
    assert [r["model"] for r in History(tmp_path / "history.jsonl").records] == ["mini"]


def test_runner_restart_required_tracks_only_child_settings():
    runner = Runner(settings_mod=settings)
    runner.state, runner.model = "ready", "Remek/basal-2.0-mini"
    runner.serve_snapshot = {"log_decisions": "", "max_len": 4096, "calibration": None}
    settings.update_serve({"enabled": True, "port": 8123, "require_key": True})  # the API server's business
    assert runner.status()["restart_required"] is False
    settings.update_serve({"max_len": 8192})
    assert runner.status()["restart_required"] is True


def test_api_serve_routes_validate_settings_and_hide_secrets(tmp_path, monkeypatch):
    from basal_ui.gateway import Gateway

    fleet = make_fleet(tmp_path)
    gateway = Gateway(fleet, settings, fleet.stats)
    app, _ = app_for(tmp_path, [], fleet=fleet, gateway=gateway)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/api/serve")
        assert response.status_code == 200
        assert response.json()["settings"]["port"] == 8000
        assert {"auto_load", "keys", "mcp_available", "mcp_hint", "lan_ip"} <= response.json().keys()
        for patch in (
            {"host": "10.0.0.1"},
            {"port": 80},
            {"port": 70000},
            {"max_len": 100},
            {"cors_origins": ["bad-origin"]},
            {"log_decisions": str(tmp_path / "missing" / "x.log")},
        ):
            assert client.put("/api/serve", json=patch).status_code == 400
        monkeypatch.setattr("basal.mcp_server.available", lambda: "install basal[mcp]")
        assert client.put("/api/serve", json={"mcp": True}).status_code == 400
        assert client.put("/api/serve", json={"enabled": True, "port": 8123}).json()["settings"]["port"] == 8123
        invalid_auto_load = client.put("/api/serve", json={"port": 9000, "auto_load": "yes"})
        assert invalid_auto_load.status_code == 400
        assert invalid_auto_load.json()["detail"] == "auto_load must be a boolean"
        assert client.get("/api/serve").json()["settings"]["port"] == 8123
        created = client.post("/api/serve/keys", json={"name": "desk"})
        assert created.status_code == 201
        secret = created.json()["key"]
        assert client.post("/api/serve/keys", json={"name": "desk"}).status_code == 400
        assert client.post("/api/serve/keys", json={"name": "!"}).status_code == 400
        listing = client.get("/api/serve").json()
        assert listing["keys"][0]["name"] == "desk"
        assert "sha256" not in str(listing) and secret not in str(listing)
        assert client.delete("/api/serve/keys/missing").status_code == 404
        key_file = settings.keys_file("a" * 64, owner=gateway.key_file_owner)
        api_keys = __import__("json").loads(key_file.read_text())["keys"]
        assert {entry["name"] for entry in api_keys} == {"desk", "basal-ui"}
        assert key_file.stat().st_mode & 0o777 == 0o600
        assert client.delete("/api/serve/keys/desk").json() == {"deleted": "desk"}
        revoked = __import__("json").loads(key_file.read_text())["keys"]
        assert [entry["name"] for entry in revoked] == ["basal-ui"]
    assert not key_file.exists()  # basal-ui removes its own key file when it exits


def test_key_routes_work_with_an_injected_gateway_without_owner_attribute(tmp_path):
    class GatewayStub:
        def start(self):
            return None

        def stop(self):
            return True

    app, _ = app_for(tmp_path, [], gateway=GatewayStub())
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        created = client.post("/api/serve/keys", json={"name": "desk"})
        assert created.status_code == 201
        assert client.delete("/api/serve/keys/desk").status_code == 200


def test_restart_requires_a_loaded_model_and_keeps_media(tmp_path, monkeypatch):
    starts = []
    monkeypatch.setattr(Runner, "_start", lambda self, assessment, gen, media=False, *_: starts.append(media))
    app, fleet = app_for(tmp_path, [OMNI], hw=Hardware("cpu", "cpu", 1024**4, None, None, frozenset({"media"})))
    settings.remember_loaded("omni", True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/restart", json={"id": "omni"}).status_code == 404
        client.post("/api/load", json={"id": "omni", "media": True})
        assert client.post("/api/restart", json={"id": "omni"}).status_code == 409  # still downloading
        fleet.runners["omni"].state = "ready"
        response = client.post("/api/restart", json={"id": "omni"})
        assert response.status_code == 202
        assert response.json()["models"][0]["media_requested"] is True
    wait_for(lambda: starts == [True, True])
    assert settings.last_models() == [{"id": "omni", "media": True}]  # a restart is no unload


def test_auto_load_loads_every_remembered_model_and_skips_unknown_ones(tmp_path, capsys, instant_start):
    settings.set_auto_load(True)
    for model_id in ("mini", "missing", "small"):
        settings.remember_loaded(model_id, False)
    app, fleet = app_for(tmp_path, [MINI, SMALL])
    with TestClient(app, base_url="http://127.0.0.1"):
        wait_for(lambda: set(fleet.loaded_ids()) == {"mini", "small"})
        events = [line["text"] for line in fleet.logs["basal-ui"].since()]
    assert "auto-load of missing skipped: model is unknown" in capsys.readouterr().err
    assert "warn auto-load of missing skipped: model is unknown" in events


def test_auto_load_waiting_on_catalog_is_cancelled_during_shutdown(tmp_path, monkeypatch):
    settings.set_auto_load(True)
    settings.remember_loaded("mini", False)
    fleet = make_fleet(tmp_path)
    loads = []
    monkeypatch.setattr(fleet, "load", lambda assessment, media=False: loads.append(assessment.variant.id))
    real_event = threading.Event
    catalog_entered, release_catalog, shutdown_started = real_event(), real_event(), real_event()
    auto_load_event = real_event()
    set_auto_load_event = auto_load_event.set
    auto_load_event.set = lambda: (shutdown_started.set(), set_auto_load_event())
    event_count = 0

    def event_factory():
        nonlocal event_count
        event_count += 1
        return auto_load_event if event_count == 1 else real_event()

    def blocked_catalog(**_):
        catalog_entered.set()
        release_catalog.wait()
        return [MINI], "test"

    monkeypatch.setattr("basal_ui.app.threading.Event", event_factory)
    app = create_app(
        catalog_fn=blocked_catalog, hardware_fn=lambda: HW, fleet=fleet, stats=fleet.stats, history=fleet.history
    )
    client = TestClient(app, base_url="http://127.0.0.1")
    client.__enter__()
    assert catalog_entered.wait(timeout=2)
    shutdown_thread = threading.Thread(target=lambda: client.__exit__(None, None, None))
    shutdown_thread.start()
    assert shutdown_started.wait(timeout=2)
    release_catalog.set()
    shutdown_thread.join(timeout=5)
    assert not shutdown_thread.is_alive()
    assert loads == []


def test_stale_overlapping_start_does_not_replace_last_ready_model(tmp_path, monkeypatch):
    import io

    runner = Runner(settings_mod=settings)
    old = SimpleNamespace(
        variant=Variant("old", "repo/old", "basal-2.0", "mini", "bf16", "bf16", None, 100, False), mode="eager"
    )
    newer = SimpleNamespace(
        variant=Variant("newer", "repo/newer", "basal-2.0", "mini", "bf16", "bf16", None, 100, False), mode="eager"
    )
    runner.gen = 1
    runner.state, runner.model = "starting", "old"
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(runner, "_build_command", lambda *args: ["fake"])

    class Process:
        def __init__(self):
            self.stdout = io.StringIO("")
            self.returncode = 0
            self.pid = 0

        def poll(self):
            return None

    monkeypatch.setattr("basal_ui.fleet.subprocess.Popen", lambda *args, **kwargs: Process())
    old_health_entered, release_old_health = threading.Event(), threading.Event()

    def healthy(*args, **kwargs):
        if threading.current_thread().name == "old-start":
            old_health_entered.set()
            release_old_health.wait()
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr("basal_ui.fleet.httpx.get", healthy)
    old_thread = threading.Thread(target=runner._start, args=(old, 1, False, tmp_path, None), name="old-start")
    old_thread.start()
    assert old_health_entered.wait(timeout=2)
    runner.gen = 2
    runner.state, runner.model = "starting", "newer"
    runner._start(newer, 2, False, tmp_path, None)
    assert [e["id"] for e in settings.last_models()] == ["newer"]
    release_old_health.set()
    old_thread.join(timeout=2)
    assert not old_thread.is_alive()
    assert [e["id"] for e in settings.last_models()] == ["newer"]


def test_load_over_the_memory_budget_is_refused_until_the_budget_allows_it(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *args: None)
    fleet = make_fleet(tmp_path, Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset()))

    def assessment(model_id):
        variant = Variant(model_id, f"repo/{model_id}", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
        return SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=10 * 1024**3)

    fleet.load(assessment("a"))
    with pytest.raises(RuntimeError) as refused:
        fleet.load(assessment("b"))
    assert str(refused.value) == (
        "over memory budget: 10.0 GiB loaded + 10.0 GiB needed > 14.0 GiB (16.0 GiB budget − "
        "2.0 GiB kept free); unload a model or raise the budget"
    )
    assert list(fleet.runners) == ["a"]
    settings.update_memory({"budget_bytes": 21 * 1024**3})
    with pytest.raises(RuntimeError, match="over memory budget"):
        fleet.load(assessment("b"))
    settings.update_memory({"reserve_bytes": 0})
    fleet.load(assessment("b"))
    memory = fleet.status()["memory"]
    assert (memory["committed_bytes"], memory["budget_bytes"], memory["over"]) == (20 * 1024**3, 21 * 1024**3, False)


def test_memory_of_an_unloading_model_stays_committed_until_its_child_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *args: None)
    fleet = make_fleet(tmp_path, Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset()))
    variant = Variant("a", "repo/a", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
    fleet.load(SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=10 * 1024**3))
    fleet.runners["a"].process = SimpleNamespace(pid=0, poll=lambda: None)
    terminating, release = threading.Event(), threading.Event()

    def slow_terminate(proc):
        terminating.set()
        release.wait()

    monkeypatch.setattr(Runner, "_terminate", staticmethod(slow_terminate))
    threading.Thread(target=fleet.unload, args=("a",), daemon=True).start()
    assert terminating.wait(2)
    assert fleet.status()["models"] == [] and fleet.status()["memory"]["committed_bytes"] == 10 * 1024**3
    with pytest.raises(RuntimeError, match="over memory budget: 10.0 GiB loaded"):
        fleet.load(SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=10 * 1024**3))
    release.set()
    wait_for(lambda: fleet.status()["memory"]["committed_bytes"] == 0)


def test_temporary_runner_memory_stays_committed_until_unload_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *args: None)
    fleet = make_fleet(tmp_path, Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset()))
    assessment = SimpleNamespace(
        variant=Variant("temp", "repo/temp", "basal-2.0", "mini", "bf16", "bf16", None, 100, False),
        mode="eager",
        est_memory_bytes=10 * 1024**3,
    )
    fleet.start_temporary("job", assessment, fleet.logs["basal-ui"])
    started, release = threading.Event(), threading.Event()

    def slow_unload(self):
        started.set()
        release.wait()

    monkeypatch.setattr(Runner, "unload", slow_unload)
    stopping = threading.Thread(target=fleet.stop_temporary, args=("job",), daemon=True)
    stopping.start()
    assert started.wait(2)
    assert fleet.status()["memory"]["committed_bytes"] == 10 * 1024**3
    other = SimpleNamespace(
        variant=Variant("other", "repo/other", "basal-2.0", "mini", "bf16", "bf16", None, 100, False),
        mode="eager",
        est_memory_bytes=10 * 1024**3,
    )
    with pytest.raises(RuntimeError, match="over memory budget"):
        fleet.load(other)
    release.set()
    stopping.join(timeout=2)
    assert not stopping.is_alive() and fleet.status()["memory"]["committed_bytes"] == 0


def test_restart_reserves_memory_until_the_replacement_load_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *args: None)
    fleet = make_fleet(tmp_path, Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset()))

    def assessment(model_id):
        variant = Variant(model_id, f"repo/{model_id}", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
        return SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=10 * 1024**3)

    fleet.load(assessment("a"))
    fleet.runners["a"].state = "ready"
    entered, release = threading.Event(), threading.Event()
    original_load = fleet.load

    def delayed_load(value, media=False, options=None, _reservation=None):
        if _reservation is not None:
            entered.set()
            release.wait()
        return original_load(value, media=media, options=options, _reservation=_reservation)

    monkeypatch.setattr(fleet, "load", delayed_load)
    errors = []

    def restart():
        try:
            fleet.restart(assessment("a"))
        except (RuntimeError, KeyError) as exc:
            errors.append(exc)

    thread = threading.Thread(target=restart, daemon=True)
    thread.start()
    assert entered.wait(2)
    with pytest.raises(RuntimeError, match="over memory budget"):
        fleet.load(assessment("b"))
    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive() and not errors and "restart:a" not in fleet.reserved


def test_a_restart_keeps_its_model_out_of_concurrent_loads_and_releases_its_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "_start", lambda *args: None)
    fleet = make_fleet(tmp_path, Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset()))

    def assessment(model_id):
        variant = Variant(model_id, f"repo/{model_id}", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)
        return SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=4 * 1024**3)

    fleet.load(assessment("a"))
    fleet.runners["a"].state = "ready"
    terminating, release = threading.Event(), threading.Event()

    def slow_terminate(proc):
        terminating.set()
        release.wait(2)

    monkeypatch.setattr(Runner, "_terminate", staticmethod(slow_terminate))
    errors = []

    def restart():
        try:
            fleet.restart(assessment("a"))
        except RuntimeError as exc:
            errors.append(exc)

    thread = threading.Thread(target=restart, daemon=True)
    thread.start()
    assert terminating.wait(2)
    with pytest.raises(RuntimeError, match="maintenance"):  # the old child is still going away
        fleet.load(assessment("a"))
    fleet.stopping = True  # the replacement load now fails
    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive() and errors
    assert fleet.reserved == {} and fleet.draining == set() and fleet.retiring == {}
    fleet.stopping = False
    fleet.load(assessment("a"))
    assert fleet.runners["a"].state == "downloading"


def test_memory_routes_validate_and_report_the_hardware_budget(tmp_path):
    app, _ = app_for(tmp_path, [], hw=Hardware("cpu", "cpu", 16 * 1024**3, None, None, frozenset(), 5))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/memory").json() == {
            "settings": {"budget_bytes": None, "reserve_bytes": 2 * 1024**3, "idle_unload_minutes": None},
            "hardware_budget_bytes": 16 * 1024**3,
            "available_bytes": 5,
        }
        assert client.put("/api/memory", json={"budget_bytes": 1024}).status_code == 400
        assert client.put("/api/memory", json={"reserve_bytes": -1}).status_code == 400
        saved = client.put(
            "/api/memory", json={"budget_bytes": 8 * 1024**3, "reserve_bytes": 0, "idle_unload_minutes": None}
        ).json()
        assert saved["settings"] == {"budget_bytes": 8 * 1024**3, "reserve_bytes": 0, "idle_unload_minutes": None}
        assert client.get("/api/status").json()["memory"]["budget_bytes"] == 8 * 1024**3


def test_rss_is_summed_per_process_group(monkeypatch):
    if os.name != "posix":
        pytest.skip("ps is POSIX-only")
    output = "  100  2048\n  100   1024\n  200 10\nbad line\n"
    monkeypatch.setattr("basal_ui.fleet.subprocess.run", lambda *a, **k: SimpleNamespace(stdout=output))
    assert rss_by_pgid() == {100: 3072 * 1024, 200: 10 * 1024}


def test_benchmark_decisions_leave_statistics_and_history_untouched(tmp_path, monkeypatch, instant_start):
    response = httpx.Response(200, json={"answers": {"q": {"type": "noul", "noul": 0.9, "confidence": 0.9}}})
    response.extensions["basal.inference"] = True
    monkeypatch.setattr(Runner, "decide", lambda self, body, path="/v1/systemone": response)
    fleet = make_fleet(tmp_path)
    fleet.load(SimpleNamespace(variant=MINI, mode="eager", est_memory_bytes=None))
    wait_for(lambda: fleet.loaded_ids() == ["mini"])
    fleet.decide("mini", {"state": "x"}, source="benchmark")
    assert fleet.stats.snapshot()["models"] == {} and fleet.history.list() == []
    assert fleet.stats.traffic_snapshot(15)["requests"] == 0
    fleet.decide("mini", {"state": "x"}, source="playground")
    assert fleet.stats.snapshot()["models"]["mini"]["requests"] == 1
    assert [(r["source"], r["answers"]["q"]["best"]) for r in fleet.history.list()] == [("playground", "true")]
    assert fleet.stats.traffic_snapshot(15)["requests"] == 1


def test_status_skips_runner_detached_during_rss_snapshot(tmp_path, instant_start, monkeypatch):
    fleet = make_fleet(tmp_path)
    fleet.load(SimpleNamespace(variant=MINI, mode="eager", est_memory_bytes=None))
    wait_for(lambda: fleet.loaded_ids() == ["mini"])
    runner = fleet.runners["mini"]
    runner.process = SimpleNamespace(pid=1, poll=lambda: None)
    entered, release = threading.Event(), threading.Event()
    result = {}

    def blocked_rss():
        entered.set()
        assert release.wait(5)
        return {}

    monkeypatch.setattr(fleet, "_rss", blocked_rss)
    thread = threading.Thread(target=lambda: result.update(fleet.status()))
    thread.start()
    try:
        assert entered.wait(5)
        with fleet.lock:
            detached, _ = fleet._detach_runner("mini")
            fleet.retiring.pop(detached, None)
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert result["models"] == []
    finally:
        release.set()
        thread.join(5)


def test_status_lists_the_requests_being_answered_per_model_until_each_returns_or_fails(
    tmp_path, monkeypatch, instant_start
):
    release, entered = threading.Event(), threading.Semaphore(0)
    response = httpx.Response(200, json={"answers": {}})

    def decide(self, body, path="/v1/systemone"):
        entered.release()
        release.wait(5)
        if body.get("fail"):
            raise httpx.ConnectError("child gone")
        return response

    monkeypatch.setattr(Runner, "decide", decide)
    fleet = make_fleet(tmp_path)
    for variant in (MINI, SMALL):
        fleet.load(SimpleNamespace(variant=variant, mode="eager", est_memory_bytes=None))
    wait_for(lambda: sorted(fleet.loaded_ids()) == ["mini", "small"])
    inflight = lambda: {m["id"]: [x["source"] for x in m["inflight"]] for m in fleet.status()["models"]}  # noqa: E731
    assert inflight() == {"mini": [], "small": []}  # idle

    def call(model, source, fail=False):
        with contextlib.suppress(httpx.HTTPError):
            fleet.decide(model, {"state": "x", "fail": fail}, source=source)

    threads = [
        threading.Thread(target=call, args=args)
        for args in (("mini", "playground"), ("mini", "api"), ("small", "mcp", True))
    ]
    for th in threads:
        th.start()
        entered.acquire(timeout=5)  # in this order: the oldest request is listed first
        time.sleep(0.01)
    assert inflight() == {"mini": ["playground", "api"], "small": ["mcp"]}
    seconds = [x["seconds"] for x in fleet.status()["models"][0]["inflight"]]
    assert seconds[0] >= seconds[1] >= 0
    release.set()
    for th in threads:
        th.join(5)
    assert inflight() == {"mini": [], "small": []}  # answered and failed requests both leave the list


def test_logs_route_lists_sources_and_reads_incrementally(tmp_path, instant_start):
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.post("/api/load", json={"id": "mini"})
        logs = client.get("/api/logs").json()
        assert logs["generation"]
        assert logs["sources"] == [{"id": "basal-ui", "state": "ui"}, {"id": "mini", "state": "ready"}]
        assert "info load requested: mini" in [line["text"] for line in logs["lines"]]
        last = logs["lines"][-1]["seq"]
        assert client.get("/api/logs", params={"after": last}).json()["lines"] == []
        old_generation = logs["generation"]
        fleet.logs["basal-ui"] = LogBuffer()
        fleet.logs["basal-ui"].append("new generation")
        restarted = client.get("/api/logs", params={"generation": old_generation, "after": last}).json()
        assert restarted["generation"] != old_generation
        assert [line["text"] for line in restarted["lines"]] == ["new generation"]
        fleet.runners["mini"].log.append("a child line")
        assert [line["text"] for line in client.get("/api/logs", params={"source": "mini"}).json()["lines"]] == [
            "a child line"
        ]
        assert client.get("/api/logs", params={"source": "nope"}).status_code == 404


def test_mutation_origin_requires_matching_scheme_host_and_port(tmp_path):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/download", json={"id": "missing"}).status_code == 400
        assert (
            client.post("/api/download", json={"id": "missing"}, headers={"Origin": "http://localhost"}).status_code
            == 400
        )
        assert (
            client.post("/api/download", json={"id": "missing"}, headers={"Origin": "http://localhost:80"}).status_code
            == 400
        )
        assert (
            client.post(
                "/api/download", json={"id": "missing"}, headers={"Origin": "http://localhost:12345"}
            ).status_code
            == 403
        )
        assert (
            client.post("/api/download", json={"id": "missing"}, headers={"Origin": "http://localhost:0"}).status_code
            == 403
        )
        assert (
            client.post("/api/download", json={"id": "missing"}, headers={"Origin": "https://localhost"}).status_code
            == 403
        )
    with TestClient(app, base_url="https://127.0.0.1") as client:
        for origin in ("https://localhost", "https://localhost:443"):
            assert client.post("/api/download", json={"id": "missing"}, headers={"Origin": origin}).status_code == 400


@pytest.mark.parametrize("origin", ["http://localhost:", "http://[::1]:"])
def test_mutation_origin_rejects_empty_port(tmp_path, origin):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/download", json={"id": "missing"}, headers={"Origin": origin})
    assert response.status_code == 403


@pytest.mark.parametrize("origin", ["http://localhost?", "http://localhost#"])
def test_mutation_origin_rejects_empty_query_and_fragment(tmp_path, origin):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/download", json={"id": "missing"}, headers={"Origin": origin})
    assert response.status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        [("Origin", "http://evil.example"), ("Origin", "http://localhost")],
        [("Origin", "http://localhost"), ("Origin", "http://evil.example")],
        [("Origin", "")],
        [("Origin", " ")],
    ],
)
def test_mutation_origin_rejects_duplicate_and_empty_headers(tmp_path, headers):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/download", json={"id": "missing"}, headers=headers)
    assert response.status_code == 403


@pytest.mark.parametrize("allowed_hosts", [("::1",), ("*",)])
def test_ipv6_loopback_host_is_allowed_explicitly_and_by_wildcard(tmp_path, allowed_hosts):
    app, _ = app_for(tmp_path, [], allowed_hosts=allowed_hosts)
    with TestClient(app, base_url="http://[::1]:7860") as client:
        assert client.get("/api/status").status_code == 200
        assert client.post("/api/unload", headers={"Origin": "http://[::1]:7860"}).status_code == 200


def test_noncanonical_ipv6_allowlist_matches_canonical_host_and_origin(tmp_path):
    app, _ = app_for(tmp_path, [], allowed_hosts=("2001:0db8::1",))
    with TestClient(app, base_url="http://[2001:db8::1]:7860") as client:
        assert client.get("/api/status").status_code == 200
        assert client.post("/api/unload", headers={"Origin": "http://[2001:db8::1]:7860"}).status_code == 200


def test_wildcard_hosts_keep_same_origin_csrf_protection(tmp_path):
    app, _ = app_for(tmp_path, [], allowed_hosts=["*"])
    with TestClient(app, base_url="http://192.0.2.10:7860") as client:
        rejected = client.post("/api/unload", headers={"Origin": "http://evil.example:7860"})
        assert rejected.status_code == 403
        accepted = client.post("/api/unload", headers={"Origin": "http://192.0.2.10:7860"})
        assert accepted.status_code == 200


def test_host_validation_precedes_engine_installation_guard(tmp_path, monkeypatch):
    app, _ = app_for(tmp_path, [])
    monkeypatch.setattr(app.state.addons, "busy", lambda: True)
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        refused = client.post("/api/load", json={"id": "missing"}, headers={"Host": "evil.example"})
        assert refused.status_code == 400
        busy = client.post("/api/load", json={"id": "missing"})
        assert busy.status_code == 409


def test_shutdown_waits_for_gateway_drain_before_shared_state_teardown(tmp_path, monkeypatch):
    order = []

    class GatewayStub:
        attempts = 0

        def start(self):
            return None

        def stop(self):
            self.attempts += 1
            order.append("gateway")
            return self.attempts > 1

    fleet = make_fleet(tmp_path)
    gateway = GatewayStub()
    fleet.shutdown = lambda: order.append("fleet")
    fleet.stats.close = lambda: order.append("stats")
    monkeypatch.setattr(settings, "remove_keys_file", lambda: order.append("keys"))
    app = create_app(
        catalog_fn=lambda **_: ([], "test"),
        hardware_fn=lambda: HW,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
        gateway=gateway,
    )
    with TestClient(app, base_url="http://127.0.0.1"):
        pass
    assert order == ["gateway", "gateway", "fleet", "stats", "keys"]


def test_presets_validate_and_strip_request_model(tmp_path):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/presets").json() == {"load": {}, "request": {}}
        result = client.put("/api/presets", json={"kind": "load", "name": "cpu", "value": {"mode": "eager"}})
        assert result.status_code == 200 and result.json()["load"]["cpu"] == {"mode": "eager"}  # the non-default ones
        from basal_ui import engine

        if "--reread" in engine.serve_flags():
            values = {"reread": 0.7, "reread_image": 280, "order_average": 3, "prepared": "off"}
            saved = client.put("/api/presets", json={"kind": "load", "name": "new", "value": values})
            assert saved.json()["load"]["new"] == values
            assert client.get("/api/presets").json()["load"]["new"] == values
        result = client.put(
            "/api/presets", json={"kind": "load", "name": "old", "value": {"long_lane": True, "soam": False}}
        )
        assert result.status_code == 200 and result.json()["load"]["old"] == {"long_lane": "on", "soam": "off"}
        result = client.put(
            "/api/presets",
            json={
                "kind": "request",
                "name": "hello",
                "value": {"model": "ignored", "questions": {"q": {"type": "choice"}}},
            },
        )
        assert result.json()["request"]["hello"] == {"questions": {"q": {"type": "choice"}}}
        assert (
            client.put("/api/presets", json={"kind": "load", "name": "bad", "value": {"unknown": 1}}).status_code == 400
        )
        assert (
            client.put("/api/presets", json={"kind": "request", "name": "bad", "value": {"questions": {}}}).status_code
            == 400
        )
        assert client.put("/api/presets", json={"kind": "load", "name": ".hidden", "value": {}}).status_code == 400


def test_model_card_reports_downloaded_local_data_and_unknown_directory(tmp_path, monkeypatch):
    community = Variant(
        "community",
        "pawelkiszczak/basal-2.0-mini",
        "basal-2.0",
        "mini",
        "bf16",
        "bf16",
        None,
        123,
        False,
        (),
        "pawelkiszczak",
    )
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "README.md").write_text("Local model card")
    (snapshot / "basal.json").write_text('{"prompt": 2}')
    checks, modes, urls = [], [], []

    def is_downloaded(variant, cache, revision=None):
        checks.append((variant.id, revision))
        return snapshot if variant.id == community.id else None

    monkeypatch.setattr(catalog, "is_downloaded", is_downloaded)
    monkeypatch.setattr(
        calibration, "shipped_file", lambda local_dir, mode, *context: modes.append(mode) or snapshot / "none"
    )
    fp8 = {"quantization_config": {"quant_algo": "FP8", "quant_method": "modelopt", "producer": {"version": "0.47.0"}}}
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **k: (
            urls.append(url) or (httpx.Response(200, json=fp8) if url.endswith("config.json") else httpx.Response(404))
        ),
    )
    app, _ = app_for(tmp_path, [community, MINI])
    settings.set_load_options("community", {"mode": "mlx-q8", "revision": "abc"})
    settings.set_load_options("mini", {"revision": "refs/pr/2"})
    with TestClient(app, base_url="http://127.0.0.1") as client:
        card = client.get("/api/models/card", params={"id": "community"}).json()
        missing = client.get("/api/models/card", params={"id": "mini"}).json()
    assert card["downloaded"] and card["local_dir"] == str(snapshot)
    assert card["author"] == "pawelkiszczak" and card["community"] is True
    assert card["basal_json"] == {"prompt": 2} and card["readme"] == "Local model card"
    assert missing["downloaded"] is False and missing["local_dir"] is None and missing["basal_json"] is None
    assert checks == [("community", "abc"), ("mini", "refs/pr/2")]  # the snapshot of the served revision
    assert modes == ["mlx-q8"]  # the calibration file of the served mode, not the default one
    assert card["quantisation"] == {"scheme": "bf16", "description": None, "engine": None}
    assert missing["quantisation"]["scheme"] == "FP8 (modelopt 0.47.0)"
    hub = "https://huggingface.co/Remek/basal-2.0-mini/raw/refs/pr/2"
    assert urls == [f"{hub}/README.md", f"{hub}/basal.json", f"{hub}/config.json"]


def test_catalog_rows_carry_the_saved_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "downloaded_bytes", lambda variant, cache_dir: None)
    app, _ = app_for(tmp_path, [MINI, SMALL])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert (
            client.put("/api/models/options", json={"id": "mini", "options": {"revision": " abc "}}).status_code == 200
        )
        rows = {m["id"]: m for m in client.get("/api/models").json()["models"]}
    assert rows["mini"]["revision"] == "abc" and rows["small"]["revision"] is None


def test_revision_reaches_cached_check_and_download_but_not_child_flags(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        catalog, "is_downloaded", lambda variant, cache_dir, revision=None: calls.append(("check", revision)) or None
    )

    class Finished:
        @staticmethod
        def is_alive():
            return False

    class Downloads:
        @staticmethod
        def start(variant, cache_dir, revision=None):
            calls.append(("download", revision))
            return {"thread": Finished(), "error": None, "path": tmp_path}

    runner = Runner(models_dir_fn=lambda: tmp_path, platform_fn=lambda: "cpu", downloads=Downloads())
    assessment = catalog.assess(MINI, HW)
    runner.options = {"revision": "refs/pr/5"}
    runner._build_command = lambda *args: ["fake"]
    runner._models_entry = lambda media, base_url=None: (None, [])
    monkeypatch.setattr(
        "basal_ui.fleet.subprocess.Popen",
        lambda *args, **kwargs: SimpleNamespace(
            stdout=__import__("io").StringIO(), poll=lambda: None, returncode=None, pid=0
        ),
    )
    monkeypatch.setattr("basal_ui.fleet.httpx.get", lambda *args, **kwargs: SimpleNamespace(status_code=200))
    runner._start(assessment, runner.gen, cache_dir=tmp_path)
    assert calls == [("check", "refs/pr/5"), ("download", "refs/pr/5")]
    del runner._build_command
    command = runner._build_command(MINI, tmp_path, assessment, False, 1, settings.serve_settings())
    assert "--revision" not in command


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("case", ["defaults", "selected", "override"])
def test_loaded_model_metadata_preserves_child_values_and_fills_missing_values(tmp_path, monkeypatch, native, case):
    native_context = {"limit": None, "overflow": "native", "truncate_head": 0.7}
    native_certified = {"0.01": {"choice": 0.99}}
    entry = {"name": MINI.id}
    if native:
        entry.update(context=native_context, certified=native_certified)
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(calibration, "served_certified", lambda *args: {"0.05": {"choice": 0.8}})
    monkeypatch.setattr(
        "basal_ui.fleet.subprocess.Popen",
        lambda *args, **kwargs: SimpleNamespace(stdout=__import__("io").StringIO(), poll=lambda: None, pid=0),
    )
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda url, **kwargs: httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", url)),
    )
    runner = Runner(models_dir_fn=lambda: tmp_path, platform_fn=lambda: "cpu")
    runner.model = MINI.id
    if case != "defaults":
        runner.options = {"context_overflow": "refuse", "truncate_head": 0.2}
    if case == "override":
        runner.extra_args = ("--context-overflow", "truncate", "--truncate-head", "0.8")
    runner._models_entry = lambda media, base_url=None: (entry, [])
    runner._start(catalog.assess(MINI, HW), runner.gen, cache_dir=tmp_path, serve=settings.serve_settings())
    fleet = make_fleet(tmp_path)
    fleet.runners[MINI.id] = runner
    from basal_ui.gateway import build_app

    with TestClient(build_app(fleet, fleet.stats), base_url="http://127.0.0.1") as client:
        result = client.get("/v1/models").json()["models"][0]
    expected = {
        "defaults": {"limit": None, "overflow": "truncate", "truncate_head": 1 / 3},
        "selected": {"limit": None, "overflow": "refuse", "truncate_head": 0.2},
        "override": {"limit": None, "overflow": "truncate", "truncate_head": 0.8},
    }
    assert result["context"] == (native_context if native else expected[case])
    assert result["certified"] == (native_certified if native else {"0.05": {"choice": 0.8}})


@pytest.mark.parametrize(("port", "capability"), [("FP8", (8, 0)), ("NVFP4", (9, 0))])
def test_backend_selection_cannot_bypass_checkpoint_hardware_requirements(tmp_path, monkeypatch, port, capability):
    monkeypatch.setattr("basal_ui.backends.sys.platform", "linux")
    checkpoint = Variant(
        "quantized", f"Remek/basal-2.0-mini-{port}", "basal-2.0", "mini", port, port, None, 2 * 1024**3, False
    )
    device = Hardware(
        "cuda",
        "NVIDIA",
        80 * 1024**3,
        80 * 1024**3,
        capability,
        frozenset({"cuda", "vllm", "sglang"}),
        available_bytes=70 * 1024**3,
    )
    app, _ = app_for(tmp_path, [checkpoint], hw=device)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for backend in ("automatic", "torch", "vllm", "sglang"):
            response = client.get("/api/models", params={"backend": backend})
            assert response.status_code == 200
            assert response.json()["models"][0]["runnable"] is False
            assert response.json()["suggestions"] == []
        modes = client.get("/api/models/options", params={"id": "quantized"}).json()["modes"]
        assert not any(mode["available"] for mode in modes if mode["mode"] not in ("ollama", "llamacpp"))


def test_idle_unload_lifecycle(tmp_path, monkeypatch, instant_start):
    app, fleet = app_for(tmp_path, [MINI])
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda *a, **k: httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert fleet.idle_thread.is_alive()
        assert client.get("/api/memory").json()["settings"]["idle_unload_minutes"] is None
        assert client.put("/api/memory", json={"idle_unload_minutes": 1}).status_code == 200
        assert client.post("/api/load", json={"id": "mini"}).status_code == 202
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        assert client.put("/api/memory", json={"idle_unload_minutes": 0}).status_code == 400
        assert client.put("/api/memory", json={"idle_unload_minutes": None}).status_code == 200
        fleet.unload_idle(max(runner.last_used, fleet.idle_settings_changed) + 61)
        assert "mini" in states(client)
        assert client.put("/api/memory", json={"idle_unload_minutes": 1}).status_code == 200
        with fleet.lease("mini"):
            fleet.unload_idle(max(runner.last_used, fleet.idle_settings_changed) + 61)
            assert "mini" in states(client)
        from basal_ui.fleet import CascadeRunner

        route = CascadeRunner(
            {"name": "route", "kind": "escalate", "levels": [{"model": "mini"}]}, settings, fleet.event
        )
        route.state = "ready"
        fleet.runners["route"] = route
        with fleet.lease("route"):
            fleet.unload_idle(max(runner.last_used, fleet.idle_settings_changed) + 61)
            assert {"mini", "route"} <= states(client).keys()
        fleet.unload_idle(max(runner.last_used, fleet.idle_settings_changed) + 61)
        assert "mini" not in states(client) and "route" not in states(client)
        assert "cascade route stopped because member mini was unloaded" in fleet.logs["basal-ui"].text()
        assert client.get("/api/status").json()["idle_unloads"]["mini"]["code"] == "idle_unload"
        assert settings.last_models()[0]["id"] == "mini"
        assert "unloaded after 1 idle minutes" in fleet.logs["mini"].text()
        settings.set_auto_load(True)
    assert not fleet.idle_thread.is_alive()
    restarted, new_fleet = app_for(tmp_path, [MINI])
    with TestClient(restarted, base_url="http://127.0.0.1") as client:
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = new_fleet.runners["mini"]
        runner.base_url = "http://localhost"
        new_fleet.unload_idle(runner.last_used + 60)
        assert "mini" in client.get("/api/status").json()["idle_unloads"]
        assert client.post("/api/load", json={"id": "mini"}).status_code == 202
        wait_for(lambda: states(client).get("mini") == "ready")
        assert "mini" not in client.get("/api/status").json()["idle_unloads"]


def test_idle_unload_rechecks_health_and_timeout(tmp_path, monkeypatch, instant_start):
    app, fleet = app_for(tmp_path, [MINI])
    health = {"status": "ok", "running": 1, "queued": 0}

    def get_health(*args, **kwargs):
        return httpx.Response(200, json=health, request=httpx.Request("GET", "http://localhost/health"))

    monkeypatch.setattr("basal_ui.fleet.httpx.get", get_health)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        now = max(runner.last_used, fleet.idle_settings_changed) + 61
        last_used = runner.last_used
        client.get("/api/status")
        assert runner.last_used == last_used
        for state, temporary in (("starting", False), ("downloading", False), ("ready", True)):
            runner.state, runner.temporary = state, temporary
            fleet.unload_idle(now)
            assert fleet.runners["mini"] is runner
        runner.state, runner.temporary = "ready", False
        for counters in ({"running": 1, "queued": 0}, {"running": 0, "queued": 1}, {"running": None, "queued": 0}):
            health.update(counters)
            fleet.unload_idle(now)
            assert "mini" in states(client)
        health.update(running=0, queued=0)

        def disable_during_health(*args, **kwargs):
            client.put("/api/memory", json={"idle_unload_minutes": None})
            return get_health()

        monkeypatch.setattr("basal_ui.fleet.httpx.get", disable_during_health)
        fleet.unload_idle(now)
        assert "mini" in states(client)


def test_idle_timeout_changes_restart_countdown(tmp_path, monkeypatch, instant_start):
    app, fleet = app_for(tmp_path, [MINI])
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda *a, **k: httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        runner.last_used -= 600
        for minutes in (3, 1):
            assert client.put("/api/memory", json={"idle_unload_minutes": minutes}).status_code == 200
            deadline = fleet.idle_settings_changed + minutes * 60
            fleet.unload_idle(deadline - 0.001)
            assert "mini" in states(client)
        fleet.unload_idle(deadline)
        assert "mini" not in states(client)


@pytest.mark.parametrize("latest", ["last_used", "settings"])
def test_idle_unload_at_float_deadline(tmp_path, monkeypatch, instant_start, latest):
    app, fleet = app_for(tmp_path, [MINI])
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda *a, **k: httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        start = math.nextafter(32.0, math.inf)
        runner.last_used = start if latest == "last_used" else 0.0
        fleet.idle_settings_changed = start if latest == "settings" else 0.0
        deadline = start + 60
        fleet.unload_idle(math.nextafter(deadline, -math.inf))
        assert "mini" in states(client)
        fleet.unload_idle(deadline)
        assert "mini" not in states(client)


def test_idle_unload_releases_fleet_lock_while_terminating(tmp_path, monkeypatch, instant_start):
    app, fleet = app_for(tmp_path, [MINI])
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda *a, **k: httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    )
    entered, release = threading.Event(), threading.Event()

    def terminate(proc):
        entered.set()
        assert release.wait(5)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        runner.est_memory_bytes = 123
        monkeypatch.setattr(Runner, "_terminate", staticmethod(terminate))
        worker = threading.Thread(target=fleet.unload_idle, args=(fleet.idle_settings_changed + 60,))
        worker.start()
        try:
            assert entered.wait(3)
            assert fleet.lock.acquire(timeout=1)
            try:
                assert "mini" not in fleet.runners
                assert fleet.retiring[runner] == 123
            finally:
                fleet.lock.release()
            with pytest.raises(KeyError), fleet.lease("mini"):
                pass
        finally:
            release.set()
            worker.join(5)
        assert not worker.is_alive()
        assert runner not in fleet.retiring


def test_idle_unload_revalidates_activity_replacement_and_shutdown(tmp_path, monkeypatch, instant_start):
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url, runner.health_polling = "http://localhost", True
        deadline = max(runner.last_used, fleet.idle_settings_changed) + 60
        good = httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        )
        monkeypatch.setattr(Runner, "decide", lambda *args, **kwargs: httpx.Response(200, json={"answers": {}}))

        def activity(*args, **kwargs):
            assert client.post("/api/decide", json={"model": "mini", "state": "x", "questions": {}}).status_code == 200
            return good

        monkeypatch.setattr("basal_ui.fleet.httpx.get", activity)
        fleet.unload_idle(deadline)
        assert fleet.runners["mini"] is runner
        runner.last_used = deadline - 60

        def replace(*args, **kwargs):
            fleet.unload("mini", forget=False)
            client.post("/api/load", json={"id": "mini"})
            wait_for(lambda: fleet.runners["mini"].state == "ready")
            return good

        monkeypatch.setattr("basal_ui.fleet.httpx.get", replace)
        fleet.unload_idle(deadline)
        replacement = fleet.runners["mini"]
        assert replacement is not runner
        assert "mini" not in client.get("/api/status").json()["idle_unloads"]
        replacement.base_url, replacement.health_polling = "http://localhost", True

        def stop(*args, **kwargs):
            fleet.stop_idle_timer()
            return good

        monkeypatch.setattr("basal_ui.fleet.httpx.get", stop)
        fleet.unload_idle(max(replacement.last_used, fleet.idle_settings_changed) + 60)
        assert fleet.runners["mini"] is replacement


def test_idle_unload_long_job_and_max_timeout(tmp_path, monkeypatch, instant_start):
    app, fleet = app_for(tmp_path, [MINI])
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda *a, **k: httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"

        def run_tool(_job, _module, _args):
            entered.set()
            assert release.wait(5)
            return {"completed": 1}

        monkeypatch.setattr("basal_ui.batch.run_tool", run_tool)
        source = tmp_path / "batch.jsonl"
        source.write_text('{"state":"x","questions":{}}\n')
        assert client.post("/api/batch", json={"id": "mini", "input": str(source)}).status_code == 202
        try:
            assert entered.wait(3)
            fleet.unload_idle(max(runner.last_used, fleet.idle_settings_changed) + 600)
            assert "mini" in fleet.runners
        finally:
            release.set()
            fleet.jobs.get("batch").thread.join(5)
        assert not fleet.jobs.get("batch").thread.is_alive()
        fleet.unload_idle(runner.last_used + 59)
        assert "mini" in fleet.runners
        assert client.put("/api/memory", json={"idle_unload_minutes": 2**53 - 1}).status_code == 200
        fleet.unload_idle(time.monotonic() + 60)
        assert "mini" in fleet.runners
        assert fleet.idle_thread.is_alive()


def test_idle_unload_decision_error_and_existing_unloaded_errors(tmp_path, monkeypatch, instant_start):
    from basal_ui.gateway import build_app

    app, fleet = app_for(tmp_path, [MINI])
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda *a, **k: httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        runner.last_used -= 120
        monkeypatch.setattr(Runner, "decide", lambda *a, **k: httpx.Response(422, json={"error": "bad"}))
        assert client.post("/api/decide", json={"model": "mini", "state": "x", "questions": {}}).status_code == 422
        fleet.unload_idle(runner.last_used + 59)
        assert "mini" in fleet.runners
        fleet.unload_idle(runner.last_used + 60)
        assert client.post("/api/decide", json={"model": "mini", "state": "x", "questions": {}}).status_code == 404
        with TestClient(build_app(fleet, fleet.stats), base_url="http://127.0.0.1") as gateway:
            response = gateway.post("/v1/systemone", json={"model": "mini", "state": "x", "questions": {}})
            assert response.status_code == 404 and response.json()["code"] == "MODEL_NOT_FOUND"


@pytest.mark.parametrize(
    "health",
    [
        {"status": "ok", "running": 0, "queued": 1},
        {"status": "ok", "running": 1, "queued": 0},
        {"status": "ok", "running": False, "queued": 0},
        {"status": "ok", "running": 0},
        {"status": "error", "running": 0, "queued": 0},
        [],
        None,
    ],
)
def test_idle_unload_unknown_or_busy_health_is_safe(tmp_path, monkeypatch, instant_start, health):
    app, fleet = app_for(tmp_path, [MINI])

    def get_health(*args, **kwargs):
        if health is None:
            raise httpx.ConnectError("unavailable")
        return httpx.Response(200, json=health, request=httpx.Request("GET", "http://localhost/health"))

    monkeypatch.setattr("basal_ui.fleet.httpx.get", get_health)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        fleet.unload_idle(max(runner.last_used, fleet.idle_settings_changed) + 60)
        assert fleet.runners["mini"] is runner


def test_api_errors_and_forwarding_failure_reset_idle_countdown(tmp_path, monkeypatch, instant_start):
    from basal_ui.gateway import build_app

    app, fleet = app_for(tmp_path, [MINI])
    monkeypatch.setattr(
        "basal_ui.fleet.httpx.get",
        lambda *a, **k: httpx.Response(
            200,
            json={"status": "ok", "running": 0, "queued": 0},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    )

    async def answer(self, client, body, path):
        if body["state"] == "failure":
            raise httpx.ConnectError("failed")
        return httpx.Response(500, json={"error": "failed"})

    monkeypatch.setattr(Runner, "adecide", answer)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.put("/api/memory", json={"idle_unload_minutes": 1})
        client.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client).get("mini") == "ready")
        runner = fleet.runners["mini"]
        runner.base_url = "http://localhost"
        with TestClient(build_app(fleet, fleet.stats), base_url="http://127.0.0.1") as gateway:
            for state, status in (("error", 500), ("failure", 502)):
                runner.last_used -= 120
                response = gateway.post("/v1/systemone", json={"model": "mini", "state": state, "questions": {}})
                assert response.status_code == status
                fleet.unload_idle(runner.last_used + 59)
                assert "mini" in fleet.runners


def test_idle_timeout_safe_integer_api_round_trip_and_rejection(tmp_path):
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        maximum = 2**53 - 1
        assert client.put("/api/memory", json={"idle_unload_minutes": maximum}).status_code == 200
        assert client.put("/api/memory", json={"reserve_bytes": 0}).json()["settings"]["idle_unload_minutes"] == maximum
        before = (tmp_path / "settings.json").read_bytes()
        for value in (2**53, 10**309, -1, 0, 1.5, "1", True):
            response = client.put("/api/memory", json={"idle_unload_minutes": value})
            assert response.status_code == 400 and "idle_unload_minutes" in response.json()["detail"]
            assert (tmp_path / "settings.json").read_bytes() == before
        assert client.get("/api/memory").json()["settings"]["idle_unload_minutes"] == maximum


def test_shared_idle_revision_restarts_countdown_and_invalidates_probe(tmp_path, monkeypatch, instant_start):
    app_a, fleet_a = app_for(tmp_path, [MINI])
    app_b, fleet_b = app_for(tmp_path, [MINI])
    request = httpx.Request("GET", "http://localhost/health")
    good = httpx.Response(200, json={"status": "ok", "running": 0, "queued": 0}, request=request)
    with (
        TestClient(app_a, base_url="http://127.0.0.1") as client_a,
        TestClient(app_b, base_url="http://127.0.0.1") as client_b,
    ):
        client_b.post("/api/load", json={"id": "mini"})
        wait_for(lambda: states(client_b).get("mini") == "ready")
        runner = fleet_b.runners["mini"]
        runner.base_url, runner.health_polling = "http://localhost", True
        runner.last_used -= 600
        assert client_a.put("/api/memory", json={"idle_unload_minutes": 2}).status_code == 200
        monkeypatch.setattr("basal_ui.fleet.httpx.get", lambda *args, **kwargs: good)
        fleet_b.unload_idle(time.monotonic())
        assert fleet_b.runners["mini"] is runner
        changed = fleet_b.idle_settings_changed
        revision = fleet_b.idle_settings_generation
        assert revision == fleet_a.idle_settings_generation
        assert client_a.put("/api/memory", json={"reserve_bytes": 0}).status_code == 200
        assert client_a.put("/api/memory", json={"idle_unload_minutes": 2}).status_code == 200
        fleet_b.refresh_idle_settings()
        assert (fleet_b.idle_settings_generation, fleet_b.idle_settings_changed) == (revision, changed)

        def change_and_revert(*args, **kwargs):
            code = "from basal_ui import settings; settings.update_memory({'idle_unload_minutes': 3}); settings.update_memory({'idle_unload_minutes': 2})"
            subprocess.run([sys.executable, "-c", code], check=True, timeout=15, env=os.environ.copy())
            return good

        monkeypatch.setattr("basal_ui.fleet.httpx.get", change_and_revert)
        fleet_b.unload_idle(changed + 120)
        assert fleet_b.runners["mini"] is runner
        assert fleet_b.idle_settings_generation == revision + 2
        assert fleet_b.idle_settings_changed >= changed
        monkeypatch.setattr("basal_ui.fleet.httpx.get", lambda *args, **kwargs: good)
        deadline = fleet_b.idle_settings_changed + 120
        fleet_b.unload_idle(math.nextafter(deadline, -math.inf))
        assert fleet_b.runners["mini"] is runner
        fleet_b.unload_idle(deadline)
        assert "mini" not in fleet_b.runners


def test_gateway_start_failure_leaves_no_idle_timer(tmp_path):
    class FailedGateway:
        def start(self):
            raise RuntimeError("gateway startup failed")

    fleet = make_fleet(tmp_path)
    app = create_app(
        catalog_fn=lambda **_: ([], "test"),
        hardware_fn=lambda: HW,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
        gateway=FailedGateway(),
    )
    try:
        with pytest.raises(RuntimeError, match="gateway startup failed"), TestClient(app, base_url="http://127.0.0.1"):
            pass
        assert fleet.idle_thread is None
    finally:
        fleet.shutdown()
        fleet.stats.close()


def test_question_sets_use_installed_engine_and_validate_inputs(tmp_path):
    presets = pytest.importorskip("basal.presets")

    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        listing = client.get("/api/question-sets")
        assert listing.status_code == 200
        assert listing.json() == [
            {
                "name": name,
                "languages": list(presets.PRESETS[name]),
                "question_count": len(presets.questions(name, "en")),
            }
            for name in presets.names()
        ]
        for name in presets.names():
            for lang, state in [
                ("pl", "example"),
                ("en", "example"),
                ("auto", "To jest zgłoszenie i sprawa"),
                ("auto", "A billing issue"),
            ]:
                payload = {"lang": lang, "state": state, "max_error": 0.05}
                response = client.post(f"/api/question-sets/{name}", json=payload)
                assert response.status_code == 200
                assert response.json() == presets.questions(name, None if lang == "auto" else lang, state, 0.05)
        assert client.post("/api/question-sets/missing", json={}).status_code == 404
        for payload in (
            {"lang": "xx"},
            {"state": []},
            {"max_error": True},
            {"max_error": 0},
            {"max_error": 1},
            {"max_error": "0.05"},
        ):
            assert client.post("/api/question-sets/triage", json=payload).status_code == 400


def test_question_sets_refuse_when_engine_lacks_capability(tmp_path, monkeypatch):
    from basal_ui import engine

    monkeypatch.setattr(engine, "feature", lambda name: False)
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/question-sets").status_code == 503
        assert client.post("/api/question-sets/triage", json={}).status_code == 503


def test_attach_route_downloads_attaches_and_lists_the_local_variant(tmp_path, monkeypatch):
    from basal_ui import engine, jobs

    models = tmp_path / "models"
    settings.set_models_dir(str(models))
    snapshot = models / "models--Qwen--Qwen3-4B" / "snapshots" / catalog.ATTACH_REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"num_parameters": 4000000000}')
    names = [f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)]
    index = json.dumps({"weight_map": dict(enumerate(names))})
    (snapshot / "model.safetensors.index.json").write_text(index)
    for name in names:
        (snapshot / name).write_bytes(b"weights")
    target_weights = snapshot / names[0]
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    monkeypatch.setattr(Fleet, "download", lambda self, variant: True)
    monkeypatch.setattr(catalog, "is_downloaded", lambda variant, *args, **kwargs: snapshot)

    def fake_run_tool(job, module, argv):
        assert module == "attach"
        assert argv[0] == snapshot and argv[-2:] == ["--format", "1"]
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "basal.json").write_text(
            json.dumps(
                {
                    "prompt": 1,
                    "readout": {"codes": "AB"},
                    "attached": {"base": "Qwen/Qwen3-4B", "revision": snapshot.name},
                }
            )
        )
        (out / "CALIBRATION.json").write_text("{}")
        (out / "tokenizer.json").write_text("{}")
        (out / "model.safetensors.index.json").write_text(index)
        (out / "config.json").symlink_to(snapshot / "config.json")
        for name in names:
            (out / name).symlink_to(snapshot / name)

    monkeypatch.setattr(jobs, "run_tool", fake_run_tool)
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/attach", json={"base": "elsewhere/model"}).status_code == 400
        response = client.post("/api/attach", json={"base": "Qwen/Qwen3-4B"})
        assert response.status_code == 202
        job = fleet.jobs.get("attach")
        job.thread.join(2)
        assert not job.thread.is_alive() and job.phase == "done", job.error
        variant = next(item for item in client.get("/api/models").json()["models"] if item["family"] == "attached")
        assert variant["id"] == "attached/qwen-qwen3-4b"
        assert variant["local_dir"] == str(models / "attached" / "qwen-qwen3-4b")
        assert variant["tier"] == "4.0B" and variant["weights_bytes"] == 3 * len(b"weights")
        assert variant["downloaded"] and variant["uncalibrated"] and variant["attached"]
        assert variant["inspect_reason"] == "attached models cannot be inspected"
        assert not any(item["id"] == variant["id"] for item in client.get("/api/models").json()["suggestions"])
        loaded = SimpleNamespace(state="ready")
        fleet.runners[variant["id"]] = loaded
        assert client.delete(f"/api/attach/{variant['id']}").status_code == 409
        del fleet.runners[variant["id"]]
        settings.set_models_dir(str(tmp_path / "relocated-models"))
        assert client.delete(f"/api/attach/{variant['id']}").status_code == 200
        assert not Path(variant["local_dir"]).exists() and target_weights.exists()
        assert settings.attached_models() == []


def test_attached_models_only_offer_supported_execution_modes():
    from basal_ui import catalog, options

    variant = Variant("attached/test", "Qwen/Qwen3-4B", "attached", "4.0B", "bf16", "bf16", None, 100, True)
    modes = options.available_modes(variant, HW, catalog.assess(variant, HW))
    available = {row["mode"] for row in modes if row["available"]}
    allowed = {"eager", "mps", "mlx", "mlx-q8", "fast"}
    assert available <= allowed
    assert any(row["mode"] in allowed for row in modes)
    refused = next(row for row in modes if row["mode"] == "vllm")
    assert refused["reason"] == catalog.ATTACHED_MODE_REASON
    assert refused["reason_code"] == "mode_attached"


def test_attach_is_unavailable_without_the_engine_feature(tmp_path, monkeypatch):
    from basal_ui import engine

    monkeypatch.setattr(engine, "feature", lambda name: False)
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/attach").json() == {"available": False, "bases": []}
        assert client.post("/api/attach", json={"base": "Qwen/Qwen3-4B"}).status_code == 400


def attached_weights(path):
    names = [f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)]
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(enumerate(names))}))
    for name in names:
        (path / name).write_bytes(b"weights")
    return names


def test_attached_output_needs_metadata_and_complete_weights(tmp_path):
    path = tmp_path / "attached" / "qwen-qwen3-4b"
    path.mkdir(parents=True)
    variant = Variant(
        "attached/qwen-qwen3-4b",
        "Qwen/Qwen3-4B",
        "attached",
        "4B",
        "bf16",
        "bf16",
        None,
        1,
        True,
        local_dir=str(path),
        cache_revision=catalog.ATTACH_REVISION,
        attached_format=1,
    )
    (path / "basal.json").write_text(
        json.dumps(
            {
                "prompt": 1,
                "attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION},
                "readout": {"codes": "AB"},
            }
        )
    )
    (path / "CALIBRATION.json").write_text('{"thresholds":{}}')
    (path / "config.json").write_text("{}")
    (path / "tokenizer.json").write_text("{}")
    names = attached_weights(path)
    index = path / "model.safetensors.index.json"
    contents = index.read_text()
    index.unlink()
    assert catalog.is_downloaded(variant, tmp_path) is None
    from unittest.mock import patch

    import huggingface_hub

    base = Variant(
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-4B",
        "attached-base",
        "unknown",
        "bf16",
        "bf16",
        None,
        None,
        True,
        cache_revision=catalog.ATTACH_REVISION,
    )
    with patch.object(huggingface_hub, "snapshot_download", return_value=str(path)):
        assert catalog.is_downloaded(base, tmp_path) is None
    (path / names[0]).unlink()
    assert catalog.is_downloaded(variant, tmp_path) is None
    index.write_text(contents)
    assert catalog.is_downloaded(variant, tmp_path) is None
    (path / names[0]).write_bytes(b"weights")
    assert catalog.is_downloaded(variant, tmp_path) == path
    (path / "CALIBRATION.json").unlink()
    assert catalog.is_downloaded(variant, tmp_path) is None


def test_attach_refuses_unapproved_inputs_before_start(tmp_path, monkeypatch):
    from basal_ui import engine

    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for body in (
            {"base": []},
            {"base": "unapproved/model"},
            {"base": "Qwen/Qwen3-4B", "format": True},
            {"base": "Qwen/Qwen3-4B", "revision": "main"},
        ):
            assert client.post("/api/attach", json=body).status_code == 400
        assert fleet.jobs.get("attach") is None


def test_attach_persistence_failure_cleans_only_owned_output(tmp_path, monkeypatch):
    from basal_ui import engine, jobs

    models = tmp_path / "models"
    settings.set_models_dir(str(models))
    snapshot = tmp_path / catalog.ATTACH_REVISION
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tokenizer.json").write_text("{}")
    names = attached_weights(snapshot)
    real_downloaded = catalog.is_downloaded
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    monkeypatch.setattr(Fleet, "download", lambda self, variant: False)
    monkeypatch.setattr(
        catalog,
        "is_downloaded",
        lambda variant, *a, **kw: snapshot if variant.family == "attached-base" else real_downloaded(variant, *a, **kw),
    )

    def attach(job, module, argv):
        out = Path(argv[argv.index("--out") + 1])
        for name in ("config.json", "tokenizer.json", "model.safetensors.index.json", *names):
            (out / name).symlink_to(snapshot / name)
        (out / "basal.json").write_text(
            json.dumps(
                {
                    "prompt": 1,
                    "attached": {"base": "Qwen/Qwen3-4B", "revision": snapshot.name},
                    "readout": {"codes": "AB"},
                }
            )
        )
        (out / "CALIBRATION.json").write_text('{"thresholds":{}}')

    monkeypatch.setattr(jobs, "run_tool", attach)
    monkeypatch.setattr(settings, "add_attached", lambda record: (_ for _ in ()).throw(OSError("disk full")))
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/attach", json={"base": "Qwen/Qwen3-4B"}).status_code == 202
        job = fleet.jobs.get("attach")
        job.thread.join(5)
        assert job.phase == "error" and "disk full" in job.error
        assert not (models / "attached" / "qwen-qwen3-4b").exists()
        assert (snapshot / names[0]).read_bytes() == b"weights"
        assert settings.attached_models() == []


def test_attach_cancel_drains_tool_and_cleans_partial_directory(tmp_path, monkeypatch):
    from basal_ui import engine, jobs

    settings.set_models_dir(str(tmp_path / "models"))
    snapshot = tmp_path / catalog.ATTACH_REVISION
    snapshot.mkdir()
    (snapshot / "weights").write_bytes(b"shared")
    entered = threading.Event()
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    monkeypatch.setattr(Fleet, "download", lambda self, variant: False)
    monkeypatch.setattr(catalog, "is_downloaded", lambda *a, **kw: snapshot)

    def attach(job, module, argv):
        out = Path(argv[argv.index("--out") + 1])
        (out / "weights").symlink_to(snapshot / "weights")
        entered.set()
        assert job.cancel.wait(5)
        job.check()

    monkeypatch.setattr(jobs, "run_tool", attach)
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/attach", json={"base": "Qwen/Qwen3-4B"}).status_code == 202
        assert entered.wait(5)
        assert client.delete("/api/attach/attached/qwen-qwen3-4b").status_code == 404
        client.delete("/api/attach")
        job = fleet.jobs.get("attach")
        job.thread.join(5)
        assert not job.thread.is_alive() and job.phase == "cancelled"
        assert not (settings.models_dir() / "attached/qwen-qwen3-4b").exists()
        assert (snapshot / "weights").read_bytes() == b"shared"
        assert settings.attached_models() == []


def test_attached_removal_waits_for_jobs_and_retains_corrupt_directory(tmp_path, monkeypatch):
    from basal_ui import engine

    models = tmp_path / "models"
    settings.set_models_dir(str(models))
    model = "attached/qwen-qwen3-4b"
    out = models / model
    out.mkdir(parents=True)
    (out / "basal.json").write_text("corrupt")
    (out / "user-file").write_text("keep")
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    app, fleet = app_for(tmp_path, [MINI])
    entered, release = threading.Event(), threading.Event()

    def job_target(job):
        entered.set()
        assert release.wait(5)

    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            fleet.jobs.start("calibrate", model, "hold", job_target)
            assert entered.wait(5)
            assert client.delete(f"/api/attach/{model}").status_code == 409
            release.set()
            fleet.jobs.get("calibrate").thread.join(5)
            response = client.delete(f"/api/attach/{model}")
            assert response.status_code == 200 and response.json()["retained_directory"]
            assert (out / "user-file").read_text() == "keep"
            assert settings.attached_models() == []
    finally:
        release.set()


def test_attached_directory_cleanup_does_not_block_status_requests(tmp_path, monkeypatch):
    from basal_ui import engine
    from basal_ui.routes import models as models_routes

    models = tmp_path / "models"
    settings.set_models_dir(str(models))
    model = "attached/qwen-qwen3-4b"
    out = models / model
    out.mkdir(parents=True)
    (out / "basal.json").write_text(
        json.dumps({"attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION}})
    )
    (out / "weights").write_bytes(b"weights")
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    app, fleet = app_for(tmp_path, [MINI])
    entered, release, status_done = threading.Event(), threading.Event(), threading.Event()
    real_rmtree = models_routes.shutil.rmtree
    responses = []

    def held_rmtree(path):
        entered.set()
        assert release.wait(5)
        return real_rmtree(path)

    monkeypatch.setattr(models_routes.shutil, "rmtree", held_rmtree)
    deleting = status = None
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            try:
                deleting = threading.Thread(target=lambda: responses.append(client.delete(f"/api/attach/{model}")))
                deleting.start()
                assert entered.wait(5)
                status = threading.Thread(
                    target=lambda: (responses.append(client.get("/api/status")), status_done.set())
                )
                status.start()
                assert status_done.wait(2)
            finally:
                release.set()
                if deleting is not None:
                    deleting.join(5)
                if status is not None:
                    status.join(5)
            assert not deleting.is_alive()
            assert not status.is_alive()
            assert [response.status_code for response in responses] == [200, 200]
        assert not out.exists()
    finally:
        release.set()
        fleet.shutdown()


def test_attached_calibration_selection_requires_matching_fitted_model(tmp_path, monkeypatch):
    from basal_ui import engine

    models = tmp_path / "models"
    settings.set_models_dir(str(models))
    model = "attached/qwen-qwen3-4b"
    out = models / model
    out.mkdir(parents=True)
    (out / "basal.json").write_text(
        json.dumps(
            {
                "prompt": 1,
                "attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION},
                "readout": {"codes": "AB"},
            }
        )
    )
    (out / "CALIBRATION.json").write_text('{"thresholds": {}}')
    (out / "config.json").write_text("{}")
    (out / "tokenizer.json").write_text("{}")
    attached_weights(out)
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    directory = settings.calibrations_dir(model)
    directory.mkdir(parents=True)
    selected = directory / "candidate.json"
    selected.write_text(json.dumps({"fitted_on": {"model": "other"}, "thresholds": {}}))
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    app, fleet = app_for(tmp_path, [MINI])
    runner = fleet._runner(fleet.logs["basal-ui"])
    runner.model, runner.model_repo, runner.state, runner.mode = model, "Qwen/Qwen3-4B", "ready", "eager"
    runner.loaded_path, runner.options = str(out), {}
    runner.models_entry = {"name": model}
    fleet.runners[model] = runner
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/calibrations/select", json={"id": model, "file": str(selected)}).status_code == 400
        assert settings.calibration_selection().get(model) is None
        selected.write_text(json.dumps({"fitted_on": {"model": str(out)}, "thresholds": {}}))
        assert client.post("/api/calibrations/select", json={"id": model, "file": str(selected)}).status_code == 200
        listed = next(m for m in client.get("/api/models").json()["models"] if m["id"] == model)
        assert listed["uncalibrated"]

        for metadata in (None, "{invalid", "[]"):
            metadata_path = out / "basal.json"
            if metadata is None:
                metadata_path.unlink()
            else:
                metadata_path.write_text(metadata)
            for path, payload in (
                ("/api/calibrations/select", {"id": model, "file": str(selected)}),
                ("/api/load", {"id": model}),
                ("/api/restart", {"id": model}),
            ):
                refused = client.post(path, json=payload)
                assert refused.status_code == 400
                assert refused.json()["code"] == "attached_calibration_metadata"


def test_attached_record_survives_engine_without_attach(tmp_path, monkeypatch):
    from basal_ui import engine

    settings.set_models_dir(str(tmp_path / "models"))
    model = "attached/qwen-qwen3-4b"
    out = settings.models_dir() / model
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: False)
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        row = next(m for m in client.get("/api/models").json()["models"] if m["id"] == model)
        assert not row["runnable"] and row["reason_code"] == "attach_unavailable"
        assert client.post("/api/load", json={"id": model}).status_code == 400
        assert settings.attached_models()[0]["id"] == model


def test_attach_cancellation_stops_waiting_for_shared_download(tmp_path, monkeypatch):
    from basal_ui import engine

    settings.set_models_dir(str(tmp_path / "models"))
    entered, release = threading.Event(), threading.Event()
    thread = threading.Thread(target=lambda: (entered.set(), release.wait(5)))
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    monkeypatch.setattr(Fleet, "download", lambda self, variant: (thread.start(), True)[1])
    app, fleet = app_for(tmp_path, [MINI])
    monkeypatch.setattr(fleet.downloads, "alive", lambda repo: thread.is_alive())
    monkeypatch.setattr(catalog, "is_downloaded", lambda *a, **kw: tmp_path / catalog.ATTACH_REVISION)
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            assert client.post("/api/attach", json={"base": "Qwen/Qwen3-4B"}).status_code == 202
            assert entered.wait(5)
            client.delete("/api/attach")
            job = fleet.jobs.get("attach")
            job.thread.join(2)
            assert not job.thread.is_alive() and job.phase == "cancelled"
            assert thread.is_alive()
            assert settings.attached_models() == []
    finally:
        release.set()
        thread.join(5)


def test_attached_load_and_remove_are_serialized(tmp_path, monkeypatch):
    from basal_ui import engine

    settings.set_models_dir(str(tmp_path / "models"))
    model = "attached/qwen-qwen3-4b"
    out = settings.models_dir() / model
    out.mkdir(parents=True)
    (out / "basal.json").write_text(
        json.dumps(
            {
                "prompt": 1,
                "attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION},
                "readout": {"codes": "AB"},
            }
        )
    )
    (out / "CALIBRATION.json").write_text('{"thresholds": {}}')
    (out / "config.json").write_text("{}")
    (out / "tokenizer.json").write_text("{}")
    attached_weights(out)
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    entered, release, delete_started = threading.Event(), threading.Event(), threading.Event()

    def load_runner(runner, assessment, **kwargs):
        entered.set()
        assert release.wait(5)
        runner.model, runner.model_repo, runner.state = model, assessment.variant.repo, "starting"
        return runner.status()

    monkeypatch.setattr(Runner, "load", load_runner)
    app, fleet = app_for(tmp_path, [MINI])
    results = {}
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            load = threading.Thread(
                target=lambda: results.setdefault("load", client.post("/api/load", json={"id": model}))
            )

            def remove():
                delete_started.set()
                results["delete"] = client.delete(f"/api/attach/{model}")

            deletion = threading.Thread(target=remove)
            load.start()
            assert entered.wait(5)
            deletion.start()
            assert delete_started.wait(5)
            release.set()
            load.join(5)
            deletion.join(5)
            assert results["load"].status_code == 202 and results["delete"].status_code == 409
            assert out.is_dir() and settings.attached_models()[0]["id"] == model
    finally:
        release.set()


def test_attached_remove_restores_files_when_persistence_fails(tmp_path, monkeypatch):
    from basal_ui import engine

    settings.set_models_dir(str(tmp_path / "models"))
    model = "attached/qwen-qwen3-4b"
    out = settings.models_dir() / model
    out.mkdir(parents=True)
    (out / "basal.json").write_text(
        json.dumps({"attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION}})
    )
    (out / "owned").write_text("preserve")
    target = tmp_path / "shared"
    target.write_text("shared")
    (out / "weight").symlink_to(target)
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    monkeypatch.setattr(settings, "save", lambda data: (_ for _ in ()).throw(OSError("disk full")))
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        assert client.delete(f"/api/attach/{model}").status_code == 500
        assert (out / "owned").read_text() == "preserve"
        assert (out / "weight").is_symlink() and target.read_text() == "shared"
        assert settings.attached_models()[0]["id"] == model
        assert list(out.parent.glob(".removing-*")) == []


@pytest.mark.parametrize("which", ["root", "output"])
def test_unsafe_attached_symlink_is_visible_and_only_record_is_removed(tmp_path, monkeypatch, which):
    from basal_ui import engine

    settings.set_models_dir(str(tmp_path / "models"))
    model = "attached/qwen-qwen3-4b"
    out = settings.models_dir() / model
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel").write_text("keep")
    out.parent.parent.mkdir(parents=True, exist_ok=True)
    if which == "root":
        out.parent.symlink_to(outside, target_is_directory=True)
    else:
        out.parent.mkdir()
        out.symlink_to(outside, target_is_directory=True)
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        row = next(x for x in client.get("/api/models").json()["models"] if x["id"] == model)
        assert not row["downloaded"]
        save = settings.save
        monkeypatch.setattr(settings, "save", lambda data: (_ for _ in ()).throw(OSError("disk full")))
        assert client.delete(f"/api/attach/{model}").status_code == 500
        assert settings.attached_models()[0]["id"] == model and (outside / "sentinel").read_text() == "keep"
        monkeypatch.setattr(settings, "save", save)
        response = client.delete(f"/api/attach/{model}")
        assert response.json() == {"deleted": model, "freed_bytes": 0, "retained_directory": True}
        assert settings.attached_models() == [] and (outside / "sentinel").read_text() == "keep"
        assert (out.parent if which == "root" else out).is_symlink()


def test_attached_non_object_config_stays_visible_and_removable(tmp_path, monkeypatch):
    from basal_ui import engine

    settings.set_models_dir(str(tmp_path / "models"))
    model = "attached/qwen-qwen3-4b"
    out = settings.models_dir() / model
    out.mkdir(parents=True)
    (out / "config.json").write_text("[]")
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    app, _ = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/api/models")
        assert response.status_code == 200
        row = next(x for x in response.json()["models"] if x["id"] == model)
        assert not row["downloaded"]
        assert client.delete(f"/api/attach/{model}").json()["retained_directory"]


def test_attached_certification_requires_active_matching_thresholds(tmp_path, monkeypatch):
    from basal_ui import engine

    settings.set_models_dir(str(tmp_path / "models"))
    model = "attached/qwen-qwen3-4b"
    out = settings.models_dir() / model
    out.mkdir(parents=True)
    (out / "basal.json").write_text(
        json.dumps(
            {
                "prompt": 1,
                "layout": "canonical",
                "attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION},
                "readout": {"codes": "AB"},
            }
        )
    )
    (out / "CALIBRATION.json").write_text('{"thresholds": {}}')
    (out / "config.json").write_text("{}")
    (out / "tokenizer.json").write_text("{}")
    attached_weights(out)
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    cal = tmp_path / "fitted.json"
    cal.write_text(
        json.dumps(
            {
                "fitted_on": {"model": str(out), "orders": 2},
                "temperature_per_prim": {"choice": 0.25},
                "thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.8}}}},
            }
        )
    )
    settings.select_calibration(model, str(cal))
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    app, fleet = app_for(tmp_path, [MINI])
    runner = fleet._runner(LogBuffer())
    runner.model, runner.model_repo, runner.state, runner.mode = model, "Qwen/Qwen3-4B", "ready", "eager"
    runner.models_entry = {"name": model, "temperature_per_prim": {"choice": 0.25}, "orders": 2, "certified": {}}
    fleet.runners[model] = runner
    with TestClient(app, base_url="http://127.0.0.1") as client:

        def row():
            return next(x for x in client.get("/api/models").json()["models"] if x["id"] == model)

        assert row()["uncalibrated"]
        assert client.get("/api/status").json()["models"][0]["uncalibrated"]
        runner.models_entry["certified"] = {"0.05": {"choice": 0.8}}
        assert not row()["uncalibrated"]
        assert not client.get("/api/status").json()["models"][0]["uncalibrated"]
        runner.models_entry["certified"] = {"0.05": {"choice": 0.9}}
        assert row()["uncalibrated"]
        changed = json.loads(cal.read_text())
        changed["thresholds"]["0.05"]["per_type"]["noul"] = {"confidence": 0.6}
        cal.write_text(json.dumps(changed))
        runner.models_entry["certified"] = {"0.05": {"choice": 0.8, "noul": 0.7}}
        assert row()["uncalibrated"]
        assert client.get("/api/status").json()["models"][0]["uncalibrated"]


def test_attached_partial_cleanup_reports_retained_staging(tmp_path, monkeypatch):
    from basal_ui import engine
    from basal_ui.routes import models as models_routes

    settings.set_models_dir(str(tmp_path / "models"))
    model = "attached/qwen-qwen3-4b"
    out = settings.models_dir() / model
    out.mkdir(parents=True)
    (out / "basal.json").write_text(
        json.dumps({"attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION}})
    )
    (out / "deleted").write_text("deleted")
    (out / "keep").write_text("recover me")
    target = tmp_path / "shared"
    target.write_text("shared")
    (out / "weight").symlink_to(target)
    settings.add_attached(
        {
            "id": model,
            "base": "Qwen/Qwen3-4B",
            "revision": catalog.ATTACH_REVISION,
            "out_dir": str(out),
            "format": 1,
            "created": 1,
        }
    )
    monkeypatch.setattr(engine, "feature", lambda name: name == "attach")
    real_rmtree = models_routes.shutil.rmtree

    def fail_after_partial(path, *args, **kwargs):
        path = Path(path)
        if path.name.startswith(".removing-"):
            assert not fleet.lock._is_owned()
            (path / out.name / "deleted").unlink()
            raise OSError("cleanup failed")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(models_routes.shutil, "rmtree", fail_after_partial)
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.delete(f"/api/attach/{model}")
        assert response.status_code == 200
        result = response.json()
        assert result["cleanup_error"] and result["retained_directory"] and result["freed_bytes"] == 0
        stage = Path(result["retained_path"])
        assert stage.parent == out.parent and (stage / out.name / "keep").read_text() == "recover me"
        assert (stage / out.name / "weight").is_symlink() and target.read_text() == "shared"
        assert not settings.attached_models()


def test_runner_calibration_origin_warning_is_process_scoped():
    from types import SimpleNamespace

    warning = "basal: warning: CALIBRATION.json: copied; its temperatures and certified thresholds may not hold for this model"
    runner = Runner()
    old = SimpleNamespace(stdout=[warning + "\n"])
    process = processes.CancellableProcess(old)
    runner.process = old
    with runner.lock:
        reader = threading.Thread(target=runner._read_logs, args=(process,))
        reader.start()
        reader.join(timeout=1)
        assert not reader.is_alive()  # PR #103 may join the reader while holding the Runner lock
    assert runner.status()["calibration_origin_warning"] == warning
    assert runner.status()["calibration_origin_warning_code"] == "calibration_origin"
    runner.process = SimpleNamespace(stdout=[])
    runner._read_logs(process)
    assert runner.status()["calibration_origin_warning"] is None


def test_unavailable_audio_storage_preserves_ordinary_history(tmp_path, monkeypatch):
    from basal_ui import history_audio

    settings.save({"keep_history_audio": True})
    monkeypatch.setattr(history_audio, "supported", lambda: False)
    app, fleet = app_for(tmp_path, [MINI])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        prefs = client.get("/api/settings").json()
        assert prefs["history_audio_available"] is False and prefs["keep_history_audio"] is False
        refusal = client.put("/api/settings", json={"keep_history_audio": True})
        assert refusal.status_code == 400 and refusal.json()["code"] == "history_audio_unsupported"
        request = {"state": "synthetic", "media": [{"type": "audio", "data": "QUJD"}]}
        fleet._record(MINI.id, request, "/v1/systemone", "playground", 200, {}, 1)
        record = fleet.history.list()[0]
        assert fleet.history.detail(record["id"], True)["replay_request"] is None
        assert not history_audio.storage_present(fleet.history.path)


def test_history_audio_settings_and_explicit_replay(tmp_path):
    app, fleet = app_for(tmp_path, [])
    body = {"state": "business", "audio": ["data:audio/wav;base64,QUJD"]}
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/settings").json()["keep_history_audio"] is False
        assert client.get("/api/settings").json()["history_audio_budget_bytes"] == 268435456
        assert client.put("/api/settings", json={"keep_history_audio": 1}).status_code == 400
        assert client.put("/api/settings", json={"keep_history_audio": True}).json()["keep_history_audio"] is True
        fleet._record("mini", body, "/v1/systemone", "playground", 200, {}, 1)
        item = client.get("/api/history").json()["items"][0]
        normal_response = client.get("/api/history/" + item["id"])
        assert normal_response.headers["cache-control"] == "no-store"
        normal = normal_response.json()
        assert normal["replay_requires_audio"] and "QUJD" not in str(normal)
        replay_response = client.get("/api/history/" + item["id"], params={"replay": "true"})
        assert replay_response.headers["cache-control"] == "no-store"
        replay = replay_response.json()
        assert replay["replay_request"]["media"] == [{"type": "audio", "data": "QUJD"}]
        assert "QUJD" not in str(replay["request"])
        client.put("/api/settings", json={"keep_history_audio": False})
        assert client.get("/api/history/" + item["id"], params={"replay": "true"}).json()["replay_request"]


def test_async_recording_does_not_block_loop_and_drains_on_cancellation(tmp_path, monkeypatch):
    import asyncio

    fleet = make_fleet(tmp_path)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def record(*_args):
        entered.set()
        release.wait()
        finished.set()

    monkeypatch.setattr(fleet, "_record", record)

    async def exercise():
        task = asyncio.create_task(fleet._arecord())
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        fleet.shutdown()


def test_sync_fleet_audio_recording_and_storage_failure_preserve_answer(tmp_path, monkeypatch):
    fleet = make_fleet(tmp_path)
    runner = Runner()
    runner.state, runner.model = "ready", "mini"
    fleet.runners["mini"] = runner
    sent = []

    def decide(_runner, body, path):
        sent.append((body, path))
        return httpx.Response(200, json={"answers": {}})

    monkeypatch.setattr(Runner, "decide", decide)
    settings.set_keep_history_audio(True)
    body = {"state": {"data": "ordinary"}, "media": [{"type": "audio", "data": "QUJD"}]}
    assert fleet.decide("mini", body).status_code == 200
    row = fleet.history.list()[0]
    assert fleet.history.detail(row["id"], True)["replay_request"] == {"model": "mini", **body}
    assert sent == [(body, "/v1/systemone")]
    monkeypatch.setattr(fleet.history, "append", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("failed")))
    assert fleet.decide("mini", body).status_code == 200
    assert "decision not recorded" in fleet.logs["basal-ui"].text()
    assert not fleet.leases and not fleet.inflight


def test_audio_policy_failure_is_coded_and_preserves_other_settings(tmp_path, monkeypatch):
    from pathlib import Path

    settings.save({"keep_history_audio": True, "unrelated": {"preserve": "value"}})
    path = tmp_path / "settings.json"
    original = path.read_bytes()
    real_read = Path.read_text

    def fail_settings(self, *args, **kwargs):
        if self == path:
            raise OSError("private path or bytes must not escape")
        return real_read(self, *args, **kwargs)

    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client, monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", fail_settings)
        reply = client.get("/api/settings")
        assert reply.status_code == 503 and reply.json()["code"] == "history_audio_policy_unavailable"
        assert "private path" not in reply.text
        reply = client.put("/api/settings", json={"keep_history_audio": False})
        assert reply.status_code == 503 and reply.json()["code"] == "history_audio_policy_unavailable"
    assert path.read_bytes() == original
    assert settings.keep_history_audio() is True


@pytest.mark.parametrize("damage", [b"{broken", b"[]", b"\xff"])
def test_audio_policy_corruption_never_reports_false_or_overwrites(tmp_path, damage):
    path = tmp_path / "settings.json"
    path.write_bytes(damage)
    with pytest.raises(settings.HistoryAudioPolicyError):
        settings.keep_history_audio()
    with pytest.raises(settings.HistoryAudioPolicyError):
        settings.set_keep_history_audio(False)
    assert path.read_bytes() == damage


@pytest.mark.parametrize("audio_storage", [False, True])
def test_invalid_history_utf8_does_not_fail_sync_decision(audio_storage, tmp_path, monkeypatch):
    fleet = make_fleet(tmp_path)
    runner = Runner()
    runner.state, runner.model = "ready", "mini"
    fleet.runners["mini"] = runner
    monkeypatch.setattr(Runner, "decide", lambda *_: httpx.Response(200, json={"answers": {}}))
    if audio_storage:
        history_path = fleet.history.path
        history_path.with_name(history_path.name + ".audio").mkdir(mode=0o700)
    fleet.history.path.write_bytes(b"\xff")
    assert fleet.decide("mini", {"state": "ordinary"}).status_code == 200
    if audio_storage:
        assert fleet.history.path.read_bytes() == b"\xff"
        assert "decision not recorded" in fleet.logs["basal-ui"].text()
    else:
        assert fleet.history.path.read_bytes().splitlines()[0] == b"\xff"
        assert len(fleet.history.list()) == 1
        assert "decision not recorded" not in (fleet.logs.get("basal-ui").text() if "basal-ui" in fleet.logs else "")


def test_audio_policy_one_shot_read_failure_keeps_other_settings(tmp_path, monkeypatch):
    from pathlib import Path

    settings.save({"keep_history_audio": True, "unrelated": {"preserve": "value"}})
    path = tmp_path / "settings.json"
    before = path.read_bytes()
    real_read = Path.read_text
    failed = False

    def first_read_fails(self, *args, **kwargs):
        nonlocal failed
        if self == path and not failed:
            failed = True
            raise OSError("temporary failure")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", first_read_fails)
    with pytest.raises(settings.HistoryAudioPolicyError):
        settings.set_keep_history_audio(False)
    assert path.read_bytes() == before
    assert settings.load()["unrelated"] == {"preserve": "value"}


def test_audio_policy_read_failure_keeps_successful_sync_decision(tmp_path, monkeypatch):
    fleet = make_fleet(tmp_path)
    runner = Runner()
    runner.state, runner.model = "ready", "mini"
    fleet.runners["mini"] = runner
    monkeypatch.setattr(Runner, "decide", lambda *_: httpx.Response(200, json={"answers": {}}))
    settings.set_keep_history_audio(True)
    monkeypatch.setattr(
        settings, "_audio_policy_data", lambda: (_ for _ in ()).throw(settings.HistoryAudioPolicyError())
    )
    assert fleet.decide("mini", {"state": "ordinary"}).status_code == 200
    assert [row["state_preview"] for row in fleet.history.list()] == ["ordinary"]


@pytest.mark.parametrize("damage", [b"{broken", b"[]", b"\xff"])
def test_audio_policy_corruption_returns_coded_api_error(tmp_path, damage):
    app, _ = app_for(tmp_path, [])
    path = tmp_path / "settings.json"
    with TestClient(app, base_url="http://127.0.0.1") as client:
        path.write_bytes(damage)
        for reply in (client.get("/api/settings"), client.put("/api/settings", json={"keep_history_audio": False})):
            assert reply.status_code == 503
            assert reply.json()["code"] == "history_audio_policy_unavailable"
            assert reply.headers["cache-control"] == "no-store"
        assert path.read_bytes() == damage
        path.unlink()


def test_cascade_api_start_routes_models_and_stops_when_member_unloads(tmp_path, monkeypatch):
    from basal_ui import engine
    from basal_ui import fleet as fleet_module

    monkeypatch.setattr(engine, "feature", lambda name: name == "router")
    app, fleet = app_for(tmp_path, [])

    class ReadyMember(Runner):
        def __init__(self, model, url):
            self.model, self.base_url, self.state, self.process = model, url, "ready", None
            self.est_memory_bytes, self.temporary, self.ready_at = 10, False, time.time()
            self.models_entry, self.rss_bytes = {"name": model}, None

        def status(self):
            return {"id": self.model, "state": self.state, "rss_bytes": None}

        def detach(self):
            self.state = "idle"
            return None, self.est_memory_bytes

    fleet.runners.update(
        {
            "a/one": ReadyMember("a/one", "http://127.0.0.1:8101"),
            "b/two": ReadyMember("b/two", "http://127.0.0.1:8102"),
        }
    )
    launched = []

    class Process:
        stdout = ()
        pid = 4321
        returncode = None

        def poll(self):
            return None

    monkeypatch.setattr(fleet_module, "rss_by_pgid", lambda: {})
    monkeypatch.setattr(fleet_module.subprocess, "Popen", lambda argv, **kwargs: (launched.append(argv), Process())[1])
    monkeypatch.setattr(
        fleet_module.httpx,
        "get",
        lambda *args, **kwargs: SimpleNamespace(
            status_code=200, json=lambda: {"status": "ok", "ready": 1, "replicas": 1, "pools": {"main": 1}}
        ),
    )
    monkeypatch.setattr(fleet_module.Runner, "_terminate", lambda proc: None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        body = {"name": "tri", "kind": "escalate", "levels": [{"model": "a/one", "below": 0.8}, {"model": "b/two"}]}
        assert client.post("/api/cascades", json={**body, "name": []}).status_code == 400
        assert client.post("/api/cascades", json=body).status_code == 201
        assert client.post("/api/cascades/tri/start").status_code == 202
        assert launched[0][-6:] == [
            "--replicas",
            "http://127.0.0.1:8101",
            "--escalate",
            "http://127.0.0.1:8102",
            "--escalate-below",
            "0.8",
        ]
        assert any(item["id"] == "tri" and item["entry"]["kind"] == "cascade" for item in fleet.model_entries())
        client.post("/api/unload", json={"id": "a/one"})
        assert "tri" not in fleet.runners


def test_cascade_start_refuses_unloaded_member(tmp_path, monkeypatch):
    from basal_ui import engine

    monkeypatch.setattr(engine, "feature", lambda name: name == "router")
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        body = {"name": "tri", "kind": "escalate", "levels": [{"model": "a/one", "below": 0.8}, {"model": "b/two"}]}
        assert client.post("/api/cascades", json=body).status_code == 201
        response = client.post("/api/cascades/tri/start")
        assert response.status_code == 409
        assert response.json()["detail"] == {
            "code": "CASCADE_MEMBER_NOT_LOADED",
            "detail": "cascade member a/one is not loaded",
            "params": {"model": "a/one"},
        }


def test_cascade_routes_explain_engine_compatibility(tmp_path, monkeypatch):
    from basal_ui import engine

    monkeypatch.setattr(engine, "feature", lambda name: False)
    app, _ = app_for(tmp_path, [])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/api/cascades")
    assert response.status_code == 409
    assert "need engine 2.5" in response.json()["detail"]


def test_cascade_cancelled_before_spawn_preserves_replacement(tmp_path, monkeypatch):
    from basal_ui import engine
    from basal_ui import fleet as fleet_module

    fleet = make_fleet(tmp_path)
    member = Runner()
    member.state, member.model, member.base_url = "ready", "member", "http://localhost:1234"
    fleet.runners["member"] = member
    spec = {
        "name": "route",
        "kind": "escalate",
        "levels": [{"model": "member"}],
        "fallback": {"url": "https://example.com", "model": "fallback"},
    }
    monkeypatch.setattr(engine, "feature", lambda name: True)
    monkeypatch.setattr(settings, "cascades", lambda: [spec])
    entered, release = threading.Event(), threading.Event()

    make_socket = fleet_module.socket.socket

    def reserve_socket(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return make_socket(*args, **kwargs)

    monkeypatch.setattr(fleet_module.socket, "socket", reserve_socket)
    monkeypatch.setattr(Runner, "_poll_health", lambda *args: None)
    monkeypatch.setattr(fleet_module.subprocess, "Popen", lambda *a, **k: pytest.fail("cancelled cascade spawned"))
    errors = []

    def start():
        try:
            fleet.start_cascade("route")
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=start)
    worker.start()
    try:
        assert entered.wait(5)
        fleet.unload("route", forget=False)
        replacement = Runner()
        with fleet.lock:
            fleet.runners["route"] = replacement
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert errors == ["cascade start cancelled"]
    assert fleet.runners["route"] is replacement


def test_cascade_unloaded_during_health_check_does_not_become_ready(tmp_path, monkeypatch):
    from basal_ui import engine
    from basal_ui import fleet as fleet_module

    fleet = make_fleet(tmp_path)
    member = Runner()
    member.state, member.model, member.base_url = "ready", "member", "http://localhost:1234"
    fleet.runners["member"] = member
    spec = {"name": "route", "kind": "escalate", "levels": [{"model": "member"}]}
    monkeypatch.setattr(engine, "feature", lambda name: True)
    monkeypatch.setattr(settings, "cascades", lambda: [spec])
    monkeypatch.setattr(Runner, "_poll_health", lambda *args: None)
    entered, release = threading.Event(), threading.Event()
    terminated = []

    class Process:
        stdout = ()
        pid = 12345
        returncode = None

        def poll(self):
            return None

    proc = Process()
    monkeypatch.setattr(fleet_module.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(Runner, "_terminate", lambda p: terminated.append(p) if p is not None else None)

    def health(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return SimpleNamespace(
            status_code=200, json=lambda: {"status": "ok", "ready": 1, "replicas": 1, "pools": {"main": 1}}
        )

    monkeypatch.setattr(fleet_module.httpx, "get", health)
    errors = []

    def start():
        try:
            fleet.start_cascade("route")
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=start)
    worker.start()
    try:
        assert entered.wait(5)
        runner = fleet.runners["route"]
        fleet.unload("route", forget=False)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert errors == ["cascade start cancelled"]
    assert runner.state == "idle" and "route" not in fleet.runners
    assert terminated == [proc]


def test_unload_persistence_failure_reaps_detached_cascade_and_member(tmp_path, monkeypatch):
    import subprocess

    from basal_ui.fleet import CascadeRunner

    app, fleet = app_for(tmp_path, [])
    member_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    cascade_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    member = Runner()
    member.model, member.state, member.process, member.est_memory_bytes = "member", "ready", member_proc, 100
    cascade = CascadeRunner(
        {"name": "route", "kind": "escalate", "levels": [{"model": "member"}]}, settings, fleet.event
    )
    cascade.state, cascade.process = "ready", cascade_proc
    fleet.runners.update({"member": member, "route": cascade})

    def fail_write(_):
        assert not fleet.lock._is_owned()
        raise OSError("settings write failed")

    monkeypatch.setattr(settings, "forget_loaded", fail_write)
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            with pytest.raises(OSError, match="settings write failed"):
                client.post("/api/unload", json={"id": "member"})
            assert member_proc.poll() is not None and cascade_proc.poll() is not None
            assert "member" not in fleet.runners and "route" not in fleet.runners
            assert not fleet.retiring and "member" not in fleet.draining
    finally:
        for proc in (member_proc, cascade_proc):
            if proc.poll() is None:
                Runner._terminate(proc)


def test_stale_stop_does_not_unload_replacement(tmp_path, monkeypatch):
    from basal_ui.fleet import CascadeRunner

    fleet = make_fleet(tmp_path)
    spec = {"name": "route", "kind": "escalate", "levels": [{"model": "member"}]}
    old = CascadeRunner(spec, settings, fleet.event)
    replacement = CascadeRunner(spec, settings, fleet.event)
    fleet.runners["route"] = old
    entered, release = threading.Event(), threading.Event()
    original = fleet.unload

    def delayed(name, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(name, **kwargs)

    monkeypatch.setattr(fleet, "unload", delayed)
    errors = []

    def stop():
        try:
            fleet.stop_cascade("route")
        except KeyError as exc:
            errors.append(exc.args[0])

    worker = threading.Thread(target=stop)
    worker.start()
    try:
        assert entered.wait(5)
        original("route", forget=False)
        with fleet.lock:
            fleet.runners["route"] = replacement
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and errors == ["route"]
    assert fleet.runners["route"] is replacement and replacement.state == "starting"
    original("route", forget=False)


def test_unrelated_repository_can_be_deleted_with_cascade_running(tmp_path, instant_start, monkeypatch):
    from basal_ui.fleet import CascadeRunner

    app, fleet = app_for(tmp_path, [MINI, SMALL])
    removed = []
    monkeypatch.setattr(catalog, "delete", lambda variant, cache_dir: removed.append(variant.repo) or 42)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/load", json={"id": MINI.id}).status_code == 202
        wait_for(lambda: states(client).get(MINI.id) == "ready")
        cascade = CascadeRunner(
            {"name": "route", "kind": "escalate", "levels": [{"model": MINI.id}]}, settings, fleet.event
        )
        cascade.state = "ready"
        fleet.runners["route"] = cascade
        assert client.post("/api/models/delete", json={"id": MINI.id}).status_code == 409
        response = client.post("/api/models/delete", json={"id": SMALL.id})
        assert response.status_code == 200 and response.json()["freed_bytes"] == 42
        assert removed == [SMALL.repo]


def test_existing_blend_with_fallback_cannot_start(tmp_path, monkeypatch):
    from basal_ui import engine

    app, fleet = app_for(tmp_path, [])
    monkeypatch.setattr(engine, "feature", lambda name: name == "router")
    monkeypatch.setattr(
        settings,
        "cascades",
        lambda: [
            {
                "name": "route",
                "kind": "blend",
                "levels": [{"model": "a"}, {"model": "b"}],
                "weights": [1, 1],
                "fallback": {"url": "http://example.test", "model": "chat"},
            }
        ],
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/cascades/route/start")
        assert response.status_code == 409 and "Blend cannot use" in response.json()["detail"]["detail"]
        assert "route" not in fleet.runners and "route" not in fleet.draining
