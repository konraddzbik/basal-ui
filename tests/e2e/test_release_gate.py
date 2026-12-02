"""Small real-model qualification scenarios used by the release receipt."""

import json
import os
import uuid
from pathlib import Path

import pytest

from basal_ui import catalog
from tests.e2e.support import CHOICE, LOAD_TIMEOUT, UI

ATTACH_BASE = "Qwen/Qwen3-4B"
ATTACH_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
TRAIN_MODEL = "Remek/basal-omni-pico"
TRAIN_REVISION = "f598459767ba6c7a1a911ba839011fe49f10957f"


def _cached_variant(models_dir, model_id):
    return next((v for v in catalog._cache_variants(Path(models_dir)) if v.id == model_id), None)


def _private_models_root(app, tmp_path, repo, snapshot):
    root = tmp_path / "models-root"
    root.mkdir(mode=0o700)
    repo_dir = snapshot.parents[1]
    (root / ("models--" + repo.replace("/", "--"))).symlink_to(repo_dir, target_is_directory=True)
    app.put("/api/settings", {"models_dir": str(root)})
    return root


def _owned_app(tmp_path, name):
    return UI(tmp_path / name).start()


def _real_decision(ui, model_id):
    result = ui.decide(model_id, CHOICE)
    answer = result["answers"]["dept"]["choice"]
    assert answer in CHOICE["questions"]["dept"]["criteria"]
    return result


def test_release_profile_inference(tmp_path):
    profile = os.environ.get("BASAL_UI_RELEASE_PROFILE")
    if not profile:
        pytest.skip("release profile inference is selected only by the release-gate runner")
    assert profile in ("cpu", "mlx", "cuda"), f"unknown release profile: {profile}"
    proof_path = os.environ.get("BASAL_UI_RELEASE_PROOF")
    assert proof_path, "BASAL_UI_RELEASE_PROOF must name this run's native proof JSON"

    app = _owned_app(tmp_path, "release-profile")
    proof = None
    try:
        hardware = app.get("/api/hardware")
        if profile == "mlx":
            assert hardware["platform"] == "apple" and "mlx" in hardware["engines"], (
                "MLX release profile requires Apple Silicon with the MLX Engine backend"
            )
            mode, device = "mlx", "mlx"
            model_env = "BASAL_E2E_MLX_MODEL"
        elif profile == "cuda":
            assert hardware["platform"] == "cuda" and "cuda" in hardware["engines"], (
                "CUDA release profile requires a detected CUDA device and Engine backend"
            )
            mode, device = "eager", "cuda"
            model_env = "BASAL_E2E_MODEL"
        else:
            mode, device = "eager", "cpu"
            model_env = "BASAL_E2E_MODEL"

        models_response = app.get("/api/models")
        models = [m for m in models_response["models"] if m["downloaded"] and m["runnable"] and m["model_compatible"]]
        selected = os.environ.get(model_env)
        if selected:
            models = [m for m in models if m["id"] == selected]
            assert models, f"{model_env}={selected} is not a cached, machine-compatible runnable model"
        else:
            models.sort(key=lambda m: (m["weights_bytes"] or 0, m["id"]))
        cached_variants = {v.id: v for v in catalog._cache_variants(Path(models_response["models_dir"]))}
        eligible = []
        for model in models:
            variant = cached_variants.get(model["id"])
            if variant is None:
                continue
            snapshot = catalog.is_downloaded(variant, Path(models_response["models_dir"]))
            if not snapshot or not variant.cache_revision or snapshot.name != variant.cache_revision:
                continue
            option_data = app.get("/api/models/options", params={"id": model["id"]})
            if any(row["mode"] == mode and row["available"] for row in option_data["modes"]):
                eligible.append((model, variant, snapshot))
                break
        if not eligible:
            pytest.fail(
                f"release profile {profile} has no cached, {mode}-eligible model with an offline catalog revision"
            )
        model, variant, snapshot = eligible[0]
        revision = snapshot.name
        assert revision == variant.cache_revision
        options = {"mode": mode, "device": device if device in ("cpu", "cuda") else None, "revision": revision}
        if device == "mlx":
            options.pop("device")
        loaded = app.load(model["id"], options)
        assert loaded["mode"] == mode and loaded["options"]["mode"] == mode, loaded
        assert loaded["options"].get("revision") == revision
        command = loaded["command"]
        assert Path(command[command.index("--model") + 1]).resolve() == snapshot.resolve()
        if device in ("cpu", "cuda"):
            assert loaded["options"]["device"] == device and command[command.index("--device") + 1] == device
        assert loaded["command"][loaded["command"].index("--mode") + 1] == mode
        _real_decision(app, model["id"])
        app.unload(model["id"])
        assert app.model(model["id"]) is None
        children = app.stop()
        assert children == [], f"owned basal-serve children remain after shutdown: {children}"
        proof = {
            "profile": profile,
            "mode": mode,
            "device": device,
            "model": model["id"],
            "revision": revision,
            "decisions": 1,
            "child_processes_after_shutdown": [],
            "hardware": {"platform": hardware["platform"], "device_name": hardware["device_name"]},
        }
        Path(proof_path).parent.mkdir(parents=True, exist_ok=True)
        Path(proof_path).write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    finally:
        if app.proc is not None and app.proc.poll() is None:
            assert app.stop() == []
    assert proof and proof["decisions"] > 0


def test_attached_model_real_lifecycle(tmp_path):
    app = _owned_app(tmp_path, "release-attach")
    model_id = "attached/qwen-qwen3-4b"
    created = False
    job_started = False
    try:
        settings = app.get("/api/settings")
        source = catalog.Variant(
            ATTACH_BASE,
            ATTACH_BASE,
            "attached-base",
            "unknown",
            "bf16",
            "bf16",
            None,
            None,
            True,
            cache_revision=ATTACH_REVISION,
        )
        cached = catalog.is_downloaded(source, Path(settings["models_dir"]))
        if not cached:
            pytest.skip(f"cached {ATTACH_BASE}@{ATTACH_REVISION} snapshot is absent; no download was attempted")
        assert cached.name == ATTACH_REVISION
        models_root = _private_models_root(app, tmp_path, ATTACH_BASE, cached)
        capability = app.get("/api/attach")
        if not capability["available"]:
            pytest.skip(f"Attach Engine capability is unavailable: {capability}")
        assert ATTACH_BASE in capability["bases"], f"Attach API does not allow required base {ATTACH_BASE}"
        output = models_root / "attached" / "qwen-qwen3-4b"
        assert not output.exists() and not output.is_symlink()
        assert not any(m["id"] == model_id for m in app.get("/api/models")["models"])
        app.post("/api/attach", {"base": ATTACH_BASE, "revision": ATTACH_REVISION, "format": 1})
        created = True
        job_started = True
        job = app.wait_job("attach", LOAD_TIMEOUT)
        job_started = False
        assert job["phase"] == "done", job
        rows = app.get("/api/models")["models"]
        attached = next((m for m in rows if m["id"] == model_id), None)
        assert attached and attached["downloaded"] and attached["revision"] == ATTACH_REVISION
        loaded = app.load(model_id)
        assert loaded["state"] == "ready"
        _real_decision(app, model_id)
        app.unload(model_id)
        assert app.model(model_id) is None
        removed = app.delete(f"/api/attach/{model_id}")
        created = False
        assert removed and not output.exists()
    finally:
        try:
            if job_started:
                app.delete("/api/attach")
                app.wait_job("attach", LOAD_TIMEOUT)
            if app.model(model_id):
                app.unload(model_id)
            if created and model_id in {m["id"] for m in app.get("/api/models")["models"]}:
                app.delete(f"/api/attach/{model_id}")
        finally:
            assert app.stop() == []


def test_finetune_real_private_lifecycle(tmp_path):
    app = _owned_app(tmp_path, "release-finetune")
    name = "release-" + uuid.uuid4().hex[:12]
    model_id = TRAIN_MODEL
    dataset = tmp_path / "labelled.jsonl"
    options_before = None
    adapter = None
    job_started = False
    try:
        models_response = app.get("/api/models")
        model = next((m for m in models_response["models"] if m["id"] == model_id and m["downloaded"]), None)
        if not model:
            pytest.skip(f"cached bf16 {TRAIN_MODEL} training base is unavailable; no download was attempted")
        assert model["port"] == "bf16" and model["recurrent"], f"unexpected training model metadata: {model}"
        variant = _cached_variant(models_response["models_dir"], model_id)
        assert variant is not None, f"offline catalog metadata is missing for cached model {model_id}"
        snapshot = catalog.is_downloaded(variant, Path(models_response["models_dir"]))
        if not snapshot or variant.cache_revision != TRAIN_REVISION or snapshot.name != TRAIN_REVISION:
            pytest.skip(f"cached {TRAIN_MODEL}@{TRAIN_REVISION} snapshot is absent; no download was attempted")
        _private_models_root(app, tmp_path, model_id, snapshot)
        capability = app.get("/api/finetune")
        if not capability["available"]:
            pytest.skip(f"fine-tuning is unavailable: {capability.get('reason') or capability.get('reason_code')}")
        assert not app.model(model_id), "isolated app unexpectedly loaded the training base"

        dataset.write_text(
            "".join(
                json.dumps(
                    {
                        "state": f"Order {i} arrived damaged; customer requests help.",
                        "question": "Choose the appropriate response.",
                        "options": ["Refund the customer", "Ignore the request"],
                        "gold": 0,
                        "group": f"release-group-{i:02d}",
                    },
                    ensure_ascii=False,
                )
                + "\n"
                for i in range(40)
            ),
            encoding="utf-8",
        )
        dataset.chmod(0o600)
        assert dataset.stat().st_mode & 0o077 == 0
        options_before = app.get("/api/models/options", params={"id": model_id})["options"]
        assert options_before.get("revision") in (None, TRAIN_REVISION)
        app.put("/api/models/options", {"id": model_id, "options": {**options_before, "revision": TRAIN_REVISION}})
        app.post(
            "/api/finetune",
            {
                "id": model_id,
                "input": str(dataset),
                "out_name": name,
                "epochs": 2,
                "lr": 0.0001,
                "rank": 2,
                "alpha": 4,
                "holdout": 0.25,
                "max_len": 128,
                "max_steps": 2,
            },
        )
        job_started = True
        job = app.wait_job("finetune", LOAD_TIMEOUT)
        job_started = False
        assert job["phase"] == "done", job
        trained = next(
            (r for r in app.get("/api/finetune", params={"id": model_id})["results"] if r["name"] == name), None
        )
        assert trained and trained["ready"] and trained["adapter"], trained
        assert trained["steps"] == 2 and trained["heldout_lines"] > 0 and trained["train_decisions"] > 0, trained
        adapter = trained["adapter"]
        assert Path(trained["output"]).is_dir() and (Path(trained["output"]) / "finetune.json").is_file()
        selected_options = {
            **options_before,
            "revision": TRAIN_REVISION,
            "adapter": adapter,
            "mode": "eager",
            "device": "cpu",
        }
        app.put("/api/models/options", {"id": model_id, "options": selected_options})
        loaded = app.load(model_id, selected_options)
        assert loaded["state"] == "ready" and loaded["options"]["adapter"] == adapter
        command = loaded["command"]
        assert Path(command[command.index("--adapter") + 1]).resolve() == Path(adapter).resolve()
        assert isinstance(loaded["entry"].get("adapter"), str) and loaded["entry"]["adapter"]
        _real_decision(app, model_id)
        app.unload(model_id)
        assert app.model(model_id) is None
        app.put("/api/models/options", {"id": model_id, "options": options_before})
        adapter = None
        removed = app.post("/api/finetune/delete", {"id": model_id, "name": name})
        assert removed and not Path(trained["output"]).exists()
    finally:
        try:
            if job_started:
                app.delete("/api/finetune")
                app.wait_job("finetune", LOAD_TIMEOUT)
            if app.model(model_id):
                app.unload(model_id)
            if options_before is not None:
                current = app.get("/api/models/options", params={"id": model_id})["options"]
                if current.get("revision") == TRAIN_REVISION and current.get("adapter") in (None, adapter):
                    app.put("/api/models/options", {"id": model_id, "options": options_before})
            results = app.get("/api/finetune", params={"id": model_id})["results"]
            if any(r["name"] == name for r in results) and not app.model(model_id):
                app.post("/api/finetune/delete", {"id": model_id, "name": name})
        finally:
            assert app.stop() == []
