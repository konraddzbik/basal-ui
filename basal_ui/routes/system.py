"""System API routes."""

from functools import partial
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import JSONResponse

from .. import engine, history_audio, memory
from ..history_audio import BUDGET as HISTORY_AUDIO_BUDGET
from ._shared import all_variants as shared_all_variants
from .context import AppContext


def create_router(context: AppContext):
    router = APIRouter()
    app = router
    fleet = context.fleet
    settings_mod = context.settings
    addon_manager = context.addon_manager
    backend_manager = context.backend_manager
    hw = context.hardware_fn
    ui_version = context.ui_version_fn
    all_variants = partial(shared_all_variants, context)

    def memory_settings_response():
        current = context.hardware_fn()
        return {
            "settings": context.settings.memory_settings(),
            "hardware_budget_bytes": current.memory_bytes,
            "available_bytes": current.available_bytes,
        }

    @router.get("/api/memory/live")
    def live_memory():
        providers = memory.PROVIDERS if context.memory_providers is None else context.memory_providers
        return memory.snapshot(context.fleet, providers, context.hardware_fn)

    @router.get("/api/memory/history")
    def memory_history(range: str = "24h"):
        try:
            return context.stats.memory_history(range)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/api/memory")
    def get_memory():
        return memory_settings_response()

    @router.put("/api/memory")
    def put_memory(body: dict = Body(...)):
        try:
            with context.fleet.lock:
                context.settings.update_memory(body)
                context.fleet.refresh_idle_settings()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return memory_settings_response()

    @app.get("/api/addons")
    def get_addons():
        return addon_manager.inventory()

    @app.post("/api/addons", status_code=202)
    def install_addon(body: dict = Body(...)):
        try:
            return addon_manager.install(body)
        except (ValueError, RuntimeError) as exc:
            return JSONResponse(
                {"detail": str(exc), "code": "addon_install_refused", "params": {"message": str(exc)}},
                status_code=400 if isinstance(exc, ValueError) else 409,
            )

    @app.delete("/api/addons")
    def cancel_addon():
        return addon_manager.cancel()

    @app.get("/api/backends")
    def get_backends(refresh: bool = False):
        try:
            return backend_manager.inventory(refresh)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/api/backends/tests")
    def get_backend_tests():
        with backend_manager.lock:
            return {"tests": backend_manager.records()}

    @app.post("/api/backends/tests", status_code=202)
    def start_backend_test(body: dict = Body(...)):
        try:
            return backend_manager.start(body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except (RuntimeError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/backends/tests/{test_id}")
    def cancel_backend_test(test_id: str):
        with backend_manager.lock:
            record = backend_manager.tests.get(test_id)
            if record is None:
                raise HTTPException(404, "Unknown test session")
            if record["status"] == "starting":
                fleet.jobs.cancel("backend-test")
            if record["restoring"]:
                fleet.jobs.cancel("backend-restore")
        return {"cancelled": test_id}

    @app.post("/api/backends/tests/{test_id}/restore", status_code=202)
    def restore_backend_models(test_id: str):
        try:
            return backend_manager.restore(test_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
    @app.get("/api/hardware")
    def get_hardware():
        return hw().to_dict()

    def settings_response():
        from huggingface_hub.constants import HF_HUB_CACHE

        models = Path(settings_mod.models_dir()).resolve()
        default = Path(HF_HUB_CACHE).resolve()
        return {
            "models_dir": str(models),
            "default_models_dir": str(default),
            "is_default": models == default,
            "check_updates": settings_mod.check_updates(),
            "keep_history_audio": settings_mod.keep_history_audio(),
            "history_audio_budget_bytes": HISTORY_AUDIO_BUDGET,
            "history_audio_available": history_audio.supported(),
        }

    @app.get("/api/settings")
    def get_settings():
        return settings_response()

    @app.put("/api/settings")
    def put_settings(body: dict = Body(...)):
        models_dir = body.get("models_dir")
        check_updates = body.get("check_updates")
        if "check_updates" in body and not isinstance(check_updates, bool):
            raise HTTPException(400, "check_updates must be a boolean")
        if "keep_history_audio" in body and not isinstance(body["keep_history_audio"], bool):
            raise HTTPException(400, "keep_history_audio must be a boolean")
        if body.get("keep_history_audio") and not history_audio.supported():
            return JSONResponse(
                {
                    "detail": "History audio retention is unavailable on this platform.",
                    "code": "history_audio_unsupported",
                },
                status_code=400,
            )
        if models_dir is not None and not isinstance(models_dir, str):
            raise HTTPException(400, "models_dir must be a string or null")
        try:
            if "models_dir" in body:
                fleet.while_idle(lambda: settings_mod.set_models_dir(models_dir))
            if "check_updates" in body:
                settings_mod.set_check_updates(check_updates)
            if "keep_history_audio" in body:
                settings_mod.set_keep_history_audio(body["keep_history_audio"])
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return settings_response()
    @app.get("/api/updates")
    def get_updates():
        from packaging.version import InvalidVersion, Version

        from .. import updates

        def newer(latest, installed):
            try:
                return latest is not None and Version(latest) > Version(installed)
            except InvalidVersion:
                return False

        enabled = settings_mod.check_updates()
        latest, error = updates.latest(updates.UI_REPO) if enabled else (None, None)
        installed = ui_version()
        engine_status = engine.status()
        engine_latest, engine_error = updates.latest(updates.ENGINE_REPO) if enabled else (None, None)
        variants, source = all_variants()
        # only the hub catalog is the whole catalog: the cache fallback would seed (or report) a partial list
        new_models = settings_mod.update_seen_ids(v.id for v in variants) if source == "hub" else []
        return {
            "enabled": enabled,
            "installed": installed,
            "latest": latest,
            "url": f"https://github.com/{updates.UI_REPO}/releases/tag/v{latest}" if latest else None,
            "newer": newer(latest, installed),
            "error": error,
            "new_models": new_models,
            "catalog": source,
            "engine": {
                **engine_status,
                "latest": engine_latest,
                "error": engine_error,
                "newer": newer(engine_latest, engine_status["version"]),
                "latest_supported": engine_latest is not None and engine.supported(engine_latest),
                "url": (
                    f"https://github.com/{updates.ENGINE_REPO}/releases/tag/v{engine_latest}" if engine_latest else None
                ),
            },
        }

    @app.post("/api/updates/seen")
    def mark_updates_seen():
        variants, source = all_variants()
        if source == "hub":
            settings_mod.mark_models_seen(v.id for v in variants)
        return get_updates()

    return router
