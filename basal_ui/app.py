"""basal-ui: a local web app that detects the hardware, suggests basal models (size and format), downloads them,
starts basal-serve for each and runs decisions in a playground.

  basal-ui --port 7860      then open http://127.0.0.1:7860

Every loaded model runs in its own basal-serve subprocess on a free loopback port that only basal-ui knows;
/api/decide and the API server (basal_ui/gateway.py, one port for every model, with its API keys) forward to it, so a
crashed or unloaded model never takes the UI down.
"""

import argparse
import asyncio
import base64
import dataclasses
import ipaddress
import json
import os
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import anyio
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import catalog, engine, hardware, history_audio, memory, settings
from . import options as load_options
from .addons import AddonManager
from .errors import CodedError
from .fetch import FetchError, FetchManager
from .fleet import Fleet
from .gateway import Gateway
from .history import History
from .history_audio import BUDGET as HISTORY_AUDIO_BUDGET
from .memory_sampler import MemorySampler
from .routes.context import AppContext
from .routes.models import create_router as create_models_router
from .routes.server_tools import create_router as create_server_tools_router
from .routes.servers import create_router as create_servers_router
from .routes.system import create_memory_router
from .routes.workflows import create_router as create_workflows_router
from .routes._shared import adapter_calibration_summary as shared_adapter_calibration_summary
from .routes._shared import calibration_fit_settings as shared_calibration_fit_settings
from .routes._shared import calibration_settings as shared_calibration_settings
from .routes._shared import calibrations_response as shared_calibrations_response
from .routes._shared import downloaded as shared_downloaded
from .routes._shared import resolve_shipped_calibration as shared_resolve_shipped_calibration
from .stats import Stats

STATIC = Path(__file__).parent / "static"
EXAMPLES = Path(__file__).parent / "examples"
MEDIA = EXAMPLES / "media"  # the files the bundled examples name in media[i].file
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac"}
AUTO_LOAD_STOP_S = 30  # shutdown waits this long for a stalled auto-load (catalog, download) before moving on
SCHEDULE_INTERVAL_S = 30


def _inline(m):
    """A bundled media item {"type", "file"} -> {"type", "data": data URL}; the file lives in basal_ui/examples/media/."""
    name = m["file"]
    if Path(name).name != name:
        raise ValueError(f"media file must be a bare name, got {name!r}")
    path = MEDIA / name
    return {
        "type": m["type"],
        "data": f"data:{MIME[path.suffix]};base64,{base64.b64encode(path.read_bytes()).decode()}",
    }


def examples():
    """The engine's bundled examples (basal-viz's list) and basal-ui's own requests (basal_ui/examples: every advanced
    question type, and media examples), in basal-viz's shape. Media examples name their files (media[i].file, inlined
    as data URLs into the request) and may carry "elements", the boxes of a choice question's options in an image:
    both stay outside the request, as "media_files" (aligned with request.media) and "elements"."""
    from basal.run import to_request
    from basal.viz import examples as engine_examples

    out = engine_examples()
    for path in sorted(EXAMPLES.glob("*.jsonl")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            elements = item.pop("elements", None)
            ex = {"file": path.stem, "id": item.get("id") or f"{path.stem}-{n + 1}", "request": to_request(item)}
            if item.get("media"):
                ex["media_files"] = [m.get("file") for m in item["media"]]
                ex["request"]["media"] = [_inline(m) if "file" in m else m for m in item["media"]]
            if elements:
                ex["elements"] = elements
            out.append(ex)
    return out


def ui_version():
    """basal-ui's installed version ("0" in a source tree that was never installed)."""
    import importlib.metadata

    try:
        return importlib.metadata.version("basal-ui")
    except importlib.metadata.PackageNotFoundError:
        return "0"


def _canonical_hostname(host):
    try:
        return ipaddress.IPv6Address(host).compressed
    except ValueError:
        return host.lower()


def _trusted_host_allowlist(allowed_hosts):
    """Canonicalize literal IPv6 hosts and bracket them for TrustedHostMiddleware."""
    hosts = []
    for host in allowed_hosts:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            hosts.append(host)
        else:
            hosts.append(f"[{address.compressed}]" if address.version == 6 else host)
    return hosts


def _origin_authority_has_valid_port(authority):
    if authority.startswith("["):
        closing = authority.find("]")
        if closing < 0:
            return False
        suffix = authority[closing + 1 :]
        if not suffix:
            return True
        port = suffix[1:] if suffix.startswith(":") else ""
        return bool(suffix.startswith(":") and port.isascii() and port.isdigit())
    if authority.count(":") > 1:
        return False
    _, delimiter, port = authority.rpartition(":")
    return not delimiter or bool(port.isascii() and port.isdigit())


def host_middleware(app, allowed_hosts):
    """Apply basal-ui's Host-header allowlist to an ASGI app."""
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_trusted_host_allowlist(allowed_hosts))
    return app


def create_app(
    catalog_fn=catalog.list_variants,
    hardware_fn=hardware.detect,
    fleet=None,
    settings_mod=settings,
    allowed_hosts=("127.0.0.1", "localhost", "::1"),
    gateway=None,
    stats=None,
    history=None,
    addons=None,
    fetch_manager=None,
    finetune=None,
    preset_fetch_manager=None,
    mcp_importer=None,
    schedules=None,
    memory_providers=None,
    memory_sampler=None,
    inspector=None,
    backends=None,
) -> FastAPI:
    stats = stats or Stats(settings_mod.stats_path())
    sampler = (
        memory_sampler
        if memory_sampler is not None
        else MemorySampler(
            stats,
            lambda: memory.snapshot(
                fleet,
                memory.PROVIDERS if memory_providers is None else memory_providers,
                hardware_fn,
                include_models=False,
            ),
        )
    )
    history = history or History(settings_mod.history_path())
    fleet = fleet or Fleet(
        models_dir_fn=settings_mod.models_dir,
        platform_fn=lambda: hardware_fn().platform,
        settings_mod=settings_mod,
        hardware_fn=hardware_fn,
        stats=stats,
        history=history,
    )
    gateway = gateway or Gateway(fleet, settings_mod, stats)
    addon_manager = addons or AddonManager(fleet, hardware_fn)
    fetch_manager = fetch_manager or FetchManager()
    from .finetune import FineTune

    finetune_manager = finetune or FineTune(fleet, settings_mod, hardware_fn, addon_manager)
    preset_fetch_manager = preset_fetch_manager or FetchManager(presets=True)
    mcp_importer = mcp_importer or FetchManager("basal_ui.mcp_import", timeout=30)
    from . import batch, paths
    from .schedules import SchedulerBusy, Schedules, validate

    schedule_stop = threading.Event()
    schedules = schedules or Schedules(
        settings_mod, fleet, partial(batch.start_scheduled, fleet, settings_mod, schedule_stop)
    )
    allowed_hosts = tuple(allowed_hosts)
    from .inspect import Inspector, inspect_app, inspectable

    inspector = inspector if inspector is not None else Inspector()
    active_inspect_reservation = None
    inspect_generation = 0

    def hw():
        return hardware_fn()

    class AttachedCalibrationMetadataError(CodedError, ValueError):
        def __init__(self, detail):
            super().__init__(400, "attached_calibration_metadata", detail)

    def check_attached_calibration(variant, path, options):
        if variant.family != "attached":
            return
        if not engine.feature("attach"):
            raise ValueError("attached models need engine 2.5")
        if not path:
            return
        from basal.server import calibration_mismatch

        from . import calibration

        local = Path(variant.local_dir) if variant.local_dir else None
        if local is None or local.parent.is_symlink() or local.is_symlink():
            raise ValueError("attached model files are missing")
        cal = calibration.load(path)
        fitted = cal.get("fitted_on")
        try:
            metadata = json.loads((local / "basal.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise AttachedCalibrationMetadataError(f"attached model metadata is missing or invalid: {exc}") from exc
        if not isinstance(metadata, dict):
            raise AttachedCalibrationMetadataError("attached model metadata must be an object")
        if catalog.is_downloaded(variant, settings_mod.models_dir()) is None:
            raise ValueError("attached model files are missing")
        adapter = None
        if options.get("adapter"):
            from types import SimpleNamespace

            from basal.adapter import identity

            try:
                adapter = SimpleNamespace(identity=identity(options["adapter"]))
            except SystemExit as exc:
                raise ValueError(str(exc)) from exc
        if (
            not isinstance(fitted, dict)
            or not fitted.get("model")
            or calibration_mismatch(cal, str(local), local, **({"adapter": adapter} if adapter else {}))
            or cal.get("prompt", 1) != metadata.get("prompt")
        ):
            raise ValueError("calibration was not fitted for this attached model and prompt format")

    def prepare(variant, media, options):
        """(assessment, the non-default load options) of a load; ValueError says why this machine cannot load it so:
        an unavailable mode, invalid options, or a variant the default mode cannot serve."""
        if variant.family == "attached" and not engine.feature("attach"):
            raise ValueError("attached models need engine 2.5")
        current = hw()
        assessment = catalog.assess(variant, current)
        merged = load_options.validate(options, assessment.mode, media)
        local = catalog.is_downloaded(variant, settings_mod.models_dir(), revision=merged.get("revision"))
        finetune_manager.check_adapter(variant.id, local, merged.get("adapter"))
        check_attached_calibration(variant, settings_mod.calibration_selection().get(variant.id), merged)
        if variant.family == "attached" and merged.get("revision") not in (None, variant.cache_revision):
            raise ValueError("attached model revision cannot be changed")
        if media:
            modes = {m["mode"]: m for m in load_options.available_media_modes(assessment, current)}
            chosen = modes.get(merged["mode"] or "eager")
            if chosen is None:
                raise ValueError("--media on needs --mode eager or vllm (the media paths of basal-omni)")
            if not chosen["available"]:
                raise ValueError(chosen["reason"])
            assessment = dataclasses.replace(assessment, mode=merged["mode"] or "eager")
        elif merged["mode"]:
            mode = next(
                m for m in load_options.available_modes(variant, current, assessment) if m["mode"] == merged["mode"]
            )
            if not mode["available"]:
                raise ValueError(f"--mode {merged['mode']}: {mode['reason']}")
            assessment = dataclasses.replace(assessment, mode=merged["mode"])
        elif not assessment.runnable:
            raise ValueError(assessment.reason)
        load_options.check_combination(variant, current, merged, assessment.mode, media)
        sized = catalog.assess(variant, current, {**merged, "mode": assessment.mode})
        assessment = dataclasses.replace(
            assessment, est_memory_bytes=sized.est_memory_bytes, fit=sized.fit, fit_now=sized.fit_now
        )
        return assessment, load_options.non_default(merged)

    auto_load_stop = threading.Event()
    auto_load_lock = threading.Lock()
    decision_server_lock = threading.Lock()

    def _stop_auto_load():
        with auto_load_lock:
            auto_load_stop.set()

    def _auto_load():
        try:
            variants, _ = all_variants()
        except Exception as exc:  # the catalog is unavailable: nothing to load
            print(f"basal-ui: auto-load skipped: {exc}", file=sys.stderr)
            fleet.event("warn", f"auto-load skipped: {exc}")
            return
        for last in settings_mod.last_models():
            if auto_load_stop.is_set():
                return
            try:
                variant = next((v for v in variants if v.id == last["id"]), None)
                if variant is None:
                    raise ValueError("model is unknown")
                assessment, options = prepare(variant, last.get("media", False), last.get("options"))
                with auto_load_lock:
                    if not auto_load_stop.is_set():
                        fleet.load(assessment, media=last.get("media", False), options=options)
                        fleet.event("info", f"auto-load: {last['id']}")
            except Exception as exc:
                print(f"basal-ui: auto-load of {last['id']} skipped: {exc}", file=sys.stderr)
                fleet.event("warn", f"auto-load of {last['id']} skipped: {exc}")

    def schedule_timer():
        while not schedule_stop.wait(SCHEDULE_INTERVAL_S):
            try:
                schedules.run_due()
            except Exception as exc:  # noqa: BLE001 — keep the timer alive and expose errors
                fleet.event("error", f"scheduled Batch scan failed: {exc}")

    @asynccontextmanager
    async def lifespan(_app):
        auto_load_thread = None

        def restore_servers():
            with decision_server_lock:
                for record in settings_mod.decision_servers():
                    fleet.attach_decision_server(record)

        await asyncio.to_thread(restore_servers)
        if settings_mod.load().get("auto_load") and settings_mod.last_models():
            auto_load_thread = threading.Thread(target=_auto_load, daemon=True)
            auto_load_thread.start()
        inspector.bind(asyncio.get_running_loop())  # the explainer's batching loop runs on this one
        await asyncio.to_thread(gateway.start)
        fleet.start_idle_timer()
        schedule_stop.clear()
        schedule_thread = threading.Thread(target=schedule_timer, name="basal-ui-schedules", daemon=True)
        schedule_thread.start()
        _app.state.schedule_thread = schedule_thread
        if sampler is not False:
            sampler.start()
            _app.state.memory_sampler = sampler
        yield
        if sampler is not False:
            await asyncio.to_thread(sampler.stop)
        schedule_stop.set()
        await mcp_importer.close()
        await preset_fetch_manager.close()
        await fetch_manager.close()
        await asyncio.to_thread(fleet.stop_idle_timer)
        await asyncio.to_thread(schedule_thread.join)
        await asyncio.to_thread(_stop_auto_load)
        if auto_load_thread is not None:
            await asyncio.to_thread(auto_load_thread.join, AUTO_LOAD_STOP_S)
            if auto_load_thread.is_alive():  # auto_load_stop keeps it from loading anything once it wakes up
                fleet.event("warn", "shutdown: auto-load is still running (catalog or download stalled); continuing")
        while not await asyncio.to_thread(gateway.stop):
            fleet.event("error", "API server shutdown is still draining; waiting before tearing down shared state")
            await asyncio.sleep(1)
        # Inspection's worker and pending load callbacks need this event loop to finish while shutdown waits.
        await asyncio.to_thread(inspector.stop)
        await asyncio.to_thread(fleet.shutdown)
        await asyncio.to_thread(schedules.shutdown)
        await asyncio.to_thread(stats.close)
        await asyncio.to_thread(settings_mod.remove_keys_file)

    app = FastAPI(title="basal-ui", lifespan=lifespan)

    @app.exception_handler(CodedError)
    async def coded_error_handler(_request: Request, exc: CodedError):
        return JSONResponse(
            {"detail": exc.detail, "code": exc.code, **exc.params},
            status_code=exc.status,
        )

    app.state.addons = addon_manager
    app.state.finetune = finetune_manager

    def feature_refusal(status, message, code, **params):
        return JSONResponse(
            {"detail": message, "code": code, "params": {"message": message, **params}}, status_code=status
        )

    app.include_router(create_server_tools_router(mcp_importer))
    route_context = AppContext(fleet, settings_mod, stats, hardware_fn, memory_providers)
    downloaded = partial(shared_downloaded, route_context)
    app.include_router(create_memory_router(route_context))

    app.state.schedules = schedules

    @app.middleware("http")
    async def protect_engine_installation(request: Request, call_next):
        paths = (
            "/api/load",
            "/api/unload",
            "/api/restart",
            "/api/download",
            "/api/decide",
            "/api/benchmark",
            "/api/calibrate",
            "/api/finetune",
            "/api/finetune/delete",
            "/api/batch",
            "/api/inspect",
            "/api/models/delete",
            "/api/attach",
        )
        if (
            request.method == "POST"
            and (
                request.url.path in paths
                or request.url.path.startswith("/api/backends/tests")
                or (
                    request.url.path.startswith("/api/cascades/")
                    and request.url.path.rsplit("/", 1)[-1] in ("start", "stop")
                )
                or (request.url.path.startswith("/api/schedules/") and request.url.path.endswith("/run"))
            )
            and addon_manager.busy()
        ):
            return JSONResponse(
                {"detail": "model operations are unavailable during Engine add-on installation", "code": "addon_busy"},
                status_code=409,
            )
        return await call_next(request)

    if STATIC.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.mount(
        "/viz",
        inspect_app(
            inspector.explainer,
            examples,
        ),
    )  # basal-viz for the Inspect view

    @app.middleware("http")
    async def refuse_cross_origin(request: Request, call_next):
        origins = [value for name, value in request.scope.get("headers", ()) if name.lower() == b"origin"]
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and origins:
            wildcard = "*" in allowed_hosts
            refused = len(origins) != 1 or not origins[0].strip(b" \t")
            if not refused:
                origin = origins[0].decode("latin1")
                try:
                    parsed = urlsplit(origin)
                    origin_host = parsed.hostname
                    origin_port = parsed.port
                    request_port = request.url.port
                    request_host = request.url.hostname
                except ValueError:
                    parsed, origin_host = None, None
                    origin_port = request_port = None
                    request_host = None
                if parsed is not None:
                    origin_port = origin_port if origin_port is not None else (443 if parsed.scheme == "https" else 80)
                    request_port = (
                        request_port if request_port is not None else (443 if request.url.scheme == "https" else 80)
                    )
                    authority = origin.partition("://")[2]
                    refused = (
                        origin_host is None
                        or not parsed.netloc
                        or not _origin_authority_has_valid_port(parsed.netloc)
                        or any(char in authority for char in "/?#")
                        or (
                            wildcard
                            and (
                                request_host is None
                                or _canonical_hostname(origin_host) != _canonical_hostname(request_host)
                            )
                        )
                        or (
                            not wildcard
                            and _canonical_hostname(origin_host)
                            not in {_canonical_hostname(host) for host in allowed_hosts}
                        )
                        or parsed.scheme != request.url.scheme
                        or parsed.username is not None
                        or parsed.password is not None
                        or origin_port != request_port
                    )
                else:
                    refused = True
            if refused:
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def page_headers(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        # the page, its scripts and the embedded inspector revalidate: an updated basal-ui must not run cached code
        # against the new API (the ETag keeps an unchanged file a 304)
        if path.startswith("/static/") or path in ("/", "/viz", "/viz/"):
            response.headers["Cache-Control"] = "no-cache"
        if response.headers.get("content-type", "").startswith("text/html"):  # no framing by other sites
            response.headers["X-Frame-Options"] = "SAMEORIGIN"
            response.headers["Content-Security-Policy"] = "frame-ancestors 'self'"
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    def all_variants(cache_dir=None, refresh=False):
        variants, source = catalog_fn(cache_dir=cache_dir or settings_mod.models_dir(), refresh=refresh)
        variants = [*variants, *catalog.attached_variants(settings_mod.attached_models(), settings_mod.models_dir())]
        return variants, source

    def find_variant(model_id):
        variants, _ = all_variants()
        variant = next((v for v in variants if v.id == model_id), None)
        if variant is None:
            raise HTTPException(400, f"unknown model {model_id!r}")
        return variant









    from .backends import Manager as BackendManager

    backend_manager = (
        backends
        if backends is not None
        else BackendManager(fleet, lambda: all_variants()[0], hardware_fn, settings_mod)
    )
    app.state.backends = backend_manager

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

    @app.exception_handler(getattr(settings_mod, "HistoryAudioPolicyError", settings.HistoryAudioPolicyError))
    async def history_audio_policy_error(_request: Request, _exc: settings.HistoryAudioPolicyError):
        return JSONResponse(
            {"detail": "History audio setting is unavailable.", "code": "history_audio_policy_unavailable"},
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )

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

        from . import updates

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











    @app.get("/api/stats")
    def get_stats():
        return stats.snapshot()

    @app.get("/api/traffic")
    def get_traffic(minutes: int = 15):
        if minutes not in (15, 60):
            raise HTTPException(400, "minutes must be 15 or 60")
        return stats.traffic_snapshot(minutes)

    @app.get("/api/traffic/history")
    def get_traffic_history(range: str = "24h"):
        try:
            return stats.traffic_history(range)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/stats")
    def reset_stats():
        stats.reset()
        return {"reset": "all"}

    @app.delete("/api/stats/{model_id:path}")
    def reset_model_stats(model_id: str):
        stats.reset(model_id)
        return {"reset": model_id}
















    @app.post("/api/inspect", status_code=202)
    def post_inspect(body: dict = Body(...)):
        from . import calibration

        nonlocal active_inspect_reservation, inspect_generation
        variant = find_variant(body.get("id"))
        current = hw()
        reason = inspectable(variant, current)
        if reason:
            raise HTTPException(400, reason)
        assessment = catalog.assess(variant, current)
        try:
            options = load_options.validate(settings_mod.load_options(variant.id), assessment.mode)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        local_dir = downloaded(variant, revision=options.get("revision"))
        cal = body.get("calibration")
        if cal is not None and cal not in {f["file"] for f in calibration.listing(variant.id, settings_mod)}:
            raise HTTPException(400, f"{cal!r} is not one of the calibrations of {variant.id} in basal-ui")
        orders = body.get("orders")
        if isinstance(orders, bool) or orders not in (None, 1, 2):
            raise HTTPException(400, "orders must be 1, 2 or null (the model's own)")
        start_ready = threading.Event()
        abort = threading.Event()
        with fleet.lock:
            job = fleet.jobs.get("inspect")
            if job is not None and job.running:
                raise HTTPException(409, "the inspector is loading a model")
            inspect_generation += 1
            reservation = f"inspect:{inspect_generation}"
            previous = active_inspect_reservation
            needed = assessment.est_memory_bytes
            try:
                fleet.reserve(reservation, needed, replacing=previous)
            except RuntimeError as exc:
                fleet.release(reservation)
                raise HTTPException(409, str(exc)) from exc

            def start(accepted_job):
                nonlocal active_inspect_reservation
                start_ready.wait()
                started = False
                try:
                    if abort.is_set():
                        accepted_job.request_cancel("inspection replacement failed")
                    accepted_job.check()
                    result = inspector.start(
                        accepted_job,
                        variant,
                        local_dir,
                        current,
                        cal,
                        orders,
                        on_exit=lambda: fleet.release(reservation),
                    )
                    started = True
                    return result
                finally:
                    if not started:
                        with fleet.lock:
                            fleet.release(reservation)
                            if active_inspect_reservation == reservation:
                                active_inspect_reservation = None

            try:
                accepted = fleet.jobs.start("inspect", variant.id, variant.id, start)
                accepted_job = fleet.jobs.get("inspect")
            except RuntimeError as exc:
                fleet.release(reservation)
                raise HTTPException(409, str(exc)) from exc
            except BaseException:
                fleet.release(reservation)
                raise
        try:
            if not inspector.stop(drain=True):
                raise RuntimeError("inspection requests are still draining")
        except BaseException as exc:
            abort.set()
            accepted_job.request_cancel("inspection replacement failed")
            start_ready.set()
            with fleet.lock:
                fleet.release(reservation)
            if isinstance(exc, RuntimeError):
                raise HTTPException(409, str(exc)) from exc
            raise
        with fleet.lock:
            if reservation in fleet.reserved:
                active_inspect_reservation = reservation
            start_ready.set()
        return accepted

    @app.delete("/api/inspect")
    def stop_inspect():
        fleet.jobs.cancel("inspect")
        inspector.stop()
        fleet.event("info", "inspector stopped")
        return inspector.state()

    @app.get("/api/inspect")
    def get_inspect():
        return inspector.state()

    @app.post("/api/paths/check")
    def check_path(body: dict = Body(...)):
        """Return bounded, read-only facts about a path used by Batch."""
        from . import paths

        preset = body.get("preset")
        if preset not in (None, ""):
            if not isinstance(preset, str):
                return JSONResponse({"detail": "preset must be a string", "code": "batch_preset_type"}, status_code=400)
            if not engine.feature("presets"):
                return JSONResponse(
                    {"detail": "Batch presets need Engine 2.5", "code": "batch_presets_unavailable"}, status_code=400
                )
            from basal.presets import names

            if preset not in names():
                return JSONResponse(
                    {
                        "detail": f"unknown preset {preset!r}",
                        "code": "batch_preset_unknown",
                        "params": {"preset": str(preset)},
                    },
                    status_code=400,
                )
        else:
            preset = None
        try:
            return paths.check(body.get("path"), body.get("kind"), preset)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/fetch")
    def fetch_url(request: Request, body: dict = Body(...)):
        try:
            url = body.get("url")
            if not isinstance(url, str):
                raise FetchError("Enter an absolute HTTP or HTTPS URL.", "fetch_address_refused", 400)
            return anyio.from_thread.run(fetch_manager.run, url, request)
        except FetchError as exc:
            return JSONResponse({"detail": str(exc), "code": exc.code}, status_code=exc.status)


    def schedule_definition(body):
        try:
            spec = validate(body)
            for key in ("input_dir", "output_dir"):
                result = paths.check(spec[key], key)
                if not result["ok"]:
                    raise ValueError(f"{key}: {result['code']}")
            return spec
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/schedules")
    def list_schedules():
        return {"schedules": schedules.list()}

    @app.post("/api/schedules", status_code=201)
    def create_schedule(body: dict = Body(...)):
        try:
            return schedules.create(schedule_definition(body))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.put("/api/schedules/{schedule_id}")
    def update_schedule(schedule_id: str, body: dict = Body(...)):
        try:
            validator = validate if set(body) <= {"paused", "paused_reason"} else schedule_definition
            return schedules.update(schedule_id, body, validator)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/schedules/{schedule_id}")
    def delete_schedule(schedule_id: str):
        try:
            schedules.delete(schedule_id)
            return {"deleted": schedule_id}
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc

    @app.post("/api/schedules/{schedule_id}/pause")
    def pause_schedule(schedule_id: str):
        try:
            return schedules.update(schedule_id, {"paused": True}, validate)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc

    @app.post("/api/schedules/{schedule_id}/resume")
    def resume_schedule(schedule_id: str):
        try:
            return schedules.update(schedule_id, {"paused": False, "paused_reason": None}, validate)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc

    @app.post("/api/schedules/{schedule_id}/run")
    def run_schedule(schedule_id: str):
        try:
            return schedules.run_now(schedule_id)
        except SchedulerBusy as exc:
            raise HTTPException(409, {"code": "schedule_owned", "detail": str(exc)}) from exc
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/schedules/{schedule_id}/preview")
    def preview_schedule(schedule_id: str):
        try:
            return schedules.preview(schedule_id)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/schedules/{schedule_id}/runs")
    def schedule_runs(schedule_id: str, cursor: int = 0):
        if cursor < 0:
            raise HTTPException(400, "cursor must be non-negative")
        try:
            return schedules.runs(schedule_id, cursor)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc




    @app.get("/api/history")
    def get_history(
        model: str | None = None,
        source: str | None = None,
        q: str | None = None,
        limit: int = 100,
        before: str | None = None,
        after: str | None = None,
        order: str = "desc",
    ):
        if order not in ("asc", "desc"):
            raise HTTPException(400, "order must be asc or desc")
        items = history.list(
            model=model or None,
            source=source or None,
            q=q or None,
            limit=max(1, min(limit, 500)),
            before=before,
            after=after,
            order=order,
        )
        return {"items": items, "models": history.models()}

    @app.get("/api/history/{record_id}")
    def get_history_record(record_id: str, replay: bool = False):
        record = history.detail(record_id, replay=replay)
        if record is None:
            raise HTTPException(404, f"unknown history record {record_id!r}")
        return JSONResponse(record, headers={"Cache-Control": "no-store"})

    @app.delete("/api/history")
    def clear_history():
        return {"cleared": history.clear()}

    @app.get("/api/logs")
    def get_logs(source: str = "basal-ui", after: int = 0, generation: str | None = None):
        with fleet.lock:
            buffers = dict(fleet.logs)
            runners = dict(fleet.runners)
        if source not in buffers:
            raise HTTPException(404, f"unknown log source {source!r}")
        sources = [{"id": "basal-ui", "state": "ui"}]
        loaded = [key for key in runners if key in buffers]
        jobs = fleet.jobs.states()
        job_logs = [key for key in buffers if key.startswith("job:")]
        gone = [key for key in buffers if key != "basal-ui" and key not in runners and key not in job_logs]
        sources += [{"id": key, "state": runners[key].state} for key in loaded]
        sources += [
            {"id": key, "state": "running" if jobs.get(key[4:], {}).get("running") else "done"} for key in job_logs
        ]
        sources += [{"id": key, "state": "gone"} for key in gone]
        buffer = buffers[source]
        changed = generation is not None and generation != buffer.generation
        return {"sources": sources, "generation": buffer.generation, "lines": buffer.since(0 if changed else after)}

    route_context.catalog_fn = catalog_fn
    route_context.gateway = gateway
    route_context.inspector = inspector
    route_context.feature_refusal = feature_refusal
    route_context.all_variants = all_variants
    route_context.find_variant = find_variant
    route_context.check_attached_calibration = check_attached_calibration
    route_context.prepare = prepare
    route_context.hw = hw
    route_context.inspectable = inspectable
    route_context.finetune_manager = finetune_manager
    route_context.calibration_settings = partial(shared_calibration_settings, route_context)
    route_context.resolve_shipped_calibration = partial(shared_resolve_shipped_calibration, route_context)
    route_context.adapter_calibration_summary = partial(shared_adapter_calibration_summary, route_context)
    route_context.attached_calibration_error = AttachedCalibrationMetadataError
    route_context.settings_mod = settings
    route_context.preset_fetch_manager = preset_fetch_manager
    route_context.examples_fn = examples
    route_context.downloaded = downloaded
    route_context.calibration_fit_settings = partial(shared_calibration_fit_settings, route_context)
    route_context.calibrations_response = partial(shared_calibrations_response, route_context)
    route_context.decision_server_lock = decision_server_lock
    app.include_router(create_models_router(route_context))
    app.include_router(create_servers_router(route_context))
    app.include_router(create_workflows_router(route_context))

    return host_middleware(app, allowed_hosts)


def main():
    from .engine import check

    engine = check()
    ap = argparse.ArgumentParser(description="basal browser UI: hardware check, model choice, playground")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if engine["experimental"]:
        commit = f"@{engine['commit'][:7]}" if engine["commit"] else ""
        print(
            f"basal-ui: experimental engine {engine['version']}{commit} (supported: {engine['supported']})", flush=True
        )
    wildcard = a.host in ("0.0.0.0", "::")
    allowed = ["*"] if wildcard else ["127.0.0.1", "localhost", "::1", a.host]
    if wildcard:
        print("WARNING: basal-ui has no authentication; it is exposed to all network hosts.", flush=True)
    import uvicorn

    print(f"basal-ui -> http://{a.host}:{a.port}", flush=True)
    uvicorn.run(create_app(allowed_hosts=allowed), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
