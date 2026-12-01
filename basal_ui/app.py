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
import math
import os
import shutil
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager, suppress
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import anyio
import httpx
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import backends, catalog, engine, hardware, history_audio, memory, settings
from . import options as load_options
from .addons import AddonManager
from .fetch import FetchError, FetchManager, explicit_loopback
from .fleet import CascadeMemberNotLoaded, Fleet
from .gateway import Gateway
from .history import History
from .history_audio import BUDGET as HISTORY_AUDIO_BUDGET
from .mcp_import import shortlist
from .memory_sampler import MemorySampler
from .stats import Stats

STATIC = Path(__file__).parent / "static"
EXAMPLES = Path(__file__).parent / "examples"
MEDIA = EXAMPLES / "media"  # the files the bundled examples name in media[i].file
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac"}
AUTO_LOAD_STOP_S = 30  # shutdown waits this long for a stalled auto-load (catalog, download) before moving on
SCHEDULE_INTERVAL_S = 30
FAMILY_ORDER = {f"basal-{n}": i for i, n in enumerate(("2.0", "omni-1.1", "omni-1.0", "omni", "1.5", "1.0"))}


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
    key_file_owner=None,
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
    if key_file_owner is None:
        key_file_owner = getattr(gateway, "key_file_owner", None) if gateway is not None else None
        if key_file_owner is None:
            owner_factory = getattr(settings_mod, "key_file_owner", None)
            key_file_owner = owner_factory() if callable(owner_factory) else None
    gateway = gateway or Gateway(fleet, settings_mod, stats, key_file_owner=key_file_owner)
    if isinstance(gateway, Gateway) and key_file_owner is not None:
        gateway.key_file_owner = key_file_owner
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

    inspector = Inspector()
    active_inspect_reservation = None
    inspect_generation = 0

    def hw():
        return hardware_fn()

    class AttachedCalibrationMetadataError(ValueError):
        pass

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

    @app.exception_handler(AttachedCalibrationMetadataError)
    async def attached_calibration_metadata_error(_request: Request, exc: AttachedCalibrationMetadataError):
        return JSONResponse({"detail": str(exc), "code": "attached_calibration_metadata"}, status_code=400)

    app.state.addons = addon_manager
    app.state.finetune = finetune_manager

    def feature_refusal(status, message, code, **params):
        return JSONResponse(
            {"detail": message, "code": code, "params": {"message": message, **params}}, status_code=status
        )

    @app.post("/api/mcp/tools")
    def import_mcp_tools(request: Request, body: dict = Body(...)):
        peer = request.client
        body = {**body, "allow_loopback": peer is not None and explicit_loopback(peer.host)}
        try:
            return anyio.from_thread.run(mcp_importer.run, body, request)
        except FetchError as exc:
            code = f"mcp_{exc.code}" if exc.code.startswith("fetch_") else exc.code
            return JSONResponse(status_code=exc.status, content={"detail": str(exc), "code": code})

    @app.post("/api/tools/shortlist")
    def shortlist_tools(body: dict = Body(...)):
        try:
            return {"tools": shortlist(body.get("tools"), body.get("query"), body.get("k", 40))}
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc), "code": "mcp_invalid_request"})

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

    def attached_uncalibrated(variant, cache_dir, current_hw):
        if variant.family != "attached":
            return False
        if not engine.feature("attach"):
            return True
        from . import calibration

        path = settings_mod.calibration_selection().get(variant.id)
        local = catalog.is_downloaded(variant, cache_dir)
        if not path or not local:
            return True
        try:
            from basal.prompt import model_layout
            from basal.server import MODES, calibration_mismatch, load_calibration

            assessment = catalog.assess(variant, current_hw)
            active, mode, options, _, entry = calibration_settings(variant)
            _, context = resolve_shipped_calibration(variant, local, assessment, active, mode, options)
            with fleet.lock:
                runner = fleet.runners.get(variant.id)
            if runner is None or not context["active"] or runner.status()["restart_required"]:
                return True
            if not isinstance(entry, dict) or entry.get("calibration_warning") or not entry.get("certified"):
                return True
            adapter = None
            if context.get("adapter"):
                from types import SimpleNamespace

                identity = entry.get("adapter")
                if not isinstance(identity, str) or not identity:
                    return True
                adapter_path = Path(context["adapter"])
                adapter = SimpleNamespace(identity=identity, path=adapter_path, name=adapter_path.name)
            orders = (entry or {}).get("orders") or options.get("orders") or 2
            cal, _, warning = load_calibration(
                local,
                MODES[context["mode"]][0],
                path,
                context["quant"],
                orders,
                layout=context["layout"] or model_layout(local),
                **({"adapter": adapter} if adapter else {}),
            )
            result = calibration.summary(path)
            table = calibration.certified_table(cal)
            served = entry["certified"]
            values = [
                (target, kind, value)
                for target, row in served.items()
                if isinstance(row, dict)
                for kind, value in row.items()
            ]
            applicable = (
                bool(values)
                and all(
                    type(value) in (int, float)
                    and math.isfinite(value)
                    and 0 <= value <= 1
                    and isinstance(table.get(target), dict)
                    and table[target].get(kind) == value
                    for target, kind, value in values
                )
                and all(isinstance(row, dict) for row in served.values())
            )
            return bool(
                warning
                or result.get("warning")
                or calibration_mismatch(cal, str(local), local, **({"adapter": adapter} if adapter else {}))
                or not isinstance(result.get("fitted_on"), dict)
                or not result["fitted_on"].get("model")
                or not applicable
            )
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            return True

    def full_status():
        status = fleet.status()
        attached = {
            row["id"]
            for row in status["models"]
            if isinstance(row.get("id"), str) and row["id"].startswith("attached/")
        }
        if attached:
            cache_dir = settings_mod.models_dir()
            variants = {v.id: v for v in catalog.attached_variants(settings_mod.attached_models(), cache_dir)}
            current_hw = hw()
            for row in status["models"]:
                if row["id"] in attached:
                    variant = variants.get(row["id"])
                    row["uncalibrated"] = not variant or attached_uncalibrated(variant, cache_dir, current_hw)
        with fleet.lock:
            servers = [
                {**{k: v for k, v in server.items() if k in ("id", "name", "url", "consent", "state")}}
                for server in fleet.decision_servers.values()
            ]
        return {
            **status,
            "decision_servers": servers,
            "router_available": engine.feature("router"),
            "serving": gateway.status(),
            "inspect": inspector.state(),
            "features": {name: engine.feature(name) for name in ("answer_sets", "conditional_questions", "rank")},
        }

    @app.get("/api/decision-servers")
    def get_decision_servers():
        status = full_status()
        return {
            "servers": [
                {
                    **server,
                    "models": [
                        m["entry"] for m in status["models"] if (m.get("entry") or {}).get("server") == server["id"]
                    ],
                }
                for server in status["decision_servers"]
            ]
        }

    @app.post("/api/decision-servers", status_code=201)
    def post_decision_server(body: dict = Body(...)):
        with decision_server_lock:
            try:
                url = body.get("url")
                if not isinstance(url, str):
                    raise ValueError("url must be an http(s) URL")
                host = urlsplit(url.strip()).hostname
                if not host:
                    raise ValueError("url must be an http(s) URL")
                try:
                    address = ipaddress.ip_address(host)
                    local = address.is_loopback
                except ValueError:
                    local = host.lower() == "localhost"
                consent = body.get("consent", False)
                if not local and consent is not True:
                    raise HTTPException(
                        400, {"code": "CONSENT_REQUIRED", "detail": f"Consent is required to send requests to {host}"}
                    )
                record = settings_mod.add_decision_server(body.get("name"), url, consent, body.get("key"))
                try:
                    fleet.attach_decision_server(record)
                except BaseException:
                    settings_mod.remove_decision_server(record["id"])
                    raise
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            return get_decision_servers()

    @app.delete("/api/decision-servers/{server_id}")
    def delete_decision_server(server_id: str):
        with decision_server_lock:
            if not settings_mod.remove_decision_server(server_id):
                raise HTTPException(404, "Decision server not found")
            fleet.remove_decision_server(server_id)
            return get_decision_servers()

    def serve_response():
        config = settings_mod.serve_settings()
        available = None
        hint = None
        try:
            from basal.mcp_server import available as mcp_available

            hint = mcp_available()
            available = hint is None
        except ImportError as exc:
            hint = str(exc)
        usage = gateway.key_usage()
        lan = fleet.lan_ip() if config["host"] == "0.0.0.0" else None
        api_keys = settings_mod.keys()  # a list of key records, not a dict view
        return {
            "settings": config,
            "auto_load": settings_mod.load().get("auto_load", False),
            "keys": [
                {**{k: v for k, v in key.items() if k != "sha256"}, "last_used": usage.get(key["name"])}
                for key in api_keys
            ],
            "mcp_available": available,
            "mcp_hint": hint,
            "lan_ip": lan,
        }

    @app.get("/api/serve")
    def get_serve():
        return serve_response()

    @app.put("/api/serve")
    def put_serve(body: dict = Body(...)):
        try:
            if "auto_load" in body and not isinstance(body["auto_load"], bool):
                raise ValueError("auto_load must be a boolean")
            patch = {k: v for k, v in body.items() if k != "auto_load"}
            if patch:
                settings_mod.update_serve(patch)
            if "auto_load" in body:
                settings_mod.set_auto_load(body["auto_load"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return serve_response()

    @app.post("/api/serve/restart")
    def restart_serve():
        fleet.event("info", "API server restart requested")
        return gateway.restart()

    @app.post("/api/serve/keys", status_code=201)
    def post_key(body: dict = Body(...)):
        try:
            if key_file_owner is None:
                record, secret = settings_mod.create_key(body.get("name"))
            else:
                record, secret = settings_mod.create_key(body.get("name"), owner=key_file_owner)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {**record, "key": secret}

    @app.delete("/api/serve/keys/{name}")
    def remove_key(name: str):
        try:
            if key_file_owner is None:
                settings_mod.delete_key(name)
            else:
                settings_mod.delete_key(name, owner=key_file_owner)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"deleted": name}

    @app.get("/api/memory/live")
    def live_memory():
        return memory.snapshot(fleet, memory.PROVIDERS if memory_providers is None else memory_providers, hardware_fn)

    @app.get("/api/memory/history")
    def memory_history(range: str = "24h"):
        try:
            return stats.memory_history(range)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/memory")
    def get_memory():
        current = hw()
        return {
            "settings": settings_mod.memory_settings(),
            "hardware_budget_bytes": current.memory_bytes,
            "available_bytes": current.available_bytes,
        }

    @app.put("/api/memory")
    def put_memory(body: dict = Body(...)):
        try:
            with fleet.lock:
                settings_mod.update_memory(body)
                fleet.refresh_idle_settings()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return get_memory()

    @app.get("/api/attach")
    def get_attach_options():
        available = engine.feature("attach")
        return {"available": available, "bases": list(catalog.ATTACHABLE) if available else []}

    @app.post("/api/attach", status_code=202)
    def post_attach(body: dict = Body(...)):
        if not engine.feature("attach"):
            return feature_refusal(400, "attached models need engine 2.5", "attach_unavailable")
        base, revision, fmt = body.get("base"), body.get("revision"), body.get("format", 1)
        if not isinstance(base, str) or base not in catalog.ATTACHABLE:
            return feature_refusal(400, f"base must be one of {', '.join(catalog.ATTACHABLE)}", "attach_base")
        if revision is not None and revision != catalog.ATTACH_REVISION:
            return feature_refusal(400, "unsupported base revision", "attach_error")
        revision = catalog.ATTACH_REVISION
        if type(fmt) is not int or fmt not in (1, 2):
            return feature_refusal(400, "format must be 1 or 2", "attach_format")
        slug = base.lower().replace("/", "-")
        model_id = f"attached/{slug}"
        if any(record.get("id") == model_id for record in settings_mod.attached_models()):
            return feature_refusal(409, f"attached model {model_id!r} already exists", "attach_exists")
        out_dir = settings_mod.models_dir() / "attached" / slug
        if out_dir.exists():
            return feature_refusal(409, f"attached model directory already exists: {out_dir}", "attach_exists")
        source = catalog.Variant(
            base, base, "attached-base", "unknown", "bf16", "bf16", None, None, True, cache_revision=revision
        )

        def attach_job(job):
            from .jobs import run_tool

            fleet.download(source)
            while fleet.downloads.alive(base):
                job.check()
                progress = fleet.downloads.status().get(base, {})
                if progress.get("error"):
                    raise RuntimeError(f"download failed: {progress['error']}")
                time.sleep(0.1)
            progress = fleet.downloads.status().get(base, {})
            if progress.get("error"):
                raise RuntimeError(f"download failed: {progress['error']}")
            snapshot = catalog.is_downloaded(source, settings_mod.models_dir(), revision=revision)
            if snapshot is None or snapshot.name != revision:
                raise RuntimeError(f"downloaded base {base!r} is incomplete or has the wrong revision")
            job.check()
            owned = False
            try:
                out_dir.parent.mkdir(parents=True, exist_ok=True)
                if out_dir.parent.is_symlink():
                    raise RuntimeError("attached model root is a symlink")
                out_dir.mkdir()
                owned = True
                run_tool(job, "attach", [snapshot, "--out", out_dir, "--format", str(fmt)])
                job.check()
                record_revision = snapshot.name
                probe = catalog.Variant(
                    model_id,
                    base,
                    "attached",
                    "unknown",
                    "bf16",
                    "bf16",
                    None,
                    None,
                    True,
                    local_dir=str(out_dir),
                    cache_revision=record_revision,
                    attached_format=fmt,
                )
                if catalog.is_downloaded(probe, settings_mod.models_dir(), trusted_weight_source=snapshot) is None:
                    raise RuntimeError("attached model output is incomplete")
                record = {
                    "id": model_id,
                    "base": base,
                    "revision": record_revision,
                    "out_dir": str(out_dir),
                    "format": fmt,
                    "created": int(time.time()),
                }
                settings_mod.add_attached(record)
                return record
            except BaseException:
                if owned:
                    shutil.rmtree(out_dir)
                raise

        try:
            with fleet.lock:
                if (
                    any(r.get("id") == model_id for r in settings_mod.attached_models())
                    or out_dir.exists()
                    or out_dir.is_symlink()
                ):
                    return feature_refusal(409, "attached model already exists", "attach_exists")
                return fleet.jobs.start("attach", model_id, f"Attach {base}", attach_job)
        except RuntimeError as exc:
            return feature_refusal(409, str(exc), "attach_error")

    @app.delete("/api/attach")
    def cancel_attach():
        return fleet.jobs.cancel("attach")

    @app.delete("/api/attach/{model_id:path}")
    def delete_attached(model_id: str):
        if not engine.feature("attach"):
            return feature_refusal(400, "attached models need engine 2.5", "attach_unavailable")
        with fleet.lock:
            record = next((r for r in settings_mod.attached_models() if r.get("id") == model_id), None)
            if record is None:
                return feature_refusal(404, f"unknown attached model {model_id!r}", "attach_error")
            base = record.get("base")
            if base not in catalog.ATTACHABLE or model_id != "attached/" + base.lower().replace("/", "-"):
                return feature_refusal(409, "invalid attached model record", "attach_error")
            raw_out_dir = record.get("out_dir")
            if not isinstance(raw_out_dir, str) or not Path(raw_out_dir).is_absolute():
                return feature_refusal(409, "invalid attached model directory", "attach_error")
            out_dir = Path(raw_out_dir)
            attached_root = out_dir.parent
            if attached_root.name != "attached" or out_dir.name != model_id.split("/", 1)[1]:
                return feature_refusal(409, "invalid attached model directory", "attach_error")
            unsafe = attached_root.is_symlink() or out_dir.is_symlink()
            try:
                unsafe = unsafe or attached_root.resolve() != attached_root or out_dir.resolve() != out_dir
            except (OSError, RuntimeError):
                unsafe = True
            with fleet.jobs.lock:
                working = any(j.running and j.model == model_id for j in fleet.jobs.jobs.values())
            if (
                working
                or model_id in fleet.runners
                or model_id in fleet.draining
                or any(r.model == model_id for r in [*fleet.retiring, *fleet.temporary.values()])
            ):
                return feature_refusal(409, "unload the attached model and stop its jobs first", "attach_busy")
            retained = unsafe
            freed = 0
            staged = None
            stage_dir = None
            if not unsafe and out_dir.exists():
                try:
                    metadata_path = out_dir / "basal.json"
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    identity = metadata.get("attached")
                    owned = (
                        not metadata_path.is_symlink()
                        and isinstance(identity, dict)
                        and identity.get("base") == base
                        and identity.get("revision") == record.get("revision")
                    )
                except (OSError, ValueError, AttributeError):
                    owned = False
                if owned:
                    stage_dir = Path(tempfile.mkdtemp(prefix=".removing-", dir=attached_root))
                    staged = stage_dir / out_dir.name
                    try:
                        out_dir.rename(staged)
                    except BaseException:
                        stage_dir.rmdir()
                        raise
                else:
                    retained = True
            try:
                settings_mod.remove_attached(model_id)
            except BaseException:
                if staged is not None:
                    staged.rename(out_dir)
                    stage_dir.rmdir()
                raise
        if staged is not None:
            try:
                freed = sum(p.stat().st_size for p in staged.rglob("*") if not p.is_symlink() and p.is_file())
                shutil.rmtree(stage_dir)
            except OSError:
                return {
                    "deleted": model_id,
                    "freed_bytes": 0,
                    "retained_directory": True,
                    "retained_path": str(stage_dir),
                    "cleanup_error": True,
                }
        return {"deleted": model_id, "freed_bytes": freed, "retained_directory": retained}

    @app.post("/api/restart", status_code=202)
    def restart_model(body: dict = Body(...)):
        model_id = body.get("id")
        current = next((m for m in fleet.status()["models"] if m["id"] == model_id), None)
        if current is None:
            raise HTTPException(404, f"model {model_id!r} is not loaded")
        if current["state"] in ("downloading", "starting"):
            raise HTTPException(409, "model is still loading")
        variants, _ = all_variants()
        variant = next((v for v in variants if v.id == model_id), None)
        if variant is None:
            raise HTTPException(400, "loaded model is no longer available")
        try:
            options = body.get("options")
            assessment, options = prepare(
                variant, current.get("media_requested", False), current.get("options") if options is None else options
            )
        except AttachedCalibrationMetadataError:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            fleet.restart(assessment, media=current.get("media_requested", False), options=options)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return full_status()

    from .backends import Manager as BackendManager

    backend_manager = BackendManager(fleet, lambda: all_variants()[0], hardware_fn, settings_mod)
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

    @app.get("/api/models")
    def get_models(refresh: bool = False, backend: str = "automatic"):
        cache_dir = settings_mod.models_dir()
        current_hw = hw()

        def mode_assessment(variant, mode, baseline_assessment):
            try:
                estimate = backends.estimate(variant, current_hw, mode)
            except (TypeError, ValueError):
                return dataclasses.replace(
                    baseline_assessment, mode=mode, est_memory_bytes=None, fit="unknown", fit_now="unknown"
                )
            overhead = catalog.GIB
            if mode in catalog.GRAPH_ENGINE_MODES:
                graph_memory = saved_options.get(variant.id, {}).get("graph_memory_gb")
                overhead = (
                    catalog.graph_memory_bytes(graph_memory)
                    if graph_memory and catalog.is_graph_backend(mode)
                    else catalog.GRAPH_ENGINE_OVERHEAD
                )
            needed = int(variant.weights_bytes * 1.2) + overhead
            if mode in ("vllm", "sglang"):
                needed = max(needed, int(current_hw.memory_bytes * load_options.DEFAULTS["gpu_memory"]))
            return dataclasses.replace(
                estimate,
                runnable=True,
                reason=None,
                mode=mode,
                est_memory_bytes=needed,
                fit=catalog._fit(needed, current_hw.memory_bytes),
                fit_now=catalog._fit(needed, current_hw.available_bytes),
            )

        installed = [
            {"id": "automatic", "name": "Automatic"},
            *[
                {"id": key, "name": value[0]}
                for key, value in backends.BACKENDS.items()
                if (key == "torch" or key in current_hw.engines) and backends.machine_reason(key, current_hw) is None
            ],
        ]
        available = {item["id"] for item in installed}
        if backend not in available:
            raise HTTPException(400, f"unknown or unavailable recommendation backend {backend!r}")
        variants, source = all_variants(refresh=refresh, cache_dir=cache_dir)
        baseline = [catalog.assess(v, current_hw) for v in variants]
        saved = settings_mod.load().get("load_options")  # once, not load_options() per row
        revisions = (
            {k: v.get("revision") for k, v in saved.items() if isinstance(v, dict)} if isinstance(saved, dict) else {}
        )
        saved_estimates, saved_options = {}, {}
        for item in baseline:
            try:
                chosen = load_options.validate((saved or {}).get(item.variant.id), item.mode)
                estimate = catalog.assess(item.variant, current_hw, chosen)
                saved_estimates[item.variant.id] = dataclasses.replace(estimate, mode=chosen["mode"] or item.mode)
                saved_options[item.variant.id] = chosen
            except (ValueError, AttributeError):
                saved_estimates[item.variant.id] = item
        recommended = list(saved_estimates.values())
        if backend != "automatic":
            recommended = []
            for item in baseline:
                modes = backends.matching_modes(backend, item.variant, current_hw)
                if not modes:
                    continue
                chosen = mode_assessment(item.variant, modes[0], item)
                if item.variant.media and backend in ("torch", "vllm"):
                    chosen = dataclasses.replace(chosen, media_mode="eager" if backend == "torch" else "vllm")
                elif item.variant.media:
                    chosen = dataclasses.replace(chosen, media_mode=None)
                recommended.append(chosen)
        baseline.sort(
            key=lambda a: (
                FAMILY_ORDER.get(a.variant.family, 99),
                catalog.TIER_ORDER.get(a.variant.tier, 99),
                a.variant.port,
                a.variant.label,
            )
        )
        recommended.sort(
            key=lambda a: (
                FAMILY_ORDER.get(a.variant.family, 99),
                catalog.TIER_ORDER.get(a.variant.tier, 99),
                a.variant.port,
                a.variant.label,
            )
        )
        recommendation_items = recommended
        if backend not in ("automatic", "torch", "vllm"):
            recommendation_items = [
                dataclasses.replace(a, variant=dataclasses.replace(a.variant, media=())) if a.variant.media else a
                for a in recommended
            ]
        suggestions = catalog.suggest(recommendation_items, current_hw, packed=backend in ("automatic", "mlx"))
        suggestions = [suggestion for suggestion in suggestions if suggestion["slot"] != "multimodal"]
        media_assessments = []
        if backend in ("automatic", "torch", "vllm"):
            media_mode = "vllm" if backend == "vllm" else "eager"
            media_hw = dataclasses.replace(current_hw, engines=current_hw.engines | {"media"})
            for item in baseline:
                capable = catalog.assess(item.variant, media_hw)
                allowed = next(
                    m for m in load_options.available_media_modes(capable, media_hw) if m["mode"] == media_mode
                )
                if item.variant.media and allowed["available"]:
                    media_assessment = mode_assessment(item.variant, media_mode, item)
                    media_assessments.append(
                        dataclasses.replace(
                            media_assessment,
                            media_mode=media_mode,
                            media_reason=item.media_reason,
                        )
                    )
        media_suggestions = catalog.suggest(media_assessments, current_hw, packed=False)
        multimodal = next((suggestion for suggestion in media_suggestions if suggestion["slot"] == "multimodal"), None)
        if multimodal:
            suggestions.append(multimodal)
        recommended_by_id = {a.variant.id: a for a in recommended}
        media_by_id = {a.variant.id: a for a in media_assessments}
        for suggestion in suggestions:
            suggestion.setdefault("media", False)
            item = media_by_id.get(suggestion["id"]) if suggestion["media"] else None
            item = item or recommended_by_id[suggestion["id"]]
            suggestion.setdefault("mode", item.mode)
            suggestion["est_memory_bytes"] = item.est_memory_bytes
            suggestion["fit"] = item.fit
            suggestion["fit_now"] = item.fit_now
        fields = (
            "id",
            "repo",
            "author",
            "community",
            "base_repo",
            "family",
            "tier",
            "port",
            "label",
            "gguf_file",
            "weights_bytes",
            "experimental",
            "recurrent",
            "local_dir",
        )
        on_disk = {a.variant.id: catalog.downloaded_bytes(a.variant, cache_dir) for a in baseline}
        compatible = {
            a.variant.id: any(
                backends.machine_reason(key, current_hw) is None and backends.matching_modes(key, a.variant, current_hw)
                for key in backends.BACKENDS
            )
            for a in baseline
        }
        return {
            "source": source,
            "recommendation_backends": installed,
            "recommendation_backend": backend,
            "recommendation_note": (
                "Recommendation slots use catalog format and tier heuristics, not measured benchmarks. "
                "Best quality means the largest fitting tier; fastest means the smallest tier. "
                "Up to five slots appear; a slot is omitted when no candidate qualifies, and Best quality or Fastest "
                "is omitted when it duplicates another core slot."
            ),
            "suggestions": suggestions,
            "models_dir": str(Path(cache_dir).resolve()),
            "models": [
                {
                    **{k: getattr(a.variant, k) for k in fields},
                    "runnable": a.runnable and (a.variant.family != "attached" or engine.feature("attach")),
                    "model_compatible": compatible[a.variant.id],
                    "reason": "attached models need engine 2.5"
                    if a.variant.family == "attached" and not engine.feature("attach")
                    else a.reason,
                    "reason_code": "attach_unavailable"
                    if a.variant.family == "attached" and not engine.feature("attach")
                    else catalog.message_fields(a.reason, "")[0],
                    "reason_params": catalog.message_fields(a.reason, "")[1],
                    "mode": a.mode,
                    "est_memory_bytes": saved_estimates[a.variant.id].est_memory_bytes,
                    "fit": saved_estimates[a.variant.id].fit,
                    "fit_now": saved_estimates[a.variant.id].fit_now,
                    "media": list(a.variant.media),
                    "media_mode": a.media_mode,
                    "media_reason": a.media_reason,
                    "media_reason_code": catalog.message_fields(a.media_reason, "")[0],
                    "media_reason_params": catalog.message_fields(a.media_reason, "")[1],
                    "downloaded": on_disk[a.variant.id] is not None,
                    "has_calibration_rows": any(settings_mod.calibrations_dir(a.variant.id).glob("*.rows.jsonl")),
                    "downloaded_bytes": on_disk[a.variant.id],
                    "revision": a.variant.cache_revision
                    if a.variant.family == "attached"
                    else revisions.get(a.variant.id),
                    "attached": a.variant.family == "attached",
                    "uncalibrated": attached_uncalibrated(a.variant, cache_dir, current_hw),
                    "inspect_reason": inspectable(a.variant, current_hw),
                }
                for a in baseline
            ],
        }

    def require_router():
        if not engine.feature("router"):
            raise HTTPException(409, f"Cascades need engine 2.5 (installed: {engine.installed()[0]})")

    @app.get("/api/cascades")
    def get_cascades():
        require_router()
        loaded = set(fleet.loaded_ids())
        return {
            "cascades": [
                {
                    **spec,
                    "running": spec["name"] in loaded,
                    "fallback": (
                        {k: v for k, v in spec.get("fallback", {}).items() if k != "key"}
                        if spec.get("fallback")
                        else None
                    ),
                }
                for spec in settings_mod.cascades()
            ]
        }

    @app.post("/api/cascades", status_code=201)
    def post_cascade(body: dict = Body(...)):
        require_router()
        try:
            name = body.get("name")
            if not isinstance(name, str):
                raise ValueError("cascade name must be a string")
            variants, _ = all_variants()
            if any(variant.id == name for variant in variants):
                raise ValueError("cascade name conflicts with a model id")
            with fleet.edit_cascade(name):
                settings_mod.set_cascade(body)
            return get_cascades()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.put("/api/cascades/{name}")
    def put_cascade(name: str, body: dict = Body(...)):
        require_router()
        payload = {**body, "name": name}
        try:
            with fleet.edit_cascade(name):
                if not any(x["name"] == name for x in settings_mod.cascades()):
                    raise KeyError(name)
                return {"cascade": settings_mod.set_cascade(payload, replace=True)}
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, f"cascade {name!r} not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/cascades/{name}")
    def delete_cascade(name: str):
        require_router()
        try:
            with fleet.edit_cascade(name):
                if not any(x["name"] == name for x in settings_mod.cascades()):
                    raise HTTPException(404, f"cascade {name!r} not found")
                settings_mod.delete_cascade(name)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return get_cascades()

    @app.post("/api/cascades/{name}/start", status_code=202)
    def start_cascade(name: str):
        require_router()
        try:
            return fleet.start_cascade(name)
        except KeyError as exc:
            raise HTTPException(404, f"cascade {name!r} not found") from exc
        except CascadeMemberNotLoaded as exc:
            raise HTTPException(
                409, {"code": "CASCADE_MEMBER_NOT_LOADED", "detail": str(exc), "params": {"model": exc.model}}
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                409, {"code": "CASCADE_START_FAILED", "detail": str(exc), "params": {"message": str(exc)}}
            ) from exc

    @app.post("/api/cascades/{name}/stop")
    def stop_cascade(name: str):
        require_router()
        try:
            return fleet.stop_cascade(name)
        except KeyError as exc:
            raise HTTPException(404, f"cascade {name!r} is not running") from exc

    def preset_snapshot(data):
        return {"load": data.get("load", {}), "request": data.get("request", {})}

    @app.get("/api/presets")
    def get_presets():
        return preset_snapshot(settings_mod.presets())

    def update_preset(body):
        kind, name, value = body.get("kind"), body.get("name"), body.get("value")
        try:
            if kind == "load" and value is not None:
                value = load_options.non_default(load_options.validate(value))
            elif kind == "request" and value is not None:
                if (
                    not isinstance(value, dict)
                    or not isinstance(value.get("questions"), dict)
                    or not value["questions"]
                ):
                    raise ValueError("request preset must contain a non-empty questions object")
                value = {k: v for k, v in value.items() if k != "model"}
            settings_mod.set_preset(kind, name, value)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.put("/api/presets")
    def put_preset(body: dict = Body(...)):
        update_preset(body)
        return get_presets()

    @app.post("/api/presets/import-url")
    def import_presets_url(request: Request, body: dict = Body(...)):
        try:
            result = anyio.from_thread.run(preset_fetch_manager.run, body.get("url"), request)
        except FetchError as exc:
            code = f"preset_{exc.code}" if exc.code.startswith("fetch_") else exc.code
            return JSONResponse({"detail": str(exc), "code": code}, status_code=exc.status)
        pack = result["state"]
        if (
            not isinstance(pack, dict)
            or not any(k in pack for k in ("load", "request"))
            or any(k in pack and not isinstance(pack[k], dict) for k in ("load", "request"))
        ):
            return JSONResponse({"detail": "Invalid presets pack.", "code": "presets_invalid_pack"}, status_code=400)
        count = 0
        try:
            for kind in ("load", "request"):
                for name, value in pack.get(kind, {}).items():
                    update_preset({"kind": kind, "name": name, "value": value})
                    count += 1
            return {
                "presets": preset_snapshot(settings_mod.presets(strict=True, require_file=count > 0)),
                "count": count,
            }
        except HTTPException as exc:
            return JSONResponse(
                {
                    "detail": f"Import stopped; earlier presets may have been saved: {exc.detail}",
                    "code": "presets_partial_import",
                },
                status_code=400,
            )
        except OSError:
            return JSONResponse(
                {
                    "detail": "Import stopped; earlier presets may have been saved. Check storage and retry.",
                    "code": "presets_partial_import",
                },
                status_code=500,
            )

    @app.get("/api/models/card")
    def get_model_card(id: str):
        variant = find_variant(id)
        cache_dir = settings_mod.models_dir()
        active, mode, options, active_path, loaded = calibration_settings(variant)
        current = hw()
        assessment = catalog.assess(variant, current)
        try:
            validated_options = load_options.validate(options, assessment.mode)
        except ValueError:
            validated_options = load_options.validate(None, assessment.mode)
        local_dir = (
            active_path
            if active
            else catalog.is_downloaded(variant, cache_dir, revision=validated_options.get("revision"))
        )
        with suppress(ValueError):
            assessment = catalog.assess(variant, current, validated_options)
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound

        try:
            info = scan_cache_dir(cache_dir)
            revisions = sorted(
                {s.commit_hash for repo in info.repos if repo.repo_id == variant.repo for s in repo.revisions}
            )
        except (CacheNotFound, OSError, ValueError):
            revisions = []
        revision = options.get("revision") or "main"
        readme = None
        if local_dir and (Path(local_dir) / "README.md").is_file():
            readme = (Path(local_dir) / "README.md").read_text(encoding="utf-8", errors="replace")[:20000]
        else:
            try:
                response = httpx.get(f"https://huggingface.co/{variant.repo}/raw/{revision}/README.md", timeout=5)
                if response.is_success:
                    readme = response.text[:20000]
            except httpx.HTTPError:
                pass

        def metadata(name):
            """A JSON object of the repository (basal.json, config.json): from the snapshot, else from the Hub."""
            try:
                if local_dir:
                    data = json.loads((Path(local_dir) / name).read_text(encoding="utf-8"))
                else:
                    response = httpx.get(f"https://huggingface.co/{variant.repo}/raw/{revision}/{name}", timeout=5)
                    data = response.json() if response.is_success else None
            except (OSError, ValueError, httpx.HTTPError):
                return None
            return data if isinstance(data, dict) else None

        basal_json, config_json = metadata("basal.json"), metadata("config.json")
        shipped_calibration = None
        if local_dir:
            from . import calibration

            try:
                path, context = resolve_shipped_calibration(variant, local_dir, assessment, active, mode, options)
                shipped_calibration = calibration.summary(path) if path.is_file() else None
                if shipped_calibration is not None:
                    shipped_calibration = adapter_calibration_summary(
                        shipped_calibration, path, local_dir, context, variant.id, True
                    )
            except (OSError, ValueError, KeyError, AttributeError) as exc:
                shipped_calibration = {"error": str(exc)}
        return {
            "id": variant.id,
            "repo": variant.repo,
            "url": f"https://huggingface.co/{variant.repo}",
            "author": variant.author,
            "community": variant.community,
            "base_repo": variant.base_repo,
            "base_revision": variant.base_revision,
            "family": variant.family,
            "tier": variant.tier,
            "port": variant.port,
            "label": variant.label,
            "size_bytes": variant.weights_bytes,
            "media": list(variant.media),
            "downloaded": local_dir is not None,
            "local_dir": str(local_dir) if local_dir else None,
            "revisions": revisions,
            "basal_json": basal_json,
            "quantisation": catalog.quantisation(variant, basal_json, config_json),
            "shipped_calibration": shipped_calibration,
            "readme": readme,
            "assessment": {
                "mode": assessment.mode,
                "runnable": assessment.runnable,
                "reason": assessment.reason,
                "reason_code": catalog.message_fields(assessment.reason, "")[0],
                "reason_params": catalog.message_fields(assessment.reason, "")[1],
                "est_memory_bytes": assessment.est_memory_bytes,
                "fit": assessment.fit,
                "fit_now": assessment.fit_now,
            },
            "modes": load_options.available_modes(variant, hw(), assessment),
            "loaded": loaded,
        }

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

    @app.get("/api/models/options")
    def get_model_options(id: str):
        variant = find_variant(id)
        current = hw()
        assessment = catalog.assess(variant, current)
        saved = settings_mod.load_options(variant.id)
        try:
            merged = load_options.validate(saved, assessment.mode)
            local_revision = merged.get("revision")
        except ValueError:  # Keep saved values visible so the user can explicitly reset them.
            merged = {**load_options.DEFAULTS, **saved}
            local_revision = None
        family_ok = variant.family == "basal-2.0" and variant.tier == "4.5B"
        packed_reason = load_options.mlx_packed_unavailable(variant, current)
        packed_code, packed_params = load_options.option_message_fields(packed_reason)
        think_reason = None if family_ok else load_options.THINK_REASON
        think_code, think_params = load_options.option_message_fields(think_reason)
        unavailable = load_options.unavailable_options()
        adapter_reason = unavailable.get("adapter")
        adapter_code, adapter_params = load_options.option_message_fields(adapter_reason)
        local = catalog.is_downloaded(variant, settings_mod.models_dir(), revision=local_revision)
        base = str(local.resolve()) if local else None
        return {
            "modes": load_options.available_modes(variant, current, assessment),
            "options": merged,
            "saved": bool(saved),
            "defaults": load_options.DEFAULTS,
            "load_choices": {key: load_options.CHOICES[key] for key in ("long_lane", "soam")},
            "media_modes": load_options.available_media_modes(assessment, current),
            "mlx_packed_reason": packed_reason,
            "mlx_packed_reason_code": packed_code,
            "mlx_packed_reason_params": packed_params,
            "unavailable": unavailable,
            "limits_available": {
                key: bool(load_options.serve_option("--" + key.replace("_", "-")))
                for key in load_options.LIMIT_DEFAULTS
            },
            "adapter_reason": adapter_reason,
            "adapter_reason_code": adapter_code,
            "adapter_reason_params": adapter_params,
            "adapters": [
                item["adapter"]
                for item in finetune_manager.results(variant.id)
                if item["ready"] and item.get("base") == base
            ],
            "think": {
                "model": family_ok,
                "vllm": "vllm" in current.engines,
                "reason": think_reason,
                "reason_code": think_code,
                "reason_params": think_params,
            },
        }

    @app.put("/api/models/options")
    def put_model_options(body: dict = Body(...)):
        variant = find_variant(body.get("id"))
        media = body.get("media", False)
        if not isinstance(media, bool):
            raise HTTPException(400, "media must be a boolean")
        try:
            current = hw()
            assessment = catalog.assess(variant, current)
            default_mode = assessment.mode
            merged = load_options.validate(body.get("options"), default_mode, media)
            local = catalog.is_downloaded(variant, settings_mod.models_dir(), revision=merged.get("revision"))
            finetune_manager.check_adapter(variant.id, local, merged.get("adapter"))
            if media:
                modes = {m["mode"]: m for m in load_options.available_media_modes(assessment, current)}
                chosen = modes.get(merged["mode"] or "eager")
                if chosen is None:
                    raise ValueError("--media on needs --mode eager or vllm (the media paths of basal-omni)")
                if not chosen["available"]:
                    raise ValueError(chosen["reason"])
                default_mode = merged["mode"] or "eager"
            elif merged["mode"]:
                chosen = next(
                    m for m in load_options.available_modes(variant, current, assessment) if m["mode"] == merged["mode"]
                )
                if not chosen["available"]:
                    raise ValueError(f"--mode {merged['mode']}: {chosen['reason']}")
                default_mode = merged["mode"]
            load_options.check_combination(variant, current, merged, default_mode, media)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        saved = load_options.non_default(merged)
        previous = settings_mod.load_options(variant.id)
        if (
            load_options.unavailable_options().get("adapter")
            and "adapter" not in (body.get("options") or {})
            and previous.get("adapter")
        ):
            saved["adapter"] = previous["adapter"]
        settings_mod.set_load_options(variant.id, saved)
        return get_model_options(variant.id)

    @app.post("/api/models/delete")
    def delete_model(body: dict = Body(...)):
        variant = find_variant(body.get("id"))
        if variant.family == "attached":
            raise HTTPException(400, "remove attached models from Library")
        try:
            freed = fleet.while_not_busy(variant.repo, lambda: catalog.delete(variant, settings_mod.models_dir()))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"freed_bytes": freed}

    @app.post("/api/download", status_code=202)
    def download(body: dict = Body(...)):
        variant = find_variant(body.get("id"))
        if variant.family == "attached":
            raise HTTPException(400, "attach the base model again")
        if not fleet.download(variant):
            raise HTTPException(409, "already on disk")
        return full_status()

    @app.post("/api/load", status_code=202)
    def load(body: dict = Body(...)):
        variant = find_variant(body.get("id"))
        media = body.get("media", False)
        if not isinstance(media, bool):
            raise HTTPException(400, "media must be a boolean")
        try:
            if "options" in body:
                options = body["options"]
            else:  # remembered; their engine mode applies with media only when it is a media mode
                options = settings_mod.load_options(variant.id)
                if media and options.get("mode") not in (None, "eager", "vllm"):
                    options = {k: v for k, v in options.items() if k != "mode"}
            assessment, options = prepare(variant, media, options)
        except AttachedCalibrationMetadataError:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            fleet.load(assessment, media=media, options=options)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return full_status()

    @app.post("/api/unload")
    def unload(body: dict | None = Body(None)):
        model_id = (body or {}).get("id")
        try:
            fleet.unload(model_id)
        except KeyError as exc:
            raise HTTPException(404, f"model {model_id!r} is not loaded") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return full_status()

    @app.get("/api/status")
    def status():
        return full_status()

    @app.get("/api/question-sets")
    def question_sets():
        if not engine.feature("presets"):
            raise HTTPException(503, "Question sets are unavailable in this Engine.")
        from basal import presets

        return [
            {
                "name": name,
                "languages": list(presets.PRESETS[name]),
                "question_count": len(presets.questions(name, lang="en")),
            }
            for name in presets.names()
        ]

    @app.post("/api/question-sets/{name}")
    def question_set(name: str, body: dict = Body(...)):
        if not engine.feature("presets"):
            raise HTTPException(503, "Question sets are unavailable in this Engine.")
        from basal import presets

        if name not in presets.names():
            raise HTTPException(404, "Unknown question set.")
        lang, state, max_error = body.get("lang", "auto"), body.get("state", ""), body.get("max_error")
        if lang not in ("auto", "pl", "en") or not isinstance(state, str):
            raise HTTPException(400, "lang must be auto, pl or en and state must be a string.")
        if max_error is not None and (
            isinstance(max_error, bool) or not isinstance(max_error, (int, float)) or not 0 < max_error < 1
        ):
            raise HTTPException(400, "max_error must be a number between 0 and 1 (exclusive).")
        return presets.questions(name, lang=None if lang == "auto" else lang, state=state, max_error=max_error)

    @app.get("/api/jobs")
    def get_jobs():
        return {"jobs": fleet.jobs.states()}

    @app.get("/api/examples")
    def get_examples():
        return examples()

    @app.post("/api/decide")
    def decide(body: dict = Body(...)):  # sync: runs in the threadpool, a slow decision does not block the UI
        body = dict(body)
        model_id = body.pop("model", None)
        source_url = body.pop("source_url", None)
        if source_url is not None and not isinstance(source_url, str):
            raise HTTPException(400, "source_url must be a string")
        if not isinstance(model_id, str) or not model_id:
            raise HTTPException(400, f"model is required; loaded: {fleet.loaded_ids()}")
        try:
            r = fleet.decide(model_id, body, source="playground", source_url=source_url)
        except KeyError as exc:
            raise HTTPException(404, f"model {model_id!r} is not loaded") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except httpx.HTTPError as exc:
            from .fleet import READ_TIMEOUT_S, upstream_error

            status, message, code = upstream_error(exc)
            body = {"detail": message, "code": code}
            if code == "UPSTREAM_TIMEOUT":
                body["params"] = {"seconds": getattr(exc, "basal_read_timeout", READ_TIMEOUT_S)}
            return JSONResponse(body, status_code=status)
        return Response(
            r.content,
            status_code=r.status_code,
            headers={k: r.headers[k] for k in ("x-request-id", "x-typesafe-request-id") if k in r.headers},
            media_type=r.headers.get("content-type", "application/json"),
        )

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

    @app.post("/api/benchmark", status_code=202)
    def post_benchmark(body: dict = Body(...)):
        """Run one model benchmark; Engine-tool checks also accept downloaded, unloaded models."""
        from . import bench

        model_id, kind = body.get("id"), body.get("kind", "benchmark")
        if kind not in ("benchmark", "loadtest", "determinism", "modes", "identity", "order_check"):
            raise HTTPException(400, "kind must be benchmark, loadtest, determinism, modes, identity or order_check")
        if kind == "modes":
            return start_modes(model_id, body)
        if kind in ("identity", "order_check"):
            return start_engine_check(model_id, kind, body, bench, engine)
        try:
            label, paths = bench.resolve_set(body.get("set", "bundled"))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            runner = fleet.ready(model_id)
            if runner.models_entry and runner.models_entry.get("kind") == "cascade":
                raise HTTPException(400, "Cascades cannot be benchmarked")
            if (runner.models_entry or {}).get("kind") == "comparison":
                raise HTTPException(400, "Comparison models cannot be benchmarked")
            if kind == "benchmark":
                return fleet.start_model_job(
                    "benchmark", model_id, label, bench.benchmark_job, fleet, model_id, paths, label
                )
            try:
                params = bench.loadtest_params(
                    body.get("params") or {}, kind, (runner.models_entry or {}).get("early_exit") or []
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            if params["synthetic"]:
                label = f"synthetic {params['synthetic']} tokens"
            return fleet.start_model_job(
                "benchmark", model_id, f"{kind}: {label}", bench.loadtest_job, fleet, model_id, label, paths, params
            )
        except KeyError as exc:
            raise HTTPException(404, f"model {model_id!r} is not loaded") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    def start_engine_check(model_id, kind, body, bench, engine):
        variant = find_variant(model_id)
        current = hw()
        assessment = catalog.assess(variant, current)
        try:
            options = load_options.validate(settings_mod.load_options(variant.id), assessment.mode)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        local_dir = downloaded(variant, revision=options.get("revision"))
        if kind == "order_check" and not engine.feature("order_check"):
            raise HTTPException(400, "order check needs Engine 2.5")
        if kind == "identity":
            dtype = body.get("dtype")
            if dtype not in ("fp32", "bf16"):
                raise HTTPException(400, "dtype must be fp32 or bf16")
            fast = next(
                (m for m in load_options.available_modes(variant, current, assessment) if m["mode"] == "fast"), None
            )
            if options.get("quant") == "nvfp4" or variant.port == "NVFP4":
                raise HTTPException(400, "Identity gate does not support NVFP4 on this Engine")
            if not fast or not fast["available"]:
                raise HTTPException(
                    400, f"identity gate requires fast mode: {fast['reason'] if fast else 'unavailable'}"
                )
            job_fn, args = bench.identity_job, (dtype.replace("fp32", "float32").replace("bf16", "bfloat16"), options)
            reservation = bench.comparison_memory(
                ["eager-fp32"] if dtype == "fp32" else ["fast"], assessment.est_memory_bytes
            )
        else:
            from basal.server import default_mode

            default = default_mode(str(local_dir))
            supported = next(
                (m for m in load_options.available_modes(variant, current, assessment) if m["mode"] == default), None
            )
            if not supported or not supported["available"]:
                raise HTTPException(400, "Order check cannot run the Engine default mode on this model and hardware")
            job_fn, args, reservation = bench.order_check_job, (), 2 * (assessment.est_memory_bytes or 0)
        try:
            with fleet.lock:
                fleet.reserve(kind, reservation)
                try:
                    return fleet.jobs.start(
                        "benchmark", variant.id, f"{kind}: {variant.id}", job_fn, fleet, variant, local_dir, *args
                    )
                except Exception:
                    fleet.release(kind)
                    raise
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/benchmark/availability")
    def benchmark_availability(id: str):
        variant = find_variant(id)
        current = hw()
        assessment = catalog.assess(variant, current)
        fast = next(
            (m for m in load_options.available_modes(variant, current, assessment) if m["mode"] == "fast"), None
        )
        try:
            options = load_options.validate(settings_mod.load_options(variant.id), assessment.mode)
        except ValueError:
            options = load_options.validate(None, assessment.mode)
        nvfp4 = options.get("quant") == "nvfp4" or variant.port == "NVFP4"
        order_reason = None
        if not engine.feature("order_check"):
            order_reason = "needs Engine 2.5"
        else:
            from basal.server import default_mode

            local_dir = downloaded(variant, revision=options.get("revision"))
            default = default_mode(str(local_dir))
            mode = next(
                (m for m in load_options.available_modes(variant, current, assessment) if m["mode"] == default), None
            )
            if not mode or not mode["available"]:
                order_reason = "Order check cannot run the Engine default mode on this model and hardware"
        return {
            "identity": {
                "available": bool(fast and fast["available"] and not nvfp4),
                "reason": "Identity gate does not support NVFP4 on this Engine"
                if nvfp4
                else fast["reason"]
                if fast
                else "fast unavailable",
                "reason_code": fast.get("reason_code") if fast and not nvfp4 else None,
                "reason_params": fast.get("reason_params") if fast and not nvfp4 else None,
            },
            "order_check": {"available": order_reason is None, "reason": order_reason},
        }

    def modes_context(variant, *, tolerate_invalid_settings=True):
        """(local dir, assessment, merged load options, the modes a comparison may run) of a downloaded variant."""
        from . import bench

        current = hw()
        assessment = catalog.assess(variant, current)
        active = None
        local_dir = None
        with fleet.lock:
            runner = fleet.runners.get(variant.id)
            if runner is not None and runner.status()["state"] == "ready":
                with runner.lock:
                    if runner.state == "ready" and runner.loaded_path:
                        local_dir = Path(runner.loaded_path)
                        active = {key: runner.options.get(key) for key in ("adapter", "mlx_forward")}
        selected = settings_mod.load_options(variant.id)
        validate_selected = selected
        if active is not None and isinstance(selected, dict):
            validate_selected = {key: value for key, value in selected.items() if key not in active}
        try:
            options = load_options.validate(validate_selected, assessment.mode)
        except ValueError as exc:
            if not tolerate_invalid_settings:
                raise HTTPException(400, str(exc)) from exc
            options = load_options.validate(None, assessment.mode)
        if active is not None:
            options.update(active)
        else:
            for key in ("adapter", "mlx_forward"):
                if not isinstance(selected, dict) or key not in selected:
                    options[key] = None
        if local_dir is None:
            local_dir = downloaded(variant, revision=options.get("revision"))
        return (
            local_dir,
            assessment,
            options,
            bench.comparison_modes(load_options.available_modes(variant, current, assessment)),
        )

    def start_modes(model_id, body):
        from . import bench

        variant = find_variant(model_id)
        local_dir, assessment, options, selectable = modes_context(variant, tolerate_invalid_settings=False)
        modes, n, lat_n = body.get("modes"), body.get("n", 100), body.get("lat_n", 30)
        if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes):
            raise HTTPException(400, "modes must be a list of distinct modes")
        unknown = [m for m in modes if m not in selectable]
        if unknown:
            raise HTTPException(400, f"{unknown[0]} cannot run here; selectable: {selectable}")
        for key, value, lo in (("n", n, 10), ("lat_n", lat_n, 5)):
            if isinstance(value, bool) or not isinstance(value, int) or value < lo:
                raise HTTPException(400, f"{key} must be an integer >= {lo}")
        try:
            with fleet.lock:
                running = fleet.jobs.get("benchmark")
                if running is not None and running.running:
                    raise HTTPException(409, "a benchmark job is already running")
                fleet.reserve("modes", bench.comparison_memory(modes, assessment.est_memory_bytes))
                try:
                    return fleet.jobs.start(
                        "benchmark",
                        variant.id,
                        f"modes: {', '.join(modes)}",
                        bench.modes_job,
                        fleet,
                        variant,
                        local_dir,
                        modes,
                        n,
                        lat_n,
                        options,
                    )
                except BaseException:
                    fleet.release("modes")
                    raise
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/modes")
    def get_comparison_modes(id: str):
        variant = find_variant(id)
        return {"modes": modes_context(variant)[3]}

    @app.delete("/api/benchmark")
    def cancel_benchmark():
        return fleet.jobs.cancel("benchmark")

    def calibration_settings(variant):
        with fleet.lock:
            runner = fleet.runners.get(variant.id)
            if runner is not None:
                with runner.lock:
                    if runner.state == "ready" and (runner.process is None or runner.process.poll() is None):
                        options = dict(runner.options)
                        entry = runner.models_entry or {}
                        if not options.get("layout") and entry.get("layout"):
                            options["layout"] = entry["layout"]
                        return True, runner.mode, options, runner.loaded_path, dict(entry) if entry else None
        return False, None, dict(settings_mod.load_options(variant.id)), None, None

    def resolve_shipped_calibration(variant, local_dir, assessment, active, mode, options):
        from basal.prompt import model_layout
        from basal.server import MODES

        from . import calibration

        options = load_options.validate(options, assessment.mode)
        mode = mode if active else options.get("mode") or assessment.mode or "eager"
        quant = options.get("quant") or MODES[mode][1]
        preset, adapter_dir = options.get("vllm_preset"), options.get("adapter")
        layout = options.get("layout") or model_layout(local_dir)
        path = calibration.shipped_file(local_dir, mode, preset, quant, layout, adapter_dir)
        context = {
            "revision": options.get("revision") or variant.base_revision or "default",
            "mode": mode,
            "quant": quant,
            "preset": preset if mode == "vllm" else None,
            "layout": layout,
            "adapter": adapter_dir,
            "active": active,
        }
        return path, context

    def adapter_calibration_summary(summary, path, local_dir, context, model_id, shipped=False):
        adapter = context.get("adapter")
        if not adapter:
            return summary
        reason = None
        if shipped and Path(path).parent.resolve() != Path(adapter).expanduser().resolve():
            reason = "The base calibration does not certify adapter weights"
        else:
            from types import SimpleNamespace

            from basal.server import calibration_mismatch

            with fleet.lock:
                runner = fleet.runners.get(model_id)
            entry = runner.models_entry if runner and context.get("active") else None
            identity = entry.get("adapter") if isinstance(entry, dict) else None
            if not isinstance(identity, str) or not identity:
                reason = "Adapter calibration identity is not verified until the model is loaded"
            else:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                fitted = data.get("fitted_on") if isinstance(data, dict) else None
                if not isinstance(fitted, dict) or not fitted.get("model"):
                    reason = "Calibration does not identify its model and adapter"
                else:
                    reason = calibration_mismatch(
                        data, str(local_dir), Path(local_dir), adapter=SimpleNamespace(identity=identity)
                    )
        if reason:
            return {**summary, "warning": reason, "thresholds": {}, "task_thresholds": {}, "gates": {}}
        return {**summary, "warning": None}

    revision_unspecified = object()

    def downloaded(variant, *, revision=revision_unspecified, tolerate_invalid_settings=True):
        if variant.family == "attached" and not engine.feature("attach"):
            raise HTTPException(400, "attached models need engine 2.5")
        if revision is revision_unspecified:
            assessment = catalog.assess(variant, hw())
            try:
                options = load_options.validate(settings_mod.load_options(variant.id), assessment.mode)
            except ValueError as exc:
                if not tolerate_invalid_settings:
                    raise HTTPException(400, str(exc)) from exc
                options = load_options.validate(None, assessment.mode)
            revision = options.get("revision")
        local_dir = catalog.is_downloaded(variant, settings_mod.models_dir(), revision=revision)
        if not local_dir:
            raise HTTPException(400, f"download {variant.id} first")
        return Path(local_dir)

    def calibration_fit_settings(variant):
        active, mode, options, local, _ = calibration_settings(variant)
        if active:
            options["mode"] = mode
        return options, Path(local) if local else downloaded(variant)

    @app.get("/api/finetune")
    def get_finetune(id: str | None = None):
        available, code, reason = finetune_manager.availability()
        return {
            "available": available,
            "reason": reason,
            "reason_code": code,
            "reason_params": {},
            "models": sorted({r["id"] for r in settings_mod.finetune_results() if isinstance(r.get("id"), str)}),
            "results": finetune_manager.results(id) if id else [],
        }

    @app.post("/api/finetune", status_code=202)
    def post_finetune(body: dict = Body(...)):
        try:
            variant = find_variant(body.get("id"))
            local_dir = downloaded(variant, tolerate_invalid_settings=False)
        except HTTPException as exc:
            return feature_refusal(exc.status_code, str(exc.detail), "finetune_model")
        try:
            return finetune_manager.start(variant, local_dir, body)
        except (ValueError, OSError) as exc:
            return feature_refusal(400, str(exc), getattr(exc, "code", "finetune_error"), **getattr(exc, "params", {}))
        except RuntimeError as exc:
            return feature_refusal(409, str(exc), getattr(exc, "code", "finetune_busy"))

    @app.delete("/api/finetune")
    def cancel_finetune():
        return fleet.jobs.cancel("finetune")

    @app.post("/api/finetune/delete")
    def delete_finetune(body: dict = Body(...)):
        try:
            return finetune_manager.delete(body.get("id"), body.get("name"))
        except (ValueError, OSError) as exc:
            return feature_refusal(400, str(exc), getattr(exc, "code", "finetune_error"), **getattr(exc, "params", {}))
        except RuntimeError as exc:
            return feature_refusal(409, str(exc), getattr(exc, "code", "finetune_busy"))

    @app.post("/api/calibrate", status_code=202)
    def post_calibrate(body: dict = Body(...)):
        from . import calibration

        variant = find_variant(body.get("id"))
        from basal.prompt import model_layout

        active, mode, selected_options, active_path, _ = calibration_settings(variant)
        from_rows = body.get("from_rows", False)
        if not isinstance(from_rows, bool):
            raise HTTPException(400, "from_rows must be a boolean")
        if not active and not from_rows:
            try:
                selected_options = load_options.validate(selected_options, catalog.assess(variant, hw()).mode)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        if active:
            local_dir = active_path
        elif from_rows:
            local_dir = None
        else:
            local_dir = catalog.is_downloaded(
                variant, settings_mod.models_dir(), revision=selected_options.get("revision")
            )
        try:
            local_dir = Path(local_dir) if local_dir else None
        except RuntimeError as exc:
            raise HTTPException(400, f"invalid model path: {exc}") from exc
        source = body.get("input")
        if not isinstance(source, str) or not source.strip():
            raise HTTPException(400, "input must be the path of a labelled JSONL file (docs/CALIBRATION.md)")
        try:
            source = Path(source).expanduser()
        except RuntimeError as exc:
            raise HTTPException(400, f"cannot read {source}: {exc}") from exc
        try:
            with source.open("rb") as f:
                f.read(1)
        except OSError as exc:
            raise HTTPException(400, f"cannot read {source}: {exc.strerror or exc}") from exc
        advanced = body.get("advanced") or {}
        if not isinstance(advanced, dict):
            raise HTTPException(400, "advanced must be an object")
        allowed = {
            "strict",
            "reference",
            "min_per_type",
            "min_blend",
            "min_family",
            "min_per_set",
            "concurrency",
            "compare",
            "save_rows",
            "report_only",
            "conformal",
            "keep_shipped",
        }
        if set(advanced) - allowed:
            raise HTTPException(400, f"unknown advanced calibration option: {min(set(advanced) - allowed)}")
        for key, flag in (("conformal", "--conformal"), ("keep_shipped", "--keep-shipped")):
            value = advanced.get(key, [])
            if not isinstance(value, list):
                raise HTTPException(400, f"{key} must be a list")
            if value and flag not in engine.calibrate_flags():
                raise HTTPException(400, f"the installed Engine does not support {flag}")
        if not all(type(x) in (int, float) and 0 < x < 1 for x in advanced.get("conformal", [])):
            raise HTTPException(400, "conformal levels must be numbers between 0 and 1")
        keep = advanced.get("keep_shipped", [])
        if any(not isinstance(x, str) or x not in ("choice", "noul", "score") for x in keep):
            raise HTTPException(400, "keep_shipped types must be choice, noul or score")
        for key in ("strict", "save_rows", "report_only"):
            if key in advanced and not isinstance(advanced[key], bool):
                raise HTTPException(400, f"{key} must be a boolean")
        for key, minimum in (
            ("min_per_type", 1),
            ("min_blend", 0),
            ("min_family", 1),
            ("min_per_set", 1),
            ("concurrency", 1),
        ):
            if key in advanced and (
                type(advanced[key]) is not int
                or advanced[key] < minimum
                or (key == "concurrency" and advanced[key] > 256)
            ):
                raise HTTPException(400, f"{key} must be an integer >= {minimum}")
        reference = advanced.get("reference")
        if reference is not None and not isinstance(reference, str):
            raise HTTPException(400, "reference must be basal-1.5, a path, or null")
        compare = advanced.get("compare", "shipped")
        if not isinstance(compare, str) or compare not in ("shipped", "none") and not compare.strip():
            raise HTTPException(400, "compare must be shipped, none, or a calibration path")
        for key, value, names in (("reference", reference, ("basal-1.5",)), ("compare", compare, ("shipped", "none"))):
            if value and value not in names:
                try:
                    path = Path(value).expanduser()
                except RuntimeError:
                    raise HTTPException(400, f"{key}: {value} is not a readable file") from None
                if not path.is_file():
                    raise HTTPException(400, f"{key}: {value} is not a readable file")
                advanced[key] = str(path)
        advanced["from_rows"] = from_rows
        if not from_rows and local_dir is None:
            raise HTTPException(400, f"download {variant.id} first")
        units = []
        if not from_rows:
            try:
                _, units = calibration.labelled(source)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        in_process = bool(units)
        targets = body.get("targets") or list(calibration.TARGETS)
        try:
            if not isinstance(targets, list) or not targets or not all(0 < float(t) < 1 for t in targets):
                raise ValueError
        except (TypeError, ValueError):
            raise HTTPException(400, "targets must be a list of max_error values between 0 and 1") from None
        if active:
            selected_options["mode"] = mode
        if from_rows:  # a refit of saved rows runs no engine and needs no memory check
            assessment, options = catalog.assess(variant, hw()), selected_options
        else:
            try:
                assessment, options = prepare(variant, False, selected_options)
            except AttachedCalibrationMetadataError:
                raise
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        if from_rows:
            name = source.name.removesuffix(".rows.jsonl")
            original = source.with_name(name + ".json")
            try:
                header, layout, identity = calibration.rows_provenance(source, original)
                options = {"layout": layout}
                advanced["rows_identity"] = identity
                advanced["rows_header"] = header
            except ValueError as exc:
                return JSONResponse({"detail": str(exc), "code": "calibration_rows_layout_unknown"}, status_code=400)
            compare = advanced.get("compare", "shipped")
            baseline = header.get("baseline") if compare == "shipped" else None if compare == "none" else compare
            if baseline:
                try:
                    calibration.load(baseline)
                except (OSError, ValueError, TypeError) as exc:
                    return JSONResponse(
                        {"detail": str(exc), "code": "calibration_rows_baseline_unavailable"}, status_code=400
                    )
            advanced["rows_baseline"] = baseline
            advanced["rows_no_baseline"] = compare == "shipped" and not baseline
        try:
            default_layout = model_layout(Path(local_dir)) if local_dir is not None and not from_rows else "canonical"
        except (OSError, ValueError, AttributeError) as exc:
            if not from_rows:
                raise HTTPException(400, f"cannot determine model layout: {exc}") from exc
            default_layout = "canonical"
        layout = options.get("layout") or default_layout
        if (layout != "canonical" or default_layout != layout) and not engine.feature("calibrate_layout"):
            return JSONResponse(
                {
                    "detail": "The installed Engine cannot calibrate this layout",
                    "code": "calibration_layout_unsupported",
                },
                status_code=400,
            )
        if keep:
            available = calibration.keep_options(
                local_dir,
                assessment.mode or "eager",
                options,
                advanced.get("compare", "shipped"),
                source if from_rows else None,
            )
            if any(t not in available for t in keep):
                raise HTTPException(400, "keep_shipped requires compatible compared thresholds for each type")
            if not from_rows and advanced.get("compare", "shipped") == "shipped":
                advanced["keep_source"] = available[keep[0]]
        out = calibration.unique_path(settings_mod.calibrations_dir(variant.id), time.strftime("%Y%m%d-%H%M%S"))
        label = f"{variant.id} on {source.name}" + (" (engine in process: task questions)" if in_process else "")
        reserve = not from_rows
        engine_args = None
        if in_process and not from_rows:
            engine_args = calibration.engine_flags(
                catalog.serve_args(variant, local_dir, assessment.mode, platform=hw().platform)
                + load_options.args(options, assessment.mode)
            )
        advanced["reserve"] = reserve
        try:
            with fleet.lock:
                if reserve:
                    fleet.reserve("calibrate", assessment.est_memory_bytes)
                try:
                    return fleet.jobs.start(
                        "calibrate",
                        variant.id,
                        label,
                        calibration.run_calibration,
                        fleet,
                        assessment,
                        local_dir,
                        source,
                        out,
                        [str(float(t)) for t in targets],
                        options,
                        engine_args,
                        advanced,
                    )
                except BaseException:
                    if reserve:
                        fleet.release("calibrate")
                    raise
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/calibrate")
    def cancel_calibrate():
        state = fleet.jobs.cancel("calibrate")
        fleet.stop_temporary("calibrate")  # basal-calibrate's requests then fail and the job ends
        return state

    def calibrations_response(variant):
        from basal.prompt import model_layout

        from . import calibration

        active, mode, options, active_path, _ = calibration_settings(variant)
        current = hw()
        assessment = catalog.assess(variant, current)
        try:
            local_revision = load_options.validate(options, assessment.mode).get("revision")
        except ValueError:
            local_revision = None
        local_dir = (
            active_path
            if active
            else catalog.is_downloaded(variant, settings_mod.models_dir(), revision=local_revision)
        )
        shipped = None
        default_layout = None
        if local_dir:
            try:
                default_layout = model_layout(local_dir)
                assessment = catalog.assess(variant, current)
                path, context = resolve_shipped_calibration(variant, local_dir, assessment, active, mode, options)
                shipped = {"file": str(path), "context": context}
                try:
                    shipped.update(
                        adapter_calibration_summary(
                            calibration.summary(path), path, local_dir, context, variant.id, True
                        )
                    )
                except (OSError, ValueError) as exc:
                    shipped["error"] = str(exc)
            except (OSError, ValueError, KeyError, AttributeError) as exc:
                shipped = {"error": str(exc)}
        files = calibration.listing(variant.id, settings_mod, local_dir)
        if local_dir and shipped and shipped.get("context", {}).get("adapter"):
            for index, item in enumerate(files):
                try:
                    files[index] = adapter_calibration_summary(
                        item, item["file"], local_dir, shipped["context"], variant.id
                    )
                except (OSError, ValueError, TypeError):
                    files[index] = {
                        **item,
                        "warning": "Adapter calibration could not be verified",
                        "thresholds": {},
                        "task_thresholds": {},
                        "gates": {},
                    }
        selected = settings_mod.calibration_selection().get(variant.id)
        selected_file = next((f for f in files if f["file"] == selected), None)
        layout = (shipped or {}).get("context", {}).get("layout")
        mismatch = bool(selected_file and layout and selected_file.get("layout") and selected_file["layout"] != layout)
        return {
            "selected": selected,
            "files": files,
            "shipped": shipped,
            "options": {
                "conformal": "--conformal" in engine.calibrate_flags(),
                "keep_shipped": "--keep-shipped" in engine.calibrate_flags(),
            },
            "layout_mismatch": mismatch,
            "layout_mismatch_code": "calibration_layout_mismatch" if mismatch else None,
            "calibrate_layout": engine.feature("calibrate_layout"),
            "default_layout": default_layout,
        }

    @app.get("/api/calibrations/keep-options")
    def calibration_keep_options(id: str, compare: str = "shipped"):
        from . import calibration

        variant = find_variant(id)
        selected_options, local_dir = calibration_fit_settings(variant)
        if "--keep-shipped" not in engine.calibrate_flags():
            return {"types": {}}
        if compare not in ("shipped", "none"):
            try:
                compare = str(Path(compare).expanduser())
            except RuntimeError:
                return {"types": {}}
        try:
            assessment, options = prepare(variant, False, selected_options)
            return {"types": calibration.keep_options(local_dir, assessment.mode or "eager", options, compare)}
        except (OSError, ValueError):
            return {"types": {}}

    @app.post("/api/calibrations/import")
    def import_calibration(body: dict = Body(...)):
        """A calibration file fitted elsewhere (basal-calibrate on another machine, a colleague's file): copied into the
        model's calibrations, then selectable; a file of another model is listed with basal-serve's warning."""
        from . import calibration

        variant = find_variant(body.get("id"))
        active, _, _, active_path, _ = calibration_settings(variant)
        if not active or not active_path:
            downloaded(
                variant, tolerate_invalid_settings=False
            )  # the listing checks the file against the model's directory
        source = body.get("path")
        if not isinstance(source, str) or not source.strip():
            raise HTTPException(400, "path must name a calibration file (JSON)")
        try:
            source = str(Path(source).expanduser())
            target = calibration.import_file(variant.id, settings_mod, source)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        fleet.event("info", f"calibration imported for {variant.id}: {source} -> {target}")
        return {"file": str(target), **calibrations_response(variant)}

    @app.get("/api/calibrations")
    def get_calibrations(id: str):
        return calibrations_response(find_variant(id))

    @app.post("/api/calibrations/select")
    def select_calibration(body: dict = Body(...)):
        from . import calibration

        variant = find_variant(body.get("id"))
        path = body.get("file")
        if path is not None and path not in {f["file"] for f in calibration.listing(variant.id, settings_mod)}:
            raise HTTPException(400, f"{path!r} is not one of the calibrations of {variant.id} in basal-ui")
        try:
            check_attached_calibration(variant, path, settings_mod.load_options(variant.id))
        except AttachedCalibrationMetadataError as exc:
            return JSONResponse({"detail": str(exc), "code": "attached_calibration_metadata"}, status_code=400)
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        settings_mod.select_calibration(variant.id, path)
        fleet.event("info", f"calibration for {variant.id}: {path or 'shipped'} (applies at the next start)")
        return calibrations_response(variant)

    @app.get("/api/calibrations/report")
    def get_calibration_report(id: str, file: str):
        from . import calibration

        variant = find_variant(id)
        if file not in {f["file"] for f in calibration.listing(variant.id, settings_mod)}:
            raise HTTPException(404, f"{file!r} is not one of the calibrations of {variant.id} in basal-ui")
        report_path = Path(file).with_suffix(".report.txt")
        if not calibration.regular_report(report_path):
            raise HTTPException(404, f"no report for {file}")
        try:
            report = report_path.read_text(encoding="utf-8")
            try:
                cal = calibration.load(file)
            except ValueError:
                return {"report": report}
            fitted = cal.get("fitted_on")
            fitted = fitted if isinstance(fitted, dict) else {}
            thresholds = cal.get("thresholds")
            thresholds = thresholds if isinstance(thresholds, dict) else {}
            details = {
                "fitted_on": {
                    k: fitted[k]
                    for k in ("revision", "model_files", "model_content", "kept_shipped", "kept_shipped_from")
                    if k in fitted
                },
                "conformal": cal.get("conformal"),
                "thresholds": thresholds,
            }
            has_details = (
                details["fitted_on"]
                or details["conformal"]
                or any(
                    any(
                        isinstance(entry, dict) and any(k in entry for k in ("icc", "design_effect", "refuted", "kept"))
                        for entry in (target.get("per_type") or {}).values()
                    )
                    for target in (details["thresholds"] or {}).values()
                    if isinstance(target, dict) and isinstance(target.get("per_type", {}), dict)
                )
            )
            return {"report": report, **({"details": details} if has_details else {})}
        except OSError as exc:
            raise HTTPException(404, f"no report for {file}") from exc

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

    @app.get("/api/batch/presets")
    def get_batch_presets():
        available = engine.feature("presets")
        if not available:
            return {
                "available": False,
                "presets": [],
                "langs": [],
                "reason": "Batch presets need Engine 2.5",
                "reason_code": "batch_presets_unavailable",
                "version": engine.status()["version"],
            }
        from basal.presets import names

        return {"available": True, "presets": names(), "langs": ["auto", "pl", "en"]}

    @app.get("/api/batch/capabilities")
    def batch_capabilities():
        from . import batch

        return batch.capabilities()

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

    @app.post("/api/batch", status_code=202)
    def post_batch(body: dict = Body(...)):
        from . import batch

        model_id = body.get("id")
        preset = body.get("preset")
        lang = body.get("lang", "auto")
        if preset is not None:
            if not engine.feature("presets"):
                return JSONResponse(
                    {"detail": "Batch presets need Engine 2.5", "code": "batch_presets_unavailable"}, status_code=400
                )
            from basal.presets import names

            if not isinstance(preset, str) or preset not in names():
                return JSONResponse(
                    {
                        "detail": f"unknown preset {preset!r}",
                        "code": "batch_preset_unknown",
                        "params": {"preset": str(preset)},
                    },
                    status_code=400,
                )
        if not isinstance(lang, str) or lang not in ("auto", "pl", "en"):
            return JSONResponse(
                {"detail": "lang must be one of auto, pl, en", "code": "batch_language_invalid"}, status_code=400
            )
        if lang != "auto" and preset is None:
            return JSONResponse(
                {"detail": "lang requires a preset", "code": "batch_language_requires_preset"}, status_code=400
            )
        source = body.get("input")
        if not isinstance(source, str) or not source.strip():
            raise HTTPException(
                400, "input must be the path of a JSONL file (docs/SERVING.md#inference-on-a-jsonl-file)"
            )
        try:
            source = Path(source).expanduser()
        except RuntimeError as exc:
            raise HTTPException(400, f"cannot read {source}: {exc}") from exc
        try:
            with source.open("rb") as stream:
                source_bytes = stream.read()
            lines = [(n, line) for n, line in enumerate(source_bytes.decode("utf-8").splitlines(), 1) if line.strip()]
        except (OSError, UnicodeDecodeError) as exc:
            raise HTTPException(400, f"cannot read {source}: {getattr(exc, 'strerror', None) or exc}") from exc
        items = []
        for n, line in lines:
            try:
                item = json.loads(line)
            except (ValueError, RecursionError):
                item = None
            is_state_only = preset and isinstance(item, dict) and "questions" not in item and "question" not in item
            if not isinstance(item, dict) or not ("questions" in item or "options" in item or is_state_only):
                raise HTTPException(
                    400,
                    f"{source.name}: line {n} is neither a simple item (state, question, "
                    "options) nor a /v1/systemone request",
                )
            if is_state_only and not isinstance(item.get("state"), str):
                return JSONResponse(
                    {
                        "detail": f"{source.name}: line {n} state must be a string",
                        "code": "batch_state_invalid",
                        "params": {"file": source.name, "line": n},
                    },
                    status_code=400,
                )
            items.append((n, item))
        if not lines:
            raise HTTPException(400, f"{source} has no lines")
        output = body.get("output")
        if output is not None and not isinstance(output, str):
            raise HTTPException(400, "output must be a string")
        try:
            out = Path(output).expanduser() if output else batch.default_output(source)
        except RuntimeError as exc:
            raise HTTPException(400, f"invalid output path: {exc}") from exc
        if out.resolve() == source.resolve():
            raise HTTPException(400, "output must not be the input file")
        if not out.parent.is_dir() or not os.access(out.parent, os.W_OK):
            raise HTTPException(400, f"cannot write to {out.parent}")
        caps = batch.capabilities()
        if caps["restart"]:
            try:
                batch.validate_paths(source, out)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        choice = body.get("choice")
        if choice is not None and (choice not in ("resume", "restart") or not caps["restart"]):
            raise HTTPException(400, "choice requires Batch resume support and must be resume or restart")
        stop_after = body.get("stop_after", 16)
        if isinstance(stop_after, bool) or not isinstance(stop_after, int) or stop_after < 0:
            raise HTTPException(400, "stop_after must be a non-negative integer")
        if stop_after != 16 and not caps["stop_after"]:
            raise HTTPException(400, "stop_after is unavailable in this Engine")
        if caps["restart"] and choice and not batch.unfinished(out):
            raise HTTPException(409, "Unfinished Batch no longer exists; start again without a choice")
        if caps["restart"] and batch.unfinished(out) and choice is None:
            return JSONResponse(
                {"detail": "Unfinished Batch found; choose Resume or Restart.", "code": "batch_choice"}, status_code=409
            )
        if caps["restart"] and choice == "resume" and not Path(str(out) + ".part").exists():
            raise HTTPException(409, "No partial output to resume; choose Restart to replace the unfinished record")
        concurrency = body.get("concurrency", 16)
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or not 1 <= concurrency <= 256:
            raise HTTPException(400, "concurrency must be an integer between 1 and 256")
        try:
            runner = fleet.ready(model_id)
        except KeyError as exc:
            raise HTTPException(404, f"model {model_id!r} is not loaded") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        try:
            batch.validate_runner(runner)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        early_exit = body.get("early_exit")
        levels = (runner.models_entry or {}).get("early_exit") or []
        if early_exit is not None and early_exit not in levels:
            raise HTTPException(
                400,
                f"early_exit must be one of {levels} for {model_id}"
                if levels
                else f"{model_id} has no early exits (basal-serve --mode fast-exit)",
            )
        comparison = (getattr(runner, "models_entry", None) or {}).get("kind") == "comparison"
        snapshot = None
        if comparison:
            for n, item in items:
                if preset and "questions" not in item and "question" not in item:
                    from basal.presets import questions

                    item["questions"] = questions(preset, None if lang == "auto" else lang, item["state"])
                error = batch.validate_comparison_item(item, runner, early_exit)
                if error:
                    detail = f"{source.name}: line {n}: {error['detail']}"
                    raise HTTPException(400, {**error, "detail": detail} if error.get("code") else detail)
            fd, name = tempfile.mkstemp(prefix="basal-ui-comparison-", suffix=".jsonl")
            snapshot = Path(name)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(source_bytes)
            except BaseException:
                snapshot.unlink(missing_ok=True)
                raise
        started = False
        try:
            result = fleet.start_model_job(
                "batch",
                model_id,
                f"{model_id} on {source.name}",
                batch.run_batch,
                fleet,
                model_id,
                source,
                out,
                concurrency,
                early_exit,
                preset,
                lang,
                choice,
                stop_after,
                caps["restart"],
                runner,
                snapshot,
                runner_expected=runner,
            )
            started = True
            return result
        except KeyError as exc:
            raise HTTPException(404, f"model {model_id!r} is not loaded") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            if snapshot is not None and not started:
                snapshot.unlink(missing_ok=True)

    @app.delete("/api/batch")
    def cancel_batch():
        return fleet.jobs.cancel("batch")

    def batch_output():
        job = fleet.jobs.get("batch")
        state = job.state() if job is not None else None
        if not state or state["phase"] != "done" or not Path(state["result"]["output"]).is_file():
            raise HTTPException(404, "no finished batch")
        return Path(state["result"]["output"])

    @app.get("/api/batch/rows")
    def get_batch_rows(offset: int = 0, limit: int = 100):
        from . import batch

        try:
            return batch.rows(batch_output(), max(0, offset), max(1, min(limit, 1000)))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/batch/download")
    def download_batch():
        path = batch_output()
        return FileResponse(path, filename=path.name, media_type="application/x-ndjson")

    @app.get("/api/benchmarks")
    def get_benchmarks():
        return stats.snapshot()["benchmarks"]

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
