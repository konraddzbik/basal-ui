"""Inspection and utility API routes."""

import threading

import anyio
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import JSONResponse

from .. import calibration, catalog, engine, paths
from .. import options as load_options
from ..fetch import FetchError
from .context import AppContext


def create_router(context: AppContext):
    router = APIRouter()
    app = router
    fleet = context.fleet
    settings_mod = context.settings
    inspector = context.inspector
    find_variant = context.find_variant
    hw = context.hardware_fn
    inspectable = context.inspectable
    downloaded = context.downloaded
    fetch_manager = context.fetch_manager
    active_inspect_reservation = None
    inspect_generation = 0
    @app.post("/api/inspect", status_code=202)
    def post_inspect(body: dict = Body(...)):
        from .. import calibration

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
        from .. import paths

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

    return router
