"""Preset, benchmark, calibration, fine-tuning, and batch API routes."""

import anyio
import dataclasses
import httpx
import json
from functools import partial
import os
from pathlib import Path
import tempfile
import time

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from .. import batch, bench, calibration, catalog, engine, options as load_options, paths
from ..fetch import FetchError
from ..jobs import Cancelled
from .context import AppContext


def create_router(context: AppContext):
    router = APIRouter()
    app = router
    fleet = context.fleet
    settings_mod = context.settings
    stats = context.stats
    feature_refusal = context.feature_refusal
    preset_fetch_manager = context.preset_fetch_manager
    examples = context.examples_fn
    find_variant = context.find_variant
    hw = context.hw
    downloaded = context.downloaded
    calibration_settings = context.calibration_settings
    prepare = context.prepare
    calibration_fit_settings = context.calibration_fit_settings
    calibrations_response = context.calibrations_response
    check_attached_calibration = context.check_attached_calibration
    AttachedCalibrationMetadataError = context.attached_calibration_error
    finetune_manager = context.finetune_manager
    def preset_snapshot(data):
        return {"load": data.get("load", {}), "request": data.get("request", {})}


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


    def modes_context(variant, *, tolerate_invalid_settings=True):
        """(local dir, assessment, merged load options, the modes a comparison may run) of a downloaded variant."""
        from .. import bench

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
        from .. import bench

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
    def batch_output():
        job = fleet.jobs.get("batch")
        state = job.state() if job is not None else None
        if not state or state["phase"] != "done" or not Path(state["result"]["output"]).is_file():
            raise HTTPException(404, "no finished batch")
        return Path(state["result"]["output"])

    @app.get("/api/presets")
    def get_presets():
        return preset_snapshot(settings_mod.presets())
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
    @app.get("/api/examples")
    def get_examples():
        return examples()
    @app.post("/api/benchmark", status_code=202)
    def post_benchmark(body: dict = Body(...)):
        """Run one model benchmark; Engine-tool checks also accept downloaded, unloaded models."""
        from .. import bench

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
    @app.get("/api/modes")
    def get_comparison_modes(id: str):
        variant = find_variant(id)
        return {"modes": modes_context(variant)[3]}

    @app.delete("/api/benchmark")
    def cancel_benchmark():
        return fleet.jobs.cancel("benchmark")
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
        from .. import calibration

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
    @app.get("/api/calibrations/keep-options")
    def calibration_keep_options(id: str, compare: str = "shipped"):
        from .. import calibration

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
        from .. import calibration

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
        from .. import calibration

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
        from .. import calibration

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
        from .. import batch

        return batch.capabilities()
    @app.post("/api/batch", status_code=202)
    def post_batch(body: dict = Body(...)):
        from .. import batch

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
    @app.get("/api/batch/rows")
    def get_batch_rows(offset: int = 0, limit: int = 100):
        from .. import batch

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

    return router
