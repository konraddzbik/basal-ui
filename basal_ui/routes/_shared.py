"""Helpers shared by UI route groups."""

import dataclasses
import json
import math
from pathlib import Path

from fastapi import HTTPException

from .. import catalog, engine, paths
from .. import options as load_options

FAMILY_ORDER = {f"basal-{n}": i for i, n in enumerate(("2.0", "omni-1.1", "omni-1.0", "omni", "1.5", "1.0"))}


def require_router(_context):
    if not engine.feature("router"):
        raise HTTPException(409, f"Cascades need engine 2.5 (installed: {engine.installed()[0]})")


def all_variants(context, cache_dir=None, refresh=False):
    variants, source = context.catalog_fn(cache_dir=cache_dir or context.settings.models_dir(), refresh=refresh)
    variants = [
        *variants,
        *catalog.attached_variants(context.settings.attached_models(), context.settings.models_dir()),
    ]
    return variants, source


def find_variant(context, model_id):
    variants, _ = all_variants(context)
    variant = next((v for v in variants if v.id == model_id), None)
    if variant is None:
        raise HTTPException(400, f"unknown model {model_id!r}")
    return variant


def check_attached_calibration(context, variant, path, options):
    if variant.family != "attached":
        return
    if not engine.feature("attach"):
        raise ValueError("attached models need engine 2.5")
    if not path:
        return
    from basal.server import calibration_mismatch

    from .. import calibration

    local = Path(variant.local_dir) if variant.local_dir else None
    if local is None or local.parent.is_symlink() or local.is_symlink():
        raise ValueError("attached model files are missing")
    cal = calibration.load(path)
    fitted = cal.get("fitted_on")
    try:
        metadata = json.loads((local / "basal.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise context.attached_calibration_error(f"attached model metadata is missing or invalid: {exc}") from exc
    if not isinstance(metadata, dict):
        raise context.attached_calibration_error("attached model metadata must be an object")
    if catalog.is_downloaded(variant, context.settings.models_dir()) is None:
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


def prepare(context, variant, media, options):
    """Return assessment and normalized non-default load options."""
    if variant.family == "attached" and not engine.feature("attach"):
        raise ValueError("attached models need engine 2.5")
    current = context.hardware_fn()
    assessment = catalog.assess(variant, current)
    merged = load_options.validate(options, assessment.mode, media)
    local = catalog.is_downloaded(variant, context.settings.models_dir(), revision=merged.get("revision"))
    context.finetune_manager.check_adapter(variant.id, local, merged.get("adapter"))
    check_attached_calibration(context, variant, context.settings.calibration_selection().get(variant.id), merged)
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


def attached_uncalibrated(context, variant, cache_dir, current_hw):
    if variant.family != "attached":
        return False
    if not engine.feature("attach"):
        return True
    from .. import calibration

    path = context.settings.calibration_selection().get(variant.id)
    local = catalog.is_downloaded(variant, cache_dir)
    if not path or not local:
        return True
    try:
        from basal.prompt import model_layout
        from basal.server import MODES, calibration_mismatch, load_calibration

        assessment = catalog.assess(variant, current_hw)
        active, mode, options, _, entry = context.calibration_settings(variant)
        _, calibration_context = context.resolve_shipped_calibration(variant, local, assessment, active, mode, options)
        with context.fleet.lock:
            runner = context.fleet.runners.get(variant.id)
        if runner is None or not calibration_context["active"] or runner.status()["restart_required"]:
            return True
        if not isinstance(entry, dict) or entry.get("calibration_warning") or not entry.get("certified"):
            return True
        adapter = None
        if calibration_context.get("adapter"):
            from types import SimpleNamespace

            identity = entry.get("adapter")
            if not isinstance(identity, str) or not identity:
                return True
            adapter_path = Path(calibration_context["adapter"])
            adapter = SimpleNamespace(identity=identity, path=adapter_path, name=adapter_path.name)
        orders = (entry or {}).get("orders") or options.get("orders") or 2
        cal, _, warning = load_calibration(
            local,
            MODES[calibration_context["mode"]][0],
            path,
            calibration_context["quant"],
            orders,
            layout=calibration_context["layout"] or model_layout(local),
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


def full_status(context):
    status = context.fleet.status()
    attached = {
        row["id"] for row in status["models"] if isinstance(row.get("id"), str) and row["id"].startswith("attached/")
    }
    if attached:
        cache_dir = context.settings.models_dir()
        variants = {v.id: v for v in catalog.attached_variants(context.settings.attached_models(), cache_dir)}
        current_hw = context.hardware_fn()
        for row in status["models"]:
            if row["id"] in attached:
                variant = variants.get(row["id"])
                row["uncalibrated"] = not variant or attached_uncalibrated(context, variant, cache_dir, current_hw)
    with context.fleet.lock:
        servers = [
            {**{k: v for k, v in server.items() if k in ("id", "name", "url", "consent", "state")}}
            for server in context.fleet.decision_servers.values()
        ]
    return {
        **status,
        "decision_servers": servers,
        "router_available": engine.feature("router"),
        "serving": context.gateway.status(),
        "inspect": context.inspector.state(),
        "features": {name: engine.feature(name) for name in ("answer_sets", "conditional_questions", "rank")},
    }


_REVISION_UNSPECIFIED = object()


def calibration_settings(context, variant):
    with context.fleet.lock:
        runner = context.fleet.runners.get(variant.id)
        if runner is not None:
            with runner.lock:
                if runner.state == "ready" and (runner.process is None or runner.process.poll() is None):
                    options = dict(runner.options)
                    entry = runner.models_entry or {}
                    if not options.get("layout") and entry.get("layout"):
                        options["layout"] = entry["layout"]
                    return True, runner.mode, options, runner.loaded_path, dict(entry) if entry else None
    return False, None, dict(context.settings.load_options(variant.id)), None, None


def resolve_shipped_calibration(context, variant, local_dir, assessment, active, mode, options):
    from basal.prompt import model_layout
    from basal.server import MODES

    from .. import calibration

    options = load_options.validate(options, assessment.mode)
    mode = mode if active else options.get("mode") or assessment.mode or "eager"
    quant = options.get("quant") or MODES[mode][1]
    preset, adapter_dir = options.get("vllm_preset"), options.get("adapter")
    layout = options.get("layout") or model_layout(local_dir)
    path = calibration.shipped_file(local_dir, mode, preset, quant, layout, adapter_dir)
    calibration_context = {
        "revision": options.get("revision") or variant.base_revision or "default",
        "mode": mode,
        "quant": quant,
        "preset": preset if mode == "vllm" else None,
        "layout": layout,
        "adapter": adapter_dir,
        "active": active,
    }
    return path, calibration_context


def adapter_calibration_summary(context, summary, path, local_dir, calibration_context, model_id, shipped=False):
    adapter = calibration_context.get("adapter")
    if not adapter:
        return summary
    reason = None
    if shipped and Path(path).parent.resolve() != Path(adapter).expanduser().resolve():
        reason = "The base calibration does not certify adapter weights"
    else:
        from types import SimpleNamespace

        from basal.server import calibration_mismatch

        with context.fleet.lock:
            runner = context.fleet.runners.get(model_id)
        entry = runner.models_entry if runner and calibration_context.get("active") else None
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


def downloaded(context, variant, *, revision=_REVISION_UNSPECIFIED, tolerate_invalid_settings=True):
    if variant.family == "attached" and not engine.feature("attach"):
        raise HTTPException(400, "attached models need engine 2.5")
    if revision is _REVISION_UNSPECIFIED:
        assessment = catalog.assess(variant, context.hardware_fn())
        try:
            options = load_options.validate(context.settings.load_options(variant.id), assessment.mode)
        except ValueError as exc:
            if not tolerate_invalid_settings:
                raise HTTPException(400, str(exc)) from exc
            options = load_options.validate(None, assessment.mode)
        revision = options.get("revision")
    local_dir = catalog.is_downloaded(variant, context.settings.models_dir(), revision=revision)
    if not local_dir:
        raise HTTPException(400, f"download {variant.id} first")
    return Path(local_dir)


def calibration_fit_settings(context, variant):
    active, mode, options, local, _ = calibration_settings(context, variant)
    if active:
        options["mode"] = mode
    return options, Path(local) if local else downloaded(context, variant)


def calibrations_response(context, variant):
    from basal.prompt import model_layout

    from .. import calibration

    active, mode, options, active_path, _ = calibration_settings(context, variant)
    current = context.hardware_fn()
    assessment = catalog.assess(variant, current)
    try:
        local_revision = load_options.validate(options, assessment.mode).get("revision")
    except ValueError:
        local_revision = None
    local_dir = (
        active_path
        if active
        else catalog.is_downloaded(variant, context.settings.models_dir(), revision=local_revision)
    )
    shipped = None
    default_layout = None
    if local_dir:
        try:
            default_layout = model_layout(local_dir)
            assessment = catalog.assess(variant, current)
            path, calibration_context = resolve_shipped_calibration(
                context, variant, local_dir, assessment, active, mode, options
            )
            shipped = {"file": str(path), "context": calibration_context}
            try:
                shipped.update(
                    adapter_calibration_summary(
                        context, calibration.summary(path), path, local_dir, calibration_context, variant.id, True
                    )
                )
            except (OSError, ValueError) as exc:
                shipped["error"] = str(exc)
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            shipped = {"error": str(exc)}
    files = calibration.listing(variant.id, context.settings, local_dir)
    if local_dir and shipped and shipped.get("context", {}).get("adapter"):
        for index, item in enumerate(files):
            try:
                files[index] = adapter_calibration_summary(
                    context, item, item["file"], local_dir, shipped["context"], variant.id
                )
            except (OSError, ValueError, TypeError):
                files[index] = {
                    **item,
                    "warning": "Adapter calibration could not be verified",
                    "thresholds": {},
                    "task_thresholds": {},
                    "gates": {},
                }
    selected = context.settings.calibration_selection().get(variant.id)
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


def schedule_definition(context, body):
    try:
        spec = context.validate_schedule(body)
        for key in ("input_dir", "output_dir"):
            result = paths.check(spec[key], key)
            if not result["ok"]:
                raise ValueError(f"{key}: {result['code']}")
        return spec
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
