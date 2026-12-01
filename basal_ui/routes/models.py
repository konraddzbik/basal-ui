"""Model, load, and fleet API routes."""

import dataclasses
import json
import shutil
import tempfile
import time
from contextlib import suppress
from functools import partial
from pathlib import Path

import httpx
from fastapi import APIRouter, Body, HTTPException

from .. import backends as backend_module
from .. import catalog, engine
from .. import options as load_options
from ..inspect import inspectable
from ._shared import FAMILY_ORDER
from ._shared import adapter_calibration_summary as shared_adapter_calibration_summary
from ._shared import all_variants as shared_all_variants
from ._shared import attached_uncalibrated as shared_attached_uncalibrated
from ._shared import calibration_settings as shared_calibration_settings
from ._shared import find_variant as shared_find_variant
from ._shared import full_status as shared_full_status
from ._shared import prepare as shared_prepare
from ._shared import resolve_shipped_calibration as shared_resolve_shipped_calibration
from .context import AppContext


def create_router(context: AppContext):
    router = APIRouter()
    app = router
    all_variants = partial(shared_all_variants, context)
    find_variant = partial(shared_find_variant, context)
    prepare = partial(shared_prepare, context)
    attached_uncalibrated = partial(shared_attached_uncalibrated, context)
    full_status = partial(shared_full_status, context)
    fleet = context.fleet
    settings_mod = context.settings
    feature_refusal = context.feature_refusal
    finetune_manager = context.finetune_manager
    calibration_settings = partial(shared_calibration_settings, context)
    resolve_shipped_calibration = partial(shared_resolve_shipped_calibration, context)
    adapter_calibration_summary = partial(shared_adapter_calibration_summary, context)
    AttachedCalibrationMetadataError = context.attached_calibration_error
    hw = context.hardware_fn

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
            from ..jobs import run_tool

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

    @app.get("/api/models")
    def get_models(refresh: bool = False, backend: str = "automatic"):
        cache_dir = settings_mod.models_dir()
        current_hw = hw()

        def mode_assessment(variant, mode, baseline_assessment):
            try:
                estimate = backend_module.estimate(variant, current_hw, mode)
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
                for key, value in backend_module.BACKENDS.items()
                if (key == "torch" or key in current_hw.engines)
                and backend_module.machine_reason(key, current_hw) is None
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
                modes = backend_module.matching_modes(backend, item.variant, current_hw)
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
                backend_module.machine_reason(key, current_hw) is None
                and backend_module.matching_modes(key, a.variant, current_hw)
                for key in backend_module.BACKENDS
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
            from .. import calibration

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

    @app.get("/api/jobs")
    def get_jobs():
        return {"jobs": fleet.jobs.states()}

    return router
