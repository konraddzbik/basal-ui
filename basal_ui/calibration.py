"""Custom calibration from basal-ui: basal-calibrate fits a calibration file on the user's labelled requests
(docs/CALIBRATION.md, input format), in basal-ui's process. Decision questions only: against a temporary, uncalibrated
basal-serve of the model (basal-calibrate --url). With task questions (classify / verify / extract with gold), whose
thresholds are certified on the answers as served with the fitted temperatures: with the engine in basal-ui's process
(basal-calibrate --model --mode). Files fitted elsewhere can be imported. The files live in
settings.calibrations_dir(model); one per model can be selected (basal-serve --calibration)."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

from basal.server import MODES, calibration_file, calibration_layout, calibration_mismatch, certified, model_identity

from .hardware import free_engine_memory

READY_POLL_S = 0.5
TARGETS = ("0.01", "0.05")


class _Capture:
    def __init__(self, log):
        self.log, self.lines, self.buffer = log, [], ""
        self.thread = threading.get_ident()
        self.lock = threading.Lock()


class _Lines(io.TextIOBase):
    """Capture calibration-thread output while forwarding unrelated server output."""

    def __init__(self, log, original=None, capture=None):
        self.capture = capture or _Capture(log)
        self.original_stdout, self.original_stderr = sys.stdout, sys.stderr
        self.original = original or self.original_stdout

    @property
    def lines(self):
        return self.capture.lines

    @lines.setter
    def lines(self, value):
        self.capture.lines = value

    def for_stream(self, original):
        return _Lines(self.capture.log, original, self.capture)

    def writable(self):
        return True

    def write(self, text):
        if threading.get_ident() != self.capture.thread:
            self.original.write(text)
            return len(text)
        with self.capture.lock:
            self.capture.buffer += text
            *done, self.capture.buffer = self.capture.buffer.split("\n")
            for line in done:
                self.capture.log.append(line)
                self.capture.lines.append(line)
        return len(text)

    def flush(self):
        if threading.get_ident() != self.capture.thread:
            self.original.flush()
            return
        with self.capture.lock:
            if self.capture.buffer:
                self.capture.log.append(self.capture.buffer)
                self.capture.lines.append(self.capture.buffer)
                self.capture.buffer = ""


def regular_report(path):
    """Whether a calibration report path is a regular, non-symlink file."""
    path = Path(path)
    return path.is_file() and not path.is_symlink()


def load(path) -> dict:
    """A calibration file's JSON; ValueError when it is not one (temperatures or certified thresholds expected)."""
    try:
        cal = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {getattr(exc, 'strerror', None) or exc}") from None
    except ValueError:
        raise ValueError(f"{path} is not JSON") from None
    if not isinstance(cal, dict) or not any(
        k in cal for k in ("temperature_per_prim", "thresholds", "task_thresholds")
    ):
        raise ValueError(f"{path} is not a basal calibration file (no temperature_per_prim or thresholds)")
    return cal


def rows_provenance(path, original):
    """Check saved-row identity against its paired calibration before retaining metadata."""
    try:
        cal = load(original)
        fitted = cal.get("fitted_on")
        if not isinstance(fitted, dict):
            raise ValueError("paired fitted_on metadata is missing or invalid")
        layout = fitted.get("layout", "canonical")
        if layout not in ("canonical", "qfirst", "state_twice"):
            raise ValueError("paired layout is invalid")
        if "revision" in fitted and (not isinstance(fitted["revision"], str) or not fitted["revision"]):
            raise ValueError("revision is invalid")
        with Path(path).open(encoding="utf-8") as source:
            header = json.loads(source.readline())
        if header.get("basal_calibrate_rows") != 1:
            raise ValueError("saved rows header is invalid")
        if header.get("layout") not in (None, layout):
            raise ValueError("layout differs between saved rows and paired calibration")
        if header.get("revision") is not None and (not isinstance(header["revision"], str) or not header["revision"]):
            raise ValueError("revision is invalid")
        row_model = header["model"]
        pair_model = fitted["model"]
        if not isinstance(row_model, str) or not row_model or not isinstance(pair_model, str) or not pair_model:
            raise ValueError("model identity is missing")
        row_name, row_revision = model_identity(row_model, Path(row_model))
        pair_name, pair_revision = model_identity(pair_model, Path(pair_model))
        if pair_revision and fitted.get("revision") and pair_revision != fitted["revision"]:
            raise ValueError("paired model path and revision disagree")
        if row_revision and header.get("revision") and row_revision != header["revision"]:
            raise ValueError("saved rows model path and revision disagree")
        pair_revision = fitted.get("revision") or pair_revision
        row_revision = header.get("revision") or row_revision
        if row_name != pair_name or row_revision and pair_revision and row_revision != pair_revision:
            raise ValueError("model or revision differs between saved rows and paired calibration")
        revision = pair_revision or row_revision
        return header, layout, {"model": pair_name, **({"revision": revision} if revision else {})}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"cannot verify saved rows provenance: {exc}") from exc


def report_warnings(report):
    """Keep engine warning text, including FIT/CERT summaries and strict-check omissions."""
    return list(
        dict.fromkeys(
            line.strip().removeprefix("warning: ")
            for line in report.splitlines()
            if line.strip().startswith("warning:")
            or (line.strip().startswith("--strict:") and "0 families tested" in line)
        )
    )


def summary(path, local_dir=None) -> dict:
    """What the Calibration table shows of a calibration file; `warning` when it belongs to another model (as
    basal-serve warns at start-up)."""
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    report_path = Path(path).with_suffix(".report.txt")
    has_report = regular_report(report_path)
    warnings = report_warnings(report_path.read_text(encoding="utf-8")) if has_report else []
    out = {
        "warnings": warnings,
        "fitted_on": cal.get("fitted_on"),
        "layout": calibration_layout(cal),
        "gates": cal.get("gates"),
        "thresholds": certified_table(cal),
        "task_thresholds": cal.get("task_thresholds") or {},
        "temperature_per_prim": cal.get("temperature_per_prim"),
        "engine": cal.get("engine"),
        "has_report": has_report,
        "imported": Path(path).name.startswith("imported-"),
    }
    if local_dir:  # basal-serve's own check, with --model the local directory as basal-ui starts it
        out["warning"] = calibration_mismatch(cal, str(local_dir), Path(local_dir))
    return out


def certified_table(cal):
    """{max_error target: {question type: certified confidence threshold}} of a calibration ({} without thresholds):
    what a client needs to tell automatable decisions from those to review."""
    table = {}
    for target in cal.get("thresholds") or {}:
        row = {t: c for t in ("choice", "noul", "score") if (c := certified(cal, float(target), t)) is not None}
        if row:
            table[target] = row
    return table


def shipped_file(local_dir, mode, preset=None, quant=None, layout="canonical", adapter_dir=None) -> Path:
    """The calibration file basal-serve loads for the model in `mode` without --calibration (adapter_dir: only with
    an engine that takes --adapter)."""
    kind, default_quant = MODES[mode][:2]
    return calibration_file(
        Path(local_dir), kind, None, quant or default_quant, preset, layout, *([adapter_dir] if adapter_dir else [])
    )


def served_certified(entry, local_dir, mode, options, selected=None) -> dict:
    """The certified thresholds of the calibration a basal-serve child loaded (`selected`, its --calibration, else the
    shipped file for its load options); {} when the child warned the file belongs to another model, or there is no
    readable file."""
    if entry is None or entry.get("calibration_warning"):
        return {}
    from basal.prompt import model_layout

    try:
        if options.get("adapter"):
            from types import SimpleNamespace

            from basal.server import load_calibration

            identity = entry.get("adapter")
            if not isinstance(identity, str) or not identity:
                return {}
            adapter_path = Path(options["adapter"]).expanduser().resolve()
            adapter = SimpleNamespace(path=adapter_path, name=adapter_path.name, identity=identity)
            kind, default_quant = MODES[mode][:2]
            cal, _, warning = load_calibration(
                Path(local_dir),
                kind,
                selected,
                options.get("quant") or default_quant,
                entry.get("orders") or options.get("orders") or 2,
                preset=options.get("vllm_preset"),
                layout=options.get("layout") or model_layout(Path(local_dir)),
                adapter=adapter,
            )
            if warning or calibration_mismatch(cal, str(local_dir), Path(local_dir), adapter=adapter):
                return {}
            if selected and not (isinstance(cal.get("fitted_on"), dict) and cal["fitted_on"].get("model")):
                return {}
            return certified_table(cal)
        path = (
            Path(selected)
            if selected
            else shipped_file(
                local_dir,
                mode,
                options.get("vllm_preset"),
                options.get("quant"),
                options.get("layout") or model_layout(Path(local_dir)),
                options.get("adapter"),
            )
        )
        cal = json.loads(path.read_text(encoding="utf-8"))
        if calibration_layout(cal) != (options.get("layout") or model_layout(Path(local_dir))):
            return {}
        return certified_table(cal)
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def listing(model_id, settings_mod, local_dir=None) -> list[dict]:
    """The calibration files of the model in basal-ui (fitted or imported), newest first; unreadable files are listed
    with the error."""
    files = []
    for path in sorted(
        settings_mod.calibrations_dir(model_id).glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        rows = path.with_suffix(".rows.jsonl")
        entry = {"file": str(path), "when": path.stat().st_mtime, "rows": str(rows) if rows.is_file() else None}
        try:
            entry.update(summary(path, local_dir))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            entry["error"] = str(exc)
        files.append(entry)
    return files


def unique_path(directory, stem) -> Path:
    """An unused JSON path in directory, with a numeric suffix when stem already exists."""
    directory = Path(directory)
    candidate = directory / f"{stem}.json"
    index = 1
    while (
        candidate.exists()
        or candidate.is_symlink()
        or candidate.with_suffix(".report.txt").exists()
        or candidate.with_suffix(".report.txt").is_symlink()
        or candidate.with_suffix(".rows.jsonl").exists()
        or candidate.with_suffix(".rows.jsonl").is_symlink()
    ):
        candidate = directory / f"{stem}-{index}.json"
        index += 1
    return candidate


def import_file(model_id, settings_mod, source) -> Path:
    """Copy a calibration file fitted elsewhere into the model's calibrations (with its report when one sits next to
    it); ValueError when it is not a calibration file."""
    source = Path(source).expanduser()
    load(source)
    directory = settings_mod.calibrations_dir(model_id)
    directory.mkdir(parents=True, exist_ok=True)
    target = unique_path(directory, f"imported-{time.strftime('%Y%m%d-%H%M%S')}-{source.stem}")
    while True:
        report_target = target.with_suffix(".report.txt")
        report_reserved = target_reserved = False
        try:
            report_fd = os.open(report_target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            report_reserved = True
            os.close(report_fd)
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            target_reserved = True
            os.close(fd)
            break
        except FileExistsError:
            if target_reserved:
                target.unlink(missing_ok=True)
            if report_reserved:
                report_target.unlink(missing_ok=True)
            target = unique_path(directory, target.stem)
        except BaseException:
            if target_reserved:
                target.unlink(missing_ok=True)
            if report_reserved:
                report_target.unlink(missing_ok=True)
            raise
    try:
        shutil.copyfile(source, target)
        report = source.with_suffix(".report.txt")
        if regular_report(report):
            shutil.copyfile(report, report_target)
        else:
            report_target.unlink(missing_ok=True)
    except BaseException:
        target.unlink(missing_ok=True)
        report_target.unlink(missing_ok=True)
        raise
    return target


def labelled(input_path):
    """(decision requests, labelled task decisions) of a basal-calibrate input; ValueError names the problem line."""
    from basal import calibrate

    try:
        bodies, _, _, units = calibrate.read(str(input_path))
    except calibrate.InputError as exc:
        raise ValueError(str(exc)) from None
    return bodies, units


def engine_flags(flags) -> list[str]:
    """The basal-serve flags basal-calibrate's engine takes (add_engine_args), of a flag list such as
    catalog.serve_args + options.args; basal-serve's own (thinking, --strict-calibration) and --model are dropped."""
    from .engine import calibrate_flags

    known = calibrate_flags()
    out, keep = [], False
    for token in flags:
        if token.startswith("--"):
            keep = token in known and token != "--model"
        if keep:
            out.append(token)
    return out


def keep_options(local_dir, mode, options, compare="shipped", rows=None):
    """Types the Engine can keep from the calibration it would compare for this fit."""
    from basal import calibrate

    if compare == "none":
        return {}
    if rows is not None:
        try:
            with Path(rows).open(encoding="utf-8") as stream:
                head = json.loads(stream.readline())
            if head.get("basal_calibrate_rows") != 1:
                return {}
            path = Path(compare if compare != "shipped" else head.get("baseline") or "")
            if not path.is_file():
                return {}
            baseline = calibrate.as_served(load(path), path, head.get("fmt"))
            identity = (
                head.get("model"),
                head.get("revision"),
                head.get("adapter"),
                None,
                head.get("kind"),
                head.get("model_files"),
                head.get("model_content"),
            )
            why = calibrate.validate_baseline(
                baseline, path.name, head.get("orders"), options.get("layout") or head.get("layout"), identity
            )
            if why or (compare == "shipped" and head.get("baseline_why")):
                return {}
            kind, quant, preset = head["kind"], head["quant"], head.get("vllm_preset")
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return {}
    else:
        from basal.prompt import model_format, model_layout
        from basal.server import default_orders

        try:
            kind, default_quant = MODES[mode][:2]
            quant, preset = options.get("quant") or default_quant, options.get("vllm_preset")
            fmt = model_format(Path(local_dir))
            layout = options.get("layout") or model_layout(Path(local_dir))
            orders = default_orders(options.get("orders"), fmt)
            adapter = None
            if options.get("adapter"):
                from basal import adapter as adapter_mod

                adapter = adapter_mod.read(options["adapter"])
            model, revision = model_identity(str(local_dir), Path(local_dir))
            baseline, path, why = calibrate.compared(
                Path(local_dir),
                kind,
                None if compare == "shipped" else compare,
                quant,
                orders,
                False,
                preset,
                layout,
                adapter,
                (model, revision, adapter.identity if adapter else None),
                fmt,
            )
            if why or path is None:
                return {}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, SystemExit):
            return {}
    if not hasattr(calibrate, "file_engine") or calibrate.file_engine(baseline, path) is None:
        return {}
    available = {}
    for question_type in ("choice", "noul", "score"):
        try:
            calibrate.check_keep_engine(
                calibrate.check_keep([question_type], baseline), baseline, path, kind, quant, preset
            )
        except (SystemExit, ValueError, TypeError, KeyError):
            continue
        available[question_type] = str(path)
    return available


def _basal_calibrate(job, argv, writer):
    """basal-calibrate's main with its output in the job's log (the redirection is process-wide: one calibration at
    a time)."""
    from basal import calibrate

    try:
        with (
            contextlib.redirect_stdout(writer.for_stream(writer.original_stdout)),
            contextlib.redirect_stderr(writer.for_stream(writer.original_stderr)),
        ):
            calibrate.main(argv)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            job.check()  # cancelled: the engine was stopped under basal-calibrate
            raise RuntimeError(
                exc.code
                if isinstance(exc.code, str)
                else writer.lines[-1]
                if writer.lines
                else f"basal-calibrate exited ({exc.code})"
            ) from None
    finally:
        writer.flush()


def name_snapshot(path, local_dir):
    """basal-calibrate 2.4.1 records `--model` as given: for a Hugging Face cache snapshot (how basal-ui passes a
    model) the file then names a local path, which basal-serve's calibration check does not match with the served repo
    id. Record the snapshot as its repo id and commit, as basal-serve names the served model (2.5.0 records them
    itself, rkinas/basal#71: the file then no longer names the local path and is left as written)."""
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    fitted = cal.get("fitted_on")
    if (
        not isinstance(fitted, dict)
        or fitted.get("model") != str(local_dir)
        or any(key in fitted for key in ("revision", "model_files", "model_content"))
    ):
        return
    model, revision = model_identity(str(local_dir), Path(local_dir))
    if revision is None:  # not a cache snapshot: the path is the model's name
        return
    fitted["model"], fitted["revision"] = model, revision
    Path(path).write_text(json.dumps(cal, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def run_calibration(
    job,
    fleet,
    assessment,
    local_dir,
    input_path,
    out_path,
    targets=TARGETS,
    options=None,
    engine_args=None,
    advanced=None,
):
    """Run basal-calibrate, either against a private child or an in-process engine."""
    in_process = engine_args is not None
    private_dir = None
    try:
        writer = _Lines(job.log)
        advanced = advanced or {}
        public_out = Path(out_path)
        public_out.parent.mkdir(parents=True, exist_ok=True)
        private_dir = tempfile.TemporaryDirectory(prefix=".calibration-", dir=public_out.parent)
        out_path = Path(private_dir.name) / public_out.name
        rows_path = out_path.with_suffix(".rows.jsonl")
        from basal.prompt import model_layout

        try:
            default_layout = (
                model_layout(Path(local_dir))
                if local_dir is not None and not advanced.get("from_rows")
                else "canonical"
            )
        except (OSError, ValueError, AttributeError):
            if not advanced.get("from_rows"):
                raise
            default_layout = "canonical"
        layout = (options or {}).get("layout") or default_layout
        common = ["--out", str(out_path), "--targets", ",".join(targets)]
        if local_dir is not None and not advanced.get("from_rows"):
            common[:0] = ["--model", str(local_dir)]
        if layout != "canonical" or (options or {}).get("layout") == "canonical" and default_layout != layout:
            common += ["--layout", layout]
        for key, flag in (
            ("min_per_type", "--min-per-type"),
            ("min_blend", "--min-blend"),
            ("min_family", "--min-family"),
            ("min_per_set", "--min-per-set"),
            ("concurrency", "--concurrency"),
        ):
            if key in advanced:
                common += [flag, str(advanced[key])]
        reference = advanced.get("reference")
        if reference:
            common += ["--reference", str(reference)]
        for key, flag in (("conformal", "--conformal"), ("keep_shipped", "--keep-shipped")):
            if advanced.get(key):
                common += [flag, ",".join(map(str, advanced[key]))]
        compare = advanced.get("keep_source") or advanced.get("compare", "shipped")
        if compare == "none":
            common.append("--no-calibration")
        elif isinstance(compare, str) and compare != "shipped":
            common += ["--calibration", compare]
        if advanced.get("strict"):
            common.append("--strict")
        if advanced.get("save_rows"):
            common += ["--save-rows", str(rows_path)]
        if advanced.get("from_rows"):
            common.append("--from-rows")
        if advanced.get("report_only"):
            common.append("--report-only")
        in_process = engine_args is not None
        engine_args = engine_args or []
        if "--layout" in engine_args:
            index = engine_args.index("--layout")
            engine_args = engine_args[:index] + engine_args[index + 2 :]
        argv = [str(input_path), *common, *engine_args]
        if advanced.get("from_rows"):
            if advanced.get("rows_no_baseline"):
                writer.write("warning: saved rows have no recorded baseline; shipped comparison is unavailable\n")
            from basal.server import load_calibration

            selected = advanced.get("rows_baseline")
            with tempfile.TemporaryDirectory(prefix="basal-ui-refit-") as temporary:
                header = {**advanced["rows_header"], "layout": layout}
                projected = None
                if selected and advanced.get("keep_shipped"):
                    header["baseline"] = str(selected)
                    projected = True
                elif selected:
                    projected, _, reason = load_calibration(
                        None, header.get("kind"), selected, header.get("quant"), header.get("orders"), layout=layout
                    )
                    if reason:
                        writer.write(
                            f"warning: {reason}: its thresholds are not compared or kept (as in basal-serve)\n"
                        )
                    baseline_path = Path(temporary) / "baseline.json"
                    baseline_path.write_text(json.dumps(projected), encoding="utf-8")
                    header["baseline"] = str(baseline_path)
                else:
                    header["baseline"] = None
                projected_rows = Path(temporary) / "input.rows.jsonl"
                with Path(input_path).open("rb") as source, projected_rows.open("wb") as target:
                    if json.loads(source.readline()) != advanced["rows_header"]:
                        raise ValueError("saved rows header changed before refit")
                    target.write((json.dumps(header) + "\n").encode())
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        job.check()
                        target.write(chunk)
                row_argv = [str(projected_rows), *common]
                if "--calibration" in row_argv:
                    index = row_argv.index("--calibration")
                    del row_argv[index : index + 2]
                output_file = Path(out_path)
                previous = output_file.stat().st_mtime_ns if output_file.exists() else None
                _basal_calibrate(job, row_argv, writer)
                job.check()
                if (
                    not advanced.get("report_only")
                    and output_file.exists()
                    and output_file.stat().st_mtime_ns != previous
                ):
                    result = json.loads(output_file.read_text(encoding="utf-8"))
                    result["baseline"] = str(selected) if projected else "none"
                    output_file.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                writer.lines = [
                    line.replace(str(projected_rows), str(input_path)).replace(
                        str(Path(temporary) / "baseline.json"), str(selected or "none")
                    )
                    for line in writer.lines
                ]
        elif in_process:
            job.progress("calibrating (engine in basal-ui's process)")
            _basal_calibrate(job, argv, writer)
        else:
            job.progress("starting model")
            runner = fleet.start_temporary(
                "calibrate",
                assessment,
                job.log,
                options,
                extra_args=["--no-calibration"],
                model_path=local_dir,
                reservation="calibrate" if advanced.get("reserve") else None,
            )
            try:
                while (state := runner.status())["state"] != "ready":
                    job.check()
                    if state["state"] == "error":
                        raise RuntimeError(state["error"])
                    if state["state"] == "idle":
                        raise RuntimeError("the temporary basal-serve was stopped")
                    time.sleep(READY_POLL_S)
                job.progress("calibrating")
                _basal_calibrate(job, [str(input_path), "--url", runner.base_url, *common], writer)
            finally:
                fleet.stop_temporary("calibrate")
        job.check()
        report = (
            "\n".join(writer.lines)
            .replace(str(out_path), str(public_out))
            .replace(str(rows_path), str(public_out.with_suffix(".rows.jsonl")))
        )
        if advanced.get("report_only"):
            return {"file": None, "report": report, "report_only": True}
        if not Path(out_path).exists():
            raise RuntimeError("basal-calibrate wrote no file")
        if advanced.get("from_rows"):
            cal = json.loads(Path(out_path).read_text(encoding="utf-8"))
            if layout != "canonical":
                cal["fitted_on"]["layout"] = layout
            cal["fitted_on"].update(advanced.get("rows_identity", {}))
            Path(out_path).write_text(json.dumps(cal, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        elif local_dir is not None:
            name_snapshot(out_path, local_dir)
        out_path.with_suffix(".report.txt").write_text(report + "\n", encoding="utf-8")
        result = summary(out_path)
        published = []
        try:
            for source in (out_path.with_suffix(".report.txt"), rows_path, out_path):
                if source.exists():
                    job.check()
                    source.chmod(0o600)
                    target = public_out.parent / source.name
                    os.link(source, target)
                    published.append((source, target))
            job.check()
        except BaseException:
            for source, target in published:
                try:
                    if os.path.samestat(source.stat(), target.stat()):
                        target.unlink()
                except FileNotFoundError:
                    pass
            raise
        return {"file": str(public_out), "report": report, "engine_in_process": in_process, **result}
    finally:
        try:
            if private_dir is not None:
                private_dir.cleanup()
        finally:
            if (advanced or {}).get("reserve"):
                fleet.release("calibrate")
            if in_process and not (advanced or {}).get("from_rows"):
                free_engine_memory()
