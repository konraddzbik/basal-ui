"""Scheduled Batch runs over changed JSONL files in configured folders."""

import fnmatch
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path


def validate(definition):
    if not isinstance(definition, dict):
        raise ValueError("schedule must be an object")
    required = {"model", "input_dir", "output_dir"}
    if required - definition.keys():
        raise ValueError(f"missing schedule fields: {', '.join(sorted(required - definition.keys()))}")
    model = definition["model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    paths = {}
    for key in ("input_dir", "output_dir"):
        raw = definition[key]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{key} must be an absolute directory")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{key} must be an absolute directory")
        paths[key] = str(path.resolve())
    pattern = definition.get("pattern", "*.jsonl")
    if not isinstance(pattern, str) or not pattern or "/" in pattern or "\\" in pattern or "\0" in pattern:
        raise ValueError("pattern must be a glob without path separators")
    interval = definition.get("interval")
    if not isinstance(interval, dict) or len(interval) != 1:
        raise ValueError("interval must contain every_minutes or daily_at")
    if "every_minutes" in interval:
        minutes = interval["every_minutes"]
        if type(minutes) is not int or not 1 <= minutes <= 525600:
            raise ValueError("every_minutes must be an integer between 1 and 525600")
        interval = {"every_minutes": minutes}
    elif "daily_at" in interval:
        daily = interval["daily_at"]
        if not isinstance(daily, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", daily):
            raise ValueError("daily_at must be a valid HH:MM time")
        interval = {"daily_at": daily}
    else:
        raise ValueError("interval must contain every_minutes or daily_at")
    concurrency = definition.get("concurrency", 16)
    if type(concurrency) is not int or not 1 <= concurrency <= 256:
        raise ValueError("concurrency must be an integer between 1 and 256")
    for key in ("overwrite", "catch_up", "paused"):
        if type(definition.get(key, False)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    paused_reason = definition.get("paused_reason")
    if paused_reason is not None and (
        not isinstance(paused_reason, str) or not paused_reason.strip() or len(paused_reason) > 200
    ):
        raise ValueError("paused_reason must be a non-empty string of at most 200 characters")
    schedule_id = definition.get("id") or uuid.uuid4().hex[:12]
    if not isinstance(schedule_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", schedule_id):
        raise ValueError("id must be 1..40 lowercase letters, digits or hyphens, starting with a letter or digit")
    return {
        "id": schedule_id,
        "model": model.strip(),
        **paths,
        "pattern": pattern,
        "concurrency": concurrency,
        "interval": interval,
        "overwrite": definition.get("overwrite", False),
        "catch_up": definition.get("catch_up", False),
        "paused": definition.get("paused", False),
        **({"paused_reason": paused_reason} if paused_reason else {}),
    }


def candidates(spec):
    paths = sorted(
        (
            path
            for path in Path(spec["input_dir"]).iterdir()
            if not path.is_symlink()
            and not path.is_dir()
            and fnmatch.fnmatchcase(path.name, spec["pattern"])
            and not path.name.endswith(".answers.jsonl")
            and not path.name.startswith(".basal-ui-schedule-")
        ),
        key=lambda path: path.name,
    )
    by_stem = {}
    for path in paths:
        if path.stem in by_stem:
            raise ValueError(f"{by_stem[path.stem]} and {path.name} would publish the same answers file")
        by_stem[path.stem] = path.name
    return paths


class SchedulerBusy(RuntimeError):
    """Another instance owns Scheduled Batch for this settings file."""


class Schedules:
    def __init__(self, settings_mod, fleet, start_batch):
        self.settings, self.fleet, self.start_batch = settings_mod, fleet, start_batch
        self.lock = threading.RLock()
        self.run_lock = threading.Lock()
        self.active = None
        self._lease = None
        self.pending = {}
        self.settings.recover_schedule_publications()

    def list(self):
        return self.settings.schedules()

    def get(self, schedule_id):
        for spec in self.list():
            if spec["id"] == schedule_id:
                return spec
        raise KeyError(schedule_id)

    def create(self, body):
        spec = validate(body)
        spec["_token"] = uuid.uuid4().hex

        def add(rows):
            if any(row["id"] == spec["id"] for row in rows):
                raise ValueError(f"schedule {spec['id']!r} already exists")
            rows.append(spec)
            return spec

        with self.lock:
            return self.settings.update_schedules(add)

    def update(self, schedule_id, body, validator=validate):
        def change(rows):
            for index, old in enumerate(rows):
                if old["id"] == schedule_id:
                    spec = validator({**old, **body, "id": schedule_id})
                    spec["_token"] = old["_token"]
                    if not spec["paused"]:
                        spec.pop("paused_reason", None)
                    elif spec.get("paused_reason") == old.get("paused_reason") and old.get("paused_reason_code"):
                        spec["paused_reason_code"] = old["paused_reason_code"]
                    rows[index] = spec
                    return spec
            raise KeyError(schedule_id)

        with self.lock:
            spec = self.settings.update_schedules(change, reset_state_id=schedule_id)
            self.pending.pop(schedule_id, None)
            return spec

    def delete(self, schedule_id):
        def remove(rows):
            for index, row in enumerate(rows):
                if row["id"] == schedule_id:
                    rows.pop(index)
                    return
            raise KeyError(schedule_id)

        with self.lock:
            self.settings.update_schedules(remove)
            self.pending.pop(schedule_id, None)

    def runs(self, schedule_id, cursor=0):
        runs = self.settings.schedule_runs(schedule_id, cursor)
        if not runs["runs"] and (cursor == 0 or not self.settings.schedule_runs(schedule_id, 0)["runs"]):
            self.get(schedule_id)
        return runs

    def preview(self, schedule_id):
        from . import paths

        with self.lock:
            spec = self.get(schedule_id)
            directory = paths.check(spec["input_dir"], "input_dir")
            if not directory["ok"]:
                raise ValueError(f"input_dir: {directory['code']}")
            processed = self.settings.schedule_state(schedule_id).get("processed", {})
            for matched in candidates(spec):
                if not matched.is_file():
                    continue
                path = matched.resolve()
                stat = path.stat()
                if processed.get(str(path)) != [stat.st_size, stat.st_mtime_ns]:
                    return {"file": str(matched), "inspection": paths.check(str(path), "jsonl")}
            return {"file": None, "inspection": None}

    @staticmethod
    def _time(now):
        return now if isinstance(now, datetime) else datetime.fromtimestamp(float(now))

    def _due(self, spec, now, force=False):
        if force:
            return True
        state = self.settings.schedule_state(spec["id"])
        scan = state.get("scan")
        if isinstance(scan, dict) and scan.get("spec") == spec:
            return not spec["paused"] or scan.get("forced", False)
        if spec["paused"]:
            return False
        last = state.get("last_scan")
        current = self._time(now)
        if "every_minutes" in spec["interval"]:
            return last is None or current.timestamp() - last >= spec["interval"]["every_minutes"] * 60
        slot_time = datetime.strptime(spec["interval"]["daily_at"], "%H:%M").time()
        today_slot = datetime.combine(current.date(), slot_time).timestamp()
        latest_slot = today_slot
        if current.timestamp() < today_slot:
            latest_slot = datetime.combine(current.date() - timedelta(days=1), slot_time).timestamp()
        if spec["catch_up"]:
            return (last is None and current.timestamp() >= today_slot) or (last is not None and last < latest_slot)
        return latest_slot <= current.timestamp() < latest_slot + 5 * 60 and (last is None or last < latest_slot)

    def _record(self, spec, row, checkpoint=False):
        try:
            self.settings.append_schedule_run(row, spec, checkpoint)
        except Exception:
            # The dequeue may already be durable; rebuild the cache before recording another outcome.
            self.pending.pop(spec["id"], None)
            raise
        try:
            current = self.get(spec["id"])
            if current.get("paused") and current != spec:
                self.pending.pop(spec["id"], None)
            elif spec["id"] in self.pending:
                scan = self.settings.schedule_state(spec["id"]).get("scan")
                if isinstance(scan, dict) and scan.get("spec") == spec:
                    self.pending[spec["id"]]["scan"] = scan
                else:
                    self.pending.pop(spec["id"], None)
        except KeyError:
            self.pending.pop(spec["id"], None)

    def _settle_without_run(self, spec, matched):
        def remove(state):
            scan = state.get("scan")
            if isinstance(scan, dict) and scan.get("spec") == spec and str(matched) in scan.get("items", []):
                scan["items"].remove(str(matched))

        if not self.settings.update_schedule_state(spec["id"], remove, expected_spec=spec):
            self.pending.pop(spec["id"], None)
            return False
        scan = self.settings.schedule_state(spec["id"]).get("scan")
        if not isinstance(scan, dict) or scan.get("spec") != spec:
            self.pending.pop(spec["id"], None)
            return False
        self.pending[spec["id"]]["scan"] = scan
        return True

    def _finish_active(self):
        if self.active is None:
            return False
        spec, row, job = self.active
        state = job.state()
        if state["running"]:
            return True
        result = state.get("result") or {}
        row.update(
            duration=max(0, state["finished"] - state["started"]),
            rows=result.get("items", 0),
            errors=result.get("errors", 0),
        )
        interrupted = state["phase"] == "cancelled"
        retry = row.get("_matched")
        if interrupted:
            row["cancelled"] = "cancelled during shutdown" if job.cancel_reason == "shutdown" else "cancelled by user"
        elif state["phase"] not in ("done", "done_with_warnings"):
            row.update(error=state.get("error") or state["phase"], errors=1)
        elif row["errors"]:
            row["error"] = "one or more requests failed"
        self._record(spec, row, checkpoint=not interrupted)
        if interrupted and retry and spec["id"] in self.pending:
            self.pending[spec["id"]]["items"].insert(0, Path(retry))
        self.active = None
        return False

    def _release_lease(self):
        if self._lease is not None:
            self._lease.close()
            self._lease = None

    @contextmanager
    def _shared_run(self):
        if self._lease is None:
            self._lease = self.settings.try_schedule_lock()
            if self._lease is None:
                yield False
                return
            # Another instance may have settled our cached scan while we were idle.
            self.pending.clear()
        try:
            yield True
        finally:
            if self.active is None:
                self._release_lease()

    def shutdown(self):
        with self.run_lock, self.lock:
            try:
                if self.active is not None and self.active[2].thread is not None:
                    self.active[2].thread.join()
                self._finish_active()
            finally:
                self._release_lease()

    def run_due(self, now=None, schedule_id=None, force=False):
        now = time.time() if now is None else now
        timestamp = self._time(now).timestamp()
        with self.run_lock, self.lock, self._shared_run() as owned:
            if not owned:
                if force:
                    raise SchedulerBusy("Scheduled Batch is busy in another basal-ui instance. Retry when it finishes.")
                return {"status": "queued"}
            self.settings.recover_schedule_publications()
            running = self._finish_active()
            jobs = getattr(self.fleet, "jobs", None)
            batch_job = jobs.get("batch") if jobs is not None else None
            if batch_job is not None and batch_job.running and (self.active is None or self.active[2] is not batch_job):
                running = True
            started = None
            outcome = "no_new_files"
            for spec in self.list():
                sid = spec["id"]
                if schedule_id is not None and sid != schedule_id:
                    continue
                stored_scan = self.settings.schedule_state(sid).get("scan")
                stored_forced = (
                    isinstance(stored_scan, dict) and stored_scan.get("spec") == spec and stored_scan.get("forced")
                )
                forced_queue = self.pending.get(sid, {}).get("forced", False) or stored_forced
                if spec["paused"] and not force and not forced_queue:
                    self.pending.pop(sid, None)
                    continue
                if (sid not in self.pending and self._due(spec, now, force)) or force:
                    from . import paths

                    try:
                        for key, kind in (("input_dir", "input_dir"), ("output_dir", "output_dir")):
                            facts = paths.check(spec[key], kind)
                            if not facts["ok"]:
                                raise ValueError(f"{key}: {facts['code']}")
                        if (
                            not force
                            and isinstance(stored_scan, dict)
                            and stored_scan.get("spec") == spec
                            and "items" in stored_scan
                        ):
                            queue = [Path(path) for path in stored_scan["items"]]
                        else:
                            queue = candidates(spec)
                    except (OSError, ValueError) as exc:
                        row = {
                            "run_id": uuid.uuid4().hex,
                            "schedule": sid,
                            "model": spec["model"],
                            "at": timestamp,
                            "duration": 0,
                            "file": None,
                            "output": None,
                            "rows": 0,
                            "errors": 1,
                            "error": str(exc),
                        }

                        def settle_failed(state):
                            state["last_scan"] = timestamp
                            state.pop("scan", None)

                        if not self.settings.update_schedule_state(sid, settle_failed, expected_spec=spec):
                            self.pending.pop(sid, None)
                            continue
                        self.pending.pop(sid, None)
                        self._record(spec, row)
                        outcome = "failed"
                        continue
                    processed = self.settings.schedule_state(sid).get("processed", {})
                    input_root = Path(spec["input_dir"]).resolve()

                    def signature(path, input_root=input_root):
                        try:
                            if path.is_symlink():
                                return str(path), None, None
                            resolved = path.resolve()
                            if resolved.parent != input_root:
                                return str(path), None, None
                            stat = resolved.stat()
                            return str(resolved), stat.st_size, stat.st_mtime_ns
                        except (OSError, RuntimeError):
                            return str(path), None, None

                    active_signature = None
                    if self.active is not None and self.active[0]["id"] == sid:
                        active_row = self.active[1]
                        active_signature = (active_row["file"], active_row["size"], active_row["mtime"])
                    queue = [
                        path
                        for path in queue
                        if (sig := signature(path)) != active_signature and processed.get(sig[0]) != list(sig[1:])
                    ]
                    pending = self.pending.get(sid)
                    if pending and pending["spec"] == spec:
                        accepted = {signature(path) for path in pending["items"]}
                        if active_signature is not None:
                            accepted.add(active_signature)
                        additions = []
                        for path in queue:
                            sig = signature(path)
                            if sig not in accepted and processed.get(sig[0]) != list(sig[1:]):
                                additions.append(path)
                                accepted.add(sig)
                        if additions:
                            scan = {**pending["scan"], "items": [*pending["scan"]["items"], *map(str, additions)]}
                            if not self.settings.update_schedule_state(
                                sid, lambda state, scan=scan: state.update(scan=scan), expected_spec=spec
                            ):
                                self.pending.pop(sid, None)
                                continue
                            pending["scan"] = scan
                            pending["items"].extend(additions)
                        pending["forced"] = pending["forced"] or force
                    else:
                        if force and isinstance(stored_scan, dict) and stored_scan.get("spec") == spec:
                            prior = [Path(path) for path in stored_scan.get("items", [])]
                            known = set(prior)
                            combined = [*prior, *(path for path in queue if path not in known)]
                            queue = [
                                path
                                for path in combined
                                if (sig := signature(path)) != active_signature
                                and processed.get(sig[0]) != list(sig[1:])
                            ]
                            stored_scan = {**stored_scan, "items": list(map(str, combined)), "forced": True}
                        scan = (
                            stored_scan
                            if isinstance(stored_scan, dict) and stored_scan.get("spec") == spec
                            else {"spec": spec, "at": timestamp, "forced": force, "items": list(map(str, queue))}
                        )
                        if "items" not in scan:
                            scan = {**scan, "items": list(map(str, queue))}
                        if not self.settings.update_schedule_state(
                            sid, lambda state, scan=scan: state.update(scan=scan), expected_spec=spec
                        ):
                            self.pending.pop(sid, None)
                            continue
                        self.pending[sid] = {"items": queue, "forced": scan["forced"], "spec": spec, "scan": scan}
                if running:
                    if self.pending.get(sid, {}).get("items"):
                        outcome = "queued"
                    continue
                pending = self.pending.get(sid)
                if pending and pending["spec"] != spec:
                    self.pending.pop(sid, None)
                    continue
                queue = pending["items"] if pending else []
                while queue:
                    matched = queue[0]
                    try:
                        if matched.is_symlink():
                            raise RuntimeError("scheduled input must not be a symbolic link")
                        path = matched.resolve()
                        if path.parent != Path(spec["input_dir"]).resolve():
                            raise RuntimeError("scheduled input escaped its watched directory")
                        stat = path.stat()
                        if not path.is_file():
                            if not self._settle_without_run(spec, matched):
                                break
                            queue.pop(0)
                            continue
                    except (OSError, RuntimeError) as exc:
                        row = {
                            "run_id": uuid.uuid4().hex,
                            "schedule": sid,
                            "model": spec["model"],
                            "at": timestamp,
                            "duration": 0,
                            "file": str(matched),
                            "output": None,
                            "rows": 0,
                            "errors": 1,
                            "error": str(exc),
                            "_matched": str(matched),
                        }
                        self._record(spec, row)
                        if sid not in self.pending:
                            break
                        queue.pop(0)
                        outcome = "failed"
                        if sid not in self.pending:
                            break
                        continue
                    signature = [stat.st_size, stat.st_mtime_ns]
                    if self.settings.schedule_state(sid).get("processed", {}).get(str(path)) == signature:
                        if not self._settle_without_run(spec, matched):
                            break
                        queue.pop(0)
                        continue
                    output = Path(spec["output_dir"]) / f"{matched.stem}.answers.jsonl"
                    row = {
                        "run_id": uuid.uuid4().hex,
                        "schedule": sid,
                        "model": spec["model"],
                        "at": timestamp,
                        "duration": 0,
                        "file": str(path),
                        "output": str(output),
                        "size": signature[0],
                        "mtime": signature[1],
                        "rows": 0,
                        "errors": 0,
                        "_matched": str(matched),
                    }
                    if not spec["overwrite"] and output.exists():
                        self._record(spec, {**row, "skipped": "output exists"})
                        if sid not in self.pending:
                            break
                        queue.pop(0)
                        outcome = "skipped"
                        continue
                    try:
                        runner = self.fleet.ready(spec["model"])
                    except (KeyError, RuntimeError) as exc:
                        reason = "model not loaded" if isinstance(exc, KeyError) else "model not ready"
                        self._record(spec, {**row, "skipped": reason})
                        if sid not in self.pending:
                            break
                        queue.pop(0)
                        outcome = "skipped"
                        continue
                    try:
                        # Keep other scans serialized while schedule edits remain available during snapshot I/O.
                        self.lock.release()
                        try:
                            job = self.start_batch(spec, path, output, signature, runner, row)
                        finally:
                            self.lock.acquire()
                        if job is None:
                            self.pending.pop(sid, None)
                            break
                    except KeyError:
                        if spec not in self.list():
                            self.pending.pop(sid, None)
                            break
                        self._record(spec, {**row, "skipped": "model not loaded"})
                        if sid not in self.pending:
                            break
                        queue.pop(0)
                        outcome = "skipped"
                        continue
                    except RuntimeError as exc:
                        if spec not in self.list():
                            self.pending.pop(sid, None)
                            break
                        if "already running" in str(exc):
                            running = True
                            outcome = "queued"
                            break
                        if "model changed during job preparation" in str(exc):
                            self._record(spec, {**row, "skipped": "model not ready"})
                            if sid not in self.pending:
                                break
                            queue.pop(0)
                            outcome = "skipped"
                            continue
                        detail = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else {"detail": str(exc)}
                        self._record(
                            spec,
                            {**row, "error": detail["detail"], "code": detail.get("code"), "errors": 1},
                            checkpoint=True,
                        )
                        outcome = "failed"
                        if sid not in self.pending:
                            break
                        queue.pop(0)
                        continue
                    queue.pop(0)
                    row["at"] = job.state()["started"]
                    self.active = (spec, row, job)
                    started = job.state()
                    running = True
                    break
                if not running and not queue and sid in self.pending:
                    input_root = Path(spec["input_dir"]).resolve()

                    def prune_processed(state, input_root=input_root):
                        processed = {}
                        for path, signature in state.get("processed", {}).items():
                            source = Path(path)
                            if source.parent != input_root:
                                processed[path] = signature
                                continue
                            try:
                                source.lstat()
                            except FileNotFoundError:
                                continue
                            except OSError:
                                processed[path] = signature
                            else:
                                processed[path] = signature
                        state["processed"] = processed

                    if not self.settings.update_schedule_state(sid, prune_processed, expected_spec=spec):
                        self.pending.pop(sid, None)
                        continue
                    self.settings.complete_schedule_scan(spec, self.pending[sid]["scan"])
                    self.pending.pop(sid, None)
            return {"status": "started", "job": started} if started is not None else {"status": outcome}

    def run_now(self, schedule_id, now=None):
        self.get(schedule_id)
        return self.run_due(now, schedule_id, force=True)
