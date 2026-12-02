"""The loaded models: one basal-serve child per Runner, owned by the Fleet with their downloads, logs, jobs, statistics and history."""

import asyncio
import dataclasses
import hashlib
import os
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from . import catalog, hardware, settings
from . import options as load_options
from .compat import DECISIONS, child_request, openai_error_body
from .history import make_record
from .jobs import Jobs, LogBuffer
from .processes import child_environment, start_cancellable_process, terminate

START_TIMEOUT_S = 1800  # --mode fast compiles for 4-17 minutes on the first start (README, Serving modes)
MODEL_LOGS_KEPT = 10  # log buffers of unloaded models kept for the Logs view
RSS_INTERVAL_S = 2  # `ps` runs at most this often for the resident memory of the children
JOB_SHUTDOWN_S = 30  # shutdown waits this long for cancelled jobs before unloading the models
READ_TIMEOUT_S = 600
COMPARISON_TIMEOUT_S = 120
COMPARISON_RESPONSE_MAX_BYTES = 16 * 1024 * 1024
ENGINE_TIMEOUT_MARGIN_S = 30


def upstream_error(exc):
    if isinstance(exc, httpx.ReadTimeout):
        limit = getattr(exc, "basal_read_timeout", READ_TIMEOUT_S)
        message = "basal-serve did not respond"
        if limit is not None:
            message += f" within {limit:g} seconds"
        return 504, message, "UPSTREAM_TIMEOUT"
    return 502, f"basal-serve: {exc}", "UPSTREAM_ERROR"


def upstream_error_body(path, status, message, code):
    return openai_error_body(status, message, code) if path in DECISIONS else {"error": message, "code": code}


def _lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 80))
            return sock.getsockname()[0]
    except OSError:
        return socket.gethostname()


def _fmt(n):
    return f"{n / 1024**3:.1f} GiB"


def rss_by_pgid() -> dict[int, int]:
    """Resident memory (bytes) per process group: a basal-serve child leads its own group (start_new_session), which
    also holds its engine's workers. Empty where ps is unavailable (Windows)."""
    if os.name != "posix":
        return {}
    try:
        out = subprocess.run(["ps", "-eo", "pgid=,rss="], capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    totals: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            totals[int(parts[0])] = totals.get(int(parts[0]), 0) + int(parts[1]) * 1024
    return totals


def strip_mcp_metadata(body):
    """Remove UI question provenance without changing the recorded request."""
    if not isinstance(body, dict) or not isinstance(body.get("questions"), dict):
        return body
    questions = body["questions"]
    changed = {
        name: {key: value for key, value in question.items() if key != "_mcp_source"}
        for name, question in questions.items()
        if isinstance(question, dict) and "_mcp_source" in question
    }
    return {**body, "questions": {**questions, **changed}} if changed else body


class Downloads:
    """Model downloads by repository, shared by the runners and the Download button. A download outlives the load that
    started it (an unload leaves it finishing into the cache); a failed one stays reported for ERROR_KEEP_S."""

    ERROR_KEEP_S = 60

    def __init__(self, event=None):
        self.lock = threading.Lock()
        self.records: dict[str, dict] = {}
        self.event = event or (lambda level, message: None)

    def start(self, variant, cache_dir, revision=None) -> dict:
        with self.lock:
            record = self.records.get(variant.repo)
            if record and record["thread"].is_alive():
                return record
            record = {
                "bar": _byte_counter(),
                "total": variant.weights_bytes or 0,
                "path": None,
                "error": None,
                "ended": None,
                "revision": revision,
                "id": variant.id,
            }
            record["thread"] = threading.Thread(target=self._run, args=(record, variant, cache_dir), daemon=True)
            self.records[variant.repo] = record
            record["thread"].start()
        self.event("info", f"download started: {variant.repo}")
        return record

    def _run(self, record, variant, cache_dir):
        try:
            path = catalog.download(variant, cache_dir, tqdm_class=record["bar"], revision=record["revision"])
        except Exception as exc:  # reported in the UI and re-raised by a waiting load
            with self.lock:
                record["error"] = exc
                record["ended"] = time.monotonic()
            self.event("error", f"download failed: {variant.repo}: {exc}")
        else:
            with self.lock:
                record["path"] = path
                record["ended"] = time.monotonic()
            self.event("info", f"download finished: {variant.repo}")

    def alive(self, repo) -> bool:
        with self.lock:
            record = self.records.get(repo)
            return bool(record and record["thread"].is_alive())

    def any_alive(self) -> bool:
        with self.lock:
            return any(record["thread"].is_alive() for record in self.records.values())

    def status(self) -> dict:
        now, out = time.monotonic(), {}
        with self.lock:
            for repo, record in list(self.records.items()):
                failed = (
                    record["error"] is not None
                    and record["ended"] is not None
                    and now - record["ended"] < self.ERROR_KEEP_S
                )
                if record["thread"].is_alive() or failed:
                    done = record["bar"].done
                    out[repo] = {
                        "id": record.get("id"),
                        "done_bytes": done,
                        "total_bytes": max(record["total"], done),
                        "error": str(record["error"]) if record["error"] is not None else None,
                    }
                else:
                    del self.records[repo]
        return out


def _child_settings(serve, calibration=None):
    """The settings a basal-serve child is started with (the rest belongs to the API server): the decision log, the
    vLLM / SGLang context and the calibration file selected for the model (None: the shipped one)."""
    return {"log_decisions": serve["log_decisions"], "max_len": serve["max_len"], "calibration": calibration}


class Runner:
    """One model: idle -> downloading -> starting -> ready, or error. Every load or unload starts a new generation; a
    background load that finds its generation outdated stops instead of touching the state."""

    def __init__(
        self,
        models_dir_fn=settings.models_dir,
        platform_fn=lambda: hardware.detect().platform,
        settings_mod=settings,
        downloads=None,
        log=None,
        event=None,
    ):
        self.models_dir_fn = models_dir_fn
        self.platform_fn = platform_fn
        self.settings_mod = settings_mod
        self.downloads = downloads if downloads is not None else Downloads()
        self.log = log if log is not None else LogBuffer()
        self.event = event or (lambda level, message: None)
        self.lock = threading.RLock()
        self.gen = 0
        self.process = None
        self.log_thread = None
        self.rss_bytes = None
        self._reset()

    def _reset(self):
        self.state, self.model, self.model_repo, self.mode = "idle", None, None, None
        self.command, self.progress, self.error, self.base_url = None, None, None, None
        self.media_requested, self.media = False, []
        self.est_memory_bytes, self.models_entry, self.ready_at = None, None, None
        self.last_used = None
        self.loaded_path = None
        self.model_path = None
        self.serve_snapshot = None  # the child settings the running basal-serve was started with
        self.extra_args, self.temporary, self.options = (), False, {}
        self.local_only, self.remember, self.snapshot_override, self.startup_calibration = False, True, None, None
        self.generation = secrets.token_hex(16)
        self.health = {"reachable": None, "running": None, "queued": None}
        self.health_checked = 0.0
        self.health_polling = False

    @property
    def pid(self):
        return self.process.pid if self.process else None

    def _poll_health(self, gen, url):
        health = {"reachable": False, "running": None, "queued": None}
        try:
            response = httpx.get(url + "/health", timeout=0.5, trust_env=False)
            data = response.json()
            status = data.get("status") if isinstance(data, dict) else None
            health["reachable"] = (response.status_code == 200 and status == "ok") or (
                response.status_code == 503 and status == "stalled"
            )
            if health["reachable"]:
                if status == "stalled":
                    health["status"] = status
                    age = data.get("engine_call_s")
                    if isinstance(age, (int, float)) and not isinstance(age, bool) and age >= 0:
                        health["engine_call_s"] = age
                for key in ("running", "queued"):
                    value = data.get(key)
                    if type(value) is int and value >= 0:
                        health[key] = value
                lane = data.get("long")
                if isinstance(lane, dict):
                    counts = {key: lane.get(key) for key in ("running", "queued")}
                    if all(type(value) is int and value >= 0 for value in counts.values()):
                        health["long"] = counts
        except (httpx.HTTPError, ValueError):
            pass
        finally:
            with self.lock:
                if gen == self.gen:
                    self.health, self.health_polling = health, False

    def status(self):
        with self.lock:
            if self.state == "ready" and self.process and self.process.poll() is not None:
                self.state = "error"
                self.error = self._exit_error(self.process, self.log_thread)
                self.event("error", f"{self.model}: {self.error}")
            if (
                self.state == "ready"
                and self.base_url
                and not self.health_polling
                and time.monotonic() - self.health_checked >= 1
            ):
                self.health_checked, self.health_polling = time.monotonic(), True
                threading.Thread(target=self._poll_health, args=(self.gen, self.base_url), daemon=True).start()
            restart_required = (
                self.state == "ready"
                and self.serve_snapshot is not None
                and not self.temporary
                and self.serve_snapshot
                != _child_settings(
                    self.settings_mod.serve_settings(), self.settings_mod.calibration_selection().get(self.model)
                )
            )
            return {
                "id": self.model,
                "model": self.model,
                "kind": "basal",
                "repo": self.model_repo,
                "state": self.state,
                "mode": self.mode,
                "command": self.command,
                "progress": self.progress,
                "error": self.error,
                "calibration_origin_warning": getattr(self.process, "calibration_origin_warning", None),
                "calibration_origin_warning_code": (
                    "calibration_origin" if getattr(self.process, "calibration_origin_warning", None) else None
                ),
                "media_requested": self.media_requested,
                "media": self.media,
                "restart_required": restart_required,
                "est_memory_bytes": self.est_memory_bytes,
                "rss_bytes": self.rss_bytes,
                "base_url": self.base_url,
                "entry": self.models_entry,
                "generation": self.generation,
                "options": dict(self.options),
                "health": dict(self.health)
                if self.state == "ready"
                else {"reachable": None, "running": None, "queued": None},
            }

    def load(
        self,
        assessment,
        media=False,
        options=None,
        extra_args=(),
        temporary=False,
        local_only=False,
        snapshot=None,
        remember=True,
        model_path=None,
    ):
        """options: load options (basal_ui/options.py; their mode replaces the assessment's, except with media);
        temporary: a private child for a job (basal-calibrate): no API key (it is reached on loopback without one),
        no calibration selected in basal-ui, not remembered for auto-load; extra_args go to basal-serve last."""
        options = load_options.non_default(load_options.validate(options, assessment.mode))
        if media:  # --media on: eager, or vLLM where chosen (prepare checks it can run)
            assessment = dataclasses.replace(assessment, mode="vllm" if options.get("mode") == "vllm" else "eager")
        elif options.get("mode"):
            assessment = dataclasses.replace(assessment, mode=options["mode"])
        with self.lock:
            if self.state in ("downloading", "starting"):
                raise RuntimeError("the model is already loading; unload it first")
            old, _ = self.detach()
            self.state, self.model, self.model_repo = "downloading", assessment.variant.id, assessment.variant.repo
            self.mode = assessment.mode
            self.media_requested, self.media = media, []
            self.est_memory_bytes = assessment.est_memory_bytes
            self.extra_args, self.temporary, self.options = tuple(extra_args), temporary, dict(options)
            self.local_only, self.snapshot_override, self.remember, self.model_path = (
                local_only,
                dict(snapshot) if snapshot is not None else None,
                remember,
                model_path,
            )
            gen = self.gen
            cache_dir = self.models_dir_fn()
            serve = {**self.settings_mod.serve_settings(), **(snapshot or {})}
            calibration = (
                snapshot.get("calibration")
                if snapshot is not None
                else None
                if temporary
                else self.settings_mod.calibration_selection().get(assessment.variant.id)
            )
            self.startup_calibration = calibration
        self._terminate(old)
        threading.Thread(
            target=self._start,
            args=(assessment, gen, media, cache_dir, serve),
            daemon=True,
        ).start()
        return self.status()

    def _update(self, gen, **fields):
        """Set fields if gen is still the current load; False when it was unloaded or replaced meanwhile."""
        with self.lock:
            if gen != self.gen:
                return False
            for k, v in fields.items():
                setattr(self, k, v)
            return True

    def _download(self, v, gen, cache_dir, revision=None):
        with self.lock:
            if gen != self.gen:
                return None
            record = self.downloads.start(v, cache_dir, revision=revision)
        while record["thread"].is_alive():
            done = record["bar"].done
            if not self._update(gen, progress={"done_bytes": done, "total_bytes": max(v.weights_bytes or 0, done)}):
                return None  # unloaded while downloading: the download finishes in the background, into the cache
            record["thread"].join(0.5)
        if record["error"] is not None:
            raise record["error"]
        return Path(record["path"])

    def _calibration(self, v):
        if self.snapshot_override is not None:
            return self.snapshot_override.get("calibration")
        return None if self.temporary else self.settings_mod.calibration_selection().get(v.id)

    def _build_command(
        self, v, path, assessment, media, port, serve, calibration=None, options=None, temporary=None, extra_args=None
    ):
        """The child is private: loopback and a free port only basal-ui knows."""
        if options is None:
            options, temporary, extra_args = self.options, self.temporary, self.extra_args
            calibration = self._calibration(v) if calibration is None else calibration
        if temporary is None:
            temporary = self.temporary
        if extra_args is None:
            extra_args = self.extra_args
        command = [
            sys.executable,
            "-m",
            "basal.server",
            *catalog.serve_args(
                v, path, assessment.mode, self.platform_fn() if media else None, platform=self.platform_fn()
            ),
            "--name",
            v.id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if calibration:
            command += ["--calibration", calibration]
        if serve["log_decisions"] and not temporary:
            command += ["--log-decisions", serve["log_decisions"]]
        if assessment.mode in ("vllm", "sglang") and options.get("max_len") is None:
            command += ["--max-len", str(serve["max_len"])]
        if not media and assessment.mode == "mps" and self.platform_fn() != "apple" and not options.get("device"):
            command += ["--device", "cpu"]
        command += load_options.args(options, assessment.mode)
        think_log = options.get("think_log") or load_options.DEFAULTS["think_log"]
        if options.get("think") and not Path(think_log).expanduser().is_absolute():
            # basal-serve resolves it against its working directory, basal-ui's: keep the vLLM log out of it
            logs = self.settings_mod.logs_dir()
            logs.mkdir(parents=True, exist_ok=True)
            command += ["--think-log", str(logs / f"{v.id.replace('/', '--')}-{Path(think_log).name}")]
        return command + list(extra_args)

    def _models_entry(self, media, base_url):
        """The child's GET /v1/models entry and, with media, its media kinds (required then, best effort else)."""
        attempts, error = (5 if media else 3), None
        for attempt in range(attempts):
            try:
                response = httpx.get(base_url + "/v1/models", timeout=1, trust_env=False)
                response.raise_for_status()
                models = response.json().get("models", [])
                entry = models[0] if models else None
                return entry, (entry.get("media", []) if media and entry else [])
            except Exception as exc:  # noqa: BLE001
                error = exc
                if attempt < attempts - 1:
                    time.sleep(0.5)
        if media:
            raise RuntimeError(f"could not read media capabilities from basal-serve: {error}")
        return None, []

    def _start(self, assessment, gen, media=False, cache_dir=None, serve=None):
        v = assessment.variant
        serve = serve or self.settings_mod.serve_settings()
        with self.lock:
            if gen != self.gen:
                return
            options = dict(self.options)
            model_path = self.model_path
            local_only = self.local_only
            temporary = self.temporary
            extra_args = self.extra_args
            remember = self.remember
            calibration = self.startup_calibration
        try:
            with self.lock:
                if gen != self.gen:
                    return
            revision = options.get("revision")
            path = (
                Path(model_path) if model_path is not None else catalog.is_downloaded(v, cache_dir, revision=revision)
            )
            with self.lock:
                if gen != self.gen:
                    return
            if path is None and (local_only or v.local_dir is not None):
                raise RuntimeError("downloaded model files are missing; this operation never downloads")
            path = path or self._download(v, gen, cache_dir, revision)
            if path is None:
                return
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            command = self._build_command(
                v, path, assessment, media, port, serve, calibration, options, temporary, extra_args
            )
            with self.lock:
                if gen != self.gen:
                    return
                self.loaded_path = str(path)
                self.state, self.progress, self.command = "starting", None, command
                self.base_url = f"http://127.0.0.1:{port}"
                base_url = self.base_url
                self.serve_snapshot = _child_settings(serve, calibration)
                process = start_cancellable_process(
                    command,
                    env=child_environment({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"} if local_only else {}),
                )
                self.process = proc = process.proc
                self.log_thread = log_thread = threading.Thread(target=self._read_logs, args=(process,), daemon=True)
                log_thread.start()
            self.event("info", f"{v.id}: basal-serve starting on 127.0.0.1:{port}: {shlex.join(map(str, command))}")
            deadline = time.monotonic() + START_TIMEOUT_S
            while time.monotonic() < deadline:
                with self.lock:
                    if gen != self.gen:
                        return
                if proc.poll() is not None:
                    raise RuntimeError(self._exit_error(proc, log_thread))
                try:
                    if httpx.get(base_url + "/health", timeout=1, trust_env=False).status_code == 200:
                        with self.lock:
                            if gen != self.gen:
                                return
                        entry, media_kinds = self._models_entry(media, base_url)
                        if entry is not None and "certified" not in entry:  # basal-serve 2.4.1 does not report them
                            # (2.5.0 does, from the calibration it applies; absent on a calibration mismatch: {})
                            from .calibration import served_certified

                            entry = {
                                **entry,
                                "certified": served_certified(entry, path, assessment.mode, options, calibration),
                            }
                        if entry is not None and "context" not in entry:
                            from basal.server import parser

                            args, _ = parser().parse_known_args(command[3:])
                            entry = {
                                **entry,
                                "context": {
                                    "limit": None,
                                    "overflow": args.context_overflow,
                                    "truncate_head": args.truncate_head,
                                },
                            }
                        with self.lock:
                            if gen != self.gen:
                                return
                            self.state, self.media = "ready", media_kinds
                            self.models_entry, self.ready_at = entry, time.time()
                            self.last_used = time.monotonic()
                            if not temporary and remember:
                                self.settings_mod.remember_loaded(v.id, media, options)
                        self.event("info", f"{v.id}: ready")
                        return
                except httpx.HTTPError:
                    pass
                with self.lock:
                    if gen != self.gen:
                        return
                time.sleep(0.5)
            raise RuntimeError(f"basal-serve did not become healthy within {START_TIMEOUT_S} s")
        except Exception as exc:  # any failure of this load is shown in the UI
            proc, current = None, False
            with self.lock:
                if gen == self.gen:
                    current = True
                    proc = self.process
                    self.process = None
                    self.gen += 1
                    self.state, self.error = "error", str(exc)
            if current:
                self.event("error", f"{v.id}: {exc}")
            self._terminate(proc)

    def _read_logs(self, process):
        proc = process.proc
        try:
            for line in proc.stdout:
                self.log.append(line.rstrip())
                if "basal: warning:" in line and "its temperatures and certified thresholds may not hold" in line:
                    proc.calibration_origin_warning = line.rstrip()
        finally:
            process.close_pipe()

    def _exit_error(self, proc, log_thread):
        # A descendant may keep stdout open after the child exits; never block status indefinitely.
        if log_thread:
            log_thread.join(timeout=1)
        excerpt = self.log.text().strip()[-2000:] or "no output"
        return f"basal-serve exited ({proc.returncode}): {excerpt}"

    def unload(self):
        proc, _ = self.detach()
        self._terminate(proc)
        return self.status()

    def detach(self):
        """Start a new generation and forget the model; -> (the child to terminate, the memory estimate it held)."""
        with self.lock:
            self.gen += 1
            proc, self.process = self.process, None
            est = self.est_memory_bytes if self.state not in ("idle", "error") else None
            self._reset()
            return proc, est

    _terminate = staticmethod(terminate)

    def _url(self, path):
        with self.lock:
            if self.state != "ready":
                raise RuntimeError(f"model {self.model} is not ready ({self.state})")
            return self.base_url + path

    def read_timeout(self):
        deadline = self.options.get("request_timeout")
        return max(READ_TIMEOUT_S, deadline + ENGINE_TIMEOUT_MARGIN_S) if deadline else READ_TIMEOUT_S

    def decide(self, body, path="/v1/systemone"):
        """basal-serve's answer to a System One or OpenAI Decisions request (path), in the path's shape."""
        child_body, reply = child_request(path, body)
        if child_body is None:
            return reply
        response = reply(
            httpx.post(
                self._url("/v1/systemone"),
                json=child_body,
                timeout=httpx.Timeout(120, read=self.read_timeout()),
                trust_env=False,
            )
        )
        response.extensions["basal.inference"] = True
        return response

    async def adecide(self, client, body, path="/v1/systemone", timeout=None):
        child_body, reply = child_request(path, body)
        if child_body is None:
            return reply
        if timeout is None:
            timeout = httpx.Timeout(120, read=self.read_timeout())
        else:
            timeout = httpx.Timeout(timeout)
            deadline = self.options.get("request_timeout")
            if deadline and timeout.read is not None:
                timeout.read = max(timeout.read, deadline + ENGINE_TIMEOUT_MARGIN_S)
        try:
            response = reply(await client.post(self._url("/v1/systemone"), json=child_body, timeout=timeout))
        except httpx.ReadTimeout as exc:
            exc.basal_read_timeout = timeout.read
            raise
        response.extensions["basal.inference"] = True
        return response


class CascadeMemberNotLoaded(RuntimeError):
    def __init__(self, model):
        super().__init__(f"cascade member {model} is not loaded")
        self.model = model


class CascadeRunner:
    """A basal-router process exposing loaded model members as one decision model."""

    def __init__(self, spec, settings_mod, event):
        self.model = self.id = spec["name"]
        self.spec, self.settings_mod, self.event = spec, settings_mod, event
        self.state, self.error, self.process = "starting", None, None
        self.est_memory_bytes, self.temporary, self.media, self.options, self.rss_bytes = 0, False, [], {}, None
        self.ready_at, self.last_used = None, time.monotonic()
        self.log = LogBuffer()
        self.lock = threading.RLock()
        self.gen = 0
        self.base_url = None
        self.command = []
        self.levels = [dict(x) for x in spec["levels"]]
        self.models_entry = {"name": self.model, "kind": "cascade", "levels": self.levels}

    def start(self, members, key=None):
        with self.lock:
            gen = self.gen
            if self.state != "starting":
                raise RuntimeError("cascade start cancelled")
        sock = socket.socket()
        try:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        except Exception:
            sock.close()
            raise
        base_url = f"http://127.0.0.1:{port}"
        argv = [
            sys.executable,
            "-m",
            "basal.router",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--replicas",
            members[self.levels[0]["model"]],
        ]
        if self.spec["kind"] == "escalate":
            for i, level in enumerate(self.levels[1:], 1):
                argv += ["--escalate", members[level["model"]], "--escalate-below", str(self.levels[i - 1]["below"])]
        else:
            for level in self.levels[1:]:
                argv += ["--blend", members[level["model"]]]
            argv += ["--blend-weights", *map(str, self.spec["weights"])]
        fallback = self.spec.get("fallback")
        env = child_environment()
        if fallback:
            argv += [
                "--fallback",
                fallback["url"],
                "--fallback-model",
                fallback["model"],
                "--fallback-below",
                str(fallback.get("below", 0.5)),
                "--fallback-timeout",
                str(fallback.get("timeout", 60)),
                "--fallback-max-tokens",
                str(fallback.get("max_tokens", 8192)),
            ]
            if key:
                env["BASAL_FALLBACK_API_KEY"] = key
        try:
            with self.lock:
                if gen != self.gen:
                    raise RuntimeError("cascade start cancelled")
                self.command, self.base_url = argv, base_url
                process = start_cancellable_process(argv, env=env)
                self.process = proc = process.proc
                sock.close()
            threading.Thread(target=self._read_logs, args=(process,), daemon=True).start()
            deadline = time.monotonic() + START_TIMEOUT_S
            while time.monotonic() < deadline:
                with self.lock:
                    if gen != self.gen:
                        raise RuntimeError("cascade start cancelled")
                if proc.poll() is not None:
                    raise RuntimeError(f"basal-router exited ({proc.returncode}): {self.log.last() or ''}")
                try:
                    response = httpx.get(base_url + "/health", timeout=0.5, trust_env=False)
                    if response.status_code == 200:
                        health = response.json()
                        if (
                            isinstance(health, dict)
                            and health.get("status") == "ok"
                            and isinstance(health.get("ready"), int)
                            and health["ready"] > 0
                            and isinstance(health.get("pools"), dict)
                            and isinstance(health["pools"].get("main"), int)
                            and health["pools"]["main"] > 0
                            and health.get("pid") in (None, proc.pid)
                        ):
                            with self.lock:
                                if gen != self.gen:
                                    raise RuntimeError("cascade start cancelled")
                                self.state, self.ready_at = "ready", time.time()
                            return self
                except (httpx.HTTPError, ValueError):
                    pass
                time.sleep(0.2)
            raise RuntimeError(f"basal-router did not become healthy within {START_TIMEOUT_S} s")
        except Exception as exc:
            sock.close()
            proc = None
            with self.lock:
                if gen == self.gen:
                    proc, self.process = self.process, None
                    self.gen += 1
                    self.error, self.state = str(exc), "error"
            Runner._terminate(proc)
            raise

    def _read_logs(self, process):
        try:
            for line in process.proc.stdout:
                self.log.append(line.rstrip())
        finally:
            process.close_pipe()

    @property
    def pid(self):
        return self.process.pid if self.process else None

    def status(self):
        with self.lock:
            if self.state == "ready" and self.process and self.process.poll() is not None:
                self.state, self.error = "error", f"basal-router exited ({self.process.returncode})"
            return {
                "id": self.model,
                "model": self.model,
                "state": self.state,
                "error": self.error,
                "kind": "cascade",
                "entry": self.models_entry,
                "models_entry": self.models_entry,
                "base_url": self.base_url,
                "pid": self.process.pid if self.process else None,
                "ready_at": self.ready_at,
                "est_memory_bytes": 0,
                "temporary": False,
                "cascade_kind": self.spec["kind"],
                "cascade_has_fallback": bool(self.spec.get("fallback")),
                "media": [],
                "options": {},
                "health": {"reachable": self.state == "ready"},
                "rss_bytes": self.rss_bytes,
            }

    _url = Runner._url
    read_timeout = Runner.read_timeout

    def _reply(self, response, reply):
        if response.status_code == 200 and (self.spec["kind"] == "blend" or self.spec.get("fallback")):
            try:
                data = response.json()
                for answer in data["answers"].values():
                    if answer is None:
                        continue
                    if self.spec["kind"] == "blend":
                        answer["calibrated"] = False
                        answer.pop("automated", None)
                    elif (
                        len(self.levels) == 2
                        and answer.get("answered_by") == "fallback"
                        and isinstance(answer.get("basal"), dict)
                        and answer["basal"].get("model") == data.get("model")
                    ):
                        # Two-member Engine replies omit the native answer's model before fallback.
                        answer["basal"]["model"] = self.levels[1]["model"]
                headers = {k: v for k, v in response.headers.items() if k not in ("content-length", "content-encoding")}
                response = httpx.Response(200, json=data, headers=headers)
            except (AttributeError, KeyError, TypeError, ValueError):
                response = httpx.Response(502, json={"error": "invalid Cascade response", "code": "UPSTREAM_ERROR"})
        result = reply(response)
        result.extensions["basal.inference"] = True
        return result

    def decide(self, body, path="/v1/systemone"):
        child_body, reply = child_request(path, body)
        if child_body is None:
            return reply
        timeout = httpx.Timeout(120, read=self.read_timeout())
        return self._reply(
            httpx.post(self._url("/v1/systemone"), json=child_body, timeout=timeout, trust_env=False), reply
        )

    async def adecide(self, client, body, path="/v1/systemone", timeout=None):
        child_body, reply = child_request(path, body)
        if child_body is None:
            return reply
        timeout = httpx.Timeout(120, read=self.read_timeout()) if timeout is None else httpx.Timeout(timeout)
        try:
            response = await client.post(self._url("/v1/systemone"), json=child_body, timeout=timeout)
        except httpx.ReadTimeout as exc:
            exc.basal_read_timeout = timeout.read
            raise
        return self._reply(response, reply)

    def stop(self):
        proc, _ = self.detach()
        Runner._terminate(proc)

    def detach(self):
        with self.lock:
            self.gen += 1
            proc, self.process = self.process, None
            self.state = "idle"
            return proc, 0

    unload = stop


class ComparisonRunner:
    """A model served by an external Decision server, with no locally owned process."""

    def __init__(self, server, entry, key):
        self.server, self.key = server, key
        self.model_name = entry.get("id") or entry.get("name")
        self.model = self.id = f"comparison:{server['id']}/{self.model_name}"
        self.state, self.error, self.process = "ready", None, None
        self.base_url = server["base_url"]
        self.model_repo = None
        self.ready_at = time.time()
        self.est_memory_bytes, self.temporary, self.options = 0, False, {}
        self.log, self.command = LogBuffer(), []
        self.update(entry, key)

    def update(self, entry, key):
        self.key = key
        self.models_entry = {
            **entry,
            "name": self.model,
            "kind": "comparison",
            "server": self.server["id"],
            "upstream_model": self.model_name,
        }
        modalities = entry.get("modalities") or entry.get("input_modalities") or []
        self.image_input = isinstance(modalities, list) and "image" in modalities or entry.get("image") is True
        limit = entry.get("max_options")
        self.option_limit = limit if type(limit) is int and limit > 0 else 26
        self.media = ["image"] if self.image_input else []
        self.reported_memory = entry.get("memory_bytes")

    @property
    def pid(self):
        return None

    def status(self):
        return {
            "id": self.model,
            "model": self.model,
            "state": self.state,
            "error": None,
            "kind": "comparison",
            "entry": self.models_entry,
            "models_entry": self.models_entry,
            "base_url": self.base_url,
            "pid": None,
            "ready_at": self.ready_at,
            "est_memory_bytes": 0,
            "reported_memory_bytes": self.reported_memory,
            "temporary": False,
            "media": self.media,
            "options": {},
            "health": {"reachable": self.state == "ready"},
            "rss_bytes": None,
        }

    def _prepare(self, body):
        from .compat import comparison_request, systemone_media, systemone_to_decisions

        hosted = bool(self.server.get("decisions_url"))
        refusal = comparison_request(body, self.image_input, self.option_limit, hosted)
        if refusal is not None:
            return refusal, None, None
        payload = {**systemone_media(body), "model": self.model_name}
        if hosted:
            payload = systemone_to_decisions(payload)
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        return None, payload, headers

    def _reply(self, response, body):
        from .compat import comparison_response, decisions_to_systemone

        if response.status_code != 200:
            status = response.status_code if response.status_code >= 400 else 502
            response = httpx.Response(
                status,
                json={"error": f"Comparison server returned HTTP {response.status_code}", "code": "UPSTREAM_ERROR"},
            )
        else:
            try:
                data = response.json()
                if self.server.get("decisions_url"):
                    request = {key: value for key, value in body.items() if key not in {"media", "images", "audio"}}
                    request["model"] = self.model_name
                    data = decisions_to_systemone(data, request)
                data = comparison_response(data, body, self.model_name)
                response = httpx.Response(200, json=data)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
                response = httpx.Response(
                    502, json={"error": "Invalid Comparison server response", "code": "UPSTREAM_ERROR"}
                )
        response.extensions["basal.inference"] = True
        return response

    def decide(self, body, path="/v1/systemone"):
        refusal, payload, headers = self._prepare(body)
        if refusal is not None:
            return refusal
        url = self.server.get("decisions_url") or self.base_url + "/v1/systemone"
        request = httpx.Request("POST", url)
        try:
            deadline = time.monotonic() + COMPARISON_TIMEOUT_S
            timeout = httpx.Timeout(1, connect=1, write=1, pool=1)
            with httpx.stream("POST", url, json=payload, headers=headers, timeout=timeout, trust_env=False) as upstream:
                content = bytearray()
                for chunk in upstream.iter_bytes():
                    if time.monotonic() >= deadline:
                        return self._reply(httpx.Response(502, request=request), body)
                    if len(content) + len(chunk) > COMPARISON_RESPONSE_MAX_BYTES:
                        return self._reply(httpx.Response(502, request=request), body)
                    content.extend(chunk)
                response = httpx.Response(
                    upstream.status_code, headers=upstream.headers, content=bytes(content), request=request
                )
        except httpx.HTTPError:
            response = httpx.Response(502, request=request)
        return self._reply(response, body)

    async def adecide(self, client, body, path="/v1/systemone", timeout=None):
        refusal, payload, headers = await asyncio.to_thread(self._prepare, body)
        if refusal is not None:
            return refusal
        url = self.server.get("decisions_url") or self.base_url + "/v1/systemone"
        request = httpx.Request("POST", url)

        async def fetch():
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=timeout if timeout is not None else COMPARISON_TIMEOUT_S,
            ) as upstream:
                content = bytearray()
                async for chunk in upstream.aiter_bytes():
                    if len(content) + len(chunk) > COMPARISON_RESPONSE_MAX_BYTES:
                        return httpx.Response(502, request=request)
                    content.extend(chunk)
                return httpx.Response(
                    upstream.status_code, headers=upstream.headers, content=bytes(content), request=request
                )

        try:
            response = await asyncio.wait_for(fetch(), timeout=COMPARISON_TIMEOUT_S)
        except (httpx.HTTPError, asyncio.TimeoutError):
            response = httpx.Response(502, request=request)
        return await asyncio.to_thread(self._reply, response, body)


class Fleet:
    """The loaded models (one Runner each, in load order), their shared downloads, logs, statistics and history."""

    def __init__(self, models_dir_fn, platform_fn, settings_mod, hardware_fn, stats=None, history=None):
        self.models_dir_fn, self.platform_fn = models_dir_fn, platform_fn
        self.settings_mod, self.hardware_fn = settings_mod, hardware_fn
        self.stats, self.history = stats, history
        self.internal_secret = os.environ.get("BASAL_UI_ADMIN_KEY") or secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.runners: dict[str, Runner] = {}
        self.decision_servers: dict[str, dict] = {}
        self.logs: dict[str, LogBuffer] = {"basal-ui": LogBuffer()}
        self.engine_addon_installing = False
        self.finetune_deleting = False
        self._engine_addon_job_target = None
        self.downloads = Downloads(self.event)
        self.jobs = Jobs(
            self.logs,
            self.event,
            start_lock=self.lock,
            start_guard=self._check_job_start,
            model_guard=self._check_job_model,
        )
        self.draining: set[str] = set()
        self.editing_cascades: set[str] = set()
        self.leases: dict[Runner, int] = {}
        self.inflight: dict[object, tuple[str, str, float]] = {}  # each request being answered: (model, source, start)
        self.stopping = False
        self.temporary: dict[str, Runner] = {}  # private children of jobs (basal-calibrate's uncalibrated server)
        self.reservation_tokens: dict[str, object] = {}
        self.reserved: dict[str, int] = {}  # memory of models a job loads into basal-ui's own process
        self.reservation_replacements: dict[str, str] = {}
        self._lan_ip = None
        self.retiring: dict[Runner, int | None] = {}  # unloaded runners whose child is still being terminated
        self._rss_cache = (0.0, {})
        self.idle_unloads = {}
        self.idle_settings_generation = settings_mod.with_idle_unload_state(lambda _timeout, revision: revision)
        self.idle_settings_changed = 0.0
        self.idle_stop = threading.Event()
        self.idle_thread = None

    def attach_decision_server(self, record):
        url = record["url"].rstrip("/")
        hosted = url.endswith("/v1/decisions")
        server = {
            **record,
            "base_url": url[: -len("/v1/decisions")] if hosted else url,
            "decisions_url": url if hosted else None,
            "polling": False,
            "next_poll": 0.0,
            "state": "starting",
        }
        with self.lock:
            if self.stopping:
                raise RuntimeError("app is shutting down")
            self.decision_servers[record["id"]] = server
        self._poll_decision_server(record["id"])

    def _poll_decision_server(self, server_id):
        with self.lock:
            server = self.decision_servers.get(server_id)
            if self.stopping or server is None or server["polling"] or time.monotonic() < server["next_poll"]:
                return
            server["polling"] = True

        def poll():
            valid, entries, key = False, [], None
            try:
                try:
                    key = self.settings_mod.decision_secret(server_id)
                    headers = {"Authorization": f"Bearer {key}"} if key else {}
                    health = httpx.get(server["base_url"] + "/health", headers=headers, timeout=2, trust_env=False)
                    if health.status_code in (200, 403, 404, 405):
                        response = httpx.get(
                            server["base_url"] + "/v1/models", headers=headers, timeout=2, trust_env=False
                        )
                        if response.status_code == 200:
                            payload = response.json()
                            entries = payload.get("data", payload.get("models")) if isinstance(payload, dict) else None
                            valid = isinstance(entries, list)
                            if valid:
                                valid = all(
                                    isinstance(entry, dict)
                                    and isinstance(entry.get("id") or entry.get("name"), str)
                                    and bool(entry.get("id") or entry.get("name"))
                                    for entry in entries
                                )
                            if not valid:
                                entries = []
                        elif response.status_code == 404 and server.get("decisions_url"):
                            entries, valid = [{"id": server["name"]}], True
                    clean = []
                    for entry in entries:
                        if not isinstance(entry, dict):
                            continue
                        name = entry.get("id") or entry.get("name")
                        if not isinstance(name, str) or not name:
                            continue
                        model = {"id": name}
                        for field in ("modalities", "input_modalities"):
                            if isinstance(entry.get(field), list):
                                model[field] = [value for value in entry[field] if value in ("text", "image")]
                        if type(entry.get("image")) is bool:
                            model["image"] = entry["image"]
                        if type(entry.get("max_options")) is int and entry["max_options"] > 0:
                            model["max_options"] = entry["max_options"]
                        if type(entry.get("memory_bytes")) in (int, float) and 0 <= entry["memory_bytes"] < float(
                            "inf"
                        ):
                            model["memory_bytes"] = entry["memory_bytes"]
                        clean.append(model)
                    entries = clean

                except (httpx.HTTPError, OSError, ValueError, TypeError):
                    valid, entries = False, []
                with self.lock:
                    if self.stopping or self.decision_servers.get(server_id) is not server:
                        return
                    server["state"] = "ready" if valid else "unavailable"
                    old = {
                        name
                        for name, runner in self.runners.items()
                        if isinstance(runner, ComparisonRunner) and runner.server is server
                    }
                    wanted = {f"comparison:{server_id}/{entry.get('id') or entry.get('name')}" for entry in entries}
                    if valid:
                        for name in old - wanted:
                            self.runners.pop(name)
                        for entry in entries:
                            name = f"comparison:{server_id}/{entry.get('id') or entry.get('name')}"
                            runner = self.runners.get(name)
                            if runner is None:
                                self.runners[name] = ComparisonRunner(server, entry, key)
                            else:
                                runner.update(entry, key)
                                runner.state = "ready"
                    else:
                        for name in old:
                            self.runners[name].state = "unavailable"
            finally:
                with self.lock:
                    if self.decision_servers.get(server_id) is server:
                        server["next_poll"], server["polling"] = time.monotonic() + 3, False

        threading.Thread(target=poll, name=f"basal-ui-decision-server-{server_id}", daemon=True).start()

    def remove_decision_server(self, server_id):
        with self.lock:
            self.decision_servers.pop(server_id, None)
            for name, runner in list(self.runners.items()):
                if isinstance(runner, ComparisonRunner) and runner.server["id"] == server_id:
                    self.runners.pop(name)

    def _check_addon_maintenance(self):
        """Reject model/process activity while uv mutates the Engine environment."""
        if self.engine_addon_installing and not self.stopping:
            raise RuntimeError("model operations are unavailable during Engine add-on installation")

    def _check_finetune_delete(self):
        if self.finetune_deleting:
            raise RuntimeError("model operations are unavailable during fine-tune output deletion")

    def _check_pending_adapter(self, options):
        from .finetune import output_directory

        for record in getattr(self.settings_mod, "finetune_results", lambda: [])():
            try:
                path = output_directory(record)
                quarantine = path.with_name(f".{path.name}.deleting").resolve()
            except (ValueError, OSError):
                continue
            for key in ("adapter", "think_adapter"):
                if value := (options or {}).get(key):
                    selected = Path(value).expanduser().resolve()
                    if selected == quarantine or quarantine in selected.parents:
                        raise RuntimeError("fine-tune output is pending cleanup")

    def _check_job_start(self, kind, target):
        if self.stopping:
            raise RuntimeError("app is shutting down")
        self._check_finetune_delete()
        if self.engine_addon_installing and (kind != "engine-addon" or target != self._engine_addon_job_target):
            raise RuntimeError("jobs are unavailable during Engine add-on installation")

    def _check_job_model(self, kind, model):
        if (
            kind != "attach"
            and isinstance(model, str)
            and model.startswith("attached/")
            and not any(r.get("id") == model for r in self.settings_mod.attached_models())
        ):
            raise RuntimeError("attached model is no longer registered")

    def event(self, level, message):
        self.logs["basal-ui"].append(f"{level} {message}")

    def internal_sha256(self):
        return hashlib.sha256(self.internal_secret.encode()).hexdigest()

    def lan_ip(self):
        if self._lan_ip is None:
            self._lan_ip = _lan_ip()
        return self._lan_ip

    def _memory(self, rss_total=0):
        config = self.settings_mod.memory_settings()
        hw = self.hardware_fn()
        budget = config["budget_bytes"] or hw.memory_bytes
        committed = (
            sum(r.est_memory_bytes or 0 for r in self.runners.values() if r.state not in ("idle", "error"))
            + sum(r.est_memory_bytes or 0 for r in self.temporary.values() if r.state not in ("idle", "error"))
            + sum(est or 0 for est in self.retiring.values())
            + sum(
                est or 0
                for key, est in self.reserved.items()
                if key not in self.reservation_replacements and key not in self.reservation_replacements.values()
            )
            + sum(
                max(self.reserved.get(new, 0), self.reserved.get(old, 0))
                for new, old in self.reservation_replacements.items()
            )
        )
        return {
            "budget_bytes": budget,
            "reserve_bytes": config["reserve_bytes"],
            "hardware_budget_bytes": hw.memory_bytes,
            "available_bytes": hw.available_bytes,
            "committed_bytes": committed,
            "rss_bytes": rss_total,
            "over": committed > budget - config["reserve_bytes"],
        }

    def check_budget(self, needed, replacing=None, *, excluding=()):
        """Raise when `needed` exceeds the budget, optionally replacing one active runner and excluding reservation
        keys (call under the fleet lock)."""
        memory = self._memory()
        committed = memory["committed_bytes"] - sum(self.reserved.get(key, 0) for key in excluding)
        if replacing is not None and replacing.state not in ("idle", "error"):
            committed -= replacing.est_memory_bytes or 0
        limit = memory["budget_bytes"] - memory["reserve_bytes"]
        if committed + (needed or 0) > limit:
            raise RuntimeError(
                f"over memory budget: {_fmt(committed)} loaded + {_fmt(needed or 0)} needed > "
                f"{_fmt(limit)} ({_fmt(memory['budget_bytes'])} budget − {_fmt(memory['reserve_bytes'])} kept "
                "free); unload a model or raise the budget"
            )

    def _runner(self, log):
        return Runner(
            models_dir_fn=self.models_dir_fn,
            platform_fn=self.platform_fn,
            settings_mod=self.settings_mod,
            downloads=self.downloads,
            log=log,
            event=self.event,
        )

    def start_temporary(
        self, kind, assessment, log, options=None, extra_args=(), local_only=False, reservation=None, model_path=None
    ) -> Runner:
        """A private, unremembered child for a job (its memory counted in the budget); stop_temporary ends it."""
        with self.lock:
            self._check_addon_maintenance()
            self._check_finetune_delete()
            self._check_pending_adapter(options)
            if kind in self.temporary:
                raise RuntimeError(f"a {kind} child is already running")
            if self.stopping:
                raise RuntimeError("app is shutting down")
            if reservation is not None:
                if reservation not in self.reserved:
                    raise RuntimeError("test memory reservation was lost")
                self.reserved.pop(reservation)
            else:
                self.check_budget(assessment.est_memory_bytes)
            runner = self.temporary[kind] = self._runner(log)
            runner.load(
                assessment,
                options=options,
                extra_args=extra_args,
                temporary=True,
                **({"model_path": model_path} if model_path is not None else {}),
                **({"local_only": True} if local_only else {}),
            )
        self.event("info", f"{kind}: temporary basal-serve for {assessment.variant.id}")
        return runner

    def stop_temporary(self, kind):
        with self.lock:
            self._check_addon_maintenance()
            runner = self.temporary.pop(kind, None)
            if runner is not None:
                self.retiring[runner] = runner.est_memory_bytes
        if runner is not None:
            runner.unload()
            with self.lock:
                self.retiring.pop(runner, None)

    def reserve(self, kind, needed, owner=None, *, replacing=None):
        """Count `needed` bytes for a job that loads a model into basal-ui's own process (RuntimeError over the
        budget); release(kind) frees them. An optional owner makes release conditional on the same reservation;
        `replacing` accounts old and new reservations as a handoff while the old one is still draining."""
        with self.lock:
            self._check_addon_maintenance()
            self._check_finetune_delete()
            if kind in self.reserved:
                raise RuntimeError(f"a {kind} job already holds memory")
            if replacing not in self.reserved:
                replacing = None
            self.check_budget(needed, excluding=(replacing,) if replacing is not None else ())
            self.reserved[kind] = needed or 0
            if replacing is not None:
                self.reservation_replacements[kind] = replacing
            if owner is not None:
                self.reservation_tokens[kind] = owner

    def release(self, kind, owner=None):
        with self.lock:
            if owner is not None and self.reservation_tokens.get(kind) is not owner:
                return False
            self.reserved.pop(kind, None)
            self.reservation_replacements.pop(kind, None)
            for new, old in list(self.reservation_replacements.items()):
                if old == kind:
                    del self.reservation_replacements[new]
            self.reservation_tokens.pop(kind, None)
            return True

    def load(self, assessment, media=False, options=None, _reservation=None, **runner_options):
        """_reservation: the memory restart() reserved; that restart also holds the model in maintenance."""
        model_id = assessment.variant.id
        with self.lock:
            self._check_addon_maintenance()
            self._check_finetune_delete()
            self._check_pending_adapter(options)
            if assessment.variant.family == "attached":
                self._check_job_model("load", model_id)
                if not catalog.is_downloaded(assessment.variant, self.models_dir_fn()):
                    raise RuntimeError("attached model files are missing")
            if self.stopping or (model_id in self.draining and _reservation is None):
                raise RuntimeError("model is unavailable during maintenance")
            existing = self.runners.get(model_id)
            state = existing.status()["state"] if existing is not None else "idle"
            if state not in ("idle", "error"):
                raise RuntimeError(f"model {model_id} is already {'loaded' if state == 'ready' else 'loading'}")
            if _reservation is None:
                self.check_budget(assessment.est_memory_bytes)
            else:
                reserved = self.reserved.get(_reservation)
                if reserved is None:
                    raise RuntimeError("restart memory reservation was lost")
                self.reserved.pop(_reservation)
            runner = self._runner(LogBuffer())
            runner.load(assessment, media=media, options=options, **runner_options)
            stopped = self._detach_cascades(model_id, "replaced") if existing is not None else []
            self.idle_unloads.pop(model_id, None)
            self.logs.pop(model_id, None)
            self.logs[model_id] = runner.log  # most recent last; a reload starts a fresh log
            self.runners[model_id] = runner
            self._prune_logs()
        for name, dependent, proc in stopped:
            self._finish_unload(name, dependent, proc)
        if existing is not None:
            existing.unload()
        self.event("info", f"load requested: {model_id}{' with media' if media else ''}")
        return self.status()

    def _prune_logs(self):
        unloaded = [
            key for key in self.logs if key != "basal-ui" and not key.startswith("job:") and key not in self.runners
        ]
        for key in unloaded[: max(0, len(self.logs) - 1 - MODEL_LOGS_KEPT)]:
            del self.logs[key]

    @contextmanager
    def edit_cascade(self, name):
        with self.lock:
            if name in self.runners or name in self.draining or name in self.editing_cascades:
                raise RuntimeError("Stop the Cascade and finish any pending change first")
            self.editing_cascades.add(name)
        try:
            yield
        finally:
            with self.lock:
                self.editing_cascades.discard(name)

    def start_cascade(self, name):
        from .engine import feature

        if not feature("router"):
            raise RuntimeError("Cascades need engine 2.5")
        with self.lock:
            self._check_addon_maintenance()
            if self.stopping or name in self.draining or name in self.runners or name in self.editing_cascades:
                raise RuntimeError("model is unavailable during maintenance or already loaded")
            self.draining.add(name)
        try:
            spec, key = self.settings_mod.cascade_launch(name)
            if spec.get("kind") == "blend" and spec.get("fallback") is not None:
                raise RuntimeError("Blend cannot use an LLM fallback")
            with self.lock:
                if self.stopping:
                    raise RuntimeError("model is unavailable during maintenance")
                members = {}
                for level in spec["levels"]:
                    member = self.runners.get(level["model"])
                    if member is None or member.status()["state"] != "ready" or level["model"] in self.draining:
                        raise CascadeMemberNotLoaded(level["model"])
                    if not isinstance(member, Runner):
                        raise RuntimeError(f"cascade member {level['model']} must be a native model")
                    members[level["model"]] = member.base_url
                runner = CascadeRunner(spec, self.settings_mod, self.event)
                self.runners[name] = runner
                self.logs[name] = runner.log
        finally:
            with self.lock:
                self.draining.discard(name)
        try:
            runner.start(members, key)
        except Exception:
            with self.lock:
                if self.runners.get(name) is runner:
                    self.runners.pop(name)
            raise
        self.event("info", f"cascade ready: {name}")
        return self.status()

    def stop_cascade(self, name):
        with self.lock:
            runner = self.runners.get(name)
            if not isinstance(runner, CascadeRunner):
                raise KeyError(name)
        return self.unload(name, _expected=runner)

    def unload(self, model_id=None, forget=True, _expected=None):
        """Unload one model and stop any cascades whose members are being removed."""
        with self.lock:
            self._check_addon_maintenance()
            if model_id is not None and (
                model_id not in self.runners or (_expected is not None and self.runners[model_id] is not _expected)
            ):
                raise KeyError(model_id)
            if model_id is not None and isinstance(self.runners[model_id], ComparisonRunner):
                raise RuntimeError("Comparison models are removed by detaching their Decision server")
            ids = (
                [model_id]
                if model_id is not None
                else [name for name, runner in self.runners.items() if not isinstance(runner, ComparisonRunner)]
            )
            dependents = self.dependent_cascades(model_id) if model_id is not None else []
            ids = dependents + ids
            if not self.stopping and any(i in self.draining for i in ids):
                raise RuntimeError("model is unavailable during maintenance")
            for name in dependents:
                self.event("info", f"cascade {name} stopped because member {model_id} was unloaded")
            retiring = []
            for i in ids:
                retiring.append(self._detach_runner(i))
            forgetting = [
                i
                for i, (runner, _) in zip(ids, retiring, strict=True)
                if forget and not isinstance(runner, CascadeRunner)
            ]
            self.draining.update(forgetting)
            self._prune_logs()
        try:
            for i in forgetting:
                self.settings_mod.forget_loaded(i)
        finally:
            with self.lock:
                self.draining.difference_update(forgetting)
            for i, (runner, proc) in zip(ids, retiring, strict=True):
                self._finish_unload(i, runner, proc)
        if model_id is None:  # every model: the private children of jobs too
            with self.lock:
                temporary = list(self.temporary)
            for kind in temporary:
                self.stop_temporary(kind)
        return self.status()

    def dependent_cascades(self, model_id):
        with self.lock:
            return [
                name
                for name, runner in self.runners.items()
                if isinstance(runner, CascadeRunner) and any(level["model"] == model_id for level in runner.levels)
            ]

    def _detach_cascades(self, model_id, reason):
        stopped = []
        for name in self.dependent_cascades(model_id):
            stopped.append((name, *self._detach_runner(name)))
            self.event("info", f"cascade {name} stopped because member {model_id} was {reason}")
        return stopped

    def _detach_runner(self, model_id):
        # Caller holds the fleet lock; retiring memory stays reserved until termination finishes.
        runner = self.runners.pop(model_id)
        proc, est = runner.detach()
        self.retiring[runner] = est
        return runner, proc

    def _finish_unload(self, model_id, runner, proc):
        Runner._terminate(proc)
        with self.lock:
            self.retiring.pop(runner, None)
        self.event("info", f"unloaded: {model_id}")

    def start_idle_timer(self):
        with self.lock:
            self.idle_stop.clear()
        self.idle_thread = threading.Thread(target=self._idle_loop, daemon=True)
        self.idle_thread.start()

    def _idle_loop(self):
        while not self.idle_stop.wait(30):
            self.unload_idle(time.monotonic())

    def stop_idle_timer(self):
        with self.lock:
            self.idle_stop.set()
        if self.idle_thread is not None:
            self.idle_thread.join()

    def _observe_idle_revision(self, revision):
        if revision != self.idle_settings_generation:
            self.idle_settings_generation = revision
            self.idle_settings_changed = time.monotonic()

    def refresh_idle_settings(self):
        with self.lock:
            self.settings_mod.with_idle_unload_state(lambda _timeout, revision: self._observe_idle_revision(revision))

    def unload_idle(self, now):
        with self.lock:
            observed_revision = self.idle_settings_generation
        timeout, settings_generation = self.settings_mod.with_idle_unload_state(
            lambda timeout, revision: (timeout, revision)
        )
        with self.lock:
            if observed_revision != self.idle_settings_generation:
                return
            self._observe_idle_revision(settings_generation)
            candidates = list(self.runners.items())
        for model_id, runner in candidates:
            if not isinstance(runner, Runner):
                continue
            with self.lock, runner.lock:
                if (
                    not timeout
                    or self.idle_stop.is_set()
                    or self.stopping
                    or self.engine_addon_installing
                    or self.runners.get(model_id) is not runner
                    or model_id in self.draining
                    or self.leases.get(runner)
                    or runner.temporary
                    or runner.state != "ready"
                    or runner.last_used is None
                    or now < max(runner.last_used, self.idle_settings_changed) + timeout * 60
                    or not runner.base_url
                ):
                    continue
                gen, url, last_used, expected_timeout = runner.gen, runner.base_url, runner.last_used, timeout
            try:
                response = httpx.get(url + "/health", timeout=0.5, trust_env=False)
                response.raise_for_status()
                health = response.json()
                if not isinstance(health, dict) or health.get("status") != "ok":
                    continue
            except (httpx.HTTPError, ValueError):
                continue
            with self.lock, runner.lock:

                def detach_if_current(
                    timeout,
                    revision,
                    model_id=model_id,
                    runner=runner,
                    gen=gen,
                    last_used=last_used,
                    expected_timeout=expected_timeout,
                    settings_generation=settings_generation,
                    health=health,
                ):
                    self._observe_idle_revision(revision)
                    if (
                        not timeout
                        or timeout != expected_timeout
                        or self.idle_stop.is_set()
                        or self.stopping
                        or self.engine_addon_installing
                        or self.runners.get(model_id) is not runner
                        or model_id in self.draining
                        or self.leases.get(runner)
                        or runner.gen != gen
                        or revision != settings_generation
                        or runner.state != "ready"
                        or runner.last_used != last_used
                        or now < max(runner.last_used, self.idle_settings_changed) + timeout * 60
                        or type(health.get("running")) is not int
                        or health["running"] != 0
                        or type(health.get("queued")) is not int
                        or health["queued"] != 0
                    ):
                        return None
                    message = f"unloaded after {timeout} idle minutes"
                    runner.log.append(message)
                    self.idle_unloads[model_id] = {"code": "idle_unload", "minutes": timeout, "at": time.time()}
                    stopped = self._detach_cascades(model_id, "unloaded")
                    detached, proc = self._detach_runner(model_id)
                    self._prune_logs()
                    return stopped, detached, proc, message

                result = self.settings_mod.with_idle_unload_state(detach_if_current)
                if result is None:
                    continue
                stopped, detached, proc, message = result
            for name, dependent, child in stopped:
                self._finish_unload(name, dependent, child)
            self._finish_unload(model_id, detached, proc)
            self.event("info", f"{model_id}: {message}")

    def restart(self, assessment, media=False, options=None):
        """Unload and load again; options None keeps the running child's load options. The model stays in maintenance
        (no concurrent load) until the replacement load starts, and a failed load releases the memory it reserved."""
        model_id = assessment.variant.id
        with self.lock:
            self._check_addon_maintenance()
            self._check_finetune_delete()
            self._check_pending_adapter(options)
            if model_id in self.draining:
                raise RuntimeError("model is unavailable during maintenance")
            current = self.runners.get(model_id)
            if current is None:
                raise KeyError(model_id)
            if isinstance(current, ComparisonRunner):
                raise RuntimeError("Comparison models cannot be restarted")
            if options is None:
                options = current.options
            self.check_budget(assessment.est_memory_bytes, replacing=current)
            stopped = self._detach_cascades(model_id, "restarted")
            proc, est = current.detach()
            self.runners.pop(model_id)
            self.retiring[current] = max(est or 0, assessment.est_memory_bytes or 0)
            self.draining.add(model_id)
            # The existing remembered model remains available for auto-load after the restart.
        self.event("info", f"restart: {model_id}")
        reservation = f"restart:{model_id}"
        try:
            for name, dependent, child in stopped:
                self._finish_unload(name, dependent, child)
            Runner._terminate(proc)
            with self.lock:
                self.retiring.pop(current, None)
                self.reserved[reservation] = assessment.est_memory_bytes or 0
            return self.load(assessment, media=media, options=options, _reservation=reservation)
        finally:
            with self.lock:
                self.retiring.pop(current, None)
                self.draining.discard(model_id)
                self.reserved.pop(reservation, None)

    def download(self, variant) -> bool:
        """Start a runner-less download into the models directory; False when the model is on disk already.
        Under the fleet lock, so the directory cannot change (while_idle) or the repository be deleted
        (while_not_busy) between the check and the start."""
        with self.lock:
            self._check_addon_maintenance()
            cache_dir = self.models_dir_fn()
            if catalog.is_downloaded(variant, cache_dir):
                return False
            self.downloads.start(variant, cache_dir)
            return True

    def status(self):
        with self.lock:
            server_ids = tuple(self.decision_servers)
        for server_id in server_ids:
            self._poll_decision_server(server_id)
        with self.lock:
            runners = dict(self.runners)
        rss = self._rss() if any(runner.process for runner in runners.values()) else {}
        models = []
        with self.lock:
            for model_id, runner in runners.items():
                if self.runners.get(model_id) is not runner:
                    continue
                runner.rss_bytes = rss.get(runner.pid) if runner.pid else None
                models.append(runner.status())
            now = time.monotonic()
            memory = self._memory(sum(m["rss_bytes"] or 0 for m in models if m.get("kind") != "cascade"))
            inflight = list(self.inflight.values())
            idle_unloads = dict(self.idle_unloads)
        for m in models:  # what basal-ui is waiting on (Playground, API server, MCP, benchmark), oldest first
            m["inflight"] = [
                {"source": source, "seconds": round(now - t0, 1)}
                for model, source, t0 in sorted(inflight, key=lambda x: x[2])
                if model == m["id"]
            ]
        return {
            "models": models,
            "idle_unloads": idle_unloads,
            "downloads": self.downloads.status(),
            "memory": memory,
            "jobs": self.jobs.states(),
        }

    def memory_snapshot(self):
        """Return cached child RSS and lightweight native runner state without status probes or settings reads."""
        with self.lock:
            runners = [runner for runner in self.runners.values() if isinstance(runner, Runner)]
            rss = dict(self._rss())
        result = []
        for runner in runners:
            with runner.lock:
                if runner.state == "idle":
                    continue
                result.append(
                    {
                        "id": runner.model,
                        "kind": "basal",
                        "state": runner.state,
                        "pid": runner.pid,
                        "rss_bytes": rss.get(runner.pid) if runner.pid else None,
                        "base_url": runner.base_url,
                        "mode": runner.mode,
                    }
                )
        return result

    def _rss(self):
        """rss_by_pgid() at most every RSS_INTERVAL_S: the UI polls every second while a model loads."""
        now = time.monotonic()
        if now - self._rss_cache[0] > RSS_INTERVAL_S:
            self._rss_cache = (now, rss_by_pgid())
        return self._rss_cache[1]

    def ready(self, model_id) -> Runner:
        with self.lock:
            self._check_addon_maintenance()
            if self.stopping or model_id in self.draining:
                raise RuntimeError(f"model {model_id} is not ready (maintenance)")
            runner = self.runners.get(model_id)
        if runner is None:
            raise KeyError(model_id)
        state = runner.status()["state"]
        if state != "ready":
            raise RuntimeError(f"model {model_id} is not ready ({state})")
        return runner

    def loaded_ids(self):
        with self.lock:
            runners = list(self.runners.items())
        return [model_id for model_id, runner in runners if runner.status()["state"] == "ready"]

    def metrics_snapshot(self):
        """Ready model count and native child identities without health probes or leases."""
        with self.lock:
            ready = []
            for model, runner in self.runners.items():
                if isinstance(runner, Runner):
                    with runner.lock:
                        if runner.state == "ready" and (runner.process is None or runner.process.poll() is None):
                            ready.append((model, runner, runner.gen, runner.base_url))
                elif runner.state == "ready" and (runner.models_entry or {}).get("kind") != "comparison":
                    ready.append((model, runner, None, None))
            return len(ready), [item for item in ready if isinstance(item[1], Runner) and item[3]]

    def metrics_current(self, model, runner, generation, url):
        with self.lock, runner.lock:
            return (
                self.runners.get(model) is runner
                and runner.gen == generation
                and runner.state == "ready"
                and runner.base_url == url
                and (runner.process is None or runner.process.poll() is None)
            )

    def model_entries(self):
        """The ready models for GET /v1/models: id, the child's own entry, the time it became ready."""
        with self.lock:
            runners = list(self.runners.items())
        return [
            {"id": model_id, "entry": runner.models_entry, "created": int(runner.ready_at or 0)}
            for model_id, runner in runners
            if runner.status()["state"] == "ready"
        ]

    def busy(self, repo) -> bool:
        """A download of the repository is running (also one left in the background by an unload), or a loaded or
        loading model comes from it."""
        with self.lock:
            return self.downloads.alive(repo) or any(
                not isinstance(r, CascadeRunner) and r.model_repo == repo and r.state != "idle"
                for r in [*self.runners.values(), *self.temporary.values()]
            )

    def maintenance_blockers(self, *, include_transient=False):
        """Return the first active blocker while the caller holds ``Fleet.lock``.

        The checks short-circuit in maintenance order, avoiding later download or job locks once activity already
        prevents maintenance. Add-on installation includes shutdown, active requests, retiring runners and leases.
        """
        if include_transient and self.stopping:
            return "stopping"
        if include_transient and self.engine_addon_installing:
            return "engine_addon_installing"
        if any(not isinstance(runner, ComparisonRunner) for runner in self.runners.values()):
            return "runners"
        if self.temporary:
            return "temporary"
        if self.downloads.any_alive():
            return "downloads"
        if include_transient and self.inflight:
            return "inflight"
        if self.reserved:
            return "reserved"
        if self.finetune_deleting:
            return "finetune_deleting"
        if include_transient and self.retiring:
            return "retiring"
        if include_transient and self.leases:
            return "leases"
        if self.jobs.running():
            return "jobs"
        return None

    def while_idle(self, fn):
        """fn() with no model, job child and download running, atomically with load()."""
        with self.lock:
            self._check_addon_maintenance()
            if self.maintenance_blockers() is not None:
                raise RuntimeError("unload every model before changing the models directory")
            return fn()

    def while_not_busy(self, repo, fn):
        """fn() while nothing uses the repository, atomically with load()."""
        with self.lock:
            self._check_addon_maintenance()
            if "finetune" in self.reserved:
                raise RuntimeError("wait for fine-tuning before deleting a model")
            if self.busy(repo):
                raise RuntimeError("unload the model first")
            return fn()

    def _record(
        self,
        model_id,
        body,
        path,
        source,
        status,
        data,
        latency_ms,
        endpoint=None,
        method="POST",
        record_traffic=True,
        server=None,
        source_url=None,
    ):
        """Count and keep the decision; a failed write is logged, never turned into a failed answer."""
        if source == "benchmark":
            return
        if record_traffic and endpoint is None:
            endpoint = {"playground": "/api/decide", "mcp": "/mcp"}.get(source, path)
        try:
            if self.stats is not None:
                self.stats.record(model_id, data, latency_ms, ok=200 <= status < 300, endpoint=endpoint, method=method)
            if self.history is not None:
                request = {"model": model_id, **body} if path == "/v1/systemone" else body
                if source_url is not None:
                    request = {**request, "source_url": source_url}
                record = make_record(model_id, source, request, status, data, latency_ms)
                if server is not None:
                    record["server"] = server
                self.history.append(record, body=request, keep_audio=self.settings_mod.keep_history_audio)
        except OSError as exc:
            message = f"[Errno {exc.errno}] {os.strerror(exc.errno)}" if exc.errno else "storage failed"
            self.event("error", f"decision not recorded: {message}")

    @staticmethod
    def _json(response):
        try:
            return response.json()
        except ValueError:
            return {"error": response.text}

    @contextmanager
    def lease(self, model_id):
        with self.lock:
            runner = self.ready(model_id)
            members = (
                [self.ready(model) for model in dict.fromkeys(level["model"] for level in runner.levels)]
                if isinstance(runner, CascadeRunner)
                else []
            )
            leased = [runner, *members]
            for model in leased:
                self.leases[model] = self.leases.get(model, 0) + 1
        try:
            yield runner
        finally:
            with self.lock:
                for model in members:
                    model.last_used = time.monotonic()
                for model in leased:
                    count = self.leases[model] - 1
                    if count:
                        self.leases[model] = count
                    else:
                        self.leases.pop(model)

    def start_model_job(self, kind, model_id, label, target, *args, runner_expected=None):
        # Acquire before scheduling: a queued job already owns its model.
        lease = self.lease(model_id)
        runner = lease.__enter__()
        if runner_expected is not None and runner is not runner_expected:
            lease.__exit__(None, None, None)
            raise RuntimeError("model changed during job preparation")

        def run(job, *values):
            try:
                return target(job, *values)
            finally:
                with self.lock:
                    runner.last_used = time.monotonic()
                lease.__exit__(None, None, None)

        try:
            return self.jobs.start(kind, model_id, label, run, *args)
        except BaseException:
            lease.__exit__(None, None, None)
            raise

    @contextmanager
    def answering(self, model_id, source, runner):
        token = object()
        with self.lock:
            self.inflight[token] = (model_id, source, time.monotonic())
        try:
            yield
        finally:
            with self.lock:
                self.inflight.pop(token, None)
                if runner is not None:
                    runner.last_used = time.monotonic()

    def decide(
        self, model_id, body, path="/v1/systemone", source="playground", endpoint=None, method="POST", source_url=None
    ):
        with self.lease(model_id) as runner:
            return self.decide_runner(runner, model_id, body, path, source, endpoint, method, source_url)

    def decide_runner(
        self,
        runner,
        model_id,
        body,
        path="/v1/systemone",
        source="playground",
        endpoint=None,
        method="POST",
        source_url=None,
    ):
        with self.answering(model_id, source, runner):
            server = runner.server["name"] if isinstance(runner, ComparisonRunner) else None
            t0 = time.perf_counter()
            try:
                response = runner.decide(strip_mcp_metadata(body), path)
            except httpx.HTTPError as exc:
                error = httpx.RequestError("Comparison server request failed") if server is not None else exc
                if isinstance(error, httpx.ReadTimeout):
                    error.basal_read_timeout = runner.read_timeout()
                status, message, code = upstream_error(error)
                self._record(
                    model_id,
                    body,
                    path,
                    source,
                    status,
                    upstream_error_body(path, status, message, code),
                    (time.perf_counter() - t0) * 1000,
                    endpoint,
                    method,
                    server=server,
                    source_url=source_url,
                )
                if error is not exc:
                    raise error from exc
                raise
            inferred = bool(response.extensions.get("basal.inference"))
            self._record(
                model_id,
                body,
                path,
                source,
                response.status_code,
                self._json(response),
                (time.perf_counter() - t0) * 1000,
                endpoint if inferred else None,
                method,
                inferred,
                server=server,
                source_url=source_url,
            )
            return response

    async def _arecord(self, *args, **kwargs):
        task = asyncio.create_task(asyncio.to_thread(self._record, *args, **kwargs))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def adecide(
        self, model_id, body, path="/v1/systemone", source="api", client=None, endpoint=None, method="POST"
    ):
        try:
            with self.lease(model_id) as runner, self.answering(model_id, source, runner):
                server = runner.server["name"] if isinstance(runner, ComparisonRunner) else None
                t0 = time.perf_counter()
                timeout = client.timeout if source == "benchmark" else None
                kwargs = {"timeout": timeout} if timeout is not None else {}
                response = await runner.adecide(client, strip_mcp_metadata(body), path, **kwargs)
        except httpx.HTTPError as exc:
            error = httpx.RequestError("Comparison server request failed") if server is not None else exc
            if isinstance(error, httpx.ReadTimeout):
                error.basal_read_timeout = getattr(error, "basal_read_timeout", runner.read_timeout())
            status, message, code = upstream_error(error)
            await self._arecord(
                model_id,
                body,
                path,
                source,
                status,
                upstream_error_body(path, status, message, code),
                (time.perf_counter() - t0) * 1000,
                endpoint,
                method,
                server=server,
            )
            if error is not exc:
                raise error from exc
            raise
        except asyncio.CancelledError as exc:
            if not exc.args or exc.args[0] != "client disconnected":
                raise
            await self._arecord(
                model_id,
                body,
                path,
                source,
                499,
                {"error": "client disconnected", "code": "CLIENT_DISCONNECTED"},
                (time.perf_counter() - t0) * 1000,
                endpoint,
                method,
                server=server,
            )
            raise
        inferred = bool(response.extensions.get("basal.inference"))
        await self._arecord(
            model_id,
            body,
            path,
            source,
            response.status_code,
            self._json(response),
            (time.perf_counter() - t0) * 1000,
            endpoint if inferred else None,
            method,
            inferred,
            server=server,
        )
        return response

    def shutdown(self):
        """Cancel the jobs, end their private children (a job reading from one fails through job.check()), wait up
        to JOB_SHUTDOWN_S for them, then unload every model. A calibration fitted inside basal-ui's own process cannot
        be interrupted: it is bounded by that wait, and its daemon thread ends with the process."""
        with self.lock:
            self.stopping = True
            self.decision_servers.clear()
            self.runners = {k: v for k, v in self.runners.items() if not isinstance(v, ComparisonRunner)}
            temporary = list(self.temporary)
        self.jobs.cancel_all()
        for kind in temporary:
            self.stop_temporary(kind)
        left = self.jobs.join(JOB_SHUTDOWN_S)
        if left:
            self.event("warn", f"shutdown: jobs still running: {', '.join(left)}")
        self.unload(forget=False)


class _Sink:
    def write(self, _text):
        pass

    def flush(self):
        pass


def _byte_counter():
    """A tqdm class for snapshot_download that prints nothing and keeps, as the class attribute `done`, the larger of
    its two aggregated byte bars: bytes received ("Downloading bytes", which Xet reports while chunks arrive) and
    bytes written ("Reconstructing", fed by every file, Xet or plain HTTP)."""
    from tqdm.auto import tqdm

    class Counter(tqdm):
        done = 0

        def __init__(self, *args, **kwargs):
            kwargs["file"] = _Sink()
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            out = super().update(n)
            if self.unit == "B" and str(self.desc).startswith(("Reconstructing", "Downloading bytes")):
                Counter.done = max(Counter.done, int(self.n))
            return out

    return Counter
