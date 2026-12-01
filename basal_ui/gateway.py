"""basal-ui's API server: one port for every loaded model. Each request names its model (`"model"` in the body); the
gateway checks API keys and CORS, serves MCP, answers OpenAI Decisions requests, then forwards to that model's
private basal-serve and counts the decision in the statistics and the history."""

import asyncio
import json
import re
import socket
import threading
import time
from contextlib import AsyncExitStack, asynccontextmanager

import httpx

from .engine import feature
from .fleet import upstream_error

SYSTEMONE = ("/v1/systemone", "/v1/basal")
DECISIONS = ("/v1/decisions", "/decisions")
SNAPSHOT_KEYS = ("host", "port", "require_key", "cors_origins", "mcp")
MAX_BODY_BYTES = 256 * 1024**2  # a request with 8 media items of 20 MiB, base64-encoded, fits


def _label(value):
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _child_metrics(text, model, metadata):
    lines = []
    for line in text.splitlines():
        if line.startswith(("# HELP ", "# TYPE ")):
            parts = line.split(None, 3)
            if len(parts) < 3 or (parts[1], parts[2]) in metadata:
                continue
            metadata.add((parts[1], parts[2]))
            lines.append(line)
        elif line and not line.startswith("#"):
            match = re.fullmatch(r'([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(?:[^"}]|"(?:\\.|[^"\\])*")*\})?(\s+.+)', line)
            if not match:
                continue
            name, labels, value = match.groups()
            labels = labels[1:-1].strip() if labels else ""
            labels = ",".join(
                item.strip()
                for item in re.split(r',(?=(?:[^"\\]*(?:\\.|"(?:\\.|[^"\\])*"))*[^"\\]*$)', labels)
                if item.strip() and not re.match(r"\s*model\s*=", item)
            )
            lines.append(f'{name}{{{labels + "," if labels else ""}model="{_label(model)}"}}{value}')
    return lines


def _group_metrics(lines):
    types = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 4 and parts[:2] == ["#", "TYPE"]:
            types[parts[2]] = parts[3]
    families = {}
    for line in lines:
        if line.startswith(("# HELP ", "# TYPE ")):
            name = line.split(None, 3)[2]
            families.setdefault(name, ([], []))[0].append(line)
        else:
            name = re.split(r"[\s{]", line, maxsplit=1)[0]
            family = name
            for suffix in ("_bucket", "_sum", "_count"):
                kind = types.get(name[: -len(suffix)]) if name.endswith(suffix) else None
                if name not in types and (kind == "histogram" or (kind == "summary" and suffix != "_bucket")):
                    family = name[: -len(suffix)]
                    break
            families.setdefault(family, ([], []))[1].append(line)
    return [line for headers, samples in families.values() for line in (*headers, *samples)]


def _api_entries(fleet):
    return [entry for entry in fleet.model_entries() if (entry["entry"] or {}).get("kind") != "comparison"]


def build_app(fleet, stats, keys=None, cors_origins=(), mcp=False, host="127.0.0.1"):
    """The gateway's ASGI app. keys: basal_ui.auth.ApiKeys or None (no key required)."""
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    from starlette.requests import ClientDisconnect
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    from .app import _trusted_host_allowlist
    from .auth import protect, request_ids
    from .compat import openai_error

    allowed_hosts = ["*"] if host in ("0.0.0.0", "::") else {host, "127.0.0.1", "localhost", "::1"}
    client: dict = {}

    def api_loaded_ids():
        return [entry["id"] for entry in _api_entries(fleet)]

    def error(path, status, message, code):
        if path in DECISIONS:
            return openai_error(status, message, code)
        return JSONResponse({"error": message, "code": code}, status_code=status)

    def loaded_text(loaded):
        return ", ".join(loaded) or "none"

    async def forward(request):
        path = request.url.path
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            return error(path, 415, "Content-Type must be application/json", "UNSUPPORTED_MEDIA_TYPE")
        raw = bytearray()
        try:
            async for chunk in request.stream():
                raw += chunk
                if len(raw) > MAX_BODY_BYTES:
                    return error(
                        path, 413, f"request body exceeds {MAX_BODY_BYTES // 1024**2} MiB", "REQUEST_TOO_LARGE"
                    )
        except ClientDisconnect:
            return Response(status_code=499)
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            return error(path, 400, "malformed JSON", "INVALID_JSON")
        if not isinstance(body, dict):
            return error(path, 400, "request body must be a JSON object", "INVALID_JSON")
        loaded = api_loaded_ids()
        model = body.get("model")
        if not isinstance(model, str) or not model:
            return error(path, 400, f"model is required; loaded models: {loaded_text(loaded)}", "MODEL_REQUIRED")
        if model not in loaded:
            return error(
                path, 404, f"model '{model}' is not loaded; loaded models: {loaded_text(loaded)}", "MODEL_NOT_FOUND"
            )
        if path in SYSTEMONE:  # the child's own API has no model field; Decisions translation drops it itself
            body = {k: v for k, v in body.items() if k != "model"}
        upstream = "/v1/systemone" if path in SYSTEMONE else "/v1/decisions"
        decision = asyncio.create_task(
            fleet.adecide(model, body, path=upstream, source="api", client=client["http"], endpoint=path)
        )
        disconnected = asyncio.create_task(request.receive())
        try:
            done, _ = await asyncio.wait((decision, disconnected), return_when=asyncio.FIRST_COMPLETED)
            if disconnected in done and disconnected.result()["type"] == "http.disconnect" and not decision.done():
                decision.cancel("client disconnected")
                await asyncio.gather(decision, return_exceptions=True)
                return Response(status_code=499)
            r = await decision
        except (KeyError, RuntimeError) as exc:  # unloaded or restarted since the check above
            return error(path, 409, f"model '{model}' is not ready: {exc}", "MODEL_NOT_READY")
        except httpx.HTTPError as exc:
            return error(path, *upstream_error(exc))
        finally:
            disconnected.cancel()
            if not decision.done():
                decision.cancel()
            await asyncio.gather(disconnected, decision, return_exceptions=True)
        return Response(
            r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
            headers={"Retry-After": r.headers["Retry-After"]} if "Retry-After" in r.headers else {},
        )

    async def models(_):
        entries = _api_entries(fleet)
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": e["id"],
                        "object": "model",
                        "created": e["created"],
                        "owned_by": "basal",
                        **({"kind": "cascade"} if e["entry"] and e["entry"].get("kind") == "cascade" else {}),
                    }
                    for e in entries
                ],
                "models": [e["entry"] or {"name": e["id"]} for e in entries],
            }
        )

    async def health(_):
        return JSONResponse({"status": "ok", "models": api_loaded_ids()})

    def admin_refusal(request):
        record = request.scope.get("basal.api_key")
        if record is not None and not record.get("admin", False):
            return JSONResponse({"error": "admin key required", "code": "FORBIDDEN"}, status_code=403)
        return None

    async def keys_route(request):
        if (refusal := admin_refusal(request)) is not None:
            return refusal
        return JSONResponse({"keys": keys.usage() if keys else []})

    async def stats_route(request):
        if (refusal := admin_refusal(request)) is not None:
            return refusal
        return JSONResponse(await run_in_threadpool(api_stats))

    def api_stats():
        data = stats.snapshot()
        for section in ("models", "benchmarks"):
            data[section] = {key: value for key, value in data[section].items() if not key.startswith("comparison:")}
        return data

    async def metrics_route(request):
        if (refusal := admin_refusal(request)) is not None:
            return refusal
        counters = ("requests", "questions", "errors", "input_tokens")
        lines = [f"# TYPE basal_ui_{key}_total counter" for key in counters]
        lines.extend(("# TYPE basal_ui_latency_quantile_seconds gauge", "# TYPE basal_ui_latency_seconds_avg gauge"))
        snapshot = await run_in_threadpool(api_stats)
        for model, entry in snapshot["models"].items():
            label = f'model="{_label(model)}"'
            for key in counters:
                lines.append(f"basal_ui_{key}_total{{{label}}} {entry[key]}")
            for quantile, key in (("0.5", "p50_ms"), ("0.95", "p95_ms")):
                if entry[key] is not None:
                    lines.append(
                        f'basal_ui_latency_quantile_seconds{{{label},quantile="{quantile}"}} {entry[key] / 1000}'
                    )
            if entry["avg_latency_ms"] is not None:
                lines.append(f"basal_ui_latency_seconds_avg{{{label}}} {entry['avg_latency_ms'] / 1000}")
        lines.extend(f"# TYPE basal_ui_traffic_{key}_15m gauge" for key in ("requests", "errors"))
        traffic = await run_in_threadpool(stats.traffic_snapshot, 15)
        for entry in traffic["endpoints"]:
            labels = f'endpoint="{_label(entry["endpoint"])}",method="{_label(entry["method"])}"'
            for key in ("requests", "errors"):
                lines.append(f"basal_ui_traffic_{key}_15m{{{labels}}} {entry[key]}")
        loaded, children = await run_in_threadpool(fleet.metrics_snapshot)
        lines.extend(("# TYPE basal_ui_models_loaded gauge", f"basal_ui_models_loaded {loaded}"))
        metadata = {("TYPE", f"basal_ui_{key}_total") for key in counters}
        metadata.update(("TYPE", f"basal_ui_traffic_{key}_15m") for key in ("requests", "errors"))

        async def scrape(model, runner, generation, url):
            try:
                response = await asyncio.wait_for(client["http"].get(url + "/metrics", timeout=2), timeout=2)
                if response.status_code != 200 or not response.headers.get("content-type", "").lower().startswith(
                    "text/"
                ):
                    return None
                if await run_in_threadpool(fleet.metrics_current, model, runner, generation, url):
                    return model, response.text
            except (httpx.HTTPError, asyncio.TimeoutError):
                pass
            return None

        for result in await asyncio.gather(*(scrape(*child) for child in children)):
            if result:
                lines.extend(_child_metrics(result[1], result[0], metadata))
        return Response(
            "\n".join(_group_metrics(lines)) + "\n",
            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
        )

    mcp_routes, mcp_run = [], None
    if mcp:
        from types import SimpleNamespace

        from basal.mcp_server import http

        async def mcp_decide(body):
            loaded = api_loaded_ids()
            # the tools' `model` argument (engine 2.5.0, list_models names the ids), else the first loaded model
            model = body.pop("model", None) or (loaded[0] if loaded else None)
            if model not in loaded:
                raise ValueError(f"model '{model}' is not loaded; loaded models: {loaded_text(loaded)}")
            try:
                r = await fleet.adecide(
                    model, body, source="mcp", client=client["http"], endpoint="/mcp", method="CALL"
                )
            except httpx.HTTPError as exc:
                status, message, code = upstream_error(exc)
                raise ValueError(f"basal server {status} {code}: {message}") from exc
            if r.status_code != 200:
                try:
                    message = r.json()["error"]
                except Exception:  # noqa: BLE001
                    message = r.text
                raise ValueError(f"basal server {r.status_code}: {message}")
            return r.json()

        server = SimpleNamespace(decide=mcp_decide, name="basal-ui")
        mcp_routes, mcp_run = http(server, host, **({"models": api_loaded_ids} if feature("mcp_models") else {}))

    @asynccontextmanager
    async def lifespan(_app):
        async with AsyncExitStack() as stack:
            client["http"] = await stack.enter_async_context(httpx.AsyncClient(timeout=120, trust_env=False))
            if mcp_run:
                await stack.enter_async_context(mcp_run())
            yield

    app = Starlette(
        routes=[
            *[Route(p, forward, methods=["POST"]) for p in SYSTEMONE + DECISIONS],
            Route("/v1/models", models),
            Route("/health", health),
            Route("/v1/keys", keys_route),
            Route("/v1/stats", stats_route),
            Route("/metrics", metrics_route),
            *mcp_routes,
        ],
        lifespan=lifespan,
    )
    return request_ids(
        TrustedHostMiddleware(protect(app, keys, cors_origins), allowed_hosts=_trusted_host_allowlist(allowed_hosts))
    )


class Gateway:
    """Runs build_app with uvicorn in a daemon thread on the configured host and port while serving is enabled."""

    def __init__(self, fleet, settings_mod, stats, key_file_owner=None):
        self.fleet, self.settings_mod, self.stats = fleet, settings_mod, stats
        self.lock = threading.RLock()
        self.server = self.thread = self.snapshot = self.keys = None
        self.error = None
        if key_file_owner is None:
            owner_factory = getattr(settings_mod, "key_file_owner", None)
            key_file_owner = owner_factory() if callable(owner_factory) else None
        self.key_file_owner = key_file_owner

    def start(self):
        import uvicorn

        from .auth import ApiKeys

        with self.lock:
            if self.server is not None:
                if self.thread.is_alive():
                    return self.status()
                self.server = self.thread = self.snapshot = self.keys = None  # exited after a timed-out stop
            config = self.settings_mod.serve_settings()
            self.error = None
            if not config["enabled"]:
                return self.status()
            host, port = config["host"], config["port"]
            try:
                addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except OSError:
                addresses = []
            for family, socktype, proto, _, address in addresses:
                try:
                    with socket.socket(family, socktype, proto) as s:
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        s.bind(address)
                    break
                except OSError:
                    continue
            else:
                self.error = f"port {port} on {host} is in use"
                self.fleet.event("error", f"API server: {self.error}")
                return self.status()
            if config["mcp"]:
                from basal.mcp_server import available

                missing = available()
                if missing:
                    self.error = missing
                    self.fleet.event("error", f"API server: {missing}")
                    return self.status()
            keys = None
            if config["require_key"]:
                if self.key_file_owner is None:
                    keys = ApiKeys(self.settings_mod.keys_file(self.fleet.internal_sha256()))
                else:
                    keys = ApiKeys(self.settings_mod.keys_file(self.fleet.internal_sha256(), owner=self.key_file_owner))
            app = build_app(self.fleet, self.stats, keys, config["cors_origins"], config["mcp"], host)
            server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
            thread = threading.Thread(target=server.run, name="basal-ui-gateway", daemon=True)
            thread.start()
            deadline = time.monotonic() + 10
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.02)
            if not server.started:
                server.should_exit = True
                thread.join(timeout=5)
                self.error = f"the API server did not start on {host}:{port}"
                self.fleet.event("error", f"API server: {self.error}")
                return self.status()
            self.server, self.thread, self.keys = server, thread, keys
            self.snapshot = {k: config[k] for k in SNAPSHOT_KEYS}
            self.fleet.event("info", f"API server listening on {host}:{port}")
            return self.status()

    def stop(self):
        with self.lock:
            server, thread = self.server, self.thread
            if server is None:
                return True
            server.should_exit = True
            thread.join(timeout=5)
            if thread.is_alive():  # a long decision keeps the old server alive: the port is not free yet
                self.error = "the API server is still finishing a request; try again in a moment"
                self.fleet.event("warn", f"API server: {self.error}")
                return False
            self.server = self.thread = self.snapshot = self.keys = None
        self.fleet.event("info", "API server stopped")
        return True

    def restart(self):
        with self.lock:
            if not self.stop():
                return self.status()
            return self.start()

    def status(self):
        with self.lock:
            if self.thread is not None and not self.thread.is_alive():
                self.server = self.thread = self.snapshot = self.keys = None
            config = self.settings_mod.serve_settings()
            snapshot = self.snapshot
            if snapshot is None and self.error is None and not config["enabled"]:
                return None
            current = {k: config[k] for k in SNAPSHOT_KEYS}
            shown = snapshot or current
            host = shown["host"]
            url_host = host if host != "0.0.0.0" else self.fleet.lan_ip() or "127.0.0.1"
            if ":" in url_host:
                url_host = f"[{url_host}]"
            return {
                "running": snapshot is not None,
                "url": f"http://{url_host}:{shown['port']}" if snapshot else None,
                "host": host,
                "port": shown["port"],
                "require_key": shown["require_key"],
                "mcp": shown["mcp"],
                "mcp_models": feature("mcp_models"),  # MCP tools take `model` and offer list_models (engine 2.5.0)
                "models": [entry["id"] for entry in _api_entries(self.fleet)],
                "restart_required": (snapshot != current) if config["enabled"] else snapshot is not None,
                "error": self.error,
            }

    def key_usage(self) -> dict:
        keys = self.keys
        return {item["name"]: item["last_used"] for item in keys.usage()} if keys else {}
