"""Decision server, API server, Cascade, and Decision routes."""

import ipaddress
from functools import partial
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import Response

from ..errors import CodedError
from ..fleet import CascadeMemberNotLoaded, upstream_error
from ._shared import all_variants as shared_all_variants
from ._shared import full_status as shared_full_status
from ._shared import require_router as shared_require_router
from .context import AppContext


def create_router(context: AppContext):
    router = APIRouter()
    app = router
    fleet = context.fleet
    settings_mod = context.settings
    gateway = context.gateway
    key_file_owner = context.key_file_owner
    full_status = partial(shared_full_status, context)
    all_variants = partial(shared_all_variants, context)
    require_router = partial(shared_require_router, context)
    decision_server_lock = context.decision_server_lock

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
                        400,
                        {
                            "code": "CONSENT_REQUIRED",
                            "detail": f"Consent is required to send requests to {host}",
                        },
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
            from ..fleet import READ_TIMEOUT_S

            status, message, code = upstream_error(exc)
            raise CodedError(
                status,
                code,
                message,
                **(
                    {"params": {"seconds": getattr(exc, "basal_read_timeout", READ_TIMEOUT_S)}}
                    if code == "UPSTREAM_TIMEOUT"
                    else {}
                ),
            ) from exc
        return Response(
            r.content,
            status_code=r.status_code,
            headers={k: r.headers[k] for k in ("x-request-id", "x-typesafe-request-id") if k in r.headers},
            media_type=r.headers.get("content-type", "application/json"),
        )

    return router
