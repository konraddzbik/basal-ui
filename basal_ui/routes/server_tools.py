"""MCP import and tool-shortlisting API routes."""

import anyio
from fastapi import APIRouter, Body, Request

from ..fetch import FetchError, explicit_loopback
from ..mcp_import import shortlist
from ..errors import CodedError


def create_router(mcp_importer):
    router = APIRouter()

    @router.post("/api/mcp/tools")
    def import_mcp_tools(request: Request, body: dict = Body(...)):
        peer = request.client
        body = {**body, "allow_loopback": peer is not None and explicit_loopback(peer.host)}
        try:
            return anyio.from_thread.run(mcp_importer.run, body, request)
        except FetchError as exc:
            code = f"mcp_{exc.code}" if exc.code.startswith("fetch_") else exc.code
            raise CodedError(exc.status, code, str(exc)) from exc

    @router.post("/api/tools/shortlist")
    def shortlist_tools(body: dict = Body(...)):
        try:
            return {"tools": shortlist(body.get("tools"), body.get("query"), body.get("k", 40))}
        except ValueError as exc:
            raise CodedError(400, "mcp_invalid_request", str(exc)) from exc

    return router
