"""MCP import and tool-shortlisting API routes."""

import anyio
from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from ..fetch import FetchError, explicit_loopback
from ..mcp_import import shortlist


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
            return JSONResponse(status_code=exc.status, content={"detail": str(exc), "code": code})

    @router.post("/api/tools/shortlist")
    def shortlist_tools(body: dict = Body(...)):
        try:
            return {"tools": shortlist(body.get("tools"), body.get("query"), body.get("k", 40))}
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc), "code": "mcp_invalid_request"})

    return router
