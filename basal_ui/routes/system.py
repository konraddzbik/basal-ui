"""System resource API routes."""

from fastapi import APIRouter, Body, HTTPException

from .. import memory
from .context import AppContext


def create_memory_router(context: AppContext):
    router = APIRouter()

    def memory_settings_response():
        current = context.hardware_fn()
        return {
            "settings": context.settings.memory_settings(),
            "hardware_budget_bytes": current.memory_bytes,
            "available_bytes": current.available_bytes,
        }

    @router.get("/api/memory/live")
    def live_memory():
        providers = memory.PROVIDERS if context.memory_providers is None else context.memory_providers
        return memory.snapshot(context.fleet, providers, context.hardware_fn)

    @router.get("/api/memory/history")
    def memory_history(range: str = "24h"):
        try:
            return context.stats.memory_history(range)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/api/memory")
    def get_memory():
        return memory_settings_response()

    @router.put("/api/memory")
    def put_memory(body: dict = Body(...)):
        try:
            with context.fleet.lock:
                context.settings.update_memory(body)
                context.fleet.refresh_idle_settings()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return memory_settings_response()

    return router
