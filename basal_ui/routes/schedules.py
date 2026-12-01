"""Scheduled Batch API routes."""

from functools import partial

from fastapi import APIRouter, Body, HTTPException

from ..schedules import SchedulerBusy
from ._shared import schedule_definition as shared_schedule_definition
from .context import AppContext


def create_router(context: AppContext):
    router = APIRouter()
    app = router
    schedules = context.schedules
    validate = context.validate_schedule
    schedule_definition = partial(shared_schedule_definition, context)

    @app.get("/api/schedules")
    def list_schedules():
        return {"schedules": schedules.list()}

    @app.post("/api/schedules", status_code=201)
    def create_schedule(body: dict = Body(...)):
        try:
            return schedules.create(schedule_definition(body))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.put("/api/schedules/{schedule_id}")
    def update_schedule(schedule_id: str, body: dict = Body(...)):
        try:
            validator = validate if set(body) <= {"paused", "paused_reason"} else schedule_definition
            return schedules.update(schedule_id, body, validator)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/schedules/{schedule_id}")
    def delete_schedule(schedule_id: str):
        try:
            schedules.delete(schedule_id)
            return {"deleted": schedule_id}
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc

    @app.post("/api/schedules/{schedule_id}/pause")
    def pause_schedule(schedule_id: str):
        try:
            return schedules.update(schedule_id, {"paused": True}, validate)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc

    @app.post("/api/schedules/{schedule_id}/resume")
    def resume_schedule(schedule_id: str):
        try:
            return schedules.update(schedule_id, {"paused": False, "paused_reason": None}, validate)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc

    @app.post("/api/schedules/{schedule_id}/run")
    def run_schedule(schedule_id: str):
        try:
            return schedules.run_now(schedule_id)
        except SchedulerBusy as exc:
            raise HTTPException(409, {"code": "schedule_owned", "detail": str(exc)}) from exc
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/schedules/{schedule_id}/preview")
    def preview_schedule(schedule_id: str):
        try:
            return schedules.preview(schedule_id)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/schedules/{schedule_id}/runs")
    def schedule_runs(schedule_id: str, cursor: int = 0):
        if cursor < 0:
            raise HTTPException(400, "cursor must be non-negative")
        try:
            return schedules.runs(schedule_id, cursor)
        except KeyError as exc:
            raise HTTPException(404, "schedule not found") from exc

    return router
