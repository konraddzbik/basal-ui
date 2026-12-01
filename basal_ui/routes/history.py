"""History, statistics, traffic, and logs API routes."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from .context import AppContext


def create_router(context: AppContext):
    router = APIRouter()
    app = router
    stats = context.stats
    history = context.history
    fleet = context.fleet

    @app.get("/api/stats")
    def get_stats():
        return stats.snapshot()

    @app.get("/api/traffic")
    def get_traffic(minutes: int = 15):
        if minutes not in (15, 60):
            raise HTTPException(400, "minutes must be 15 or 60")
        return stats.traffic_snapshot(minutes)

    @app.get("/api/traffic/history")
    def get_traffic_history(range: str = "24h"):
        try:
            return stats.traffic_history(range)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/stats")
    def reset_stats():
        stats.reset()
        return {"reset": "all"}

    @app.delete("/api/stats/{model_id:path}")
    def reset_model_stats(model_id: str):
        stats.reset(model_id)
        return {"reset": model_id}

    @app.get("/api/history")
    def get_history(
        model: str | None = None,
        source: str | None = None,
        q: str | None = None,
        limit: int = 100,
        before: str | None = None,
        after: str | None = None,
        order: str = "desc",
    ):
        if order not in ("asc", "desc"):
            raise HTTPException(400, "order must be asc or desc")
        items = history.list(
            model=model or None,
            source=source or None,
            q=q or None,
            limit=max(1, min(limit, 500)),
            before=before,
            after=after,
            order=order,
        )
        return {"items": items, "models": history.models()}

    @app.get("/api/history/{record_id}")
    def get_history_record(record_id: str, replay: bool = False):
        record = history.detail(record_id, replay=replay)
        if record is None:
            raise HTTPException(404, f"unknown history record {record_id!r}")
        return JSONResponse(record, headers={"Cache-Control": "no-store"})

    @app.delete("/api/history")
    def clear_history():
        return {"cleared": history.clear()}

    @app.get("/api/logs")
    def get_logs(source: str = "basal-ui", after: int = 0, generation: str | None = None):
        with fleet.lock:
            buffers = dict(fleet.logs)
            runners = dict(fleet.runners)
        if source not in buffers:
            raise HTTPException(404, f"unknown log source {source!r}")
        sources = [{"id": "basal-ui", "state": "ui"}]
        loaded = [key for key in runners if key in buffers]
        jobs = fleet.jobs.states()
        job_logs = [key for key in buffers if key.startswith("job:")]
        gone = [key for key in buffers if key != "basal-ui" and key not in runners and key not in job_logs]
        sources += [{"id": key, "state": runners[key].state} for key in loaded]
        sources += [
            {"id": key, "state": "running" if jobs.get(key[4:], {}).get("running") else "done"} for key in job_logs
        ]
        sources += [{"id": key, "state": "gone"} for key in gone]
        buffer = buffers[source]
        changed = generation is not None and generation != buffer.generation
        return {"sources": sources, "generation": buffer.generation, "lines": buffer.since(0 if changed else after)}

    return router
