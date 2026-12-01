"""The Inspect view: basal-viz's Explainer for one downloaded model, loaded into basal-ui's own process (the page reads
every layer of the PyTorch model) and served at /viz by inspect_app: basal-viz's routes with basal-ui's copy of its
page (static/viz.html: relative API paths for the /viz mount, requests posted from the Playground)."""

import asyncio
import contextlib
import gc
import json
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from basal.facts import inject as inject_facts
from basal.server import http_status
from basal.viz import Explainer, compare_served

from .engine import feature
from .jobs import Cancelled

VIZ_PAGE = Path(__file__).parent / "static" / "viz.html"


def explained(body):
    """The request basal-viz explains: with "facts": "auto" its state carries the computed facts, as basal-serve reads
    it (basal-viz 2.4.1 explains the state without them; 2.5.0 injects them itself, so the request goes with "off")."""
    if not isinstance(body, dict) or body.get("facts") != "auto":
        return body
    state = body.get("state")
    return {
        **body,
        "state": inject_facts(state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)),
        "facts": "off",
    }


def inspect_app(explainer_fn, examples_fn, lifespan=None):
    """basal-viz's page and API (/, /api/info, /api/examples, /api/explain, as basal-viz's main builds them).
    explainer_fn() is the Explainer in use; RuntimeError when there is none yet: 503 on info and explain."""
    from starlette.applications import Starlette
    from starlette.responses import FileResponse, JSONResponse
    from starlette.routing import Route

    def current():
        try:
            return explainer_fn(), None
        except RuntimeError as e:
            return None, JSONResponse({"error": str(e)}, status_code=503)

    async def info(_):
        ex, unavailable = current()
        return unavailable or JSONResponse(ex.info)

    async def explain(request):
        ex, unavailable = current()
        if unavailable:
            return unavailable
        generation = ex._generation
        session = ex._session
        explanation = stop_waiter = decision = None
        started = False
        try:
            body = await request.json()
            async with ex._explain_lock:
                with ex._inspector.lock:
                    if session["stopped"].is_set() or generation != ex._inspector.gen:
                        return JSONResponse({"error": "inspection session stopped"}, status_code=409)
                    session["inflight"] += 1
                    ex._inspector.explain_requests += 1
                    started = True
                loop = asyncio.get_running_loop()
                explanation = asyncio.ensure_future(loop.run_in_executor(None, ex.explain, explained(body)))
                stop_waiter = asyncio.create_task(session["stopped"].wait())
                done, _ = await asyncio.wait((explanation, stop_waiter), return_when=asyncio.FIRST_COMPLETED)
                if stop_waiter in done:
                    return JSONResponse({"error": "inspection session stopped"}, status_code=409)
                res = explanation.result()
                decision = asyncio.create_task(ex.srv.decide(body))
                done, _ = await asyncio.wait((decision, stop_waiter), return_when=asyncio.FIRST_COMPLETED)
                if stop_waiter in done:
                    return JSONResponse({"error": "inspection session stopped"}, status_code=409)
                served = decision.result()
            if session["stopped"].is_set() or generation != ex._inspector.gen:
                return JSONResponse({"error": "inspection session stopped"}, status_code=409)
            return JSONResponse(compare_served(res, served))
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=http_status(e))
        finally:
            if stop_waiter is not None:
                stop_waiter.cancel()
            pending = []
            if explanation is not None and not explanation.done():
                pending.append(explanation)
            if decision is not None and not decision.done():
                pending.append(decision)
            if pending:
                remaining = len(pending)

                def drained(task):
                    nonlocal remaining
                    with contextlib.suppress(BaseException):
                        task.result()
                    remaining -= 1
                    if remaining == 0:
                        ex._inspector._finish_explain(session)

                for task in pending:
                    task.add_done_callback(drained)
            elif started:
                ex._inspector._finish_explain(session)

    return Starlette(
        routes=[
            Route("/", lambda _: FileResponse(VIZ_PAGE)),
            Route("/api/info", info),
            Route("/api/examples", lambda _: JSONResponse(examples_fn())),
            Route("/api/explain", explain, methods=["POST"]),
        ],
        lifespan=lifespan,
    )


NOT_INSPECTABLE = (
    "basal-viz reads the bf16 PyTorch weights of basal-1.0, basal-1.5, basal-2.0 and basal-omni, and the MLX ports of "
    "basal-1.0, basal-1.5 and basal-2.0 on Apple Silicon; download one of those variants"
)
OMNI_NEEDS_ENGINE = (
    "Gemma 4 basal-omni needs an engine whose basal-viz reads it (proposed upstream: "
    "rkinas/basal#75); this engine's basal-viz reads basal-1.0, basal-1.5 and basal-2.0"
)
MLX_NEEDS_ENGINE = (
    "basal-viz reads MLX ports from basal engine 2.5.0 on (--mode mlx); this engine's basal-viz reads bf16 PyTorch "
    "weights"
)
MLX_NEEDS_MAC = "basal-viz reads MLX ports on Apple Silicon with basal[mlx]"
ATTACHED_NOT_INSPECTABLE = "attached models cannot be inspected"


LLAMA_FAMILIES = ("basal-1.0", "basal-1.5", "basal-2.0")  # basal/viz.py: MLX modes read Llama-architecture layers


def inspectable(variant, hw) -> str | None:
    """None when basal-viz can read the variant on this machine, else why not: bf16 PyTorch weights (Gemma 4
    basal-omni only with an engine whose basal-viz reads it), MLX ports of the Llama families on Apple Silicon with an
    engine whose basal-viz has the MLX modes (2.5.0); never the recurrent basal-omni-pico or other ports."""
    if variant.family == "attached":
        return ATTACHED_NOT_INSPECTABLE
    if variant.recurrent:
        return NOT_INSPECTABLE
    if variant.port.startswith("MLX"):
        if variant.experimental or variant.family not in LLAMA_FAMILIES:
            return NOT_INSPECTABLE
        if not feature("viz_mlx"):
            return MLX_NEEDS_ENGINE
        if hw.platform != "apple" or "mlx" not in hw.engines:
            return MLX_NEEDS_MAC
        return None
    if variant.port != "bf16":
        return NOT_INSPECTABLE
    if variant.experimental and not variant.family.startswith("basal-omni"):
        return NOT_INSPECTABLE
    if variant.experimental and not feature("viz_gemma4"):
        return OMNI_NEEDS_ENGINE
    return None


def device(hw) -> str:
    return "mps" if hw.platform == "apple" else "cuda" if hw.platform == "cuda" else "cpu"


class Inspector:
    """At most one Explainer; its basal-serve batching loop (Server.worker) runs on basal-ui's event loop, which the
    page's /viz/api/explain awaits on."""

    def __init__(self):
        self.ex, self.model, self.state_name, self.error, self.calibration = None, None, "idle", None, None
        self.loop, self.worker, self.gen = None, None, 0
        self.lock = threading.RLock()
        self.worker_done = threading.Event()
        self.worker_done.set()
        self.ex_generation = None
        self.session = None
        self.explain_requests = 0
        self.workers_active = 0
        self.forward_requests = 0
        self.free_after_explains = False

    def bind(self, loop):
        """The event loop of basal-ui's HTTP server (captured at start-up)."""
        self.loop = loop

    def explainer(self):
        with self.lock:
            if self.ex is None or self.state_name != "ready":
                raise RuntimeError("no model is being inspected: start one in basal-ui's Inspect view")
            return self.ex

    def start(self, job, variant, local_dir, hw, calibration=None, orders=None, on_exit=None):
        """Load the Explainer and run its batching loop on the UI event loop."""
        self.stop()
        with self.lock:
            if job.cancel.is_set():
                raise Cancelled()
            gen = self.gen
            self.model, self.state_name, self.error = variant.id, "loading", None
        job.progress("loading model")
        mlx = variant.port.startswith("MLX")  # basal-viz --mode mlx: the MLX engine's layers, on the Mac's GPU
        try:
            with self.lock:
                if gen != self.gen or job.cancel.is_set():
                    if gen == self.gen:
                        self.ex, self.worker, self.ex_generation, self.session = None, None, None, None
                        self.model, self.state_name, self.error, self.calibration = None, "idle", None, None
                    raise Cancelled()
            ex = Explainer(
                SimpleNamespace(
                    model=str(local_dir),
                    mode="mlx" if mlx else None,
                    dtype="bfloat16",
                    device=None if mlx else device(hw),
                    orders=orders,
                    calibration=calibration,
                )
            )
        except Cancelled:
            self._free_engine_memory_if_idle()
            raise
        except BaseException as exc:
            with self.lock:
                if gen == self.gen:
                    self.state_name, self.error = "error", str(exc)
            raise

        async def start_worker():
            with self.lock:
                if gen != self.gen or job.cancel.is_set():
                    if gen == self.gen:
                        self.model, self.state_name, self.error, self.calibration = None, "idle", None, None
                    return False
                ex.name = ex.info["model"] = variant.id
                ex._explain_lock = asyncio.Lock()
                ex._generation = gen
                session = {
                    "stopped": asyncio.Event(),
                    "inflight": 0,
                    "forwards": 0,
                    "forwards_done": threading.Event(),
                    "exited": False,
                    "released": False,
                    "idle": threading.Event(),  # set once the session exited and nothing is in flight
                }
                session["forwards_done"].set()
                session["on_exit"] = on_exit
                ex._session = session
                ex._inspector = self
                forward = getattr(ex.srv, "forward", None)
                if forward is not None:

                    def tracked_forward(*args, **kwargs):
                        with self.lock:
                            session["forwards"] += 1
                            self.forward_requests += 1
                            session["forwards_done"].clear()

                        async def run_forward():
                            try:
                                return await forward(*args, **kwargs)
                            finally:
                                self._finish_forward(session)

                        return run_forward()

                    ex.srv.forward = tracked_forward
                completion = threading.Event()

                def finished(task):
                    try:
                        try:
                            exc = task.exception()
                        except asyncio.CancelledError:
                            exc = None
                        session["stopped"].set()
                        with self.lock:
                            self.workers_active -= 1
                            current = gen == self.gen
                            if current:
                                self.ex, self.worker, self.ex_generation, self.session = None, None, None, None
                                self.model = None
                                self.state_name = "error" if exc is not None else "idle"
                                self.error = str(exc) if exc is not None else None
                                self.calibration = None
                                if exc is not None:
                                    self.free_after_explains = True
                        self._retire_session(session)
                    finally:
                        completion.set()

                self.worker_done = completion
                self.worker = self.loop.create_task(ex.srv.worker())
                self.workers_active += 1
                self.worker.add_done_callback(finished)
                self.ex = ex
                self.ex_generation = gen
                self.session = session
                self.model, self.state_name, self.error, self.calibration = variant.id, "ready", None, calibration
                return True

        startup = None
        try:
            with self.lock:
                if gen != self.gen or job.cancel.is_set():
                    raise Cancelled()
                startup = start_worker()
            try:
                future = asyncio.run_coroutine_threadsafe(startup, self.loop)
            except BaseException:
                startup.close()
                raise
            if not future.result():
                raise Cancelled()
        except BaseException:
            with self.lock:
                if gen == self.gen and self.state_name == "loading":
                    self.ex, self.worker, self.ex_generation, self.session = None, None, None, None
                    self.model, self.state_name, self.error, self.calibration = None, "idle", None, None
            del ex
            self._free_engine_memory_if_idle()
            raise
        return {"model": variant.id, "info": ex.info}

    def _finish_forward(self, session):
        with self.lock:
            session["forwards"] -= 1
            self.forward_requests -= 1
            if session["forwards"] == 0:
                session["forwards_done"].set()
            should_release = (
                session["exited"] and session["inflight"] == 0 and not session["forwards"] and not session["released"]
            )
            if should_release:
                session["released"] = True
                session["idle"].set()
            free_memory = (
                self.explain_requests == 0
                and self.forward_requests == 0
                and self.workers_active == 0
                and self.free_after_explains
            )
            if free_memory:
                self.free_after_explains = False
        self._cleanup_and_release(session, should_release, free_memory)

    def _finish_explain(self, session):
        with self.lock:
            session["inflight"] -= 1
            self.explain_requests -= 1
            should_release = (
                session["exited"] and session["inflight"] == 0 and session["forwards"] == 0 and not session["released"]
            )
            if should_release:
                session["released"] = True
                session["idle"].set()
            free_memory = (
                self.explain_requests == 0
                and self.forward_requests == 0
                and self.workers_active == 0
                and self.free_after_explains
            )
            if free_memory:
                self.free_after_explains = False
        self._cleanup_and_release(session, should_release, free_memory)

    def _free_engine_memory_if_idle(self):
        with self.lock:
            if self.explain_requests or self.forward_requests or self.workers_active:
                self.free_after_explains = True
                return
            self.free_after_explains = False
        self._best_effort_free()

    def _cleanup_and_release(self, session, should_release, free_memory):
        try:
            if free_memory:
                self._best_effort_free()
        finally:
            if should_release and session["on_exit"] is not None:
                session["on_exit"]()

    @staticmethod
    def _best_effort_free():
        try:
            gc.collect()
            Inspector._free_engine_memory()
        except Exception:
            logging.getLogger(__name__).exception("inspection cache cleanup failed")

    def _retire_session(self, session):
        with self.lock:
            session["exited"] = True
            should_release = session["inflight"] == 0 and session["forwards"] == 0 and not session["released"]
            if should_release:
                session["released"] = True
                session["idle"].set()
            free_memory = (
                self.explain_requests == 0
                and self.forward_requests == 0
                and self.workers_active == 0
                and self.free_after_explains
            )
            if free_memory:
                self.free_after_explains = False
        self._cleanup_and_release(session, should_release, free_memory)

    @staticmethod
    def _free_engine_memory():
        try:
            from .hardware import free_engine_memory

            free_engine_memory()
        except ImportError:
            pass

    def stop(self, timeout=5, *, drain=False):
        """Stop the current session, waiting (bounded) for its worker to exit and its Engine forwards to finish; with
        `drain`, also for its explain requests, returning whether everything drained in time."""
        deadline = time.monotonic() + timeout
        with self.lock:
            self.gen += 1
            was_loading = self.state_name == "loading"
            worker, self.worker = self.worker, None
            done = self.worker_done
            session, self.session = self.session, None
            self.free_after_explains = True
            if session is not None and self.loop is not None:
                self.loop.call_soon_threadsafe(session["stopped"].set)
            if self.ex is not None:
                self.ex._generation = -1
            self.ex, self.model, self.state_name, self.error, self.calibration = None, None, "idle", None, None
            self.ex_generation = None
            if worker is not None:
                self.loop.call_soon_threadsafe(worker.cancel)
        exited = worker is None or done.wait(timeout=max(0, deadline - time.monotonic()))
        if session is not None:
            session["forwards_done"].wait(timeout=max(0, deadline - time.monotonic()))
        if drain:
            drained = session is None or session["idle"].wait(timeout=max(0, deadline - time.monotonic()))
            if exited and drained and not was_loading:
                self._free_engine_memory_if_idle()
            return bool(exited and drained)
        if exited and not was_loading and session is None:
            self._free_engine_memory_if_idle()
        return None

    def state(self) -> dict:
        """What the Playground's handoff compares with the served model: the engine, option orders and calibration."""
        with self.lock:
            out = {"model": self.model, "state": self.state_name, "error": self.error}
            if self.ex is not None and self.state_name == "ready":
                info = self.ex.info
                out.update(
                    mode=info["mode"],
                    device=info["device"],
                    orders=info["orders"],
                    calibration=self.calibration,
                    temperatures=info["temperatures"],
                    temperature_per_bucket=info["temperature_per_bucket"],
                )
            return out
