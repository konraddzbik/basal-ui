"""Measurements of one model from basal-ui: the benchmark preset (latency, throughput and accuracy over the bundled
examples or a custom JSONL set, docs/BENCHMARK_SETS.md), configurable load tests and determinism checks (basal-loadtest
against the model's basal-serve) and engine-mode comparisons (basal-bench); the engine's tools run as subprocesses."""

import asyncio
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import httpx
from basal.bench import DEFAULT_QUESTIONS
from basal.loadtest import body

from . import engine
from . import options as load_options
from .engine import bench_flags
from .jobs import Cancelled, run_tool

MIN_ITEMS = 10
WARMUP = 5


def load_items(paths) -> list[dict]:
    """Simple-format items {"state", "question", "options", "gold"?} of each file, in file order, tagged with the
    file's stem; ValueError names a malformed line."""
    items = []
    for path in paths:
        path = Path(path)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: not JSON ({exc})") from exc
            if not (
                isinstance(item, dict)
                and isinstance(item.get("options"), list)
                and len(item["options"]) >= 2
                and isinstance(item.get("state"), (str, dict))
                and isinstance(item.get("question"), str)
            ):
                raise ValueError(f'{path}:{number}: expected {{"state", "question", "options" (2 or more)}}')
            gold = item.get("gold")
            if "gold" in item and not (
                isinstance(gold, int) and not isinstance(gold, bool) and 0 <= gold < len(item["options"])
            ):
                raise ValueError(f"{path}:{number}: gold must index options")
            items.append({**item, "_file": path.stem})
    return items


def resolve_set(spec) -> tuple[str, list[str]]:
    """ "bundled" or a path to a .jsonl file or a directory of them -> (label, files); ValueError says why not."""
    if spec in (None, "", "bundled"):
        return "bundled", list(DEFAULT_QUESTIONS)
    if not isinstance(spec, str):
        raise ValueError('set must be "bundled" or a path')
    path = Path(spec).expanduser()
    if not path.exists():
        raise ValueError(f"{path} does not exist")
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"{path} contains no .jsonl files")
    try:
        items = load_items(files)
    except OSError as exc:
        raise ValueError(f"cannot read {exc.filename}: {exc.strerror}") from exc
    if len(items) < MIN_ITEMS:
        raise ValueError(
            f"{path}: {len(items)} items with state, question and options; a benchmark set needs at "
            f"least {MIN_ITEMS} (docs/BENCHMARK_SETS.md)"
        )
    return str(path), [str(f) for f in files]


def _correct(item, response_json):
    """None without gold or an answer, else whether the most probable option is the gold one."""
    gold = item.get("gold")
    if not isinstance(gold, int) or isinstance(gold, bool):
        return None
    try:
        probabilities = response_json["answers"]["q0"]["probabilities"]
        return max(probabilities, key=probabilities.get) == f"option_{gold + 1}"
    except (KeyError, TypeError, ValueError):
        return None


async def run_benchmark(fleet, model_id, paths, label, job, n_seq=30, n_conc=120, concurrency=8) -> dict:
    """Warm-up, n_seq sequential requests (latency), n_conc at `concurrency` (throughput); every first answer to an
    item with `gold` is scored. Requests go through fleet.adecide with source "benchmark": not counted in the
    statistics or the history. Progress and cancellation through the job (basal_ui/jobs.py)."""
    items = load_items(paths)
    if not items:
        raise ValueError(f"{label}: no items")
    n = WARMUP + n_seq + n_conc
    order = [i % len(items) for i in range(n)]  # small sets are reused
    scored: dict[int, bool] = {}
    error_statuses = {}
    progress = job.progress

    def check():
        if job.cancel.is_set():
            raise Cancelled()

    def score(index, response):
        if index in scored or response.status_code != 200:
            return
        result = _correct(items[index], response.json())
        if result is not None:
            scored[index] = result

    async with httpx.AsyncClient(timeout=300) as client:

        async def ask(index):
            check()
            t0 = time.perf_counter()
            response = await fleet.adecide(model_id, body(items[index]), source="benchmark", client=client)
            if response.status_code >= 400:
                key = str(response.status_code)
                error_statuses[key] = error_statuses.get(key, 0) + 1
                if error_statuses[key] == 1:
                    job.log.append(
                        f"HTTP {key}: {response.text[:1000]} [request {response.headers.get('x-request-id', 'unavailable')}]"
                    )
            return time.perf_counter() - t0, response

        for done, index in enumerate(order[:WARMUP]):
            progress("warm-up", done, WARMUP)
            _, response = await ask(index)
            response.raise_for_status()
            score(index, response)
        latencies = []
        for done, index in enumerate(order[WARMUP : WARMUP + n_seq]):
            progress("sequential", done, n_seq)
            seconds, response = await ask(index)
            response.raise_for_status()
            latencies.append(seconds * 1000)
            score(index, response)
        semaphore = asyncio.Semaphore(concurrency)
        finished = 0

        async def one(index):
            nonlocal finished
            async with semaphore:
                try:
                    _, response = await ask(index)
                except httpx.HTTPError:
                    return None
                finished += 1
                progress("concurrent", finished, n_conc)
                return index, response

        progress("concurrent", 0, n_conc)
        t0 = time.perf_counter()
        tasks = [asyncio.create_task(one(i)) for i in order[WARMUP + n_seq :]]

        async def watch_cancel():
            while not job.cancel.is_set():
                await asyncio.sleep(0.05)

        watcher = asyncio.create_task(watch_cancel())
        results_task = None
        try:
            results_task = asyncio.gather(*tasks)
            done, _ = await asyncio.wait((results_task, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                raise Cancelled()
            results = results_task.result()
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if results_task is not None:
                await asyncio.gather(results_task, return_exceptions=True)
            raise
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        wall = time.perf_counter() - t0
    check()  # a cancel during the last in-flight requests must not store a result
    ok, tokens = 0, 0
    for result in results:
        if result is None or result[1].status_code != 200:
            continue
        index, response = result
        ok += 1
        usage = response.json().get("usage") or {}
        tokens += usage.get("input_tokens", 0) or 0
        score(index, response)
    latencies.sort()
    by_file: dict[str, list[bool]] = {}
    for index, correct in scored.items():
        by_file.setdefault(items[index]["_file"], []).append(correct)
    values = list(scored.values())
    return {
        "model": model_id,
        "set": label,
        "items": len(items),
        "when": time.time(),
        "p50_ms": statistics.median(latencies) if latencies else None,
        "p95_ms": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else None,
        "mean_ms": statistics.fmean(latencies) if latencies else None,
        "decisions_per_s": ok / wall if wall else None,
        "questions_per_s": ok / wall if wall else None,
        "input_tokens_per_s": tokens / wall if wall else None,
        "errors": len(results) - ok,
        "error_statuses": error_statuses,
        "accuracy": {
            "overall": sum(values) / len(values) if values else None,
            "by_file": {stem: sum(v) / len(v) for stem, v in sorted(by_file.items())},
        },
    }


def benchmark_job(job, fleet, model_id, paths, label):
    """The benchmark job's target: run it, keep the result in the statistics file (last BENCHMARKS per model)."""
    result = asyncio.run(run_benchmark(fleet, model_id, paths, label, job))
    if fleet.stats is not None:
        fleet.stats.add_benchmark(model_id, result)
    return result


LOADTEST_DEFAULTS = {
    "synthetic": None,
    "long_frac": 0.0,
    "seed": 0,
    "questions_per_request": 1,
    "n_seq": 200,
    "n_conc": 1000,
    "concurrency": 32,
    "early_exit": None,
    "determinism": 0,
}


def _int(params, key, lo, hi=None):
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < lo or (hi is not None and value > hi):
        raise ValueError(f"{key} must be an integer" + (f" between {lo} and {hi}" if hi is not None else f" >= {lo}"))
    return value


def loadtest_params(params, kind, early_exit_levels) -> dict:
    """The parameters of a load test or determinism check merged over LOADTEST_DEFAULTS; ValueError names the bad one."""
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    unknown = set(params) - set(LOADTEST_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown parameter: {sorted(unknown)[0]}")
    p = {**LOADTEST_DEFAULTS, **params}
    for key in ("n_seq", "n_conc", "concurrency"):
        _int(p, key, 1)
    _int(p, "questions_per_request", 1, 5)
    _int(p, "seed", 0)
    _int(p, "determinism", 0)
    if kind == "determinism" and p["determinism"] < 1:
        p["determinism"] = 50
    if kind == "loadtest":
        p["determinism"] = 0
    if p["synthetic"] is not None:
        _int(p, "synthetic", 50)
    if isinstance(p["long_frac"], bool) or not isinstance(p["long_frac"], (int, float)) or not 0 <= p["long_frac"] <= 1:
        raise ValueError("long_frac must be between 0 and 1")
    if p["early_exit"] is not None and p["early_exit"] not in early_exit_levels:
        raise ValueError(
            f"early_exit must be one of {early_exit_levels}"
            if early_exit_levels
            else "the model has no early exits (basal-serve --mode fast-exit)"
        )
    return p


def loadtest_args(url, paths, params) -> list[str]:
    """basal-loadtest's flags for the parameters (loadtest_params) against `url`."""
    args = [
        "--url",
        url,
        "--questions",
        *map(str, paths),
        "--seed",
        params["seed"],
        "--questions-per-request",
        params["questions_per_request"],
        "--n-seq",
        params["n_seq"],
        "--n-conc",
        params["n_conc"],
        "--concurrency",
        params["concurrency"],
    ]
    if params["synthetic"] is not None:
        args += ["--synthetic", params["synthetic"], "--long-frac", params["long_frac"]]
    if params["early_exit"] is not None:
        args += ["--early-exit", params["early_exit"]]
    if params["determinism"]:
        args += ["--determinism", params["determinism"]]
    return [str(a) for a in args]


def loadtest_job(job, fleet, model_id, label, paths, params):
    """basal-loadtest (or --determinism N) against the model's basal-serve; the result is kept with the benchmarks."""
    runner = fleet.ready(model_id)
    job.progress("running")
    with tempfile.TemporaryDirectory(prefix="basal-ui-loadtest-") as tmp:
        out_path = Path(tmp) / "out.json"
        out = run_tool(
            job,
            "loadtest",
            [*loadtest_args(runner.base_url + "/v1/systemone", paths, params), "--out", str(out_path)],
            out_path,
        )
    kind = "determinism" if params["determinism"] else "loadtest"
    out.pop("url", None)
    result = {"kind": kind, "model": model_id, "set": label, "params": params, "when": time.time(), **out}
    if fleet.stats is not None:
        fleet.stats.add_benchmark(model_id, result)
    return result


def comparison_modes(available) -> list[str]:
    """The modes a comparison may run: the available basal-serve modes (basal_ui/options.available_modes) plus the
    basal-bench references eager-fp32, vllm@deterministic and fast-exit@<policy> where their engine is available."""
    modes = [m["mode"] for m in available if m["available"]]
    out = (["eager-fp32"] if "eager" in modes else []) + modes
    if "vllm" in modes:
        out.append("vllm@deterministic")
    if "fast-exit" in modes:
        out += [f"fast-exit@{p}" for p in ("off", "0.999", "0.995", "0.99", "0.98")]
    return out


def comparison_memory(modes, est_memory_bytes) -> int:
    """The memory a comparison holds at its peak: one mode at a time, eager-fp32 at twice the bf16 weights."""
    return (2 if "eager-fp32" in modes else 1) * (est_memory_bytes or 0)


def identity_args(local_dir, dtype, options, out_json) -> list[str]:
    """Build basal-bench's fast-path identity gate command for the saved serving options."""
    from basal.server import lean_tree

    lean, tree = lean_tree(
        options.get("lean", load_options.DEFAULTS["lean"]),
        options.get("tree", load_options.DEFAULTS["tree"]),
        "graph",
    )
    args = ["--identity", "--model", str(local_dir), "--dtype", dtype, "--out", str(out_json)]
    for key, flag in (
        ("attn", "--attn"),
        ("merge", "--merge"),
        ("lean", "--lean"),
        ("tree", "--tree"),
        ("gemma_attn", "--gemma-attn"),
    ):
        value = lean if key == "lean" else tree if key == "tree" else options.get(key)
        if value is not None and value != load_options.DEFAULTS.get(key):
            args += [flag, str(value)]
    return args


def order_args(local_dir, out_json) -> list[str]:
    return ["--order-check", "--model", str(local_dir), "--out", str(out_json)]


def identity_job(job, fleet, variant, local_dir, dtype, options):
    """Run the Engine identity gate, store its per-path results and release its memory reservation."""
    try:
        with tempfile.TemporaryDirectory(prefix="basal-ui-identity-") as directory:
            out_json = str(Path(directory) / "identity.json")
            result = run_tool(job, "bench", identity_args(local_dir, dtype, options, out_json), out_path=out_json)
    finally:
        fleet.release("identity")
    rows = result.get("rows") if isinstance(result, dict) else None
    if (
        not isinstance(rows, list)
        or not rows
        or not all(
            isinstance(r, dict)
            and r.get("gate") in ("pass", "FAIL")
            and isinstance(r.get("path"), str)
            and isinstance(r.get("max_dp"), (int, float))
            and not isinstance(r.get("max_dp"), bool)
            and math.isfinite(r["max_dp"])
            and r["max_dp"] >= 0
            and bool(r["path"])
            for r in rows
        )
    ):
        raise RuntimeError("invalid identity gate output")
    stored = {
        "kind": "identity",
        "model": variant.id,
        "dtype": dtype,
        "rows": rows,
        "pass": all(row.get("gate") == "pass" for row in rows),
        "engine": engine.installed()[0],
        "when": time.time(),
    }
    if fleet.stats is not None:
        fleet.stats.add_benchmark(variant.id, stored)
    return stored


def order_check_job(job, fleet, variant, local_dir):
    """Run Engine 2.5's option-order check and save its report unchanged."""
    try:
        with tempfile.TemporaryDirectory(prefix="basal-ui-order-check-") as directory:
            out_json = str(Path(directory) / "order-check.json")
            result = run_tool(job, "bench", order_args(local_dir, out_json), out_path=out_json)
    finally:
        fleet.release("order_check")

    def valid_block(block):
        return (
            isinstance(block, dict)
            and isinstance(block.get("n"), int)
            and not isinstance(block["n"], bool)
            and block["n"] > 0
            and all(
                isinstance(block.get(key), (int, float))
                and not isinstance(block[key], bool)
                and math.isfinite(block[key])
                and 0 <= block[key] <= 1
                for key in ("flip_reversed", "flip_rotated", "flip_any")
            )
        )

    if (
        not valid_block(result)
        or not isinstance(result.get("mode"), str)
        or not result["mode"]
        or not isinstance(result.get("by_k"), dict)
        or not result["by_k"]
        or not all(isinstance(key, str) and key and valid_block(block) for key, block in result["by_k"].items())
    ):
        raise RuntimeError("invalid order check output")
    stored = {"kind": "order_check", "model": variant.id, "when": time.time(), "report": result}
    if fleet.stats is not None:
        fleet.stats.add_benchmark(variant.id, stored)
    return stored


def bench_args(local_dir, modes, n, lat_n, gguf, options) -> list[str]:
    """basal-bench's flags: the modes in order on the downloaded model, the bundled examples."""
    args = [
        "--model",
        str(local_dir),
        "--modes",
        *modes,
        "--n",
        str(n),
        "--lat-n",
        str(lat_n),
        "--ollama-url",
        options["ollama_url"],
        "--llamacpp-url",
        options["llamacpp_url"],
    ]
    if gguf:
        args += ["--gguf", gguf]
    if options.get("ollama_model"):
        args += ["--ollama-model", options["ollama_model"]]
    if options.get("mlx_packed"):
        args.append("--mlx-packed")
    flags = bench_flags()
    for key in ("adapter", "mlx_forward"):
        flag = "--" + key.replace("_", "-")
        if options.get(key) and flag in flags:
            args += [flag, options[key]]
    return args


def modes_job(job, fleet, variant, local_dir, modes, n, lat_n, options):
    """basal-bench, one mode loaded, measured and freed at a time in its own process; the first mode that runs is the
    reference of the agreement. basal-bench stops at a mode that fails: that mode is kept with its error and the rest
    run in a new process after the reference again (its repeated row is dropped). The memory reserved by the caller is
    released at the end. Kept with the benchmarks."""
    gguf = str(Path(local_dir) / variant.gguf_file) if variant.gguf_file else None
    rows, ref_mode, pending = [], None, list(modes)
    try:
        while pending:
            job.check()
            run_modes = ([ref_mode] if ref_mode else []) + pending
            measured = []

            def row(r, run_modes=run_modes, measured=measured, rows=rows, ref_mode=ref_mode):
                if r.get("mode") not in run_modes:
                    return
                measured.append(r)
                job.progress(r["mode"], len(rows) + len(measured) - (1 if ref_mode else 0), len(modes))

            job.progress(pending[0], len(rows), len(modes))
            try:
                run_tool(job, "bench", bench_args(local_dir, run_modes, n, lat_n, gguf, options), on_json=row)
                error = None
            except RuntimeError as exc:  # the mode after the last measured one failed
                error = str(exc)
            reference_failed = bool(run_modes[0] == ref_mode and not measured)  # it measured fine the first time
            new = measured[1:] if run_modes[0] == ref_mode else measured
            for r in new:
                if r["mode"] in ("mlx", "mlx-q8"):
                    r["mlx_packed"] = options.get("mlx_packed", False)
            rows += new
            if ref_mode is None and new:
                ref_mode = new[0]["mode"]
            pending = pending[len(new) :]
            if not pending:
                break
            if error is None:
                error = "basal-bench ended without measuring this mode"
            if reference_failed:  # no reference for the agreement any more: the remaining modes are not measured
                rows += [{"mode": m, "error": f"reference mode {ref_mode}: {error}"} for m in pending]
                break
            rows.append({"mode": pending[0], "error": error})
            pending = pending[1:]
        job.progress("done", len(modes), len(modes))
        if not any("error" not in r for r in rows):
            raise RuntimeError("; ".join(f"{r['mode']}: {r['error']}" for r in rows))
    finally:
        fleet.release("modes")
    items = next((r["n"] for r in rows if "n" in r), n)
    result = {
        "kind": "modes",
        "model": variant.id,
        "set": "bundled",
        "items": items,
        "when": time.time(),
        "modes": rows,
    }
    if fleet.stats is not None:
        fleet.stats.add_benchmark(variant.id, result)
    return result
