"""Load options of a model in basal-ui: the engine mode and the basal-serve runtime settings (attention, determinism,
option orders, batching, caching, scheduling, context policy, the CUDA graph engine's kernel switches, the Gemma 4
eager forward, calibration strictness, thinking, early exit). DEFAULTS are basal-serve's own defaults, and args()
emits only the options that differ from them. Incompatible combinations are not re-checked here: the child refuses
them with basal-serve's own message, shown on the model's row and in its log."""

import math
import re
from types import SimpleNamespace

from basal.engine import VLLM_PRESETS
from basal.gdn_graph import refused as gdn_refused
from basal.prompt import LAYOUTS
from basal.server import MODES, lean_arg, lean_tree, refuse_layout_caches, validate_quant

from .catalog import ATTACHED_MODE_REASON, _cuda_graph, _quantized_hardware_reason, graph_memory_bytes, is_graph_backend
from .engine import feature, serve_flags, serve_modes, serve_option

# basal-omni-pico and other Qwen3.5 models (Variant.recurrent): basal-serve's own rules (engine.recurrent_refused,
# gdn_graph.refused; 2.5.0 lifted the 2.4 refusals of the caches, compact rows and --lean), MLX from 2.5.0 ("mlx_recurrent")

LIMIT_DEFAULTS = {
    "max_requests": 1024,
    "request_timeout": None,
    "max_body_mb": 256.0,
    "max_branches": 4096,
    "max_prompt_mb": 512,
    "stall_s": None,
}
DEFAULTS = {
    **{
        key: (option[1] if (option := serve_option("--" + key.replace("_", "-"))) else default)
        for key, default in LIMIT_DEFAULTS.items()
    },
    "mode": None,
    "quant": None,
    "revision": None,
    "attn": "auto",
    "gemma_attn": "auto",
    "deterministic": False,
    "orders": None,
    "auto_tau": 0.6,
    "auto_band": [0.2, 0.8],
    "soam": "auto",
    "max_batch": 64,
    "wait_ms": 0.0,
    "batch_window_ms": 3.0,
    "state_cache_gb": 0.0,
    "prefix_cache": False,
    "scheduler": "auto",
    "long_lane": (serve_option("--long-lane") or ((), "off"))[1],
    "long_tokens": 2048,
    "long_share": 0.5,
    "long_slice_ms": 10.0,
    "context_overflow": "truncate",
    "truncate_head": 1 / 3,
    "max_len": None,
    "vllm_preset": "default",
    "gpu_memory": 0.6,
    "ollama_url": "http://127.0.0.1:11434",
    "ollama_model": None,
    "llamacpp_url": "http://127.0.0.1:8080",
    "http_parallel": 1,
    "device": None,
    "think": False,
    "think_tokens": 256,
    "think_python": None,
    "think_url": None,
    "early_exit": "off",
    "mlx_packed": False,
    "layout": None,
    "adapter": None,
    # the CUDA graph engine's kernel switches
    "merge": "auto",
    "lean": "off",
    "tree": "dense",
    "batches": "auto",
    "readout_layer": "off",
    "template_prefix": "auto",
    "fp8_accum": "fast",
    # --mode eager with a Gemma 4 model (basal-omni)
    "eager_attn": "math",
    "eager_forward": None,
    "ple_offload": False,
    "vllm_fast_prefill": "auto",
    "dtype": "bfloat16",
    "exit_heads": None,
    "strict_calibration": False,
    "think_calibration": None,
    "think_model": None,
    "think_adapter": None,
    "think_memory": 0.3,
    "think_max_len": 8192,
    "think_log": "basal-think-vllm.log",
    # the engine 2.5 load options (unavailable_options(): a flag the installed basal-serve lacks is refused)
    "mlx_forward": "mlx-lm",
    "mlx_compute": "auto",
    "order_average": None,
    "reread": None,
    "reread_combine": "mean",
    "reread_max_tokens": 2048,
    "reread_image": None,
    "prepared": "auto",
    "vllm_overlap": False,
    "global_attn": "flex",
    "compile_scope": "model",
    "state_cache_lock": False,
    "state_cache_bits": 16,
    "fp8_scaling": "auto",
    "fp8_bf16_layers": 2,  # basal.engine.FP8_BF16_LAYERS (2.5)
    "quant_load": "gpu",
    "graph_memory_gb": None,
    "nvfp4_amax": None,
    "nvfp4_scope": "all",
    "long_lane_gdn": False,
    "rank_max_candidates": 10_000,  # basal.rank.MAX_CANDIDATES (2.5)
}
CHOICES = {
    "soam": ("auto", *(serve_option("--soam") or ((), None))[0]),
    "long_lane": (serve_option("--long-lane") or (("off",), "off"))[0],
    "quant": (None, "fp8", "nvfp4", "q8"),  # --quant int8 is in basal-serve 2.5.0's choices, validate_quant refuses it
    "attn": ("auto", "fa2", "fa3", "fa4", "cudnn"),
    "gemma_attn": ("auto", "math", "flex", "fa3", "fa3+math"),
    "scheduler": ("auto", "on", "off"),
    "context_overflow": ("truncate", "refuse"),
    "vllm_preset": tuple(VLLM_PRESETS),
    "device": (None, "cuda", "mps", "cpu"),
    "early_exit": ("off", "0.999", "0.995", "0.99", "0.98"),
    "merge": ("auto", "on", "off"),
    "lean": ("auto", "on", "pass2", "off"),
    "tree": ("auto", "dense", "flex"),
    "batches": ("auto", "compact", "default", "fine"),
    "readout_layer": ("auto", "on", "off"),
    "template_prefix": ("auto", "on", "off"),
    "fp8_accum": ("fast", "full"),
    "eager_forward": (None, "basal", "hf"),
    "vllm_fast_prefill": ("auto", "off"),
    "dtype": ("bfloat16", "float16", "float32"),
    "layout": (None, *LAYOUTS),
    "mlx_forward": ("mlx-lm", "basal"),
    "mlx_compute": ("auto", "bf16"),
    "reread_combine": ("mean", "second"),
    "global_attn": ("flex", "triton"),
    "compile_scope": ("model", "layer"),
    "state_cache_bits": (16, 8),
    "fp8_scaling": ("auto", "row", "block"),
    "quant_load": ("gpu", "cpu"),
    "nvfp4_scope": ("all", "mlp"),
    "reread_image": (None, 70, 140, 280, 560, 1120),
}
BOOLS = (
    "deterministic",
    "prefix_cache",
    "think",
    "ple_offload",
    "strict_calibration",
    "vllm_overlap",
    "state_cache_lock",
    "long_lane_gdn",
    "mlx_packed",
)
# key: (minimum, maximum, integer, minimum excluded)
NUMBERS = {
    **{key: (0, None, key in ("max_requests", "max_branches"), True) for key in LIMIT_DEFAULTS},
    "auto_tau": (0, 1, False, False),
    "max_batch": (1, None, True, False),
    "wait_ms": (0, None, False, False),
    "batch_window_ms": (0, None, False, False),
    "state_cache_gb": (0, None, False, False),
    "long_tokens": (1, None, True, False),
    "long_share": (0, 1, False, False),
    "long_slice_ms": (0, None, False, False),
    "truncate_head": (0, 1, False, False),
    "gpu_memory": (0, 1, False, True),
    "http_parallel": (1, None, True, False),
    "think_tokens": (1, None, True, False),
    "think_memory": (0, 1, False, True),
    "think_max_len": (512, None, True, False),
    "order_average": (2, None, True, False),
    "reread": (0, 1, False, True),
    "reread_max_tokens": (1, None, True, False),
    "fp8_bf16_layers": (0, None, True, False),
    "graph_memory_gb": (0, None, False, True),
    "rank_max_candidates": (1, None, True, False),
}
TEXTS = (
    "ollama_url",
    "ollama_model",
    "llamacpp_url",
    "think_python",
    "think_url",
    "exit_heads",
    "think_calibration",
    "think_model",
    "think_adapter",
    "think_log",
    "prepared",
    "nvfp4_amax",
    "adapter",
)
ORDERS = re.compile(r"1|2|auto|2le(?:[2-9]|[1-9]\d*)\Z")
KERNELS = "sdpa|efficient|cudnn|fa3|fa4"
EAGER_ATTN = re.compile(rf"math|auto|sliding=({KERNELS}),full=({KERNELS})\Z")
# the order of the Engine section; the GPU graph modes first
MODE_ORDER = (
    "fast",
    "fast-nocompile",
    "fast-exit",
    "fp8",
    "int8",
    "nvfp4",
    "eager",
    "vllm",
    "sglang",
    "mlx",
    "mlx-q8",
    "mps",
    "gguf",
    "strix",
    "tpu",
    "ollama",
    "llamacpp",
)


def _number(key, value):
    lo, hi, integer, open_lo = NUMBERS[key]
    valid = not isinstance(value, bool) and isinstance(value, (int, float))
    if valid and (not integer or isinstance(value, float) or key in ("max_requests", "max_branches")):
        try:
            valid = math.isfinite(value)
        except OverflowError:
            valid = False
    strict_integer = key in ("order_average", "reread_max_tokens", "fp8_bf16_layers", "rank_max_candidates")
    if not valid or (integer and int(value) != value) or (strict_integer and not isinstance(value, int)):
        raise ValueError(f"load option {key} must be {'an integer' if integer else 'a number'}")
    if (value <= lo if open_lo else value < lo) or (hi is not None and value > hi):
        raise ValueError(
            f"load option {key} must be {'above' if open_lo else 'at least'} {lo}"
            + (f" and at most {hi}" if hi is not None else "")
        )
    if key == "graph_memory_gb":
        graph_memory_bytes(value)
    return int(value) if integer else float(value)


def validate(options: dict | None, default_mode: str | None = None, media=False) -> dict:
    """The options merged over DEFAULTS; ValueError names the offending option. A quantisation is checked against the
    chosen mode, else the model's default mode (or eager for media)."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("options must be an object")  # noqa: TRY004 — validation exposes a ValueError API
    out = dict(DEFAULTS)
    unavailable = unavailable_options()
    for key, value in options.items():
        if key == "long_lane":
            if isinstance(value, bool):
                value = "on" if value else DEFAULTS[key]
            elif value == "auto" and value not in CHOICES[key]:
                value = DEFAULTS[key]
        elif key == "soam" and isinstance(value, bool):
            value = "auto" if value else "off"
        if key not in DEFAULTS:
            raise ValueError(f"unknown load option: {key}")
        if key == "mode":
            if value is not None and (not isinstance(value, str) or value not in MODES):
                raise ValueError(f"load option mode must be one of {list(MODES)}")
        elif key in CHOICES:
            if value not in CHOICES[key] or (
                key in ("reread_image", "state_cache_bits") and value is not None and type(value) is not int
            ):
                raise ValueError(f"load option {key} must be one of {[c for c in CHOICES[key] if c is not None]}")
        elif key in BOOLS:
            if not isinstance(value, bool):
                raise ValueError(f"load option {key} must be true or false")
        elif key in NUMBERS:
            value = None if value is None and DEFAULTS[key] is None else _number(key, value)
            if key in LIMIT_DEFAULTS and value != DEFAULTS[key] and not serve_option("--" + key.replace("_", "-")):
                raise ValueError(f"load option {key} is not available in the installed Engine")
        elif key == "revision":
            value = (value.strip() or None) if isinstance(value, str) else value
            if value is not None and (
                not isinstance(value, str)
                or not re.fullmatch(r"[0-9A-Za-z._/-]{1,64}", value)
                or value.startswith(("-", "/"))
                or value.endswith("/")
                or ".." in value.split("/")
            ):
                raise ValueError("load option revision must match [0-9A-Za-z._/-]{1,64}")
        elif key in TEXTS:
            if value is not None and not isinstance(value, str):
                raise ValueError(f"load option {key} must be a string")
            value = value.strip() or None if isinstance(value, str) else None
            if value is None and DEFAULTS[key] is not None:
                value = DEFAULTS[key]
            if key == "adapter" and value is not None:  # a typo or a DoRA adapter: refused before basal-serve starts
                reason = unavailable.get("adapter")
                if reason:
                    raise ValueError(f"load option adapter: {reason}")
                from basal import adapter as adapter_module

                try:
                    adapter_module.validate(value)
                except SystemExit as exc:  # basal-serve's own message
                    raise ValueError(f"load option adapter: {exc}") from None
        elif key == "orders":
            if value is not None and not (isinstance(value, str) and ORDERS.fullmatch(value)):
                raise ValueError("load option orders must be 1, 2, auto or 2le<N> (N >= 2)")
        elif key == "auto_band":
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value)
                or not 0 <= value[0] <= value[1] <= 1
            ):
                raise ValueError("load option auto_band must be [low, high] with 0 <= low <= high <= 1")
            value = [float(x) for x in value]
        elif key == "max_len":
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or not 512 <= value <= 131072
            ):
                raise ValueError("load option max_len must be an integer between 512 and 131072")
        elif key == "eager_attn" and not (isinstance(value, str) and EAGER_ATTN.fullmatch(value)):
            raise ValueError(f"load option eager_attn must be math, auto or sliding=K,full=K with K in {KERNELS}")
        out[key] = value
    if media and out["mode"] not in (None, "eager", "vllm"):
        raise ValueError("--media on needs --mode eager or vllm (the media paths of basal-omni)")
    for key, reason in unavailable.items():  # a value saved on a newer engine never reaches basal-serve as a flag
        if out[key] != DEFAULTS[key]:
            raise ValueError(f"load option {key}: {reason}")
    effective_mode = out["mode"] or ("eager" if media else default_mode)
    if out["quant"] and effective_mode:
        try:
            validate_quant(effective_mode, out["quant"])
        except SystemExit as exc:  # basal-serve's own message
            raise ValueError(str(exc)) from None
    return out


def non_default(options: dict) -> dict:
    """The options that differ from basal-serve's defaults."""
    return {k: v for k, v in options.items() if k in DEFAULTS and v != DEFAULTS[k]}


def _value(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def args(options: dict, mode: str | None = None) -> list[str]:
    """basal-serve flags of the non-default options; the mode is applied by the runner (serve_args's --mode)."""
    merged = validate(options)
    mode = mode or merged["mode"] or "eager"
    kind, mode_quant, compiled = MODES[mode]
    quant = merged["quant"] or mode_quant
    graph = is_graph_backend(mode)
    applicable = {
        "prepared": kind in ("graph", "exit") and compiled,
        "compile_scope": graph and compiled,
        "global_attn": graph,
        "graph_memory_gb": graph,
        "state_cache_lock": graph,
        "state_cache_bits": graph,
        "fp8_scaling": graph and quant == "fp8",
        "fp8_bf16_layers": graph and quant in ("fp8", "nvfp4", "int8"),
        "quant_load": graph and quant in ("fp8", "nvfp4", "int8"),
        "nvfp4_amax": graph and quant == "nvfp4",
        "nvfp4_scope": graph and quant == "nvfp4",
    }
    flags = []
    for key, value in non_default(merged).items():
        if key in applicable and not applicable[key]:
            continue
        flag = "--" + key.replace("_", "-")
        if key in ("mode", "revision"):
            continue
        if key in ("deterministic", "strict_calibration", "mlx_packed"):
            flags.append(flag)
        elif key in (
            "prefix_cache",
            "ple_offload",
            "vllm_overlap",
            "state_cache_lock",
            "long_lane_gdn",
        ):
            flags += [flag, "on" if value else "off"]
        elif key == "think":
            flags += [flag, "auto"]
        elif key == "auto_band":
            flags += [flag, *map(_value, value)]
        else:
            flags += [flag, _value(value)]
    return flags


def exit_heads_unavailable(v) -> str | None:
    """Why --mode fast-exit cannot use this variant's own exit heads, or None (only some basal-1.0 repos ship them)."""
    if v.family != "basal-1.0":
        return OPTION_TEMPLATES["mode_exit_heads"]
    return None if v.exit_heads else OPTION_TEMPLATES["mode_exit_heads_missing"]


def available_modes(v, hw, assessment) -> list[dict]:
    """Every basal-serve mode in MODE_ORDER with whether this machine can serve the variant with it and why not."""
    graph = _cuda_graph(v, hw)
    cap = hw.cuda_capability or (0, 0)
    nvidia = hw.platform == "cuda" and "rocm" not in hw.engines  # ROCm reports platform "cuda" too
    mlx_port = v.port.startswith("MLX") or v.port == "bf16"
    reasons = {
        "fast": graph,
        "fast-nocompile": graph,
        "fast-exit": graph or exit_heads_unavailable(v),
        "fp8": graph or fp8_unavailable(hw),
        "nvfp4": graph or (None if cap >= (10, 0) and nvidia else OPTION_TEMPLATES["mode_nvfp4_blackwell"]),
        "int8": graph or int8_unavailable(v, hw),
        "eager": None if v.port == "bf16" else OPTION_TEMPLATES["mode_eager_format"].format(port=v.port),
        "vllm": (
            OPTION_TEMPLATES["mode_vllm_install"]
            if "vllm" not in hw.engines
            else None
            if nvidia
            else OPTION_TEMPLATES["mode_vllm_hardware"]
        ),
        "sglang": (
            OPTION_TEMPLATES["mode_sglang_install"]
            if "sglang" not in hw.engines
            else None
            if nvidia
            else OPTION_TEMPLATES["mode_sglang_hardware"]
        ),
        "mlx": (
            OPTION_TEMPLATES["mode_mlx_device"]
            if hw.platform != "apple"
            else OPTION_TEMPLATES["mode_mlx_install"]
            if "mlx" not in hw.engines
            else None
            if mlx_port
            else OPTION_TEMPLATES["mode_mlx_format"].format(port=v.port)
        ),
        "mps": None if v.port == "bf16" else OPTION_TEMPLATES["mode_mps_format"].format(port=v.port),
        "gguf": (
            OPTION_TEMPLATES["mode_gguf_install"]
            if "gguf" not in hw.engines
            else None
            if v.port == "GGUF"
            else OPTION_TEMPLATES["mode_gguf_variant"]
        ),
        "strix": (
            OPTION_TEMPLATES["mode_strix"]
            if "strix" not in hw.engines
            else OPTION_TEMPLATES["mode_strix_format"]
            if v.port != "bf16"
            else OPTION_TEMPLATES["mode_architecture"]
            if v.family.startswith("basal-omni")
            else None
        ),
        "tpu": (
            OPTION_TEMPLATES["mode_tpu"]
            if "tpu" not in hw.engines
            else OPTION_TEMPLATES["mode_tpu_format"]
            if v.port != "bf16"
            else OPTION_TEMPLATES["mode_architecture"]
            if v.family.startswith("basal-omni")
            else None
        ),
        "ollama": None,
        "llamacpp": None,  # external services: their URL fields are required then
    }
    reasons["mlx-q8"] = reasons["mlx"] or (
        None if v.port in ("bf16", "MLX") else OPTION_TEMPLATES["mode_mlx_q8"].format(port=v.port)
    )
    if v.recurrent:
        for m in ("fast", "fast-nocompile"):
            reasons[m] = reasons[m] or (None if "fla" in hw.engines else FLA_REASON)
        for m in ("fp8", "nvfp4", "int8"):  # refused on every GPU: the model's own reason first
            reasons[m] = gdn_refused(m, device=False)
        reasons["fast-exit"] = reasons["mps"] = RECURRENT_REASON
        if not feature("mlx_recurrent"):
            reasons["mlx"] = reasons["mlx-q8"] = MLX_RECURRENT_REASON
        else:  # 2.5.0: MLX serves Qwen3.5 from its bf16 weights, in float32; quantised weights are refused
            reasons["mlx"] = reasons["mlx"] or (None if v.port == "bf16" else MLX_Q8_RECURRENT_REASON)
            reasons["mlx-q8"] = reasons["mlx"] or MLX_Q8_RECURRENT_REASON
    if "int8" not in serve_modes():  # installed parser does not declare this mode
        reasons["int8"] = OPTION_TEMPLATES["mode_int8_engine"]
    hardware_reason = _quantized_hardware_reason(v, hw)
    if hardware_reason:
        for mode in MODE_ORDER:
            if mode not in ("ollama", "llamacpp"):
                reasons[mode] = reasons[mode] or hardware_reason
    if v.family == "attached":
        for mode in MODE_ORDER:
            if mode not in ("eager", "mps", "mlx", "mlx-q8", "fast"):
                reasons[mode] = ATTACHED_MODE_REASON
    return [
        {
            "mode": m,
            "kind": MODES[m][0] if m in MODES else None,
            "compiled": MODES[m][2] if m in MODES else False,
            "available": reasons[m] is None,
            "reason": reasons[m],
            "reason_code": _availability_message(reasons[m])[0],
            "reason_params": _availability_message(reasons[m])[1],
            "default": m == assessment.mode,
        }
        for m in MODE_ORDER
    ]


def _availability_message(text):
    return option_message_fields(text)


def available_media_modes(assessment, hw) -> list[dict]:
    """The modes of a load with media (--media on): eager wherever basal[media] is installed, vLLM on CUDA with
    basal[vllm] (basal-serve refuses the checkpoints vLLM reads differently, basal-omni-1.1-max)."""
    media_mode = getattr(assessment, "media_mode", None)
    reason = getattr(assessment, "media_reason", None) if media_mode is None else None
    nvidia = hw.platform == "cuda" and "rocm" not in hw.engines
    vllm = reason or (None if nvidia and "vllm" in hw.engines else OPTION_TEMPLATES["mode_vllm_media"])
    eager = _availability_message(reason)
    vllm_message = _availability_message(vllm)
    return [
        {
            "mode": "eager",
            "available": reason is None,
            "reason": reason,
            "reason_code": eager[0],
            "reason_params": eager[1],
            "default": True,
        },
        {
            "mode": "vllm",
            "available": vllm is None,
            "reason": vllm,
            "reason_code": vllm_message[0],
            "reason_params": vllm_message[1],
            "default": False,
        },
    ]


OPTION_TEMPLATES = {
    "think_unavailable": "thinking is available for basal-2.0 4.5B with basal[vllm] (docs/THINKING.md)",
    "think_setup": "thinking is available for basal-2.0 4.5B with basal[vllm] (docs/THINKING.md); or give the Python of an environment with vLLM, or a running think server's URL",
    "mlx_packed_device": "MLX packed needs Apple Silicon with basal[mlx]",
    "mlx_packed_format": "MLX packed needs a Llama basal-1.x or basal-2.0 model in bf16 or MLX format",
    "mlx_packed_mode": "--mlx-packed needs --mode mlx or mlx-q8 without media",
    "mode_exit_heads": "exit heads ship with basal-1.0",
    "mode_exit_heads_missing": "this checkpoint ships no exit heads (exit_heads/heads.pt)",
    "mode_nvfp4_blackwell": "NVFP4 needs a Blackwell GPU (capability 10.0+)",
    "mode_int8_engine": "--mode int8 needs basal engine 2.5.0 or newer",
    "mode_int8_model": "--mode int8 quantises the bf16 weights of basal-omni ultra at load (the model its accuracy gate passed on); use fast (bf16) for this model",
    "mode_int8_hardware": "int8 matrix multiplies need compute capability 8.0+ (Ampere and newer); use fast (bf16) on this GPU",
    "mode_eager_format": "the eager engine reads bf16 weights, not {port}",
    "mode_vllm_install": "install basal[vllm] (own environment, docs/INSTALL.md)",
    "mode_vllm_hardware": "vLLM needs an NVIDIA GPU",
    "mode_sglang_install": "install sglang[srt] in its own environment (docs/INSTALL.md)",
    "mode_sglang_hardware": "SGLang needs an NVIDIA GPU",
    "mode_mlx_device": "MLX runs on Apple Silicon only",
    "mode_mlx_install": "install basal[mlx]",
    "mode_mlx_format": "MLX reads MLX ports or bf16 weights, not {port}",
    "mode_mps_format": "mps reads bf16 weights, not {port}",
    "mode_gguf_install": "install basal[gguf] (llama-cpp-python)",
    "mode_gguf_variant": "needs a GGUF variant",
    "mode_strix": "needs AMD Strix Halo with ROCm PyTorch (docs/benchmarks/STRIX_HALO.md)",
    "mode_tpu": "needs a TPU VM with basal[tpu]",
    "mode_strix_format": "Strix supports bf16 weights only",
    "mode_tpu_format": "TPU supports bf16 weights only",
    "mode_architecture": "Strix and TPU require a Llama-architecture model",
    "mode_mlx_q8": "{port} weights are quantised already (mlx-q8 quantises at load)",
    "mode_fp8_hardware": "FP8 matrix multiplies need compute capability 8.9+ (Ada, Hopper, Blackwell); use fast (bf16) on this GPU",
    "mode_attached": "attached models serve in eager, mps, mlx, mlx-q8 or fast",
    "mode_vllm_media": "vLLM media serving needs an NVIDIA GPU with basal[vllm] (docs/OMNI.md)",
    "reason_recurrent": "recurrent-state layers (Gated DeltaNet, Qwen3.5): fast-exit and mps keep attention keys and values only and would answer wrongly; basal-serve refuses them. Use fast (CUDA), eager, vllm or gguf",
    "reason_mlx_recurrent": "MLX serves recurrent-state models (Qwen3.5) from basal engine 2.5.0 on; use eager on this engine",
    "reason_mlx_q8_recurrent": "quantised MLX weights are not checked for Qwen3.5 (Gated DeltaNet) models; serve the bf16 weights with mlx",
    "reason_mlx_recurrent_caches": "--state-cache-gb / --prefix-cache on --mode mlx keep attention keys and values only, not the recurrent states of Qwen3.5 (Gated DeltaNet) models; serve it without them",
    "reason_fla": "the CUDA graph engine runs Qwen3.5's Gated DeltaNet layers with flash-linear-attention: pip install flash-linear-attention (or serve with --mode eager)",
    "reason_long_lane": "--long-lane is not available for Qwen3.5 (Gated DeltaNet) models",
    "reason_gdn_quant": "--mode {quant} is not available for Qwen3.5 (Gated DeltaNet) models: the CUDA graph engine serves them in bf16 (--mode fast); --mode vllm runs their FP8 checkpoints",
    "adapter_engine": "LoRA adapters at load need basal engine 2.5.0 or newer",
    "option_engine": "needs basal engine 2.5.0 or newer",
}
RECURRENT_REASON = OPTION_TEMPLATES["reason_recurrent"]
MLX_RECURRENT_REASON = OPTION_TEMPLATES["reason_mlx_recurrent"]
MLX_Q8_RECURRENT_REASON = OPTION_TEMPLATES["reason_mlx_q8_recurrent"]
FLA_REASON = OPTION_TEMPLATES["reason_fla"]
THINK_REASON = OPTION_TEMPLATES["think_unavailable"]


def option_message_fields(text):
    if text is None:
        return None, None
    from .catalog import message_fields

    code, params = message_fields(text, "")
    if code is not None:
        return code, params
    for code, template in OPTION_TEMPLATES.items():
        keys = re.findall(r"\{(\w+)\}", template)
        pattern = re.escape(template)
        for key in keys:
            pattern = pattern.replace(re.escape("{" + key + "}"), f"(?P<{key}>.*?)", 1)
        match = re.fullmatch(pattern, text)
        if match:
            return code, match.groupdict()
    return None, None


def think_unavailable(v, hw, options=None) -> str | None:
    """Why `think` cannot be turned on for the variant here (None: it can). The reasoning model runs on vLLM: in
    basal-ui's environment, or another one named by think_python, or an already running server at think_url."""
    if v.family != "basal-2.0" or v.tier != "4.5B":
        return THINK_REASON
    options = options or {}
    if "vllm" not in hw.engines and not (options.get("think_python") or options.get("think_url")):
        return OPTION_TEMPLATES["think_setup"]
    return None


def mlx_packed_unavailable(v, hw):
    if hw.platform != "apple" or "mlx" not in hw.engines:
        return OPTION_TEMPLATES["mlx_packed_device"]
    if v.family not in ("basal-1.0", "basal-1.5", "basal-2.0") or not (v.port == "bf16" or v.port.startswith("MLX")):
        return OPTION_TEMPLATES["mlx_packed_format"]
    return None


# the load options that are a basal-serve flag of the engine that introduced them (not the flags basal-ui owns:
# --mode, --media, the think server's); adapter joined them: its reason adds the module probe
ENGINE_FLAGS = {
    key: "--" + key.replace("_", "-")
    for key in (
        "mlx_forward",
        "mlx_compute",
        "order_average",
        "reread",
        "reread_combine",
        "reread_max_tokens",
        "reread_image",
        "prepared",
        "vllm_overlap",
        "global_attn",
        "compile_scope",
        "state_cache_lock",
        "state_cache_bits",
        "fp8_scaling",
        "fp8_bf16_layers",
        "quant_load",
        "graph_memory_gb",
        "nvfp4_amax",
        "nvfp4_scope",
        "long_lane_gdn",
        "rank_max_candidates",
        "adapter",
    )
}


def unavailable_options() -> dict[str, str]:
    """Why each engine-gated load option cannot be used here ({}: every one is available), keyed by option: the
    installed basal-serve does not declare its flag (engine.serve_flags); the adapter also needs basal.adapter."""
    unavailable = {
        key: OPTION_TEMPLATES["option_engine"] for key, flag in ENGINE_FLAGS.items() if flag not in serve_flags()
    }
    if not feature("adapter"):
        unavailable["adapter"] = OPTION_TEMPLATES["adapter_engine"]
    return unavailable


def fp8_unavailable(hw):
    """Why fp8 cannot run here, None when it can: basal-serve ≥ 2.3.2 stops --mode fp8 / --quant fp8 before loading
    below compute capability 8.9 (engine.fp8_refused)."""
    if hw.platform == "cuda" and ((hw.cuda_capability or (0, 0)) < (8, 9) or "rocm" in hw.engines):
        return OPTION_TEMPLATES["mode_fp8_hardware"]
    return None


def int8_unavailable(v, hw):
    """Why --mode int8 / --quant int8 cannot serve this variant here, None when it can: basal-serve 2.5.0 quantises
    basal-omni ultra's bf16 weights only (engine.omni_quant_refused, OMNI_QUANT_SHAPES) on compute capability 8.0+
    (int8block.int8_refused)."""
    if not (v.family.startswith("basal-omni") and v.tier == "ultra" and v.port == "bf16"):
        return OPTION_TEMPLATES["mode_int8_model"]
    if hw.platform != "cuda" or (hw.cuda_capability or (0, 0)) < (8, 0) or "rocm" in hw.engines:
        return OPTION_TEMPLATES["mode_int8_hardware"]
    return None


def check_combination(v, hw, options, default_mode, media=False):
    """ValueError for the experimental options this variant or machine cannot use (merged options)."""
    mode = options["mode"] or ("eager" if media else default_mode)
    from basal import server

    native = None
    if hasattr(server, "serve_options") or v.recurrent or options["long_lane_gdn"]:
        try:
            command = ["--model", v.repo, "--mode", mode, *args(options, mode)]
            if MODES[mode][0] == "gguf" and v.gguf_file:
                command += ["--gguf", v.gguf_file]
            native = server.parser().parse_args(command)
            if hasattr(server, "serve_options"):
                server.serve_options(native)
            elif getattr(native, "long_lane_gdn", "off") == "on" and native.long_lane != "on":
                raise ValueError("--long-lane-gdn on needs --long-lane on")
        except SystemExit as exc:
            message = "The installed Engine rejected these load options" if isinstance(exc.code, int) else str(exc)
            raise ValueError(message) from None
    if options["mlx_packed"]:
        reason = mlx_packed_unavailable(v, hw)
        if media or mode not in ("mlx", "mlx-q8"):
            reason = "--mlx-packed needs --mode mlx or mlx-q8 without media"
        if reason:
            raise ValueError(reason)
    if media and mode not in ("eager", "vllm"):
        raise ValueError("--media on needs --mode eager or vllm (the media paths of basal-omni)")
    if options["batches"] not in ("auto", "default") and MODES[mode][0] not in ("graph", "exit"):
        raise ValueError("--batches compact/fine needs the CUDA graph engine")
    if options["layout"] not in (None, "canonical"):  # basal-serve 2.4.1: the caches hold the canonical prompt only
        try:
            refuse_layout_caches(
                options["layout"],
                SimpleNamespace(
                    state_cache_gb=options["state_cache_gb"], prefix_cache="on" if options["prefix_cache"] else "off"
                ),
            )
        except SystemExit as exc:  # basal-serve's own message
            raise ValueError(str(exc)) from None
    kind, mode_quant, compiled = MODES[mode]
    quant = options["quant"] or mode_quant
    if options["adapter"]:
        from basal.server import adapter_refused, adapter_refused_kind

        refusal = adapter_refused_kind(kind, quant)
        if refusal:
            raise ValueError(adapter_refused(options["adapter"], f"--mode {mode}", refusal))
    if v.recurrent and kind == "graph":  # basal-serve 2.4: Qwen3.5 in the graph engine runs bf16 plain/branched rows
        lean, tree = lean_tree(options["lean"], options["tree"], kind, compiled, quant)
        reason = gdn_refused(
            quant,
            options["state_cache_gb"],
            options["prefix_cache"],
            options["batches"],
            lean_arg(lean),
            tree,
            options["readout_layer"],
            options["template_prefix"],
            device=False,
        )
        # 2.5.1 serves it with --long-lane-gdn on (its bf16 answers agree with float32 a little less often than
        # eager's); on 2.4.1 validate() refuses the option itself, so the gate here keeps its meaning
        if not reason and native.long_lane == "on" and getattr(native, "long_lane_gdn", "off") != "on":
            reason = OPTION_TEMPLATES["reason_long_lane"]
        if reason:
            raise ValueError(reason)
    if v.recurrent and kind == "mlx":  # basal/engine.py MLXBackend (2.5.0): Qwen3.5 in bf16, without the caches
        if not feature("mlx_recurrent"):
            raise ValueError(MLX_RECURRENT_REASON)
        if quant == "q8" or v.port != "bf16":
            raise ValueError(MLX_Q8_RECURRENT_REASON)
        if options["state_cache_gb"] or options["prefix_cache"]:
            raise ValueError(OPTION_TEMPLATES["reason_mlx_recurrent_caches"])
    if quant == "fp8" and kind in ("graph", "exit"):
        reason = fp8_unavailable(hw)
        if reason:
            raise ValueError(reason)
    if quant == "int8" and kind in ("graph", "exit"):
        reason = int8_unavailable(v, hw)
        if reason:
            raise ValueError(reason)
    if mode == "mps" and options["device"] == "cuda":
        raise ValueError("--mode mps runs on Apple Silicon or CPU; choose --device mps or cpu")
    if options["device"] == "mps" and "mps" not in hw.engines:
        raise ValueError("--device mps needs an available Apple Silicon MPS device")
    if options["think"]:
        reason = think_unavailable(v, hw, options)
        if reason:
            raise ValueError(reason)
    if mode == "fast-exit" and v.family == "basal-1.0" and not options["exit_heads"] and not v.exit_heads:
        raise ValueError(
            f"--mode fast-exit: {OPTION_TEMPLATES['mode_exit_heads_missing']}; give an exit heads directory (exit_heads)"
        )
    if options["early_exit"] != "off" and mode != "fast-exit":
        raise ValueError("early_exit needs --mode fast-exit (the exit heads of basal-1.0, bf16 on CUDA)")
