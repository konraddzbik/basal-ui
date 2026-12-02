"""Hugging Face catalog of the basal models and hardware-aware model selection.

Each repository from the supported basal authors (and each .gguf file of a -GGUF repository) is one Variant. assess()
reports whether this machine can serve it and whether it fits the memory budget; suggest() selects model cards by fit.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .hardware import Hardware

_REPO_RE = re.compile(
    r"^basal-(omni-)?(\d+\.\d+)-(mini|max|ultra|\d+(?:\.\d+)?B)"
    r"(?:-(FP8|NVFP4|GGUF|MLX(?:-8bit|-6bit|-bf16|-fp4)?|oQ6e))?$"
)
_PICO_RE = re.compile(r"^basal-omni-(pico)(?:-(FP8|NVFP4|GGUF|MLX(?:-8bit)?))?$")
ATTACHABLE = ("Qwen/Qwen3-4B",)
ATTACH_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
ATTACHED_MODE_REASON = "attached models serve in eager, mps, mlx, mlx-q8 or fast"
_BASE_FILES = ("*.json", "*.jinja", "*.model", "*.txt")
TIER_ORDER = {"pico": 0, "mini": 1, "1.5B": 2, "4.5B": 3, "max": 4, "ultra": 5}
AUTHORS = ("Remek", "pawelkiszczak", "agentGreg")
CURRENT_TEXT_FAMILY = "basal-2.0"
# docs/HARDWARE.md, Recommendation: bf16 on data-centre GPUs (launch-bound at batch 1) and on the RTX 4090 (FP8
# compilation stalled there); FP8 on other GPUs with compute capability 8.9+
_BF16_GPUS = ("A100", "H100", "H200", "H800", "B100", "B200", "B300", "GH200", "GB200", "4090")
GIB = 1024**3
# The --mode values of the CUDA graph engine, and what it holds besides the weights: CUDA graphs and the compile
# workspace (basal 2.3.3-2.3.5 after start-up in --mode fast: basal-2.0-mini 7.1-9.0 GB for 3.19 GB of weights,
# 4.5B 14.4-15.2 GB for 9.51, basal-omni-1.0-mini 18.9 for 15.9; H100, RTX 4060 Ti 16 GB, RTX 4090)
GRAPH_ENGINE_MODES = ("fast", "fast-nocompile", "fast-exit", "fp8", "nvfp4", "int8")
GRAPH_ENGINE_OVERHEAD = 4 * GIB
ASSESSMENT_TEMPLATES = {
    "cuda_graph_gpu": "needs an NVIDIA GPU (the CUDA graph engine)",
    "cuda_graph_port": "the CUDA graph engine reads bf16 or FP8 weights, not {port}",
    "cuda_graph_capability": "the CUDA graph engine needs compute capability 8.0+ (Ampere or newer)",
    "fp8_hardware": "FP8 checkpoints need an NVIDIA GPU with compute capability 8.9+ (Ada, Hopper, Blackwell).",
    "fp8_vllm": "This FP8 checkpoint is served with vLLM: install basal[vllm] (own environment).",
    "nvfp4_hardware": "NVFP4 checkpoints need a Blackwell GPU (compute capability 10.0+).",
    "nvfp4_vllm": "NVFP4 checkpoints are served with vLLM: install basal[vllm] (own environment).",
    "mlx_hardware": "MLX ports run on Apple Silicon only.",
    "mlx_dependency": "MLX ports need mlx and mlx-lm: install basal[mlx].",
    "gguf_base": "this GGUF conversion ships no tokenizer or calibration and its model card names no base model",
    "gguf_dependency": "GGUF files need llama-cpp-python: install basal[gguf].",
    "cuda_capability": "The basal engine needs an NVIDIA GPU with compute capability 8.0+ (Ampere or newer); on this GPU use a GGUF file with basal[gguf].",
    "omni_apple_dependency": "basal-omni on Apple Silicon needs mlx and mlx-lm: install basal[mlx].",
    "omni_hardware": "basal-omni needs an NVIDIA GPU or Apple Silicon.",
    "media_absent": "this checkpoint has no image or audio encoder",
    "media_dependency": "images and audio need pillow, soundfile, scipy and torchvision: install basal[media]",
    "suggest_recommended": "{tier} in {label}: needs about {estimate} GB of {memory} GB available",
    "suggest_recommended_budget": "{tier} in {label}: needs about {estimate} GB of a {memory} GB budget",
    "suggest_packed": "{tier} in {label}: needs about {estimate} GB of {memory} GB available; about 1.5x faster with --mlx-packed (Load options)",
    "suggest_packed_budget": "{tier} in {label}: needs about {estimate} GB of a {memory} GB budget; about 1.5x faster with --mlx-packed (Load options)",
    "suggest_recommended_unknown": "{tier} in {label}: needs about {estimate} GB of a {memory} budget",
    "suggest_packed_unknown": "{tier} in {label}: needs about {estimate} GB of a {memory} budget; about 1.5x faster with --mlx-packed (Load options)",
    "suggest_best": "the largest tier that fits now: needs about {estimate} GB",
    "suggest_fastest": "the smallest tier: needs about {estimate} GB",
    "suggest_lightest": "{tier}: the smallest basal model, text on a CPU or a small GPU; needs about {estimate} GB, served with --mode {mode}",
    "suggest_multimodal": "{kinds}, served with --mode {mode}",
}


def _format_message(code: str, params: dict) -> str:
    values = dict(params)
    if isinstance(values.get("kinds"), list):
        values["kinds"] = " and ".join({"image": "images"}.get(kind, kind) for kind in values["kinds"])
    if values.get("memory", 0) is None:
        values["memory"] = "—"
    if values.get("estimate") is None:
        values["estimate"] = "—"
    text = ASSESSMENT_TEMPLATES[code].format(**values)
    return text.replace("— GB", "—") if params.get("estimate", 0) is None else text


def _message(code: str, **params) -> dict:
    return {"text": _format_message(code, params), "code": code, "params": params}


def _coded(code: str | None, **params) -> tuple[str | None, str | None, dict]:
    if code is None:
        return None, None, {}
    return _format_message(code, params), code, params


def _text(code: str, **params) -> str:
    return _format_message(code, params)


def _message_fields(text: str | None, codes: tuple[str, ...]) -> tuple[str | None, dict | None]:
    if text is None:
        return None, None
    for code in codes:
        template = ASSESSMENT_TEMPLATES[code]
        keys = re.findall(r"\{(\w+)\}", template)
        pattern = re.escape(template)
        for key in keys:
            pattern = pattern.replace(re.escape("{" + key + "}"), f"(?P<{key}>.*?)", 1)
        match = re.fullmatch(pattern, text)
        if match:
            return code, match.groupdict()
    return None, None


def message_fields(text: str | None, prefix: str) -> tuple[str | None, dict | None]:
    return _message_fields(text, tuple(code for code in ASSESSMENT_TEMPLATES if code.startswith(prefix)))


def _suggestion(slot: str, model_id: str, code: str, *, reasons: list[str], **params) -> dict:
    text, code, params = _coded(code, **params)
    return {"slot": slot, "id": model_id, "why": text, "why_code": code, "why_params": params, "reasons": reasons}


def _suggestion_reasons(slot: str, item: "Assessment", *, preferred_format_selected: bool | None = None) -> list[str]:
    reasons = []
    mode_available = (
        item.media_mode is not None and item.media_reason is None if slot == "multimodal" else item.runnable
    )
    if mode_available:
        reasons.append("This model is compatible with an available Backend and Execution mode on this machine.")
    if item.fit_now == "unknown":
        memory_reason = {
            "fits": "Available memory is unknown; estimated memory fits the hardware budget.",
            "tight": "Available memory is unknown; estimated memory is a tight fit in the hardware budget.",
            "unknown": "Memory fit cannot be estimated for this model.",
        }.get(item.fit, "Estimated memory fits the hardware budget.")
    else:
        memory_reason = {
            "fits": "Estimated memory fits the available memory now.",
            "tight": "Estimated memory is a tight fit in the available memory now.",
            "unknown": "Memory fit cannot be estimated for this model.",
        }.get(item.fit_now, "Estimated memory fits the hardware budget.")
    reasons.append(memory_reason)
    reasons.append(
        {
            "recommended": (
                "Preferred family and format; 4.5B is chosen when it fits comfortably, otherwise mini or the "
                "smallest available tier."
                if preferred_format_selected
                else "Preferred family; selected for memory fit because the preferred format is unavailable or does "
                "not fit."
            ),
            "best_quality": "Largest tier with a comfortable memory fit.",
            "fastest": "Mini-tier heuristic, not measured throughput.",
            "lightest": "Runnable recurrent model in the preferred available format.",
            "multimodal": (
                "Largest image/audio-capable checkpoint; a tight fit may be selected when none fits comfortably."
            ),
        }[slot]
    )
    return reasons


# The basal-omni checkpoints that carry image / audio encoders (docs/OMNI.md); basal-omni-1.1-max is Gemma 4 Unified
# without them, and the quantised ports drop them.
MEDIA_KINDS = {
    ("basal-omni-1.0", "mini"): ("image", "audio"),
    ("basal-omni-1.0", "max"): ("image", "audio"),
    ("basal-omni-1.0", "ultra"): ("image",),
}
# Models with recurrent-state layers (Qwen3.5: Gated DeltaNet and attention layers), text only. basal-serve 2.4 serves
# them in --mode fast / fast-nocompile on CUDA with flash-linear-attention (gdn_graph.GDNGraphBackend), refuses
# fast-exit, fp8, nvfp4 and mps, and defaults to fast on Hopper with fla, eager elsewhere; 2.4.1's mlx is not checked on
# them, 2.5.0's --mode mlx serves them from bf16 weights (basal/engine.py MLXBackend; basal_ui.options, "mlx_recurrent")
# (basal/server.py:default_mode, basal/gdn_graph.py:refused, default_fast).
RECURRENT_MODELS = {("basal-omni", "pico")}


@dataclass(frozen=True)
class Variant:
    id: str
    repo: str
    family: str
    tier: str
    port: str
    label: str
    gguf_file: str | None
    weights_bytes: int | None
    experimental: bool
    media: tuple[str, ...] = ()
    author: str = "Remek"
    base_repo: str | None = None
    base_revision: str | None = None  # the card's base_model_revision: the base snapshot is pinned to it
    weights_only: bool = False  # a GGUF repository without tokenizer and calibration: they come from base_repo
    recurrent: bool = False  # RECURRENT_MODELS
    cache_revision: str | None = None  # the complete snapshot selected by the offline catalog
    local_dir: str | None = None
    attached_format: int | None = None
    exit_heads: bool = False  # the repository ships exit_heads/heads.pt (--mode fast-exit)

    @property
    def community(self) -> bool:
        return self.family != "attached" and self.author != "Remek"


def attached_variants(records, models_dir) -> list[Variant]:
    """Build catalog variants from persistent attached-model records."""
    out = []
    for record in records:
        base, model_id, directory = record.get("base"), record.get("id"), record.get("out_dir")
        if not isinstance(base, str) or base not in ATTACHABLE or not isinstance(directory, str):
            continue
        if model_id != "attached/" + base.lower().replace("/", "-"):
            continue
        path = Path(models_dir) / "attached" / model_id.split("/", 1)[1]
        if str(path) != directory:
            continue
        unsafe = path.parent.is_symlink() or path.is_symlink()
        try:
            config = {} if unsafe else json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}
        if not isinstance(config, dict):
            config = {}
        weights = [] if unsafe else [p for p in path.glob("*.safetensors") if p.is_file()]
        try:
            weight_bytes = sum(p.stat().st_size for p in weights) if weights else None
        except OSError:
            weight_bytes = None
        try:
            params = float(config.get("num_parameters") or (weight_bytes or 0) / 2)
        except (TypeError, ValueError):
            params = (weight_bytes or 0) / 2
        tier = f"{params / 1_000_000_000:.1f}B"
        out.append(
            Variant(
                model_id,
                base,
                "attached",
                tier,
                "bf16",
                "bf16",
                None,
                weight_bytes,
                True,
                author=base.split("/", 1)[0],
                local_dir=str(path),
                cache_revision=record.get("revision"),
                attached_format=record.get("format"),
            )
        )
    return out


@dataclass(frozen=True)
class Assessment:
    variant: Variant
    runnable: bool
    reason: str | None
    mode: str | None
    est_memory_bytes: int | None
    fit: str
    fit_now: str
    media_mode: str | None
    media_reason: str | None
    reason_code: str | None = None
    reason_params: dict | None = None
    media_reason_code: str | None = None
    media_reason_params: dict | None = None


def parse_repo(repo_id: str) -> tuple[str, str, str] | None:
    """(family, tier, port) of a basal repository name, None for anything else."""
    match = _REPO_RE.fullmatch(repo_id.rsplit("/", 1)[-1])
    if match:
        omni, version, tier, port = match.groups()
        family = f"basal-{'omni-' if omni else ''}{version}"
    else:  # basal-omni-pico has no version in its name
        match = _PICO_RE.fullmatch(repo_id.rsplit("/", 1)[-1])
        if not match:
            return None
        family, (tier, port) = "basal-omni", match.groups()
    port = {"oQ6e": "MLX-oQ6e"}.get(port, port) or "bf16"
    return family, tier, port


def _label(port: str, filename: str | None = None) -> str:
    if port == "GGUF" and filename:
        quant = re.search(r"-(Q\w+|F16|BF16)\.gguf$", filename, re.IGNORECASE)
        return f"GGUF {quant.group(1)}" if quant else "GGUF"
    return {
        "MLX-8bit": "MLX 8-bit",
        "MLX-6bit": "MLX 6-bit",
        "MLX-bf16": "MLX bf16",
        "MLX-fp4": "MLX fp4",
        "MLX-oQ6e": "MLX oQ6e (oMLX 6-bit)",
        "MLX": "MLX 8-bit",
    }.get(port, port)


def quantisation(v: Variant, basal_json: dict | None, config: dict | None) -> dict:
    """{"scheme", "description", "engine"} of a variant from its repo markers; values None when absent. The scheme:
    the GGUF file's quantisation (its label), config.json quantization_config (ModelOpt FP8 / NVFP4 ports) or
    quantization (MLX ports), else bf16 for unquantised weights; description and engine: basal.json's free text."""
    config, basal_json = config or {}, basal_json or {}
    scheme = None
    qc, mlx = config.get("quantization_config"), config.get("quantization")
    if v.port == "GGUF":
        scheme = v.label
    elif isinstance(qc, dict) and qc.get("quant_algo"):
        producer = qc.get("producer")
        version = producer.get("version") if isinstance(producer, dict) else None
        detail = " ".join(str(part) for part in (qc.get("quant_method"), version) if part)
        scheme = f"{qc['quant_algo']} ({detail})" if detail else str(qc["quant_algo"])
    elif isinstance(mlx, dict) and mlx.get("bits"):
        scheme = " ".join(str(part) for part in ("MLX", mlx.get("mode"), f"{mlx['bits']}-bit") if part)
        if mlx.get("group_size"):
            scheme += f", group size {mlx['group_size']}"
    elif v.port == "bf16":
        scheme = "bf16"
    return {"scheme": scheme, "description": basal_json.get("quantization"), "engine": basal_json.get("engine")}


def _variants(
    repo: str,
    files: dict[str, int | None],
    author: str = "Remek",
    base_repo: str | None = None,
    base_revision: str | None = None,
    cache_revision: str | None = None,
) -> list[Variant]:
    """The variants of one repository from its file names and sizes."""
    family, tier, port = parse_repo(repo)
    weights_only = port == "GGUF" and not any(name in files for name in ("tokenizer.json", "CALIBRATION.json"))
    base_repo, base_revision = (base_repo, base_revision) if weights_only and base_repo else (None, None)

    def make(filename, size):
        return Variant(
            f"{repo}:{filename}" if filename else repo,
            repo,
            family,
            tier,
            port,
            _label(port, filename),
            filename,
            size,
            family.startswith("basal-omni"),
            MEDIA_KINDS.get((family, tier), ()) if port == "bf16" else (),
            author,
            base_repo,
            base_revision,
            weights_only,
            (family, tier) in RECURRENT_MODELS,
            cache_revision,
            exit_heads=EXIT_HEADS in files,
        )

    if port == "GGUF":
        return [make(name, size) for name, size in files.items() if name.lower().endswith(".gguf")]
    sizes = [size for name, size in files.items() if name.endswith(".safetensors") and not _optional(name)]
    return [make(None, sum(sizes) if sizes and None not in sizes else None)]


EXIT_HEADS = "exit_heads/heads.pt"  # basal-serve --mode fast-exit loads these from the snapshot


@lru_cache(maxsize=1)
def _hub_variants() -> tuple[Variant, ...]:
    from huggingface_hub import HfApi

    api = HfApi()
    repos = [
        (m.id, author)
        for author in AUTHORS
        for m in api.list_models(author=author, search="basal")
        if m.id.split("/", 1)[0] == author and parse_repo(m.id)
    ]

    def get(repo, author):
        info = api.model_info(repo, files_metadata=True)
        files = {f.rfilename: f.size for f in info.siblings or []}
        card = getattr(info, "card_data", None)
        return _variants(
            repo,
            files,
            author,
            _first(getattr(card, "base_model", None)),
            _first(getattr(card, "base_model_revision", None)),
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        return tuple(v for group in pool.map(lambda item: get(*item), repos) for v in group)


def _first(value) -> str | None:
    """A model card's base_model value (a repo id, or a list of them: the first) as one repo id."""
    if isinstance(value, list):
        value = value[0] if value else None
    return (value.strip("'\" ") or None) if isinstance(value, str) else None


def _front_matter(readme: str, key: str) -> str | None:
    """The first value of `key` in a README's YAML front matter (`key: value`, or the first `- value` of a list)."""
    match = (
        re.search(rf"(?m)^{key}:[ \t]*([^\s\[\]-][^\s]*)[ \t]*$", readme)
        or re.search(rf"(?m)^{key}:[ \t]*\n[ \t]*-[ \t]*([^\s]+)", readme)
        or re.search(rf"(?m)^{key}:[ \t]*\[[ \t]*([^\s,\]]+)", readme)
    )
    return _first(match.group(1)) if match else None


def _cache_variants(cache_dir: Path) -> list[Variant]:
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.errors import CacheNotFound

    try:
        cache = scan_cache_dir(cache_dir)
    except (CacheNotFound, OSError, ValueError):
        return []
    out = []
    for repo in cache.repos:
        author = repo.repo_id.split("/", 1)[0]
        if repo.repo_type != "model" or author not in AUTHORS or not parse_repo(repo.repo_id) or not repo.revisions:
            continue
        revisions = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
        main = next((r for r in repo.revisions if "main" in r.refs), None)
        if main:
            revisions.remove(main)
            revisions.insert(0, main)
        selected = None
        for rev in revisions:
            files = {f.file_path.relative_to(rev.snapshot_path).as_posix(): f.size_on_disk for f in rev.files}
            weights = _cached_weight_paths(rev.snapshot_path, parse_repo(repo.repo_id)[2], cache_root=cache_dir)
            if weights is not None:
                selected = rev, files, weights
                break
        if selected is None:
            continue
        revision, files, weights = selected
        if parse_repo(repo.repo_id)[2] != "GGUF":
            weight_names = {p.relative_to(revision.snapshot_path).as_posix() for p in weights}
            files = {
                name: size for name, size in files.items() if not name.endswith(".safetensors") or name in weight_names
            }
        base_repo = base_revision = None
        if parse_repo(repo.repo_id)[2] == "GGUF" and not any(
            name in files for name in ("tokenizer.json", "CALIBRATION.json")
        ):
            readme = next((f.file_path for f in revision.files if f.file_name == "README.md"), None)
            if readme and readme.is_file():
                text = readme.read_text(encoding="utf-8", errors="replace")
                base_repo = _front_matter(text, "base_model")
                if base_repo:
                    base_revision = _front_matter(text, "base_model_revision")

        out += _variants(repo.repo_id, files, author, base_repo, base_revision, revision.commit_hash)
    return out


def list_variants(refresh: bool = False, cache_dir: Path | None = None) -> tuple[list[Variant], str]:
    """All variants from the Hub (cached in this process); offline, the ones in the selected cache."""
    if refresh:
        _hub_variants.cache_clear()
    try:
        return list(_hub_variants()), "hub"
    except Exception:  # noqa: BLE001 — cache fallback is expected when the Hub is unavailable
        if cache_dir is None:
            from huggingface_hub.constants import HF_HUB_CACHE

            cache_dir = Path(HF_HUB_CACHE)
        return _cache_variants(cache_dir), "cache"


def _cuda_graph(v: Variant, hw: Hardware) -> str | None:
    if hw.platform != "cuda":
        return _text("cuda_graph_gpu")
    if v.port not in ("bf16", "FP8"):
        return _text("cuda_graph_port", port=v.port)
    if hw.cuda_capability and hw.cuda_capability < (8, 0):
        return _text("cuda_graph_capability")
    return None


def omni_fast(hw: Hardware) -> bool:
    """The upstream Gemma fast default: FA3 on Hopper or FlexAttention on sm_120."""
    return hw.platform == "cuda" and ("gemma-fast" in hw.engines or (hw.cuda_capability or (0, 0))[0] == 12)


def _quantized_hardware_reason(v: Variant, hw: Hardware) -> str | None:
    """Stored low-precision checkpoints require their native device, regardless of local Execution mode."""
    cap = hw.cuda_capability or (0, 0)
    if v.port == "FP8" and (hw.platform != "cuda" or cap < (8, 9) or "rocm" in hw.engines):
        return _text("fp8_hardware")
    if v.port == "NVFP4" and (hw.platform != "cuda" or cap < (10, 0) or "rocm" in hw.engines):
        return _text("nvfp4_hardware")
    return None


def _mode(v: Variant, hw: Hardware) -> tuple[str | None, str | None]:
    """(basal-serve --mode, None) or (None, why this machine cannot serve the variant)."""
    cap = hw.cuda_capability or (0, 0)
    hardware_reason = _quantized_hardware_reason(v, hw)
    if hardware_reason:
        return None, hardware_reason
    if v.port == "FP8":
        if v.family == CURRENT_TEXT_FAMILY:  # loaded as stored by the basal engine
            return "fast", None
        if "vllm" not in hw.engines:
            return None, _text("fp8_vllm")
        return "vllm", None
    if v.port == "NVFP4":
        if "vllm" not in hw.engines:
            return None, _text("nvfp4_vllm")
        return "vllm", None
    if v.port.startswith("MLX"):
        if hw.platform != "apple":
            return None, _text("mlx_hardware")
        if "mlx" not in hw.engines:
            return None, _text("mlx_dependency")
        return "mlx", None
    if v.port == "GGUF":
        if v.gguf_file and v.weights_only and v.base_repo is None:
            return None, _text("gguf_base")
        if "gguf" not in hw.engines:
            return None, _text("gguf_dependency")
        return "gguf", None
    if v.recurrent:  # basal-serve defaults to fast on Hopper with fla, eager elsewhere
        fast = False
        if hw.platform == "cuda" and "fla" in hw.engines:
            from basal import gdn_graph

            architectures = getattr(gdn_graph, "ACCELERATED_ARCHITECTURES", None)
            fast = cap in architectures if architectures is not None else cap[0] == 9
        return ("fast" if fast else "eager"), None
    if hw.platform == "cuda":
        if hw.cuda_capability and cap < (8, 0) and not v.experimental:
            return None, _text("cuda_capability")
        return ("eager" if v.experimental and not omni_fast(hw) else "fast"), None
    if hw.platform == "apple":
        if "mlx" in hw.engines:
            return "mlx", None
        if v.family == "attached":
            return "mps", None
        if v.experimental:
            return None, _text("omni_apple_dependency")
        return "mps", None
    if "tpu" in hw.engines and not v.experimental:
        return "tpu", None
    if v.family == "attached":
        return "eager", None
    if v.experimental:
        return None, _text("omni_hardware")
    return "eager", None


def _media_mode(v: Variant, hw: Hardware) -> tuple[str | None, str | None]:
    """("eager", None) when this machine can serve the variant with --media on, else (None, why not)."""
    if not v.media:
        return None, _text("media_absent")
    if "media" not in hw.engines:
        return None, _text("media_dependency")
    return "eager", None


def _fit(est: int | None, budget: int | None) -> str:
    if est is None or budget is None:
        return "unknown"
    if est <= 0.85 * budget:
        return "fits"
    if est <= budget:
        return "tight"
    return "too_large"


def is_graph_backend(mode):
    from basal.server import MODES

    return MODES.get(mode, (None,))[0] == "graph"


def graph_memory_bytes(value):
    """Convert graph GiB to bytes without overflowing the floating-point estimate."""
    if value > sys.float_info.max / GIB:
        raise ValueError("load option graph_memory_gb is too large to convert to bytes")
    try:
        return int(value * GIB)
    except (OverflowError, ValueError):
        raise ValueError("load option graph_memory_gb is too large to convert to bytes") from None


def assess(v: Variant, hw: Hardware, options: dict | None = None) -> Assessment:
    mode, reason = _mode(v, hw)
    overhead = GIB
    effective_mode = (options or {}).get("mode") or mode
    if effective_mode in GRAPH_ENGINE_MODES:
        graph_memory = (options or {}).get("graph_memory_gb") if is_graph_backend(effective_mode) else None
        overhead = graph_memory_bytes(graph_memory) if graph_memory else GRAPH_ENGINE_OVERHEAD
    est = int(v.weights_bytes * 1.2) + overhead if v.weights_bytes is not None else None  # weights + runtime + KV cache
    fit = _fit(est, hw.memory_bytes) if hw.memory_bytes else "unknown"
    fit_now = _fit(est, hw.available_bytes)
    media_mode, media_reason = _media_mode(v, hw)
    return Assessment(v, mode is not None, reason, mode, est, fit, fit_now, media_mode, media_reason)


def preferred_format(hw: Hardware) -> str:
    """The format label to recommend on this machine."""
    if hw.platform == "cuda":
        name = hw.device_name.upper()
        if (
            "rocm" not in hw.engines
            and (hw.cuda_capability or (0, 0)) >= (8, 9)
            and not any(gpu in name for gpu in _BF16_GPUS)
        ):
            return "FP8"
        return "bf16"
    if hw.platform == "apple" and "mlx" in hw.engines:
        return "MLX 8-bit"
    if "gguf" in hw.engines:
        return "GGUF Q8_0"
    return "bf16"


def _gb_number(size: int | None) -> float | None:
    return None if size is None else float(f"{size / 1_000_000_000:.1f}")


def _gb(size: int | None) -> str:
    return "—" if size is None else f"{size / 1_000_000_000:.1f} GB"


def suggest(items: list[Assessment], hw: Hardware, *, packed: bool = True) -> list[dict]:
    """Return up to five localized suggestion slots: recommended, best_quality, fastest, lightest and multimodal.

    A slot is omitted when it has no eligible candidate; best_quality and fastest are also omitted when their
    candidate duplicates another core slot. Lightest and multimodal are selected independently and may share a model.
    Candidates must fit the memory budget and available memory now; a comfortable fit wins over a tight one. Where
    available memory is unknown, the budget fit stands in for it.
    """

    def now(a: Assessment) -> str:
        return a.fit if a.fit_now == "unknown" else a.fit_now

    def largest(pool: list[Assessment]) -> Assessment | None:
        pool = [a for a in pool if now(a) == "fits"] or [a for a in pool if now(a) == "tight"]
        return max(pool, key=lambda a: TIER_ORDER.get(a.variant.tier, -1), default=None)

    fitting = [
        a
        for a in items
        if a.variant.family != "attached" and not a.variant.community and a.fit != "too_large" and now(a) != "too_large"
    ]
    text = [a for a in fitting if a.runnable and not a.variant.experimental]
    families = sorted({a.variant.family for a in text}, reverse=True)
    suggestions = []
    if families:
        family = CURRENT_TEXT_FAMILY if CURRENT_TEXT_FAMILY in families else families[0]
        family_items = [a for a in text if a.variant.family == family]
        preferred = [a for a in family_items if a.variant.label == preferred_format(hw)]
        fits = [a for a in family_items if now(a) == "fits"]
        preferred_fits = [a for a in preferred if now(a) == "fits"]
        pool = preferred_fits or fits or preferred or family_items
        by_tier = {a.variant.tier: a for a in sorted(pool, key=lambda a: now(a) != "fits", reverse=True)}
        smallest = by_tier[min(by_tier, key=lambda tier: TIER_ORDER.get(tier, 99))]
        large = by_tier.get("4.5B")
        recommended = large if large and now(large) == "fits" else by_tier.get("mini", smallest)
        best = largest(pool)
        best = best if best and now(best) == "fits" else None
        fastest = by_tier.get("mini")
        if recommended:
            available = hw.available_bytes is not None
            memory = _gb_number(hw.available_bytes if available else hw.memory_bytes)
            v = recommended.variant
            params = {
                "tier": v.tier,
                "label": v.label,
                "estimate": _gb_number(recommended.est_memory_bytes),
                "memory": memory,
            }
            code = (
                "suggest_recommended"
                if available
                else "suggest_recommended_budget"
                if memory is not None
                else "suggest_recommended_unknown"
            )
            if (
                packed
                and hw.platform == "apple"
                and "mlx" in hw.engines
                and v.family in ("basal-1.0", "basal-1.5", "basal-2.0")
                and (v.port == "bf16" or v.port.startswith("MLX"))
            ):
                code = (
                    "suggest_packed"
                    if available
                    else "suggest_packed_budget"
                    if memory is not None
                    else "suggest_packed_unknown"
                )
            suggestions.append(
                _suggestion(
                    "recommended",
                    v.id,
                    code,
                    reasons=_suggestion_reasons(
                        "recommended", recommended, preferred_format_selected=v.label == preferred_format(hw)
                    ),
                    **params,
                )
            )
        if best and best is not recommended:
            suggestions.append(
                _suggestion(
                    "best_quality",
                    best.variant.id,
                    "suggest_best",
                    reasons=_suggestion_reasons("best_quality", best),
                    estimate=_gb_number(best.est_memory_bytes),
                )
            )
        if fastest and fastest not in (recommended, best):
            suggestions.append(
                _suggestion(
                    "fastest",
                    fastest.variant.id,
                    "suggest_fastest",
                    reasons=_suggestion_reasons("fastest", fastest),
                    estimate=_gb_number(fastest.est_memory_bytes),
                )
            )
    light = [a for a in fitting if a.runnable and a.variant.recurrent]
    if light:
        pick = next((a for a in light if a.variant.label == preferred_format(hw)), None) or next(
            (a for a in light if a.variant.port == "bf16"), light[0]
        )
        suggestions.append(
            _suggestion(
                "lightest",
                pick.variant.id,
                "suggest_lightest",
                reasons=_suggestion_reasons("lightest", pick),
                tier=pick.variant.tier,
                estimate=_gb_number(pick.est_memory_bytes),
                mode=pick.mode,
            )
        )
    multimodal = largest([a for a in fitting if a.variant.media])
    if multimodal:
        media_available = multimodal.media_mode is not None and multimodal.media_reason is None
        media_mode = multimodal.media_mode or "eager"
        media_reason_code = message_fields(multimodal.media_reason, "media_dependency")[0]
        suggestions.append(
            {
                **_suggestion(
                    "multimodal",
                    multimodal.variant.id,
                    "suggest_multimodal",
                    reasons=_suggestion_reasons("multimodal", multimodal),
                    kinds=list(multimodal.variant.media),
                    mode=media_mode,
                ),
                "mode": media_mode,
                "media": True,
                "media_available": media_available,
                "media_reason": multimodal.media_reason,
                "media_reason_code": media_reason_code,
                "media_reason_params": {},
                "media_setup": None if media_available else "#backends",
            }
        )
    return suggestions


def _optional(name: str) -> bool:
    """Files the default serving modes never read: the 4.5B's thinking-mode model (think/, a second full copy)."""
    return name.startswith("think/")


# engine 2.5's prepared start-up kernels (prepared/<key>/, one per GPU class and engine version). basal-ui downloads them
# with the model: it passes basal-serve the snapshot directory, where --prepared auto finds them (prepared.locate); the
# engine fetches them itself only for a Hugging Face id. A snapshot without them (downloaded before the repository
# shipped them) is still complete: without kernels for its GPU, basal-serve compiles as on a cold start.
PREPARED = "prepared/*"


def download_kwargs(v: Variant, revision: str | None = None) -> dict:
    """snapshot_download filters for one variant and optional pinned revision."""
    kwargs = {"allow_patterns": [v.gguf_file, *_BASE_FILES]} if v.port == "GGUF" else {"ignore_patterns": ["think/*"]}
    revision = revision if revision is not None else v.cache_revision
    if revision is not None:
        kwargs["revision"] = revision
    return kwargs


def base_dir(v: Variant, cache_dir: Path) -> Path | None:
    """The cached base model metadata snapshot required to serve a weights-only GGUF."""
    if not v.base_repo:
        return None
    from huggingface_hub import snapshot_download

    try:
        path = Path(
            snapshot_download(
                v.base_repo,
                cache_dir=cache_dir,
                local_files_only=True,
                allow_patterns=list(_BASE_FILES),
                **_base_revision(v),
            )
        )
    except Exception:  # noqa: BLE001 — an absent or partial snapshot is not downloaded
        return None
    return path if all((path / name).is_file() for name in ("tokenizer.json", "CALIBRATION.json")) else None


def _base_revision(v: Variant) -> dict:
    return {"revision": v.base_revision} if v.base_revision else {}


def _attached_weights_complete(path: Path) -> bool:
    try:
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        expected = {f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)}
        return set(index["weight_map"].values()) == expected and all(
            (path / name).is_file() and (path / name).stat().st_size > 0 for name in expected
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _attached_weight_sources(v: Variant, cache_root: Path, trusted_source: Path | None) -> set[Path]:
    if trusted_source is None:
        if not v.cache_revision:
            return set()
        trusted_source = cache_root / f"models--{v.repo.replace('/', '--')}" / "snapshots" / v.cache_revision
    trusted_source = Path(trusted_source)
    weights = _cached_weight_paths(trusted_source, v.port, cache_root=cache_root)
    if not weights:
        return set()
    try:
        return {trusted_source.resolve(), *(path.resolve() for path in weights)}
    except (OSError, RuntimeError):
        return set()


def _validated_download(
    v: Variant,
    cache_dir: Path,
    revision: str | None = None,
    trusted_weight_source: Path | None = None,
) -> tuple[Path, list[Path]] | None:
    if v.local_dir is not None:
        path = Path(v.local_dir)
        if v.family == "attached" and (
            v.cache_revision != ATTACH_REVISION or path.parent.is_symlink() or path.is_symlink()
        ):
            return None
        try:
            meta = json.loads((path / "basal.json").read_text(encoding="utf-8"))
            cal = json.loads((path / "CALIBRATION.json").read_text(encoding="utf-8"))
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            weights = _variant_weight_paths(v, path, cache_dir, trusted_weight_source)
            valid = (
                _attached_weights_complete(path)
                and meta.get("attached", {}).get("base") == v.repo
                and (v.cache_revision is None or meta.get("attached", {}).get("revision") == v.cache_revision)
                and meta.get("readout")
                and type(v.attached_format) is int
                and meta.get("prompt") == v.attached_format
                and v.attached_format in (1, 2)
                and isinstance(cal, dict)
                and isinstance(config, dict)
                and (path / "config.json").is_file()
                and (path / "tokenizer.json").is_file()
                and weights
                and all(weight.stat().st_size > 0 for weight in weights)
            )
            return (path, weights) if valid else None
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            return None
    from huggingface_hub import snapshot_download

    kwargs = download_kwargs(v, revision)
    if "ignore_patterns" in kwargs:  # huggingface_hub: any kept file missing makes the snapshot incomplete
        kwargs["ignore_patterns"] = [*kwargs["ignore_patterns"], PREPARED]
    try:
        path = Path(snapshot_download(v.repo, cache_dir=cache_dir, local_files_only=True, **kwargs))
    except Exception:  # noqa: BLE001 — an absent or partial snapshot is not downloaded
        return None
    weights = _cached_weight_paths(path, v.port, v.gguf_file, cache_root=cache_dir)
    if (
        not weights
        or (v.family == "attached-base" and not _attached_weights_complete(path))
        or (v.base_repo and base_dir(v, cache_dir) is None)
    ):
        return None
    return path, weights


def is_downloaded(
    v: Variant,
    cache_dir: Path,
    revision: str | None = None,
    *,
    trusted_weight_source: Path | None = None,
) -> Path | None:
    """The local snapshot directory if the weights and any required base metadata are cached."""
    validated = _validated_download(v, cache_dir, revision, trusted_weight_source)
    return validated[0] if validated else None


def _variant_weight_paths(
    v: Variant, path: Path, cache_root: Path, trusted_weight_source: Path | None = None
) -> list[Path] | None:
    trusted_paths = _attached_weight_sources(v, cache_root, trusted_weight_source) if v.family == "attached" else ()
    return _cached_weight_paths(path, v.port, v.gguf_file, cache_root=cache_root, trusted_paths=trusted_paths)


def _contained_weight_path(candidate, snapshot_path, cache_root, trusted_paths=()) -> bool:
    """Whether a file resolves inside its snapshot, its repository's pinned Hub blobs, or an explicitly trusted base.

    A `models--…` entry of the configured root may itself be a link into another cache (a private models root that
    points at the Hub cache): the layout is then checked in the cache that really holds the repository."""
    try:
        resolved = Path(candidate).resolve()
        snapshot = Path(snapshot_path).resolve()
        cache = Path(cache_root).resolve()
        if not resolved.is_file():
            return False
        if resolved.is_relative_to(snapshot):
            return True
        for trusted in trusted_paths:
            trusted = Path(trusted).resolve()
            if resolved == trusted or (trusted.is_dir() and resolved.is_relative_to(trusted)):
                return True
        parts = Path(snapshot_path).parts
        if len(parts) < 3 or not parts[-3].startswith("models--") or parts[-2] != "snapshots":
            return False
        repo_root = (cache / parts[-3]).resolve()  # the configured root's entry, wherever it really lives
        real_cache = repo_root.parent
        if snapshot != repo_root / "snapshots" / parts[-1]:
            return False
        repo_blobs = repo_root / "blobs"
        if repo_blobs.is_symlink():
            return False
        repo_blob_root = repo_blobs.resolve()
        if repo_blob_root.is_relative_to(repo_root) and resolved.is_relative_to(repo_blob_root):
            name = resolved.relative_to(repo_blob_root).parts
            if len(name) == 1 and re.fullmatch(r"[0-9a-f]{64}", name[0]):
                return True
        shared_blob_root = (real_cache / "blobs").resolve()
        if shared_blob_root.is_relative_to(real_cache) and resolved.is_relative_to(shared_blob_root):
            parts = resolved.relative_to(shared_blob_root).parts
            return len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[1]) is not None and parts[0] == parts[1][:2]
        return False
    except (OSError, RuntimeError, ValueError):
        return False


def _cached_weight_paths(
    path: Path,
    port: str,
    gguf_file: str | None = None,
    *,
    cache_root: Path,
    trusted_paths=(),
) -> list[Path] | None:
    """Validated weight files in a snapshot, or None when its index or files are incomplete."""
    if gguf_file:
        relative = Path(gguf_file)
        if relative.is_absolute() or ".." in relative.parts:
            return None
        paths = [path / relative]
    elif port == "GGUF":
        paths = list(path.glob("*.gguf"))
    elif (path / "model.safetensors.index.json").exists():
        try:
            index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
            names = set(index["weight_map"].values())
            if not names or any(
                not isinstance(name, str)
                or Path(name).is_absolute()
                or ".." in Path(name).parts
                or not (path / name).absolute().is_relative_to(path.absolute())
                for name in names
            ):
                return None
            paths = [path / name for name in names]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
    else:
        paths = [p for p in path.glob("*.safetensors") if not _optional(p.name)]
    return paths if paths and all(_contained_weight_path(p, path, cache_root, trusted_paths) for p in paths) else None


def download(v: Variant, cache_dir: Path, tqdm_class=None, revision: str | None = None) -> str:
    """Download a variant and, when needed, its base model metadata snapshot."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(v.repo, cache_dir=cache_dir, tqdm_class=tqdm_class, **download_kwargs(v, revision))
    if v.base_repo:
        snapshot_download(
            v.base_repo,
            cache_dir=cache_dir,
            tqdm_class=tqdm_class,
            allow_patterns=list(_BASE_FILES),
            **_base_revision(v),
        )
    return path


def downloaded_bytes(v: Variant, cache_dir: Path) -> int | None:
    """Bytes of the variant's weights in the selected cache, None if not downloaded."""
    validated = _validated_download(v, cache_dir)
    if validated is None:
        return None
    _path, weights = validated
    return sum(weight.stat().st_size for weight in weights)


def delete(v: Variant, cache_dir: Path) -> int:
    """Remove the variant from the selected cache and return the bytes freed. GGUF repositories hold several
    variants, so only the variant's .gguf file goes, and the whole repository once no .gguf file is left."""
    if v.local_dir is not None:
        return 0
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.errors import CacheNotFound

    try:
        cache = scan_cache_dir(cache_dir)
    except (CacheNotFound, OSError, ValueError):
        return 0
    repo = next((r for r in cache.repos if r.repo_id == v.repo and r.repo_type == "model"), None)
    if repo is None:
        return 0
    freed = 0
    if v.gguf_file:
        target_name = Path(v.gguf_file).as_posix()
        if Path(v.gguf_file).is_absolute() or ".." in Path(v.gguf_file).parts:
            return 0
        files = [
            (file, file.file_path.relative_to(revision.snapshot_path).as_posix())
            for revision in repo.revisions
            for file in revision.files
        ]
        repo_blob_root = Path(cache_dir) / f"models--{v.repo.replace('/', '--')}" / "blobs"
        try:
            cache_root = Path(cache_dir).resolve()
            blob_root = repo_blob_root.resolve()
            owns_blobs = not repo_blob_root.is_symlink() and blob_root.is_relative_to(cache_root)
        except (OSError, RuntimeError):
            owns_blobs = False

        def referenced_elsewhere(file_path, blob_target):
            for other, _other_name in files:
                if other.file_path == file_path or not other.file_path.exists():
                    continue
                try:
                    if other.blob_path.resolve() == blob_target:
                        return True
                except (OSError, RuntimeError):
                    return True
            return False

        for file, relative_name in files:
            if relative_name != target_name:
                continue
            file_path, blob_path = file.file_path, file.blob_path
            try:
                size = file_path.stat().st_size
                file_target, blob_target = file_path.resolve(), blob_path.resolve()
            except FileNotFoundError:
                file_path.unlink(missing_ok=True)
                continue
            except (OSError, RuntimeError):
                continue
            referenced = referenced_elsewhere(file_path, blob_target)
            if file_path == blob_path and referenced:
                continue
            file_path.unlink(missing_ok=True)
            if file_target != blob_target:
                freed += size
            elif referenced:
                continue
            elif file_path == blob_path:
                freed += size
            elif owns_blobs and blob_target.is_relative_to(blob_root):
                blob_path.unlink(missing_ok=True)
                freed += size
        remaining_cache = scan_cache_dir(cache_dir)
        remaining_repo = next(
            (r for r in remaining_cache.repos if r.repo_id == v.repo and r.repo_type == "model"), None
        )
        if remaining_repo is not None and any(
            f.file_name.lower().endswith(".gguf") for rev in remaining_repo.revisions for f in rev.files
        ):
            return freed
        if remaining_repo is None:
            cache.delete_revisions(*[r.commit_hash for r in repo.revisions]).execute()
            return freed
        cache, repo = remaining_cache, remaining_repo
    freed += repo.size_on_disk
    cache.delete_revisions(*[r.commit_hash for r in repo.revisions]).execute()
    return freed


def serve_args(
    v: Variant, local_dir: Path, mode: str, media_platform: str | None = None, platform: str | None = None
) -> list[str]:
    """basal-serve arguments; media_platform (the Hardware.platform) serves with images / audio (--media on)."""
    if media_platform:
        if mode == "vllm":
            return ["--model", str(local_dir), "--mode", "vllm", "--media", "on"]
        args = ["--model", str(local_dir), "--mode", "eager", "--media", "on"]
        return args + {"apple": ["--device", "mps"], "cpu": ["--device", "cpu"]}.get(media_platform, [])
    args = ["--model", str(local_dir), "--mode", mode]
    if v.base_repo and v.gguf_file:
        model_dir = base_dir(v, local_dir.parents[2])
        if model_dir is None:
            raise FileNotFoundError(f"base model metadata is not downloaded: {v.base_repo}")
        args[1] = str(model_dir)
    if v.port == "GGUF":
        args += ["--gguf", str(local_dir / v.gguf_file)]
    if mode == "eager" and v.port == "bf16" and platform == "cpu":
        args += ["--device", "cpu"]
    return args
