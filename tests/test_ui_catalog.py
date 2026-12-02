import json
import math
import re
from pathlib import Path

import pytest

from basal_ui import catalog
from basal_ui.catalog import (
    Variant,
    _label,
    _media_mode,
    _variants,
    assess,
    base_dir,
    delete,
    download,
    download_kwargs,
    downloaded_bytes,
    is_downloaded,
    parse_repo,
    serve_args,
    suggest,
)
from basal_ui.hardware import Hardware


def hw(platform="cuda", name="H100", cap=(9, 0), engines=frozenset({"cuda"}), memory=80 * 1024**3, available=None):
    return Hardware(platform, name, memory, memory, cap, engines, available)


def variant(repo="Remek/basal-2.0-4.5B", port=None, size=None, gguf=None):
    family, tier, parsed_port = parse_repo(repo)
    port = port or parsed_port
    size = size if size is not None else int({"mini": 2, "4.5B": 8, "max": 12, "ultra": 16}.get(tier, 8) * 1024**3)
    return Variant(
        f"{repo}:{gguf}" if gguf else repo,
        repo,
        family,
        tier,
        port,
        _label(port, gguf),
        gguf,
        size,
        family.startswith("basal-omni"),
        recurrent=(family, tier) in catalog.RECURRENT_MODELS,
    )


def test_hardware_detects_media_engine(monkeypatch):
    from basal_ui import hardware

    find_spec = hardware.importlib.util.find_spec
    packages = {"PIL", "soundfile", "scipy", "torchvision"}
    hardware._static.cache_clear()
    try:
        monkeypatch.setattr(
            hardware.importlib.util, "find_spec", lambda name: object() if name in packages else find_spec(name)
        )
        assert "media" in hardware.detect().engines
        monkeypatch.setattr(
            hardware.importlib.util, "find_spec", lambda name: None if name == "torchvision" else find_spec(name)
        )
        hardware._static.cache_clear()
        assert "media" not in hardware.detect().engines
    finally:
        hardware._static.cache_clear()


def test_media_kinds_and_mode_eligibility():
    for tier, kinds in (("mini", ("image", "audio")), ("max", ("image", "audio")), ("ultra", ("image",))):
        (v,) = _variants(f"Remek/basal-omni-1.0-{tier}", {})
        assert v.media == kinds
        (mlx,) = _variants(f"Remek/basal-omni-1.0-{tier}-MLX-8bit", {})
        assert mlx.media == ()
    for repo in ("Remek/basal-omni-1.1-max", "Remek/basal-omni-1.0-mini-MLX"):
        (v,) = _variants(repo, {})
        assert v.media == ()

    v = _variants("Remek/basal-omni-1.0-mini", {})[0]
    for platform in ("cuda", "apple", "cpu"):
        assert _media_mode(v, hw(platform, engines=frozenset({"media"}))) == ("eager", None)
        mode, reason = _media_mode(v, hw(platform, engines=frozenset()))
        assert mode is None and "install basal[media]" in reason
    assert (
        _media_mode(_variants("Remek/basal-2.0-mini", {})[0], hw())[1]
        == "this checkpoint has no image or audio encoder"
    )


def test_media_serve_args_devices():
    v = _variants("Remek/basal-omni-1.0-mini", {})[0]
    for platform, device in (("cuda", []), ("apple", ["--device", "mps"]), ("cpu", ["--device", "cpu"])):
        args = serve_args(v, Path("/model"), "mlx", media_platform=platform)
        assert args == ["--model", "/model", "--mode", "eager", "--media", "on", *device]


def test_parse_repo_contract_names():
    assert parse_repo("Remek/basal-omni-1.0-max-GGUF") == ("basal-omni-1.0", "max", "GGUF")
    assert parse_repo("Remek/basal-2.0-4.5B-MLX-8bit") == ("basal-2.0", "4.5B", "MLX-8bit")
    assert parse_repo("Remek/basalt-1.0-4.5B") is None
    assert parse_repo("Remek/basal-1.0-4.5B-GGUF-extra") is None
    assert parse_repo("Remek/basal-omni-pico") == ("basal-omni", "pico", "bf16")
    assert parse_repo("Remek/basal-omni-pico-GGUF") == ("basal-omni", "pico", "GGUF")
    assert parse_repo("Remek/basal-pico") is None
    assert parse_repo("Remek/basal-omni-1.0-pico") is None


def test_quantisation_reads_the_repo_markers():
    mlx = variant("Remek/basal-2.0-mini-MLX-8bit")
    config = {"quantization": {"bits": 8, "group_size": 64, "mode": "affine"}}
    assert catalog.quantisation(mlx, None, config)["scheme"] == "MLX affine 8-bit, group size 64"
    gguf = variant("Remek/basal-omni-pico-GGUF", "GGUF", gguf="basal-omni-pico-Q8_0.gguf")
    assert catalog.quantisation(gguf, None, None)["scheme"] == "GGUF Q8_0"
    fp8 = variant("Remek/basal-omni-1.0-mini-FP8")
    basal_json = {"quantization": "ModelOpt FP8 of the language model", "engine": "basal-serve --mode vllm"}
    assert catalog.quantisation(fp8, basal_json, {"quantization_config": {"quant_algo": "FP8"}}) == {
        "scheme": "FP8",
        "description": basal_json["quantization"],
        "engine": basal_json["engine"],
    }
    assert catalog.quantisation(fp8, None, None) == {"scheme": None, "description": None, "engine": None}


def test_assessment_runtime_engines_and_fit_boundaries():
    fp8 = variant("Remek/basal-2.0-4.5B-FP8", "FP8")
    assert assess(fp8, hw(cap=(8, 9))).runnable
    assert not assess(fp8, hw(cap=(8, 6))).runnable
    mlx = variant("Remek/basal-2.0-4.5B-MLX-8bit", "MLX-8bit")
    assert not assess(mlx, hw(platform="cuda", engines=frozenset({"cuda"}))).runnable
    assert assess(mlx, hw(platform="apple", cap=None, engines=frozenset({"mlx"}))).runnable
    gguf = variant("Remek/basal-2.0-4.5B-GGUF", "GGUF", gguf="model-Q8_0.gguf")
    a = assess(gguf, hw(engines=frozenset()))
    assert not a.runnable and "basal[gguf]" in a.reason
    assert not assess(
        variant("Remek/basal-omni-1.0-mini", "bf16"), hw(platform="cpu", cap=None, engines=frozenset())
    ).runnable
    size = 10 * 1024**3
    v = variant(size=size)
    budget = size * 1.2 + 4 * 1024**3  # the H100 default is fast: the CUDA graph engine's overhead
    apple = hw("apple", "M4 Max", None, frozenset({"mlx"}), 64 * 1024**3)
    assert assess(v, apple).est_memory_bytes == int(size * 1.2) + 1024**3
    assert assess(v, hw(memory=math.ceil(budget / 0.85))).fit == "fits"
    assert assess(v, hw(memory=int(budget))).fit == "tight"
    assert assess(v, hw(memory=int(budget), available=math.ceil(budget / 0.85))).fit_now == "fits"
    assert assess(v, hw(memory=int(budget), available=int(budget))).fit_now == "tight"
    assert assess(v, hw(memory=int(budget), available=0)).fit_now == "too_large"
    unknown = Variant("unknown", "Remek/basal-2.0-4.5B", "basal-2.0", "4.5B", "bf16", "bf16", None, None, False)
    assert assess(unknown, hw()).fit == "unknown"
    assert assess(v, hw()).fit_now == "unknown"
    weights_4_5b = variant(size=9_510_000_000)  # basal-2.0-4.5B in bf16, --mode fast measured 14.4-15.2 GB
    assert (
        assess(weights_4_5b, Hardware("cuda", "RTX 4060 Ti", 17_179_869_184, None, (8, 9), frozenset({"cuda"}))).fit
        == "tight"
    )
    assert (
        assess(weights_4_5b, Hardware("cuda", "RTX 4090", 25_769_803_776, None, (8, 9), frozenset({"cuda"}))).fit
        == "fits"
    )


def test_suggestions_by_hardware_and_available_memory():
    def choices(hw_, repos):  # built the way the catalog builds them, so basal-omni bf16 carries its media kinds
        return suggest(
            [assess(_variants(repo, {"model.safetensors": variant(repo).weights_bytes})[0], hw_) for repo in repos], hw_
        )

    apple = hw("apple", "M4 Max", None, frozenset({"mlx"}), 24 * 1024**3, 6 * 1024**3)
    repos = ["Remek/basal-2.0-4.5B-MLX-8bit", "Remek/basal-2.0-max-MLX-8bit", "Remek/basal-2.0-mini-MLX-8bit"]
    cards = choices(apple, repos)
    assert cards[0]["slot"] == "recommended"
    assert cards[0]["id"] == "Remek/basal-2.0-mini-MLX-8bit"
    assert cards[0]["why"].endswith("; about 1.5x faster with --mlx-packed (Load options)")
    bf16_fallback = suggest([assess(variant("Remek/basal-2.0-mini"), apple)], apple)
    assert bf16_fallback[0]["slot"] == "recommended"
    assert "Preferred family and format" not in bf16_fallback[0]["reasons"][-1]
    assert "preferred format is unavailable or does not fit" in bf16_fallback[0]["reasons"][-1]

    dc = hw("cuda", "H100", (9, 0), frozenset({"cuda"}), 80 * 1024**3, 70 * 1024**3)
    cards = choices(dc, ["Remek/basal-2.0-mini", "Remek/basal-2.0-4.5B", "Remek/basal-2.0-max"])
    assert [(card["slot"], card["id"]) for card in cards[:3]] == [
        ("recommended", "Remek/basal-2.0-4.5B"),
        ("best_quality", "Remek/basal-2.0-max"),
        ("fastest", "Remek/basal-2.0-mini"),
    ]
    assert cards[0]["why"] == "4.5B in bf16: needs about 14.6 GB of 75.2 GB available"
    assert "--mlx-packed" not in cards[0]["why"]

    omni = "Remek/basal-omni-1.0-mini"
    without_media = choices(dc, [omni])
    assert without_media[-1]["slot"] == "multimodal"
    assert without_media[-1]["media"] is True and without_media[-1]["media_available"] is False
    assert without_media[-1]["media_reason_code"] == "media_dependency"
    assert "available Backend and Execution mode" not in without_media[-1]["reasons"]
    assert without_media[-1]["media_setup"] == "#backends"
    media_hw = hw("cuda", "H100", (9, 0), frozenset({"cuda", "media"}), 80 * 1024**3, 70 * 1024**3)
    media_cards = choices(media_hw, [omni])
    media_card = next(card for card in media_cards if card["slot"] == "multimodal")
    assert media_card["id"] == omni
    assert media_card["media"] is True and media_card["media_available"] is True
    assert media_card["mode"] == "eager"
    assert media_card["media_setup"] is None and media_card["media_reason_code"] is None


def test_single_multimodal_suggestion_when_no_text_model_is_runnable():
    host = hw("cpu", "CPU", None, frozenset({"media"}), 16 * 1024**3, 12 * 1024**3)
    repo = "Remek/basal-omni-1.0-mini"
    model = _variants(repo, {"model.safetensors": variant(repo).weights_bytes})[0]
    candidate = assess(model, host)

    cards = suggest([candidate], host)

    assert candidate.variant.media == ("image", "audio")
    assert not candidate.runnable and candidate.media_mode == "eager" and candidate.media_reason is None
    assert [(card["slot"], card["id"]) for card in cards] == [("multimodal", repo)]
    assert cards[0]["reasons"][-1] == (
        "Largest image/audio-capable checkpoint; a tight fit may be selected when none fits comfortably."
    )


def test_suggestion_codes_reproduce_english_text_with_structured_params():
    apple = hw("apple", "M4 Max", None, frozenset({"mlx"}), 24 * 1024**3, 6 * 1024**3)
    repos = ["Remek/basal-2.0-mini-MLX-8bit", "Remek/basal-2.0-4.5B-MLX-8bit"]
    cards = suggest([assess(variant(repo), apple) for repo in repos], apple)
    assert cards[0]["why_code"] == "suggest_packed"
    assert cards[0]["why_params"] == {"tier": "mini", "label": "MLX 8-bit", "estimate": 3.7, "memory": 6.4}

    for card in cards:
        template = catalog.ASSESSMENT_TEMPLATES[card["why_code"]]
        assert set(card["why_params"]) == set(re.findall(r"\{(\w+)\}", template))
        assert card["why"] == catalog._format_message(card["why_code"], card["why_params"])
        for key, value in card["why_params"].items():
            if key in ("estimate", "memory"):
                assert isinstance(value, (int, float))
            elif key == "kinds":
                assert isinstance(value, list) and set(value) <= {"image", "audio"}
            else:
                assert isinstance(value, str) and not any(
                    word in value for word in ("available", "budget", "images and audio")
                )

    budget = hw("cpu", "CPU", None, frozenset(), 8 * 1024**3, None)
    budget_card = suggest([assess(variant("Remek/basal-2.0-mini"), budget)], budget)[0]
    assert budget_card["why_code"] == "suggest_recommended_budget"
    assert budget_card["why"] == catalog._format_message(budget_card["why_code"], budget_card["why_params"])
    unknown_size = Variant("mini", "Remek/basal-2.0-mini", "basal-2.0", "mini", "bf16", "bf16", None, None, False)
    unknown_card = suggest([assess(unknown_size, budget)], budget)[0]
    assert unknown_card["why_params"]["estimate"] is None
    assert unknown_card["why"] == "mini in bf16: needs about — of a 8.6 GB budget"
    source = (Path(__file__).parents[1] / "basal_ui/static/i18n.js").read_text()
    polish = dict(re.findall(r'"code:([^"]+)": "([^"]*)"', source))[unknown_card["why_code"]]
    translated = polish.format(**{**unknown_card["why_params"], "estimate": "—", "memory": 8.6})
    assert translated.replace("— GB", "—") == "mini w formacie bf16: potrzeba około — z budżetu 8.6 GB"


def test_server_templates_have_matching_polish_placeholders():
    from basal_ui import backends, options
    from basal_ui.jobs import PHASE_TEMPLATES

    source = (Path(__file__).parents[1] / "basal_ui/static/i18n.js").read_text()
    translated = dict(re.findall(r'"code:([^"]+)": "([^"]*)"', source))
    tables = (catalog.ASSESSMENT_TEMPLATES, backends.BACKEND_TEMPLATES, options.OPTION_TEMPLATES, PHASE_TEMPLATES)
    for table in tables:
        for code, template in table.items():
            assert code in translated
            assert set(re.findall(r"\{(\w+)\}", template)) == set(re.findall(r"\{(\w+)\}", translated[code]))


def test_pico_is_recurrent_and_follows_basal_serve_default_modes():
    pico = variant("Remek/basal-omni-pico", size=1_700_000_000)
    assert pico.recurrent and pico.experimental and pico.media == ()
    (built,) = _variants("Remek/basal-omni-pico", {"model.safetensors": 1})
    assert built.recurrent and built.media == ()
    # basal-serve 2.4: fast on Hopper with flash-linear-attention, eager on other GPUs, Apple Silicon and the CPU
    assert assess(pico, hw(engines=frozenset({"cuda", "fla"}))).mode == "fast"
    for machine in (
        hw(),
        hw(cap=(8, 9), engines=frozenset({"cuda", "fla"})),
        hw("apple", "M4 Max", None, frozenset({"mlx"}), 64 * 1024**3),
        hw("cpu", "cpu", None, frozenset()),
    ):
        a = assess(pico, machine)
        assert a.runnable and a.mode == "eager"
    assert serve_args(pico, Path("/m"), "eager", platform="cpu")[-2:] == ["--device", "cpu"]
    gguf = variant("Remek/basal-omni-pico-GGUF", "GGUF", 900_000_000, "basal-omni-pico-Q8_0.gguf")
    assert assess(gguf, hw("cpu", "cpu", None, frozenset({"gguf"}))).mode == "gguf"


def test_lightest_suggestion_is_pico_in_the_preferred_format():
    pico = variant("Remek/basal-omni-pico", size=1_700_000_000)
    gguf = variant("Remek/basal-omni-pico-GGUF", "GGUF", 900_000_000, "basal-omni-pico-Q8_0.gguf")
    cpu = hw("cpu", "CPU", None, frozenset({"gguf"}), 64 * 1024**3, 64 * 1024**3)
    cards = suggest([assess(v, cpu) for v in (pico, gguf, variant())], cpu)
    (light,) = [card for card in cards if card["slot"] == "lightest"]
    assert light["id"] == gguf.id and light["why"].endswith("served with --mode gguf")
    apple = hw("apple", "M4 Max", None, frozenset({"mlx"}), 64 * 1024**3)
    cards = suggest([assess(v, apple) for v in (pico, gguf, variant("Remek/basal-2.0-mini-MLX-8bit"))], apple)
    assert [card["slot"] for card in cards] == ["recommended", "lightest"]
    assert cards[1]["id"] == pico.id and cards[1]["why"].endswith("served with --mode eager")


def test_available_memory_parses_macos_vm_stat(monkeypatch):
    from basal_ui import hardware

    output = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 10.\nPages inactive: 20.\nPages speculative: 3.\n"
    )
    monkeypatch.setattr(hardware.sys, "platform", "darwin")
    monkeypatch.setattr(hardware.subprocess, "check_output", lambda *args, **kwargs: output)
    assert hardware._available_bytes() == 33 * 16384


def test_memory_on_windows_comes_from_global_memory_status(monkeypatch):
    from basal_ui import hardware

    monkeypatch.setattr(hardware.sys, "platform", "win32")
    monkeypatch.setattr(hardware, "_windows_memory", lambda: (16 * 1024**3, 6 * 1024**3))
    assert hardware._ram() == 16 * 1024**3 and hardware._available_bytes() == 6 * 1024**3
    monkeypatch.setattr(hardware, "_windows_memory", lambda: None)
    assert hardware._ram() is None and hardware._available_bytes() is None


def test_gguf_launch_and_download_patterns():
    v = variant("Remek/basal-2.0-4.5B-GGUF", "GGUF", gguf="basal-2.0-4.5B-Q8_0.gguf")
    assert serve_args(v, Path("/models/repo"), "gguf")[-2:] == ["--gguf", "/models/repo/basal-2.0-4.5B-Q8_0.gguf"]
    assert download_kwargs(v)["allow_patterns"][0] == v.gguf_file


def test_thinking_model_is_neither_counted_nor_downloaded():
    files = {"model.safetensors": 9, "think/model.safetensors": 9, "prepared/abc/inductor.bin": 5, "basal.json": 1}
    (v,) = _variants("Remek/basal-2.0-4.5B", files)
    assert v.weights_bytes == 9
    assert download_kwargs(v) == {"ignore_patterns": ["think/*"]}  # prepared/ comes along: basal-serve finds it there


def test_serving_mode_per_family_and_port():
    apple = hw("apple", "M4 Max", None, frozenset({"mlx"}), 64 * 1024**3)
    assert assess(variant("Remek/basal-2.0-4.5B-MLX-8bit", "MLX-8bit"), apple).mode == "mlx"  # the port as stored
    h100 = hw()
    assert assess(variant("Remek/basal-omni-1.0-max", "bf16"), h100).mode == "eager"
    older_fp8 = assess(variant("Remek/basal-1.5-4.5B-FP8", "FP8"), h100)
    assert not older_fp8.runnable and "basal[vllm]" in older_fp8.reason
    assert assess(variant("Remek/basal-1.5-4.5B-FP8", "FP8"), hw(engines=frozenset({"cuda", "vllm"}))).mode == "vllm"
    assert "--device" not in serve_args(variant("Remek/basal-omni-1.0-max", "bf16"), Path("/m"), "eager")


def test_eager_cpu_device_flag_is_only_set_for_cpu_platform():
    v = variant("Remek/basal-2.0-mini")
    assert "--device" not in serve_args(v, Path("/m"), "eager")
    assert serve_args(v, Path("/m"), "eager", platform="cpu")[-2:] == ["--device", "cpu"]


def test_tpu_is_default_for_bf16_text_models_when_available():
    tpu = hw("cpu", "TPU VM", None, frozenset({"tpu"}))
    assert assess(variant("Remek/basal-2.0-mini"), tpu).mode == "tpu"


def test_cpu_with_llama_cpp_prefers_gguf_q8():
    cpu = hw("cpu", "CPU", None, frozenset({"gguf"}), 64 * 1024**3, 64 * 1024**3)
    repo = "Remek/basal-2.0-4.5B-GGUF"
    items = [
        assess(Variant(f"{repo}:{f}", repo, "basal-2.0", "4.5B", "GGUF", label, f, 5 * 1024**3, False), cpu)
        for f, label in (("basal-2.0-4.5B-Q5_K_M.gguf", "GGUF Q5_K_M"), ("basal-2.0-4.5B-Q8_0.gguf", "GGUF Q8_0"))
    ]
    items.append(assess(variant(), cpu))
    assert suggest(items, cpu)[0]["id"] == f"{repo}:basal-2.0-4.5B-Q8_0.gguf"


def test_delete_gguf_variants_removes_only_selected_file_then_repo(tmp_path):
    repo_id = "Remek/basal-2.0-mini-GGUF"
    repo = tmp_path / "models--Remek--basal-2.0-mini-GGUF"
    blobs, snapshot = repo / "blobs", repo / "snapshots" / ("a" * 40)
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("a" * 40)
    names = ("basal-2.0-mini-Q4_K_M.gguf", "basal-2.0-mini-Q8_0.gguf")
    for index, name in enumerate(names, 1):
        blob = blobs / (str(index) * 64)
        blob.write_bytes(bytes([index]) * index)
        (snapshot / name).symlink_to(blob)
    first, second = _variants(repo_id, {name: index for index, name in enumerate(names, 1)})

    assert delete(first, tmp_path) == 1
    assert not (snapshot / names[0]).exists()
    assert (snapshot / names[1]).exists()
    assert repo.is_dir()
    assert delete(second, tmp_path) == 2
    assert not repo.exists()


def test_old_cuda_bf16_requires_ampere_but_omni_remains_eager():
    sm75 = hw(cap=(7, 5))
    text = assess(variant("Remek/basal-2.0-mini"), sm75)
    assert not text.runnable
    assert text.reason == (
        "The basal engine needs an NVIDIA GPU with compute capability 8.0+ (Ampere or newer); "
        "on this GPU use a GGUF file with basal[gguf]."
    )
    omni = assess(variant("Remek/basal-omni-1.0-mini"), sm75)
    assert omni.runnable and omni.mode == "eager"


def test_suggestion_prefers_fit_before_preferred_format():
    apple = hw("apple", "M4 Max", None, frozenset({"mlx"}), 24 * 1024**3, 4_200_000_000)
    preferred = variant("Remek/basal-2.0-mini-MLX-8bit", "MLX-8bit", 3_000_000_000)
    compact = variant("Remek/basal-2.0-mini-MLX-fp4", "MLX-fp4", 2_000_000_000)
    cards = suggest([assess(preferred, apple), assess(compact, apple)], apple)
    assert cards[0]["id"] == compact.id


def _gguf_cache(tmp_path):
    repo = tmp_path / "models--Remek--basal-2.0-mini-GGUF"
    blobs, snapshot = repo / "blobs", repo / "snapshots" / ("b" * 40)
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("b" * 40)
    return blobs, snapshot


def test_delete_gguf_in_a_cache_of_copied_files_counts_the_freed_file(tmp_path):
    blobs, snapshot = _gguf_cache(tmp_path)
    selected, other = "basal-2.0-mini-Q4_K_M.gguf", "basal-2.0-mini-Q8_0.gguf"
    (snapshot / selected).write_bytes(b"12345")  # no symlinks (Windows default): the snapshot holds the file
    (blobs / ("c" * 64)).write_bytes(b"67")
    (snapshot / other).symlink_to(blobs / ("c" * 64))
    first, _ = _variants("Remek/basal-2.0-mini-GGUF", {selected: 5, other: 2})
    assert delete(first, tmp_path) == 5
    assert not (snapshot / selected).exists()
    assert (snapshot / other).read_bytes() == b"67"


def test_delete_gguf_keeps_a_blob_another_file_name_still_uses(tmp_path):
    blobs, snapshot = _gguf_cache(tmp_path)
    selected, other = "basal-2.0-mini-Q4_K_M.gguf", "basal-2.0-mini-Q8_0.gguf"
    blob = blobs / ("c" * 64)
    blob.write_bytes(b"12345")
    (snapshot / selected).symlink_to(blob)
    (snapshot / other).symlink_to(blob)
    first, _ = _variants("Remek/basal-2.0-mini-GGUF", {selected: 5, other: 5})
    assert delete(first, tmp_path) == 0
    assert not (snapshot / selected).exists()
    assert (snapshot / other).read_bytes() == b"12345"


def test_delete_nested_gguf_unlinks_unreferenced_repo_blob_while_other_variant_remains(tmp_path):
    blobs, snapshot = _gguf_cache(tmp_path)
    selected, other = "nested/model.gguf", "other.gguf"
    selected_blob, other_blob = blobs / ("d" * 64), blobs / ("e" * 64)
    selected_blob.write_bytes(b"selected")
    other_blob.write_bytes(b"other")
    nested, other_path = snapshot / selected, snapshot / other
    nested.parent.mkdir()
    nested.symlink_to(selected_blob)
    other_path.symlink_to(other_blob)
    variants = _variants("Remek/basal-2.0-mini-GGUF", {selected: 8, other: 5})

    assert delete(variants[0], tmp_path) == 8
    assert not nested.exists() and not selected_blob.exists()
    assert other_path.read_bytes() == b"other" and other_blob.exists()


def test_delete_gguf_selects_nested_relative_path_with_duplicate_basename(tmp_path):
    _blobs, snapshot = _gguf_cache(tmp_path)
    nested, root = snapshot / "nested" / "model.gguf", snapshot / "model.gguf"
    nested.parent.mkdir()
    nested.write_bytes(b"nested")
    root.write_bytes(b"root")
    variants = _variants(
        "Remek/basal-2.0-mini-GGUF", {"nested/model.gguf": nested.stat().st_size, "model.gguf": root.stat().st_size}
    )

    assert delete(variants[0], tmp_path) == len(b"nested")
    assert not nested.exists() and root.exists()


def test_delete_gguf_keeps_nested_blob_shared_with_duplicate_basename(tmp_path):
    blobs, snapshot = _gguf_cache(tmp_path)
    blob = blobs / ("c" * 64)
    blob.write_bytes(b"shared")
    nested, root = snapshot / "nested" / "model.gguf", snapshot / "model.gguf"
    nested.parent.mkdir()
    nested.symlink_to(blob)
    root.symlink_to(blob)
    variants = _variants("Remek/basal-2.0-mini-GGUF", {"nested/model.gguf": 6, "model.gguf": 6})

    assert delete(variants[0], tmp_path) == 0
    assert not nested.exists() and root.read_bytes() == b"shared"


def test_new_community_ports_and_weights_only_gguf(monkeypatch):
    class Api:
        def list_models(self, *, author, search):
            return [
                type("Model", (), {"id": f"{author}/basal-1.0-4.5B-GGUF"})(),
                type("Model", (), {"id": "other/basal-1.0-4.5B-GGUF"})(),
            ]

        def model_info(self, repo, *, files_metadata):
            return type(
                "Info",
                (),
                {
                    "siblings": [type("File", (), {"rfilename": "model-Q8_0.gguf", "size": 12})()],
                    "card_data": type("Card", (), {"base_model": "Remek/basal-1.0-4.5B"})(),
                },
            )()

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    catalog._hub_variants.cache_clear()
    try:
        variants = catalog._hub_variants()
        assert {v.author for v in variants} == set(catalog.AUTHORS)
        assert all(v.community == (v.author != "Remek") and v.base_repo == "Remek/basal-1.0-4.5B" for v in variants)
        assert parse_repo("agentGreg/basal-1.5-mini-MLX-6bit")[2] == "MLX-6bit"
        assert parse_repo("agentGreg/basal-1.5-mini-MLX-bf16")[2] == "MLX-bf16"
        assert parse_repo("pawelkiszczak/basal-1.0-4.5B-oQ6e")[2] == "MLX-oQ6e"
        assert _label("MLX-6bit") == "MLX 6-bit"
        assert _label("MLX-bf16") == "MLX bf16"
        assert _label("MLX-oQ6e") == "MLX oQ6e (oMLX 6-bit)"
        assert not suggest([assess(v, hw()) for v in variants], hw())
        community_media = Variant(
            "community-media",
            "agentGreg/basal-omni-1.0-mini",
            "basal-omni-1.0",
            "mini",
            "bf16",
            "bf16",
            None,
            10,
            True,
            media=("image",),
            author="agentGreg",
        )
        media_hw = hw(engines=frozenset({"cuda", "media"}))
        assert suggest([assess(community_media, media_hw)], media_hw) == []
    finally:
        catalog._hub_variants.cache_clear()


def test_community_cache_reads_weights_only_gguf_base_model(monkeypatch, tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    gguf = snapshot / "model-Q8_0.gguf"
    gguf.write_bytes(b"gguf weights")
    readme = snapshot / "README.md"
    readme.write_text("---\nbase_model:\n- Remek/basal-1.0-4.5B\nbase_model_revision: abc123\n---\n")
    readmefile = type(
        "File", (), {"file_name": "README.md", "size_on_disk": readme.stat().st_size, "file_path": readme}
    )()
    file = type("File", (), {"file_name": "model-Q8_0.gguf", "size_on_disk": gguf.stat().st_size, "file_path": gguf})()
    repo = type(
        "Repo",
        (),
        {
            "repo_type": "model",
            "repo_id": "pawelkiszczak/basal-1.0-4.5B-GGUF",
            "revisions": [
                type(
                    "Revision",
                    (),
                    {
                        "files": [file, readmefile],
                        "refs": {"main"},
                        "last_modified": 0,
                        "snapshot_path": snapshot,
                        "commit_hash": "a" * 40,
                    },
                )()
            ],
        },
    )()
    outsider = type(
        "Repo",
        (),
        {
            "repo_type": "model",
            "repo_id": "other/basal-1.0-4.5B-GGUF",
            "revisions": [
                type(
                    "Revision",
                    (),
                    {
                        "files": [file, readmefile],
                        "refs": {"main"},
                        "last_modified": 0,
                        "snapshot_path": snapshot,
                        "commit_hash": "b" * 40,
                    },
                )()
            ],
        },
    )()
    monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda _: type("Cache", (), {"repos": [repo, outsider]})())
    (v,) = catalog._cache_variants(tmp_path)
    assert v.community and v.author == "pawelkiszczak"
    assert v.base_repo == "Remek/basal-1.0-4.5B" and v.base_revision == "abc123" and v.weights_only


def _bf16_cache(tmp_path, snapshots: dict[str, dict[str, bytes]], main: str):
    """A Remek/basal-2.0-mini cache with the given snapshots (revision -> files) and refs/main."""
    repo = tmp_path / "models--Remek--basal-2.0-mini"
    for revision, files in snapshots.items():
        snapshot = repo / "snapshots" / revision
        snapshot.mkdir(parents=True)
        for name, data in files.items():
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / name).write_bytes(data)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(main)
    return repo / "snapshots" / main


BF16_MINI = Variant("mini", "Remek/basal-2.0-mini", "basal-2.0", "mini", "bf16", "bf16", None, 100, False)


def test_a_sharded_snapshot_is_downloaded_only_with_every_shard_its_index_names(tmp_path):
    index = json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    ).encode()
    snapshot = _bf16_cache(
        tmp_path,
        {"a" * 40: {"model.safetensors.index.json": index, "model-00001-of-00002.safetensors": b"1"}},
        "a" * 40,
    )
    assert is_downloaded(BF16_MINI, tmp_path) is None
    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"2")
    assert is_downloaded(BF16_MINI, tmp_path) == snapshot
    (snapshot / "model.safetensors.index.json").write_text("{not json")
    assert is_downloaded(BF16_MINI, tmp_path) is None


def test_an_offline_entry_counts_the_main_snapshot_only(tmp_path):
    _bf16_cache(
        tmp_path,
        {
            "a" * 40: {"model-00001-of-00002.safetensors": b"1" * 10, "model-00002-of-00002.safetensors": b"2" * 10},
            "b" * 40: {"model.safetensors": b"3" * 7},
        },
        "b" * 40,
    )
    (v,) = catalog._cache_variants(tmp_path)
    assert v.weights_bytes == 7 and v.cache_revision == "b" * 40


@pytest.mark.parametrize(
    "main_files",
    [
        {"config.json": b"{}"},
        {
            "model.safetensors.index.json": json.dumps(
                {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
            ).encode(),
            "model-00001-of-00002.safetensors": b"partial",
        },
    ],
    ids=("metadata-only-main", "partial-sharded-main"),
)
def test_offline_catalog_falls_back_to_newest_complete_snapshot(tmp_path, main_files):
    _bf16_cache(
        tmp_path,
        {
            "a" * 40: {"model.safetensors": b"complete weights"},
            "b" * 40: main_files,
        },
        "b" * 40,
    )
    (v,) = catalog._cache_variants(tmp_path)
    snapshot = tmp_path / "models--Remek--basal-2.0-mini" / "snapshots" / ("a" * 40)
    assert v.cache_revision == "a" * 40
    assert is_downloaded(v, tmp_path) == snapshot
    assert v.weights_bytes == len(b"complete weights")


def test_weights_only_gguf_download_and_serve_require_base_metadata(monkeypatch, tmp_path):
    v = Variant(
        "repo:model-Q8_0.gguf",
        "pawelkiszczak/basal-1.0-4.5B-GGUF",
        "basal-1.0",
        "4.5B",
        "GGUF",
        "GGUF Q8_0",
        "model-Q8_0.gguf",
        12,
        False,
        author="pawelkiszczak",
        base_repo="Remek/basal-1.0-4.5B",
        base_revision="b" * 40,
        weights_only=True,
    )
    variant_snapshot = tmp_path / "models--pawelkiszczak--basal-1.0-4.5B-GGUF" / "snapshots" / ("a" * 40)
    metadata_snapshot = tmp_path / "models--Remek--basal-1.0-4.5B" / "snapshots" / ("b" * 40)
    variant_snapshot.mkdir(parents=True)
    (variant_snapshot / v.gguf_file).write_text("gguf")
    metadata_snapshot.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "CALIBRATION.json"):
        (metadata_snapshot / name).write_text("{}")
    calls = []

    def snapshot_download(repo, **kwargs):
        calls.append((repo, kwargs))
        return str(metadata_snapshot if repo == v.base_repo else variant_snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    assert download_kwargs(v, "deadbeef")["revision"] == "deadbeef"
    assert download(v, tmp_path, revision="deadbeef") == str(variant_snapshot)
    assert [(repo_name, kwargs.get("revision")) for repo_name, kwargs in calls] == [
        (v.repo, "deadbeef"),
        (v.base_repo, "b" * 40),  # the base snapshot pinned to the card's base_model_revision
    ]
    calls.clear()
    assert is_downloaded(v, tmp_path, "deadbeef") == variant_snapshot
    assert calls[0][1]["revision"] == "deadbeef"
    assert base_dir(v, tmp_path) == metadata_snapshot and calls[-1][1]["revision"] == "b" * 40
    local = tmp_path / "models--pawelkiszczak--basal-1.0-4.5B-GGUF" / "snapshots" / ("a" * 40)
    assert serve_args(v, local, "gguf") == [
        "--model",
        str(metadata_snapshot),
        "--mode",
        "gguf",
        "--gguf",
        str(local / v.gguf_file),
    ]
    (metadata_snapshot / "CALIBRATION.json").unlink()  # config.json and tokenizer only: not the served metadata
    assert base_dir(v, tmp_path) is None
    assert is_downloaded(v, tmp_path, "deadbeef") is None


def test_weights_only_gguf_without_a_base_model_is_not_runnable():
    gguf_hw = hw(engines=frozenset({"gguf"}))
    (orphan,) = _variants("pawelkiszczak/basal-1.0-4.5B-GGUF", {"model-Q8_0.gguf": 12}, "pawelkiszczak")
    assert orphan.weights_only and orphan.base_repo is None
    assessment = assess(orphan, gguf_hw)
    assert not assessment.runnable and "names no base model" in assessment.reason
    (based,) = _variants(
        "pawelkiszczak/basal-1.0-4.5B-GGUF", {"model-Q8_0.gguf": 12}, "pawelkiszczak", "Remek/basal-1.0-4.5B"
    )
    assert assess(based, gguf_hw).mode == "gguf"
    (shipped,) = _variants("Remek/basal-2.0-mini-GGUF", {"m-Q8_0.gguf": 7, "tokenizer.json": 1})
    assert not shipped.weights_only and assess(shipped, gguf_hw).mode == "gguf"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("---\nbase_model: Remek/basal-2.0-mini\n---\n", "Remek/basal-2.0-mini"),
        ("---\nbase_model: 'Remek/basal-2.0-mini'\n---\n", "Remek/basal-2.0-mini"),
        ("---\nbase_model:\n  - Remek/basal-2.0-mini\n  - other/x\n---\n", "Remek/basal-2.0-mini"),
        ("---\nbase_model: [Remek/basal-2.0-mini, other/x]\n---\n", "Remek/basal-2.0-mini"),
        ("---\nbase_model_relation: quantized\n---\n", None),
    ],
)
def test_readme_base_model_scalar_and_list_forms(text, expected):
    assert catalog._front_matter(text, "base_model") == expected


def test_hub_base_model_list_takes_the_first_entry(monkeypatch):
    class Api:
        def list_models(self, *, author, search):
            return [type("Model", (), {"id": f"{author}/basal-1.0-4.5B-GGUF"})()] if author == "pawelkiszczak" else []

        def model_info(self, repo, *, files_metadata):
            return type(
                "Info",
                (),
                {
                    "siblings": [type("File", (), {"rfilename": "model-Q8_0.gguf", "size": 12})()],
                    "card_data": type(
                        "Card", (), {"base_model": ["Remek/basal-1.0-4.5B", "other/x"], "base_model_revision": "abc"}
                    )(),
                },
            )()

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    catalog._hub_variants.cache_clear()
    try:
        (v,) = catalog._hub_variants()
    finally:
        catalog._hub_variants.cache_clear()
    assert v.base_repo == "Remek/basal-1.0-4.5B" and v.base_revision == "abc"


def test_base_model_gguf_delete_keeps_its_metadata(tmp_path):
    blobs, snapshot = _gguf_cache(tmp_path)
    name = "basal-2.0-mini-Q8_0.gguf"
    (snapshot / name).write_bytes(b"weights")
    repo = "Remek/basal-2.0-mini-GGUF"
    (snapshot.parent.parent / "refs" / "main").write_text("b" * 40)
    base = tmp_path / "models--Remek--basal-2.0-mini"
    base_snapshot = base / "snapshots" / ("c" * 40)
    base_snapshot.mkdir(parents=True)
    (base / "refs").mkdir()
    (base / "refs" / "main").write_text("c" * 40)
    (base_snapshot / "config.json").write_text("{}")
    v = Variant(
        f"{repo}:{name}",
        repo,
        "basal-2.0",
        "mini",
        "GGUF",
        "GGUF Q8_0",
        name,
        7,
        False,
        base_repo="Remek/basal-2.0-mini",
    )
    assert delete(v, tmp_path) == 7
    assert (base_snapshot / "config.json").exists()


def test_recurrent_accelerated_architectures_and_old_fallback(monkeypatch):
    from basal import gdn_graph

    pico = variant("Remek/basal-omni-pico")
    for declared in (True, False):
        if declared:
            monkeypatch.setattr(gdn_graph, "ACCELERATED_ARCHITECTURES", {(9, 0), (12, 0)}, raising=False)
        else:
            monkeypatch.delattr(gdn_graph, "ACCELERATED_ARCHITECTURES", raising=False)
        for cap, expected in (((9, 0), "fast"), ((12, 0), "fast" if declared else "eager"), ((12, 1), "eager")):
            assert catalog._mode(pico, hw(cap=cap, engines=frozenset({"cuda", "fla"})))[0] == expected
            assert catalog._mode(pico, hw(cap=cap, engines=frozenset({"cuda"})))[0] == "eager"


def test_offline_cache_keys_preserve_duplicate_basenames_deterministically(tmp_path, monkeypatch):
    from types import SimpleNamespace

    snapshot = tmp_path / "snapshot"
    (snapshot / "think").mkdir(parents=True)
    root = snapshot / "model.safetensors"
    nested = snapshot / "think" / "model.safetensors"
    root.write_bytes(b"root")
    nested.write_bytes(b"think")
    revision = SimpleNamespace(
        files=[
            SimpleNamespace(file_path=root, file_name=root.name, size_on_disk=root.stat().st_size),
            SimpleNamespace(file_path=nested, file_name=nested.name, size_on_disk=nested.stat().st_size),
        ],
        refs={"main"},
        last_modified=0,
        snapshot_path=snapshot,
        commit_hash="a" * 40,
    )
    repo = SimpleNamespace(repo_type="model", repo_id="Remek/basal-2.0-mini", revisions=[revision])
    monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda _: SimpleNamespace(repos=[repo]))

    (item,) = catalog._cache_variants(tmp_path)

    assert item.weights_bytes == len(b"root")
    assert nested.exists()


@pytest.mark.parametrize("escape", ["parent", "absolute"])
def test_weight_map_paths_cannot_escape_snapshot_even_when_target_exists(tmp_path, escape):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"external")
    name = "../outside.safetensors" if escape == "parent" else str(outside)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": name}}))
    assert catalog._cached_weight_paths(snapshot, "bf16", cache_root=tmp_path) is None


def test_weight_map_allows_huggingface_blob_symlinks(tmp_path):
    repo = tmp_path / "models--Remek--basal-2.0-mini"
    snapshot = repo / "snapshots" / ("a" * 40)
    blobs = repo / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    blob = blobs / ("b" * 64)
    blob.write_bytes(b"weights")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model.safetensors"}}))
    (snapshot / "model.safetensors").symlink_to(blob)

    assert catalog._cached_weight_paths(snapshot, "bf16", cache_root=tmp_path) == [snapshot / "model.safetensors"]


def test_weight_map_allows_huggingface_shared_xet_blob_symlinks(tmp_path):
    cache = tmp_path / "cache"
    repo = cache / "models--Remek--basal-2.0-mini"
    snapshot = repo / "snapshots" / ("a" * 40)
    shared_blob = cache / "blobs" / "bb" / ("b" * 64)
    snapshot.mkdir(parents=True)
    shared_blob.parent.mkdir(parents=True)
    shared_blob.write_bytes(b"weights")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model.safetensors"}}))
    (snapshot / "model.safetensors").symlink_to(shared_blob)

    assert catalog._cached_weight_paths(snapshot, "bf16", cache_root=cache) == [snapshot / "model.safetensors"]


def test_weight_map_rejects_external_symlink_targets(tmp_path):
    cache = tmp_path / "cache"
    snapshot = cache / "models--Remek--basal-2.0-mini" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"external")
    (snapshot / "weights.safetensors").symlink_to(outside)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "weights.safetensors"}}))

    assert catalog._cached_weight_paths(snapshot, "bf16", cache_root=cache) is None


def _hub_layout_with_blobs(tmp_path, name="models--Remek--basal-2.0-mini"):
    """A Hub-style cache whose weight is a blob link, as huggingface_hub stores it."""
    hub = tmp_path / "hub"
    repo = hub / name
    snapshot = repo / "snapshots" / ("a" * 40)
    blob = repo / "blobs" / ("b" * 64)
    snapshot.mkdir(parents=True)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"weights")
    (snapshot / "model.safetensors").symlink_to(blob)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("a" * 40)
    return hub, repo, snapshot


def test_private_models_root_may_link_repositories_into_another_cache(tmp_path, monkeypatch):
    """A models directory of `models--…` links into the Hub cache (how the release gate isolates its models)."""
    hub, repo, _snapshot = _hub_layout_with_blobs(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    (root / repo.name).symlink_to(repo, target_is_directory=True)
    monkeypatch.setattr(catalog, "_hub_variants", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    snapshot = root / repo.name / "snapshots" / ("a" * 40)

    assert is_downloaded(BF16_MINI, root) == snapshot
    assert downloaded_bytes(BF16_MINI, root) == len(b"weights")
    assert [v.id for v in catalog.list_variants(cache_dir=root)[0]] == [BF16_MINI.repo]


def test_linked_repository_still_refuses_weights_outside_its_own_cache(tmp_path):
    hub, repo, snapshot = _hub_layout_with_blobs(tmp_path)
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"external")
    (snapshot / "model.safetensors").unlink()
    (snapshot / "model.safetensors").symlink_to(outside)
    root = tmp_path / "root"
    root.mkdir()
    (root / repo.name).symlink_to(repo, target_is_directory=True)

    assert catalog._cached_weight_paths(root / repo.name / "snapshots" / ("a" * 40), "bf16", cache_root=root) is None


def test_models_root_reached_through_another_path_still_validates(tmp_path):
    """The configured root may be a link or an aliased path (macOS /var → /private/var); validation follows it."""
    hub, repo, _snapshot = _hub_layout_with_blobs(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(hub, target_is_directory=True)

    found = is_downloaded(BF16_MINI, alias)
    assert found is not None and found.resolve() == (alias / repo.name / "snapshots" / ("a" * 40)).resolve()


def test_weight_map_rejects_symlink_loops(tmp_path):
    snapshot = tmp_path / "cache" / "models--Remek--model" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    loop = snapshot / "weights.safetensors"
    loop.symlink_to(loop)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": loop.name}}))

    assert catalog._cached_weight_paths(snapshot, "bf16", cache_root=snapshot.parents[2]) is None


def test_weight_map_rejects_refs_sidecar_blob(tmp_path):
    cache = tmp_path / "cache"
    snapshot = cache / "models--Remek--model" / "snapshots" / ("a" * 40)
    blobs = snapshot.parents[1] / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    sidecar = blobs / (("b" * 64) + ".refs")
    sidecar.write_bytes(b"not weights")
    (snapshot / "model.safetensors").symlink_to(sidecar)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model.safetensors"}}))

    assert catalog._cached_weight_paths(snapshot, "bf16", cache_root=cache) is None


def test_weight_map_rejects_symlinked_repo_blob_directory(tmp_path):
    cache = tmp_path / "cache"
    repo = cache / "models--Remek--model"
    snapshot = repo / "snapshots" / ("a" * 40)
    outside_blobs = tmp_path / "outside-blobs"
    snapshot.mkdir(parents=True)
    outside_blobs.mkdir()
    blob = outside_blobs / ("b" * 64)
    blob.write_bytes(b"weights")
    (repo / "blobs").symlink_to(outside_blobs)
    (snapshot / "model.safetensors").symlink_to(repo / "blobs" / blob.name)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model.safetensors"}}))

    assert catalog._cached_weight_paths(snapshot, "bf16", cache_root=cache) is None


def test_attached_weight_paths_reject_shared_blob_outside_configured_cache(tmp_path):
    cache = tmp_path / "cache"
    output = cache / "attached" / "qwen-qwen3-4b"
    output.mkdir(parents=True)
    external_blob = tmp_path / "blobs" / "aa" / ("a" * 64)
    external_blob.parent.mkdir(parents=True)
    external_blob.write_bytes(b"weights")
    names = [f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)]
    index = json.dumps({"weight_map": dict(enumerate(names))})
    (output / "basal.json").write_text(
        json.dumps(
            {
                "prompt": 1,
                "attached": {"base": "Qwen/Qwen3-4B", "revision": catalog.ATTACH_REVISION},
                "readout": {"codes": "AB"},
            }
        )
    )
    (output / "CALIBRATION.json").write_text("{}")
    (output / "config.json").write_text("{}")
    (output / "tokenizer.json").write_text("{}")
    (output / "model.safetensors.index.json").write_text(index)
    for name in names:
        (output / name).symlink_to(external_blob)
    variant = Variant(
        "attached/qwen-qwen3-4b",
        "Qwen/Qwen3-4B",
        "attached",
        "4B",
        "bf16",
        "bf16",
        None,
        1,
        False,
        local_dir=str(output),
        cache_revision=catalog.ATTACH_REVISION,
        attached_format=1,
    )

    assert catalog.is_downloaded(variant, cache) is None


def test_rocm_recommends_bf16_and_attached_delete_does_not_touch_hub_cache(tmp_path):
    rocm = hw("cuda", "AMD Instinct MI300X", (9, 4), frozenset({"cuda", "rocm"}))
    assert catalog.preferred_format(rocm) == "bf16"
    snapshot = _bf16_cache(tmp_path, {"a" * 40: {"model.safetensors": b"shared base weights"}}, "a" * 40)
    weight = snapshot / "model.safetensors"
    attached = Variant(
        "attached",
        "Remek/basal-2.0-mini",
        "attached",
        "mini",
        "bf16",
        "bf16",
        None,
        100,
        False,
        local_dir=str(tmp_path / "attached"),
    )
    assert delete(attached, tmp_path) == 0
    assert weight.read_bytes() == b"shared base weights"


def test_attached_variant_with_missing_weights_has_unknown_size(tmp_path):
    models_dir = tmp_path / "models"
    model_id = "attached/qwen-qwen3-4b"
    directory = models_dir / "attached" / "qwen-qwen3-4b"
    directory.mkdir(parents=True)

    (item,) = catalog.attached_variants(
        [
            {
                "id": model_id,
                "base": "Qwen/Qwen3-4B",
                "out_dir": str(directory),
                "revision": catalog.ATTACH_REVISION,
                "format": 1,
            }
        ],
        models_dir,
    )

    assert item.weights_bytes is None
