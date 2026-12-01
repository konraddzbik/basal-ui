# basal-ui

**A local browser app for [basal](https://github.com/rkinas/basal) decision models: pick a model your machine can
run, load it, ask typed questions with calibrated confidence, and serve it to your own apps.**

[![Release CI](https://github.com/pawelkiszczak/basal-ui/actions/workflows/release-ci.yml/badge.svg?branch=stage)](https://github.com/pawelkiszczak/basal-ui/actions/workflows/release-ci.yml)
[![PyPI](https://img.shields.io/pypi/v/basal-ui)](https://pypi.org/project/basal-ui/)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](https://pypi.org/project/basal-ui/)
[![Engine](https://img.shields.io/badge/engine-basal%20%3E%3D2.4.1%2C%3C2.9-6b5b95)](https://github.com/rkinas/basal)
[![License](https://img.shields.io/github/license/pawelkiszczak/basal-ui)](LICENSE)

![basal-ui tour: load basal-2.0-mini in Model manager, then ask it a question in the Playground](https://raw.githubusercontent.com/pawelkiszczak/basal-ui/main/docs/images/tour.gif)

In the style of LM Studio: basal-ui detects your hardware, lists every basal model on Hugging Face with what this
machine can run, downloads the one you choose and starts a private `basal-serve` for each loaded model.

## What it does

- **Dashboard**: recorded Decision traffic in input tokens/s and requests/s, latency, errors, endpoint traffic and
  loaded-model activity. Recent traffic is local to this app process; lifetime model usage is shared with Model manager.
  **Load downloaded model** is available here and throughout the app without leaving the current task.

  <img src="https://raw.githubusercontent.com/pawelkiszczak/basal-ui/main/docs/images/dashboard.png" width="900" alt="Studio Dashboard: real Decision throughput, model activity and endpoint traffic">

- **Models**: basal checkpoints with machine/model compatibility and memory estimates. Suggested explains its
  tier/format heuristics, supports detected local Backend choices and includes native multimodal checkpoints with
  explicit add-on guidance. Download models, then load or review their options from any model-dependent view.

  <img src="https://raw.githubusercontent.com/pawelkiszczak/basal-ui/main/docs/images/models.png" width="900" alt="Models: suggested and all basal variants with what this machine can run">

- a **Playground** with an inline choice editor, typed answers and a calibration/evidence rail. Compare the same
  request on two loaded models, or copy System One curl, Python, OpenAI curl and MCP examples without silently
  dropping unsupported fields. Images and voice clips support basal-omni, with numbered elements marked on a screenshot.

  <img src="https://raw.githubusercontent.com/pawelkiszczak/basal-ui/main/docs/images/playground.png" width="900" alt="Playground request editor with a source URL and estimated State context">

- a **Model manager** with separate **Library**, **Usage by model**, **Benchmarks** and **Calibration** tabs.
  The Library manages local models, [named Cascades](docs/USAGE.md#cascades), and external Decision servers.
  Benchmarks and Calibration provide measurement and tuning controls.

  <img src="https://raw.githubusercontent.com/pawelkiszczak/basal-ui/main/docs/images/model-manager.png" width="900" alt="Studio Model manager: Library with live inference, memory and loaded models">

- **Backends → Engine add-ons**: explicitly install the current Engine's `media`, `gguf` or `finetune` dependencies with `uv`,
  logs and cancellation. Existing package versions and the Engine are preserved; stop models/jobs first and restart afterward.
  [Installation safety and prerequisites](docs/BACKENDS.md#installing-engine-add-ons).
- **Batch** inference over JSONL, with read-only path checks, first-request previews, and [folder schedules](docs/USAGE.md#batch);
- **Inspect**, which embeds `basal-viz` to show how a decision is made, layer by layer;
- an **API server** with named API keys, CORS, request ids, typed errors, OpenAI Decisions translation and MCP — one
  port for every loaded model.

  <img src="https://raw.githubusercontent.com/pawelkiszczak/basal-ui/main/docs/images/api-server.png" width="900" alt="API server: one port for every loaded model, keys and MCP">

- categorized **Settings** for memory/storage, defaults and appearance; **Green** and **Orange** skins with
  light/dark/system themes. A keyboard-accessible **Quick actions** rail helps discover commands without leaving the task.

## Install

### Release candidate from source

The release candidate builds **0.2.0** with Engine **2.8.0**. See [What's new in 0.2.0](docs/WHATS_NEW.md#020).
Install the candidate from `stage` with [uv](https://docs.astral.sh/uv/) and `make`:

```bash
git clone --branch stage https://github.com/pawelkiszczak/basal-ui.git
cd basal-ui
make install
make run                    # then open http://127.0.0.1:7860
```

Engine extras are optional. For MLX on Apple Silicon, install the extra after `make install`:

```bash
uv pip install "basal[mlx] @ https://github.com/rkinas/basal/archive/refs/tags/v2.8.0.tar.gz"
```

### PyPI package

Stable **[0.1.0 is available on PyPI](https://pypi.org/project/basal-ui/0.1.0/)**. Install that exact version:

```bash
uv venv
uv pip install "basal @ https://github.com/rkinas/basal/archive/refs/tags/v2.4.1.tar.gz" "basal-ui==0.1.0"
uv run --no-sync basal-ui    # then open http://127.0.0.1:7860
```

Or as a standalone tool:

```bash
uv tool install "basal-ui==0.1.0" --with "basal @ https://github.com/rkinas/basal/archive/refs/tags/v2.4.1.tar.gz"
```

The engine extras of your machine are chosen on the *engine* install, not on basal-ui, for example
`uv pip install "basal[mlx] @ https://github.com/rkinas/basal/archive/refs/tags/v2.4.1.tar.gz"`
on Apple Silicon (`mlx`), or `basal[gguf]`, `basal[fp8]`, `basal[vllm]` elsewhere; `basal[media]` for images and audio
on basal-omni. Use `basal-ui[mcp]==0.1.0` for the UI API server's MCP endpoint. basal-ui does not declare the Engine
as a dependency: PyPI rejects direct-URL requirements, and the PyPI package named `basal` is an unrelated project. Instead
basal-ui checks for the Engine at startup and refuses to start without it, printing the install command above.

## Supported engine range

basal-ui runs on upstream engine releases `>=2.4.1,<2.9` (see `basal_ui/engine.py`). An engine outside that range is
refused with the install command of a supported release.

## Experimental engine

To try an engine change that has not shipped in a supported release (for example a proposal branch from the fork
[pawelkiszczak/basal](https://github.com/pawelkiszczak/basal)):

```bash
uv pip install "basal @ git+https://github.com/pawelkiszczak/basal@<topic-branch>"
BASAL_UI_ENGINE_UNCHECKED=1 basal-ui
```

basal-ui starts and shows a persistent **experimental engine** badge in the top bar with the engine's version (and
commit). Features the engine does not provide yet stay hidden or greyed out with their reason.

## Documentation

| | |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | the browser app end to end |
| [docs/API.md](docs/API.md) | basal-ui's API server: keys, CORS, errors, OpenAI Decisions, MCP, clients |
| [docs/E2E.md](docs/E2E.md) | real-model release gate, coverage, and verification history |
| [docs/BACKENDS.md](docs/BACKENDS.md) | Backend inventory, compatibility, isolated Inference tests and Engine add-on installation |
| [docs/WHATS_NEW.md](docs/WHATS_NEW.md) | the changelog |
| [CONTRIBUTING.md](CONTRIBUTING.md) | dev setup, code style, tests, [branches and CI](CONTRIBUTING.md#branches-and-ci) (`dev` → `stage` → `main`), pull requests, the Engine-proposal pipeline, [releasing](CONTRIBUTING.md#releasing) |
| [CONTRIBUTORS.md](CONTRIBUTORS.md) | who built basal-ui and the work it stands on |
| [SECURITY.md](SECURITY.md) | supported versions and private vulnerability reports |
| [rkinas/basal](https://github.com/rkinas/basal) | the engine |

## Contributors

- **Paweł Kiszczak** — [@pawelkiszczak](https://github.com/pawelkiszczak), author and maintainer.
- **Greg Brzezinka** — [@agentGreg](https://github.com/agentGreg), History fixes and E2E regressions.
- **Konrad** — [@konraddzbik](https://github.com/konraddzbik), interaction, accessibility and Studio feature ideas.
- **Marek Wolański** — [@marekwolansky](https://github.com/marekwolansky), Green/Orange skins and visual direction.
- **Remigiusz Kinas** — [@rkinas](https://github.com/rkinas), the basal Engine and models.
- **lukaspoloki** — [@lukaspoloki](https://github.com/lukaspoloki), the Engine's basal-viz inspector.

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for full attribution and the related pull requests, and
[CONTRIBUTING.md](CONTRIBUTING.md) to contribute. Contributor proposals were selectively adapted where noted;
credit does not imply that their complete PRs were merged.

## License

Apache-2.0. basal-ui by Paweł Kiszczak; it wraps the [basal engine](https://github.com/rkinas/basal) by Remigiusz
Kinas, also Apache-2.0. See [NOTICE](NOTICE) for bundled fonts and UI libraries.

