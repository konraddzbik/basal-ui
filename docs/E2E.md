# End-to-end tests of basal-ui

The release gate of basal-ui. `tests/e2e/` starts a real basal-ui (`python -m basal_ui.app` on a free port, its own
settings directory under pytest's temporary directory), loads real models from your models directory into real
`basal-serve` children, and drives everything a user can do: basal-ui's HTTP API, its API server (keys, both request
shapes, MCP) and the pages in Chromium. The unit tests (`tests/test_ui_*.py`) cover the same routes with stubbed
children; these tests are what catches a broken model start, a page script error or an engine that disagrees.

They are skipped unless `BASAL_E2E=1`, so `pytest` stays fast.

```bash
uv sync --group dev --extra mcp --extra e2e      # the dev group pins the engine release basal-ui is tested with
uv pip install --reinstall-package basal "basal[mlx,media] @ https://github.com/rkinas/basal/archive/refs/tags/v2.8.0.tar.gz"  # Apple Silicon with text and media coverage
uv run --no-sync playwright install chromium     # once: the page tests drive Chromium
BASAL_E2E=1 uv run --no-sync pytest tests/e2e -v -rs  # minutes; -rs lists what this machine skipped and why
```

Run it on every hardware class you ship for (Apple Silicon, an NVIDIA GPU, a CPU-only machine): each run tests the
engines that machine has and lists the rest as skipped.

Install the Engine extras for the host after syncing; `--extra e2e` installs Playwright, not MLX, media dependencies
or another Engine backend. Keep subsequent test commands `--no-sync` so the prepared environment is reused.

On Linux with an NVIDIA GPU, replace the CPU-only torch wheel `uv sync` installs with a CUDA build of the same torch
version, and give `--mode fast` (and `fp8`/`nvfp4`, which compile too) a Python with its development headers:
Triton builds a small C driver against `Python.h` at the first compile. Install `python3.X-dev` for the system Python
or use a uv-managed one (`uv sync --managed-python`). Without the headers every compiled start fails with
`InductorError: CalledProcessError`; a root-owned `~/.triton/cache` (left by a container run) fails the same way, so
point `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` at a directory you own.

## Models

| Fixture | Picked | Used by |
|---|---|---|
| `text_model` | the smallest downloaded, runnable text model, basal-2.0 first (`BASAL_E2E_MODEL`) | almost everything |
| `second_model` | another one (`BASAL_E2E_SECOND_MODEL`) | several models on one API port, memory budget, restart |
| `bf16_model` | bf16 PyTorch weights of basal-2.0 / 1.5 / 1.0 (`BASAL_E2E_BF16_MODEL`) | Inspect, mode comparison |
| `mlx_model` | an MLX port of basal-2.0 / 1.5 / 1.0 (`BASAL_E2E_MLX_MODEL`) | Inspect with basal-viz `--mode mlx` (engine 2.5.0, Apple Silicon) |
| `pico_model` | basal-omni-pico in bf16 (`BASAL_E2E_PICO_MODEL`) | basal-omni-pico with `--mode mlx` (engine 2.5.0, Apple Silicon) |
| Audio-capable model | a downloaded model with an available media Backend (`BASAL_E2E_MEDIA_MODEL`, e.g. `Remek/basal-omni-1.0-max`) | Playground microphone capture and real audio inference with the Engine media extra |

A fixture with no model on disk skips its tests; `BASAL_E2E_DOWNLOAD=1` downloads `Remek/basal-2.0-mini` (bf16,
3.2 GB: runnable on CUDA, Apple Silicon and the CPU) through basal-ui's Download button instead. Other variables:
`BASAL_E2E_MODELS_DIR` (the models directory to use; default: basal-ui's default, the Hugging Face cache) and
`BASAL_E2E_LOAD_TIMEOUT` (seconds for a model start or a job; default 1800, since `--mode fast` compiles for minutes).
On Apple Silicon, `Remek/basal-2.0-mini-MLX-8bit` and `Remek/basal-2.0-mini` cover the common text fixtures.
For the recording test, install the Engine media extra and make an audio-capable model available in the same cache.

## Commit-bound release qualification

`make e2e` remains useful for development. For release evidence, use `make release-gate` from a clean checkout
with the pinned Engine, Chromium and already cached models. It runs the full lint, unit, E2E and clean-package
checks without pytest filtering or automatic model downloads. Keep the output outside the checkout.

```bash
make release-gate ARGS='--profile mlx --output /tmp/basal-gate-mlx'
make release-submit ARGS='--report /tmp/basal-gate-mlx/report.json --repo pawelkiszczak/basal-ui'
make release-verify ARGS='--commit COMMIT_SHA --repo pawelkiszczak/basal-ui --branch stage'
```

CPU, MLX and CUDA are separate mandatory qualifications. The native proof uses an explicit real device and
Execution mode, a real Decision and snapshot revision, and verifies child cleanup. The new Attach and fine-tuning
cases use cached bases, private inputs/outputs and real adapter-backed inference. Install the Engine's declared
`finetune` extra on a qualified host to exercise training; missing models or dependencies are recorded as skips,
not successful training. No qualification command provisions a machine or downloads weights implicitly.

Receipts record the exact commit/tree, environment, collected cases and actual JUnit outcomes. Collection/result
mismatches, empty suites, failures/errors and the wrong native device block qualification. Skips retain their
test IDs and reasons. Publication requires every collected E2E case to pass on at least one of the three profiles.
Only conditional kept-threshold, Thinking/vLLM and CUDA fast-exit cases can remain uncovered with an explicit
nonempty waiver; missing Attach, fine-tuning or native-device evidence cannot be waived.

Submit receipts through the authenticated GitHub CLI. `release/e2e/cpu`, `release/e2e/mlx` and `release/e2e/cuda`
statuses are commit-bound operator attestations. Publication rejects missing or stale-commit receipts and a
newer failed qualification, and also checks exact-commit release CI and open `release-blocker` issues.
See [the release procedure](../CONTRIBUTING.md#local-qualification-and-publication-gates).

## What is tested

| File | Feature group | Checks |
|---|---|---|
| `test_lifecycle.py` | start, auto-load, shutdown | a load with options is remembered; a new basal-ui on the same settings loads it again with them; Ctrl+C (SIGINT) leaves no `basal-serve` child |
| `test_models.py` | several models, API server | two models behind one port with a required key: `/v1/models`, `MODEL_REQUIRED`, 401 / 404, request ids, OpenAI Decisions, `/v1/stats` closed to user keys, MCP tool discovery / `decide` when MCP is installed; statistics, history (API and MCP), key last-use; the memory budget refusing a load; restart onto a new child, logs, Download refusing a model on disk, unload |
| `test_safety.py` | decision safety | the entry's `certified` thresholds and `context`; `act` with `max_error` deferred below the certified threshold (or without one); a state over the context truncated with consistent token counts; History's `deferred` / `truncated` flags |
| `test_question_types.py` | every question type | each `advanced.jsonl` request (multi, act, tool, classify, verify, compress, extract) answers in its own shape: keys, sets, costs, verdicts, kept units and their offsets, extracted values and their spans; per-type statistics; `facts` and `lang`; evidence spans or its refusal |
| `test_calibration.py` | custom calibration | task questions (classify) fitted with the engine in basal-ui's process and its memory released; a file of another model imported with basal-serve's warning and its report; a fit against a temporary uncalibrated child, its report and listing, the child's memory released; selecting the file: Restart to apply, `--calibration`, no calibration warning; back to the shipped file; cancel; refused inputs (with the problem line) |
| `test_engine_features.py` | 2.3.1 integration | real CPU packed and MLX packed loads, inference and restart; child health idle counters; Chromium with explicitly simulated 422/503/500 responses, missing/unreachable counters, warning rendering, packed and cache help |
| `test_load_options.py` | load options | every mode of `MODE_ORDER` with reasons for the unavailable ones and the default available; options in the command; `--context-overflow refuse` returning 422; invalid / unavailable options refused; the Engine's refusal of prefix cache with `--deterministic`, before restart when the parser supports preflight or on the model's row after start; remembered options used by a plain load |
| `test_backends.py` | the backend manager | an explicit inference test of a downloaded model on an installed backend in an isolated app; browser navigation, filtering and dialogs ([BACKENDS.md](BACKENDS.md#verification)) |
| `test_recording.py` | audio Decisions | Chromium captures a synthetic microphone clip, submits mono 16 kHz PCM WAV, and a real audio-capable Engine returns a Decision with audio token usage |
| `test_batch.py` | batch | every line answered in order, the summary, paging, the download; not counted in the statistics; cancel without an output file; refused files |
| `test_measurements.py` | benchmarks | the preset (44 items), a load test (questions per request), a determinism check on a model loaded with `deterministic` (identical answers), two engine modes in process agreeing on 90% or more with the memory released |
| `test_inspect.py` | Inspect | basal-viz at `/viz` for a bf16 model: info, an explanation that matches basal-serve's probabilities, memory counted then released |
| `test_experimental.py` | thinking, early exit | refused where they cannot run; with basal-2.0 4.5B and vLLM: forced reasoning with its text, and `think: off`; with basal-1.0 bf16 on CUDA: every early-exit level |
| `test_pages.py` | the pages (Chromium) | every view without a script error; WCAG contrast of visible text in both themes; the Playground building each advanced request exactly as written, sending it and rendering its type's view (source highlighting, claim tables); the builder keeping what its fields cannot write (rubric labels, `option_keys`) until edited; no automation claim on media or unvalidated answers; a media example on a text model (its file names, the notice, the element probabilities over the screenshot, the audio player); the builder's type switch, cost matrix, multi-tool set options and inline errors; the safety strip; the load options dialog with each switch scoped to its backend, load-option presets, the Setup note and the revision chip; Model manager section order and the two Models tabs; the Playground draft kept across the language switch (including invalid JSON and the media notice); Batch; History and Logs, including real-model recording, browser Replay and resubmission preserving structured state and choice descriptions named `data`; importing a calibration in the Calibration block; Inspect embedding basal-viz and explaining a Playground decision with what differs, and the handoff's notes and refusals; the model card, the theme switch, keyboard shortcuts and the usage line's branches / lane; Polish and English server-coded model reasons (including unavailable older families), suggestion explanations and options-mode reasons; no dictionary string left in English in the Polish UI |
| `test_pages.py::test_cascade_router_keyboard_focus_protocol_and_attribution` | Cascades (two native models and Chromium) | real router lifecycle, polling focus, gateway request shapes and MCP where available, History/Usage/traffic, and a controlled loopback fallback |
| `test_elements.py` | marked image elements (Chromium) | natural-pixel box coordinates despite display scaling; drawing, tiny-box rejection, movement, resizing, edge clamping, deletion/renumbering and the 26-box limit; labels, linked choice question, read-only options, clear/delete cleanup, original-image restore, marked PNG badge and re-edit; one-image restriction; clean decide payload and probability overlay; saved-request round trip; evidence disabled with media and re-enabled without it |
| `test_activity.py` | history, calibration and logs polling (Chromium) | oldest-first history draining of more than one page per poll; the 500-row live-only limit and older-page pagination across idle polls; delayed calibration responses never replacing the selected model's controls; the Logs view clearing old lines when a buffer's generation changes |
| `test_visual.py` | responsive presentation (Chromium) | all twelve views and every Manager tab fit 1440–390 px in both themes; loaded calibration tables scroll locally; phone header and question controls stay contained and named |
| `test_pages.py` | Studio Dashboard, Manager and shared loader (Chromium) | real Decision throughput/public endpoint attribution; shared lifetime usage/reset; unavailable Stats/status recovery; Manager routes; scroll/text selection across polling; downloaded-model loading across views; Saved revision preservation; retained attachments and unsupported-media refusal |
| `test_release_gate.py` | release qualification | real CPU/MLX/CUDA device inference with snapshot identity and cleanup; cached-base Attached model lifecycle; private two-step fine-tuning, held-out report and adapter-backed Decision |

A test that needs hardware or a model this machine does not have is skipped with the reason (for example the CUDA
graph modes on Apple Silicon, thinking without vLLM, early exit without a CUDA GPU).

## Stage gate for 0.2.0 candidate 3, 2026-12-02

Tested stage commit [`a78ac23`](https://github.com/pawelkiszczak/basal-ui/commit/a78ac23) on an Apple M4 Max
(128 GB, macOS 27.0.1 arm64), Python 3.13.11, Engine 2.8.0 with MLX 0.32.5 and the media extra, and Chromium
156.0.8078.4. Models from the local HF cache: `Remek/basal-2.0-mini-MLX-8bit` as the text fixture and
`Remek/basal-2.0-mini` (bf16) as the second and BF16 fixture. The
[release CI matrix](https://github.com/pawelkiszczak/basal-ui/actions/runs/46832960334) passed all 20 jobs and
`ci-ok` on the same commit.

| Check | Result |
| --- | --- |
| Full real-model E2E (`BASAL_E2E=1 pytest tests/e2e`) | 264 passed, 6 skipped in 16m 10s. |
| Skips | thinking (basal-2.0 4.5B with vLLM), early exit (basal-1.0 bf16 on CUDA), basal-omni-pico, two audio-capable-model tests (microphone recording, media example), one calibration case without compatible kept thresholds. |
| Fake-backed Chromium files within the run | `test_options_race.py`, `test_accessibility.py`, model-free `test_activity.py`: all passed. |

The first run of this candidate (`ccd82eb`) failed 8 and errored 14: `/viz` lost its translation helpers
without the shared namespace, the orange skins' status-color pins, a synthetic-status race, and the second-model
fixtures naming the bf16 model before it was downloaded. The fixes and their regressions are in #211, #213 and
#215. Release CI on `ccd82eb` failed every Python 3.10 job and every Engine without `basal.presets`; the test
changes in #211 make the matrix pass on all tested Engines (local parity: 3.10 + Engine 2.4.1, 1139 passed,
21 skipped).

`make screenshots` on this tree refreshed the 14 README images and the tour GIF; it also exposed `terminate()`
failing on macOS when a child had already exited (fixed in #218). Passing this Apple Silicon run does not
validate CUDA, vLLM or Pico hardware.

## Stage acceptance for Engine 2.8, 2026-11-21

Tested stage commit [`2ca295c`](https://github.com/pawelkiszczak/basal-ui/commit/2ca295c17d885373fed06b3152ce6458720fda5e)
on an Apple M4 Max (128 GB, macOS 27.0.1 arm64), Python 3.13.11, Engine 2.8.0 with MLX 0.32.4 and the media extra,
and Chromium 156.0.8078.4. Tests used isolated settings and existing snapshots in offline mode. The normal
`python -m basal_ui` entry point returned HTTP 200 from `/api/status` without `BASAL_UI_ENGINE_UNCHECKED` on
each tested Engine release (2.4.1, 2.5.0, 2.5.1, 2.6.0 and 2.8.0). The
[release CI matrix](https://github.com/pawelkiszczak/basal-ui/actions/runs/44716845001) passed all 20 jobs and `ci-ok`.

| Check | Result |
| --- | --- |
| Offline E2E, automatic text-fixture selection | 59 passed, 1 failed, 163 skipped out of 223 cases in 5m 22s. Backend inference and real audio recording passed. |
| Conditional-question browser fixture | Status polling disabled the editor mid-test because the fixture had no ready model. A stable synthetic ready status fixed the race. The affected test and two neighboring tests passed on the focused rerun. |
| Targeted real-model E2E with cached `Remek/basal-omni-1.0-max` | 3 passed, covering answer sets and conditional skips, browser Replay, and Batch resume. |
| Engine features, catalog, options, and Polish i18n | 129 passed, including simulated SM120 and SM121 mode predictions. |

Of the 163 skips, 156 required a runnable text fixture and three required a BF16 text fixture. One each required an
MLX text port, Pico BF16, basal-2.0 4.5B with vLLM for Thinking, or basal-1.0 BF16 on CUDA for fast-exit.
The local basal-2.0-mini and Pico snapshots had missing weight files. The first run, which explicitly selected
basal-2.0-mini, was stopped after repeated fixture setup errors. The counts above are from the completed run using
automatic text-fixture selection and the cached audio model.

Full acceptance for [#63](https://github.com/pawelkiszczak/basal-ui/issues/63) still needs complete text, MLX,
and Pico fixtures for the offline suite and hardware evidence for Pico on SM120 with FLA and on GB10/SM121.
The simulated predictions leave both hardware cases open.

## Focused Engine 2.8 load-options check, 2026-11-18

On macOS Apple Silicon with Engine 2.8.0 and MLX, an offline cached `Remek/basal-2.0-mini` ran
`tests/e2e/test_load_options.py`: 6 passed and the pico-only test skipped because pico was not downloaded.
The browser load-options and synthetic calibration-warning row checks each passed in Chromium; the load-options
screenshot was captured from that real model. A separate load used copied metadata with a synthetic foreign
calibration and read the shared weights through a symlink: Engine 2.8 emitted its origin warning and the model row
showed it. Settings and auxiliary caches were isolated. This is not the complete release E2E gate; CUDA and other
hardware remain untested.

## Stage gate, engine 2.5.1, 2026-11-02

`stage` at [`9e96e4b`](https://github.com/pawelkiszczak/basal-ui/commit/9e96e4b) (merged
[#35](https://github.com/pawelkiszczak/basal-ui/pull/35); its tree is identical to the tested `dev` commit
`38e53f1`). Pin 2.5.1, range `>=2.4.1,<2.6`, package version still `0.1.0`: no version bump, tag, `main` promotion
or publication. Host and models as in the [Engine 2.5.0 gate](#engine-250-gate-2026-11-02); offline
(`HF_HUB_OFFLINE=1`).

| Check | Engine 2.5.1 | Engine 2.5.0 | Engine 2.4.1 |
|---|---|---|---|
| Full e2e (`make e2e`) | 129 passed, 2 skipped | 129 passed, 2 skipped | 124 passed, 7 skipped |
| Unit suite (`make test`), 4 runs on 2.5.1 and 2.4.1 | 385 passed, 1 skipped each | 385 passed, 1 skipped | 381 passed, 5 skipped each |
| Feature probes on | 6 / 6 | 6 / 6 | 0 / 6 |
| Unit coverage, three engines combined (`--cov-branch`) | 86.23% (baseline `caf98d9`: 85.88%); no uncovered line or branch among the lines changed since `caf98d9` | | |
| PR CI (`ci-ok`, Ubuntu/macOS × Python 3.10/3.13 × three engines) | passed on [#35](https://github.com/pawelkiszczak/basal-ui/pull/35) | | |

The skips are those of the 2.5.0 gate: thinking and early exit (hardware), and on 2.4.1 by design the three
context-policy checks, Inspect of an MLX port and basal-omni-pico on `--mode mlx`.

Also checked on this tree:

- Wheel and sdist built; `twine check` passed; installed with engine 2.5.1 in a clean Python 3.10 venv and run from
  outside the checkout: all 20 static assets referenced by `/` plus `/` and `/viz/` answered 200 with `no-cache`; the
  engine reported 2.5.1, not experimental, latest supported; `Remek/basal-2.0-mini` (local copy without `prepared/`)
  listed as downloaded, loaded in `mps` and answered.
- The API server of that install with a required key and MCP: System One (with `x-request-id` echoed), OpenAI
  Decisions, an empty `questions` refused with 422 `INVALID_REQUEST` and `detail`, 401 `UNAUTHORIZED` without a key,
  `/v1/models` with the child's `certified` and `context`, MCP `list_models`; the engine's stdio bridge
  (`basal-mcp --url … --model … --api-key …`) answered with the named model and reported the gateway's 401 for a
  wrong key.
- Chromium over all eleven views in English and Polish, light and dark, without a script error; the Playground's MCP
  example named the selected model, and a decision rendered the safety strip and the context meter.
- `catalog.download` of `Remek/basal-2.0-mini` fetched `prepared/8ec427959bcceb5504f4/` into the snapshot.
- The unit suite against upstream `main` (2.5.1, `1605082`) with `BASAL_UI_ENGINE_UNCHECKED=1`: 385 passed, 1 skipped.
- 86 local links across 22 Markdown files: none broken.

Not validated: `--mode int8` and `--prepared auto` loading shipped kernels need a CUDA GPU (unit tests only for int8);
NVIDIA/Strix/TPU hardware.

## Engine 2.5.0 gate 2026-11-02

Branch `pawelkiszczak/update-2.5` (engine range `>=2.4.1,<2.6`, pin 2.5.0), the same tree run on both tested engine
releases. A development verification record, not a release.

Host: Apple M4 Max (arm64), macOS 27.0.1, Python 3.13.11, MLX 0.32.4, Chromium (Playwright 1.64.1), the engine with
its MLX extra. Cached `Remek/basal-2.0-mini-MLX-8bit` (`text_model`, `mlx_model`), `Remek/basal-2.0-mini` bf16
(`second_model`, `bf16_model`) and `Remek/basal-omni-pico` (`pico_model`; its 2 November snapshot was fetched once).
Run offline (`HF_HUB_OFFLINE=1`).

| Check | Engine 2.5.0 | Engine 2.4.1 |
|---|---|---|
| Full e2e (`make e2e`) | 129 passed, 2 skipped | 124 passed, 7 skipped |
| Unit suite (`make test`) | 385 passed, 1 skipped | 381 passed, 5 skipped |
| Feature probes on (`engine.FEATURES`) | 6 / 6 | 0 / 6 |
| Unit coverage, both runs combined (`--cov-branch`) | 86.17% (baseline at `caf98d9`: 85.88%); no uncovered line or branch among the changed lines of `basal_ui/` | |

Skips on 2.5.0: thinking (needs basal-2.0 4.5B and vLLM) and early exit (basal-1.0 bf16 on CUDA). On 2.4.1 also, by
design: the three context-policy checks (its `GET /v1/models` reports no context), Inspect of an MLX port (no MLX modes
in its basal-viz) and basal-omni-pico on `--mode mlx` (its MLX engine does not serve Qwen3.5). New on 2.5.0 and passing:
MCP `list_models` and `model` routing behind one API port, the Playground's MCP example for the selected model,
basal-viz `--mode mlx` on `basal-2.0-mini-MLX-8bit` (device `mlx`), basal-omni-pico loaded with `--mode mlx` and
answering, the `int8` row with its reason, the context and certified-threshold checks against the child's own values.
The first 2.5.0 run failed one page test that counted 16 modes (17 with `int8`); it now counts `MODE_ORDER`.
Not validated here: `--mode int8` on an NVIDIA GPU (unit tests only), NVIDIA/Strix/TPU hardware.

## Stable release gate 2026-11-02

Stable **[v0.1.0](https://github.com/pawelkiszczak/basal-ui/releases/tag/v0.1.0)** is published on
[PyPI](https://pypi.org/project/basal-ui/0.1.0/). The selected implementation was merged through
[#10](https://github.com/pawelkiszczak/basal-ui/pull/10) into `dev`,
[#12](https://github.com/pawelkiszczak/basal-ui/pull/12) into `stage`, and
[#13](https://github.com/pawelkiszczak/basal-ui/pull/13) into `main`.

The fresh stage run tested commit `b7b7954ebdd222f935cb5fe810afa0b471a280a8`. Its Git tree exactly matched
released main commit `43fea09a086add72010465677607fadd930de2ad`, which the annotated `v0.1.0` tag identifies.
The [stage evidence](https://github.com/pawelkiszczak/basal-ui/pull/13#issuecomment-6576851940) was recorded
before merging main. Later documentation-only commits do not move that tag or replace its published artifacts.

| Release check | Observed result |
|---|---|
| Local lint, format and lock checks | Passed |
| Local unit tests | 362 passed, 3 skipped; 88% coverage |
| Fresh exact-stage real-model/Chromium E2E | 122 passed, 5 skipped in 305.33 seconds |
| Protected promotion and post-merge main CI | Ubuntu/macOS × Python 3.10/3.13 with Engine 2.4.1 passed |
| Stable wheel and sdist | Built; both passed `twine check` |
| Stable packaged-app HTTP smoke | Started with Engine 2.4.1, served all 18 referenced static assets, reported installed version 0.1.0 |
| Publish version classification | `v0.1.0` produced `prerelease=false`; the RC1 tag was rejected |
| Protected publication workflow | Build, approved PyPI upload and stable GitHub release completed successfully |

The E2E host was macOS/Apple Silicon (arm64), Python 3.13.11, Engine 2.4.1 with MLX, cached
`Remek/basal-2.0-mini-MLX-8bit` and `Remek/basal-2.0-mini` (bf16), and Chromium. No models were downloaded.
The prepared dev/MCP/E2E/MLX environment was reused without dependency synchronization. A temporary install
of the stable wheel supplied distribution metadata through `PYTHONPATH`; source import from the stage worktree
and installed metadata `0.1.0` were verified before `HF_HUB_OFFLINE=1 make e2e ARGS='-q -rs --tb=short'`.

The three unit skips were missing Pillow and two adapter checks requiring Engine 2.5.1. The five E2E skips
were thinking without cached 4.5B/vLLM, early exit without CUDA/basal-1.0 bf16, and three context-policy cases
whose required metadata this Engine does not report. This is not additional hardware, encoder or model-accuracy
certification. Historical RC1 records below intentionally retain their original version and scope.

[Post-merge main CI](https://github.com/pawelkiszczak/basal-ui/actions/runs/41442990431) and the
[completed publication workflow](https://github.com/pawelkiszczak/basal-ui/actions/runs/41443483539) provide
the remote release evidence.

## Selected Studio features gate 2026-11-02

Implemented on `feat/studio-feature-selections`, based on Studio commit `86c1322`. The approved preview is
`prototype/pr-feature-choices` at `878282c`: Appearance A (both Green and Orange), Choice editor A, comparison A,
API examples B, Settings C, command discovery C, path guidance B and calibration explanation B. Contributor
ideas from PRs #9 and #11 were selectively adapted, not merged wholesale; see [CONTRIBUTORS.md](../CONTRIBUTORS.md).
Version `0.1.0rc1`, Engine pins and the supported range are unchanged. This gate is not a release or branch promotion.

| Local check | Observed result |
|---|---|
| `make lint` | Ruff lint and format checks passed; 87 files formatted |
| `make test` | 362 passed, 3 skipped; 88% coverage |
| Full offline real-model `make e2e ARGS='-q -rs --tb=short'` | 122 passed, 5 skipped |
| Focused raw-JSON/example freshness and interrupted option-key/cost-draft checks | 3 passed; included in the full gate |
| `make screenshots` | Thirteen real-inference PNGs and the tour GIF refreshed |
| Generated API examples executed against the real gateway | System One curl, Python, OpenAI Decisions curl and initialized streamable-HTTP MCP all returned real answers |
| Native two-model comparison | Both models answered the same frozen request; an actual unload race produced one successful result and one model-specific HTTP 404 |
| Native Settings, commands and paths | Saved memory/default controls, preserved category drafts, keyboard command navigation, Unicode JSONL inspection and a real two-row Batch run with zero errors |
| Native MCP configuration | Running endpoint configuration copied; disabling MCP and restarting disabled copying and showed setup guidance; MCP then restored |
| Documentation links | 80 local file/heading links across 18 Markdown documents checked; no errors |

The full gate used macOS/Apple Silicon, Python 3.13.11, Engine 2.4.1 and offline cached text/bf16 models with MLX.
Contrast covers Green/Orange in light/dark themes; responsive checks include Settings at 1440/1280/1024/768/390 px.
The language-draft regression removes an option, edits a cost matrix, leaves a blank or duplicate option key,
switches language and completes the key without losing its costs. Invalid type changes are refused until the
row is corrected. Editing raw request JSON disables stale generated examples.

Explicit path inspection did not increment Decision traffic or write an output file. Only the subsequent Batch
run wrote its requested output. The first-row preview is not a full dataset validation. Comparison calls do count
as real Decisions; exporting code does not. Calibration explanations use the served model's facts and do not
establish a new accuracy guarantee.

Unit skips: Pillow is absent, and two adapter checks require Engine 2.5.1. E2E skips: thinking needs a cached 4.5B
model plus vLLM, early exit needs CUDA/basal-1.0 bf16, and three context-policy cases need metadata absent from this
Engine's `/v1/models`. Media draft/rendering checks are not new image/audio inference proof. Other hardware and
encoders remain unverified by this gate. GitHub CI remains a separate merge gate.

## Studio refinement gate 2026-10-30

The follow-up to the approved Studio redesign is verified on `feat/studio-redesign` in
[PR #10](https://github.com/pawelkiszczak/basal-ui/pull/10), still targeting `dev`. Version `0.1.0rc1`, Engine pins
and the supported range are unchanged; this is not a release, merge or `stage`/`main` promotion.
The host and offline text/bf16 model configuration are the same as the earlier Studio gate below.

| Local check | Observed result |
|---|---|
| `make lint` | Ruff lint and format checks passed |
| `make test` | 348 passed, 3 skipped; 88% coverage |
| Full offline real-model `make e2e ARGS='-v -rs --tb=short'` | 120 passed, 5 skipped |
| Focused cross-view attachment and existing media-editor regressions | 20 passed; included in the full gate |
| `make screenshots` | Nine real-inference screenshots and the tour GIF refreshed |
| Extracted-wheel runtime smoke | Packaged `addons.py`, app/Backend assets and status/add-on/model/traffic APIs returned HTTP 200; static `no-cache` retained; unconfirmed package installation refused with HTTP 400 |
| Real Engine media-extra installation | Completed through the UI in a disposable virtual environment; Engine 2.4.1, Torch, NumPy and Transformers versions unchanged; fresh-process probes passed |
| Restart after media installation | Media detected as installed; cached `Remek/basal-omni-1.0-max` loaded through the shared picker in eager/MPS mode with image/audio support |
| Real multimodal image Decision | Bundled revenue-chart example completed with two answers, 806 input tokens and 546 media tokens on eager/MPS |
| Documentation links | 74 local file/heading links across all 18 repository Markdown documents checked; no errors |

Regression tests first exposed and then verified fixes for manually selected Backends bypassing stored FP8/NVFP4
hardware requirements, cross-view loads clearing Playground attachments, and cancellation during installer
preparation/verification. Desktop and phone Dashboard checks preserve scroll position and selected endpoint text
across real polling. Backend recommendation loads retain Saved revision/options unless explicitly remembered.
The attachment-transition test advertises image capability for one text model solely to exercise draft retention;
it does not claim that text checkpoint performs image inference.

The real image smoke verifies the installed encoders/request path, not model accuracy or media calibration.
Audio inference was not exercised.

The add-on smoke changed only its disposable environment, not the running user's packages. GGUF source-build
flags and cancellation/maintenance boundaries have regression coverage; an actual GGUF build was not performed.
The five E2E skips remain those described below. Missing NVIDIA/ROCm/Strix/TPU hardware is not certified by this run.
The wheel build still emits the previously recorded setuptools data-directory discovery warnings.
GitHub's required `ci-ok` remains a separate merge gate; CI does not run real-model E2E.

## Studio redesign gate 2026-10-30

Validated on `feat/studio-redesign`, based on `dev` commit
[`f37fe44`](https://github.com/pawelkiszczak/basal-ui/commit/f37fe44d765f9e4ce6aab1b77fcea43e833e63c8).
This is feature-branch verification, not a release or a claim of promotion to `stage`/`main`.
Package version `0.1.0rc1` and the supported Engine range are unchanged.

Host: Apple Silicon (arm64), macOS, Python 3.13.11, Engine 2.4.1 with MLX and Chromium.
The configured cached models were `Remek/basal-2.0-mini-MLX-8bit` and `Remek/basal-2.0-mini`
(also selected for bf16 inspection). No weights were downloaded.

| Local check | Observed result |
|---|---|
| `make lint` | Ruff lint and format check passed |
| `make test` | 318 passed, 3 skipped; 88% coverage |
| Full real-model `make e2e ARGS='-v -rs --tb=short'` | 115 passed, 5 skipped |
| Focused unavailable-data and responsive regressions | 2 passed |
| `make screenshots` | Nine real-inference screenshots and the tour GIF refreshed; no dependency sync |
| Live API/MCP smoke | HTTP 200 through all four gateway aliases and MCP; traffic retained each public path and `CALL /mcp` |
| Wheel build/runtime smoke | `0.1.0rc1` wheel built; extracted-package app, Dashboard JS/CSS and `/api/traffic` returned HTTP 200 with static `no-cache` headers; lifetime Stats shape preserved |

The full run used the offline command in the [earlier dev record](#verified-dev-gate-2026-10-29).
The five skips remain explicit: thinking needs a downloaded 4.5B model and vLLM; early exit needs basal-1.0 bf16 on CUDA;
three context-policy checks need metadata absent from Engine 2.4.1's `GET /v1/models`.
This does not validate unavailable NVIDIA/Strix/TPU hardware or replace a `stage` gate.

The wheel build emits setuptools data-directory discovery warnings. The runtime smoke imports the extracted wheel,
not the checkout, and verifies the new assets/API; no prototype assets are packaged. No package was published.

The browser gate covers all eleven views, every Manager panel, both themes at 1440/1280/1024/768/390 px,
Polish localization and draft preservation. Real Decisions establish the Dashboard counters; HTTP 503 responses
are injected only for deterministic unavailable-data cases, not to simulate a physical GPU or storage failure.
Regression checks retain viewport-centred dialogs, contrast, local table scrolling, original numeric shortcuts,
History context/older pages, delayed calibration responses and Logs generation changes.
GitHub's required `ci-ok` check remains a separate merge gate; CI does not run real-model E2E.

## Verified dev gate 2026-10-29

The reviewed changes are integrated in
[`f97ad69`](https://github.com/pawelkiszczak/basal-ui/commit/f97ad69cb62e627e686081433ab6624a4ce3165e)
through merged [PR #6](https://github.com/pawelkiszczak/basal-ui/pull/6), including
[@agentGreg's PR #4](https://github.com/pawelkiszczak/basal-ui/pull/4) and
[PR #5](https://github.com/pawelkiszczak/basal-ui/pull/5). Its tree matches the locally tested
[`c9b7661`](https://github.com/pawelkiszczak/basal-ui/commit/c9b7661e12c54c6e3d7738a51436675a2545f86f).
This is a development verification record, not a release: no promotion to `stage`/`main` or PyPI publication was performed.

Host: Apple Silicon (arm64), macOS, Python 3.13.11, Engine 2.4.1 with its MLX extra and Chromium. The models were
already cached; no weights were downloaded.

| Check | Observed result |
|---|---|
| Full e2e before the contributor follow-up | 111 passed, 5 skipped |
| Full e2e after the contributor follow-up | 112 passed, 5 skipped |
| Unit suite (`make test`) | 314 passed, 3 skipped; 88% coverage |
| Ruff lint and format check (`make lint`) | Passed |
| [Post-merge CI](https://github.com/pawelkiszczak/basal-ui/actions/runs/40956690254) | Ubuntu/macOS × Python 3.10/3.13 × Engine 2.4.1, plus `releases` and `ci-ok`: passed |

After the setup above, reproduce the real-model run with:

```sh
HF_HUB_OFFLINE=1 \
BASAL_E2E_MODEL=Remek/basal-2.0-mini-MLX-8bit \
BASAL_E2E_SECOND_MODEL=Remek/basal-2.0-mini \
BASAL_E2E_BF16_MODEL=Remek/basal-2.0-mini \
make e2e ARGS='-v -rs --tb=short'
```

The five e2e skips were:

- Thinking: requires a downloaded basal-2.0 4.5B model and vLLM.
- Early exit: requires basal-1.0 bf16 on a CUDA GPU.
- Three context-policy checks: Engine 2.4.1's `GET /v1/models` did not report the required policy metadata.

The History regression sends ordinary structured `state.data` and a choice description named `data` through a real
model, persisted History, browser Replay and resubmission without changing them. The translated-reason regression
always supplies an older unavailable model and enables **Older families** in both Polish and English passes.
Nested audio/image payload redaction is covered by unit tests; it does not add audio input support to the Decisions API.
Browser HTTP-error, health-warning and polling edge cases use deterministic fixtures, not physical GPU failures.
Passing this Apple Silicon run does not validate NVIDIA/Strix/TPU hardware or replace the e2e gate on `stage`.

## Writing more

Use the session `ui` fixture and its helpers (`tests/e2e/support.py`): `ui.load(id, options)` brings a model to ready
with exactly those options (restarting it if needed), `ui.run_job(path, body, kind)` starts a background job and waits
for it, `ui.detail(method, path, body, status)` returns the message of a refused request. Tests share one basal-ui,
so each one loads what it needs and puts back what it changes (options, calibration selection, memory settings).

## Focused 2.3.1 gate

Run `uv run --no-sync pytest -q tests/test_ui_engine_features.py` for simulated capability, option lifecycle (including auto-load),
health caching/missing fields, both HTTP error envelopes, gateway/Playground forwarding, Batch error records, and
calibration warning tests. Run the hardware/browser gate with existing local models only:

```sh
BASAL_E2E=1 HF_HUB_OFFLINE=1 \
BASAL_E2E_MODEL=Remek/basal-2.0-mini-MLX-8bit \
BASAL_E2E_BF16_MODEL=Remek/basal-2.0-mini \
uv run --no-sync pytest -q tests/e2e/test_engine_features.py
```

The example selects Apple Silicon models; change the selections for another host. MLX checks skip with a reason
when unavailable. CPU packed runs on the host CPU, even on an Apple machine. The browser error/health-warning edge
cases use simulated responses, so their success does not prove a physical GPU OOM or NVIDIA graph acceptance.
NVIDIA compact/fine and sm_120 routing still require hardware-specific acceptance; capability tests alone do not
prove the kernels. Calibration jobs may finish as `done_with_warnings`; the release helper treats that as completed
work and the tests must inspect its warnings/thresholds instead of treating completion as certification.
