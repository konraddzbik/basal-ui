"""Refresh the README's screenshots and tour GIF (docs/images/) from a real basal-ui with a real model.

Starts basal-ui on a fresh settings directory, loads Remek/basal-2.0-mini and a second downloaded runnable model
(HF_HUB_OFFLINE=1), and captures the Studio views and selected request tools in Chromium (1440x1000 at 2x,
the default light theme). It then records a tour (Models, load the model in Model manager, ask a question in the
Playground) and converts it to a GIF with ffmpeg. `make screenshots`; needs the e2e extra, `playwright install chromium`
and ffmpeg on PATH. Exits non-zero on any failure.
"""

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

from basal_ui.processes import group_alive, terminate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
PORT = None
GATEWAY_PORT = None
URL = None


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def api(method, path, **kwargs):
    response = httpx.request(method, URL + path, timeout=30, **kwargs)
    response.raise_for_status()
    return response.json()


def start(tmp):
    global PORT, GATEWAY_PORT, URL
    PORT = free_port()
    GATEWAY_PORT = free_port()
    while GATEWAY_PORT == PORT:
        GATEWAY_PORT = free_port()
    URL = f"http://127.0.0.1:{PORT}"
    settings_path = Path(tmp) / "settings.json"
    readiness_models_dir = Path(tmp) / "readiness-models"
    settings_path.write_text(json.dumps({"models_dir": str(readiness_models_dir)}), encoding="utf-8")
    env = {**os.environ, "BASAL_UI_CONFIG": str(settings_path), "HF_HUB_OFFLINE": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "basal_ui", "--port", str(PORT)], env=env, start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise SystemExit(f"basal-ui exited ({proc.returncode})")
            try:
                api("GET", "/api/status")
                settings = api("GET", "/api/settings")
            except httpx.HTTPError:
                time.sleep(0.5)
                continue
            if not isinstance(settings, dict) or settings.get("models_dir") != str(readiness_models_dir.resolve()):
                time.sleep(0.5)
                continue
            default_models_dir = settings.get("default_models_dir")
            if not isinstance(default_models_dir, str) or not default_models_dir:
                raise SystemExit("basal-ui did not return its default models directory")
            configured = api("PUT", "/api/settings", json={"models_dir": default_models_dir})
            if not isinstance(configured, dict) or configured.get("models_dir") != str(
                Path(default_models_dir).resolve()
            ):
                raise SystemExit("basal-ui did not restore its default models directory")
            api("PUT", "/api/serve", json={"enabled": True, "port": GATEWAY_PORT, "require_key": True})
            gateway = api("POST", "/api/serve/restart")
            if not isinstance(gateway, dict) or not gateway.get("running") or gateway.get("port") != GATEWAY_PORT:
                raise SystemExit(f"API server did not start on {GATEWAY_PORT}")
            return proc
        raise SystemExit("basal-ui did not answer /api/status within 60 s")
    except BaseException:
        stop(proc)
        raise


def _descendant_groups(pid):
    output = subprocess.run(["ps", "-eo", "pid=,ppid=,pgid="], capture_output=True, text=True, check=True).stdout
    parents, groups = {}, {}
    for line in output.splitlines():
        process, parent, group = map(int, line.split())
        parents[process] = parent
        groups[process] = group
    descendants = {pid}
    while True:
        children = {process for process, parent in parents.items() if parent in descendants} - descendants
        if not children:
            break
        descendants.update(children)
    return {groups[process] for process in descendants if process in groups}


def stop(proc):
    if os.name != "posix":
        terminate(proc)
        return
    try:
        groups = _descendant_groups(proc.pid) - {proc.pid}
    except (OSError, subprocess.SubprocessError):
        groups = set()
    for group in groups:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGTERM)
    terminate(proc)
    deadline = time.monotonic() + 5
    while any(group_alive(group) for group in groups):
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    remaining = [group for group in groups if group_alive(group)]
    for group in remaining:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)
    deadline = time.monotonic() + 5
    while any(group_alive(group) for group in remaining) and time.monotonic() < deadline:
        time.sleep(0.1)


MODEL = "Remek/basal-2.0-mini"
LOAD_TIMEOUT_S = 600
GIF_LIMIT = 3 * 2**20
# the Playground request of the e2e gate (tests/e2e/support.py CHOICE)
CHOICE = {
    "state": "Klient pisze, że karta została zablokowana po trzech błędnych PIN-ach i prosi o odblokowanie.",
    "questions": {
        "dept": {
            "type": "choice",
            "instructions": "Do którego działu skierować zgłoszenie?",
            "criteria": {"cards": "karty płatnicze", "loans": "kredyty", "online": "bankowość internetowa"},
        }
    },
}
SHOTS = (
    ("dashboard", None, "dashboard"),
    ("overview", None, "overview"),
    ("models", None, "models"),
    ("playground", None, "playground"),
    ("manager", "library", "model-manager"),
    ("manager", "usage", "model-usage"),
    ("manager", "benchmarks", "model-benchmarks"),
    ("manager", "calibration", "model-calibration"),
    ("api", None, "api-server"),
    ("settings", None, "settings"),
)
READY = "id => (statusCache?.models || []).some(m => m.id === id && m.state === 'ready')"


def wait_ready(model_id):
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while time.monotonic() < deadline:
        m = next((m for m in api("GET", "/api/status")["models"] if m["id"] == model_id), None)
        if m and m["state"] == "ready":
            return
        if m and m["state"] == "error":
            raise SystemExit(f"{model_id} failed to load: {m.get('error')}")
        time.sleep(1)
    raise SystemExit(f"{model_id} not ready after {LOAD_TIMEOUT_S} s")


def open_page(context):
    page = context.new_page()
    page.set_default_timeout(LOAD_TIMEOUT_S * 1000)
    page.goto(URL + "/")
    page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache && modelData.length > 0")
    return page


def show(page, name, manager_tab=None):
    if name == "settings":
        page.locator("#openSettings").click()
    else:
        destination = page.locator(f'.side-nav [data-view="{name}"]')
        if not destination.is_visible():
            page.locator(".nav-tools summary").click()
        destination.click()
    if manager_tab:
        page.locator(f'[data-manager-tab="{manager_tab}"]').click()
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(800)  # views render their lists after their own requests


def ask(page):
    page.select_option("#playgroundModel", MODEL)
    page.evaluate("r => setRequest(r)", CHOICE)
    page.click("#sendButton")
    page.wait_for_selector("#results .chips.safety")


def screenshots(browser, second_model):
    context = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)
    page = open_page(context)
    page.wait_for_function(READY, arg=MODEL)
    show(page, "playground")
    ask(page)
    for view, manager_tab, name in SHOTS:
        show(page, view, manager_tab)
        page.screenshot(path=str(OUT / f"{name}.png"))
        print(f"docs/images/{name}.png")
    show(page, "manager", "library")
    page.click(f'#loadedModels .options-model[data-id="{MODEL}"]')
    page.locator('#optionsForm details[data-section="Engine"]').evaluate("element => element.open = false")
    page.locator('#optionsForm details[data-section="Batching"]').evaluate("element => element.open = true")
    page.locator('#optionsForm details[data-section="Scheduling"]').evaluate("element => element.open = true")
    page.locator("#loadOptions").screenshot(path=str(OUT / "load-options.png"))
    page.click("#optionsCancel")
    print("docs/images/load-options.png")
    show(page, "batch")
    page.fill("#batchInput", "basal_ui/examples/advanced.jsonl")
    page.click("#checkBatchPaths")
    page.wait_for_selector("#pathInspector pre")
    page.screenshot(path=str(OUT / "batch.png"))
    print("docs/images/batch.png")
    show(page, "playground")
    page.click("#generateRequestCode")
    page.locator("#requestCode").screenshot(path=str(OUT / "api-examples.png"))
    print("docs/images/api-examples.png")
    selectors = page.locator("#decisionCompare .dt-model")
    selectors.nth(0).select_option(MODEL)
    selectors.nth(1).select_option(second_model)
    page.click("#dt-run")
    page.wait_for_function("() => document.querySelectorAll('#decisionCompare .dt-raw').length === 2")
    page.locator("#decisionCompare").screenshot(path=str(OUT / "model-comparison.png"))
    print("docs/images/model-comparison.png")
    context.close()


def tour(browser, tmp):
    videos = Path(tmp) / "video"
    context = browser.new_context(
        viewport={"width": 960, "height": 600},
        record_video_dir=str(videos),
        record_video_size={"width": 960, "height": 600},
    )
    page = open_page(context)
    page.wait_for_timeout(1500)
    show(page, "models")
    page.wait_for_timeout(1500)
    show(page, "manager")  # the Load buttons of the models on disk
    load = page.locator(f'section.view[data-page="manager"] button.load-model.primary[data-id="{MODEL}"]').first
    load.scroll_into_view_if_needed()
    page.wait_for_timeout(1000)
    load.click()
    page.wait_for_function(READY, arg=MODEL)
    page.wait_for_timeout(1000)
    show(page, "playground")
    ask(page)
    page.locator("#results").scroll_into_view_if_needed()
    page.wait_for_timeout(2000)
    video = page.video.path()
    context.close()  # writes the video
    return Path(video)


def gif(webm):
    out = OUT / "tour.gif"
    for fps, width in ((10, 960), (8, 800)):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(webm),
                "-vf",
                f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
                str(out),
            ],
            check=True,
        )
        if out.stat().st_size < GIF_LIMIT:
            print(f"docs/images/tour.gif ({out.stat().st_size / 2**20:.1f} MiB, {fps} fps, {width} px)")
            return
    raise SystemExit(f"tour.gif is {out.stat().st_size / 2**20:.1f} MiB at 8 fps / 800 px; shorten the tour")


def main():
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not on PATH")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        proc = start(tmp)
        try:
            api("POST", "/api/load", json={"id": MODEL})
            wait_ready(MODEL)
            alternatives = [
                model
                for model in api("GET", "/api/models")["models"]
                if model["id"] != MODEL and model["downloaded"] and model["runnable"]
            ]
            if not alternatives:
                raise SystemExit("Model comparison screenshots need a second downloaded runnable model.")
            second_model = min(alternatives, key=lambda model: model.get("weights_bytes") or float("inf"))["id"]
            api("POST", "/api/load", json={"id": second_model})
            wait_ready(second_model)

            with sync_playwright() as p:
                browser = p.chromium.launch()
                try:
                    screenshots(browser, second_model)
                    api("POST", "/api/unload", json={})
                    deadline = time.monotonic() + 60
                    while api("GET", "/api/status")["models"]:
                        if time.monotonic() > deadline:
                            raise SystemExit(f"{MODEL} did not unload within 60 s")
                        time.sleep(0.5)
                    webm = tour(browser, tmp)
                finally:
                    browser.close()
            gif(webm)
        finally:
            stop(proc)


if __name__ == "__main__":
    main()
