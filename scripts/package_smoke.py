#!/usr/bin/env python3
"""Build and exercise the installed basal-ui release package."""

import argparse
import ast
import email.parser
import json
import os
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import suppress
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_FILES = (
    "static/index.html",
    "static/app.js",
    "static/app.css",
    "static/vendor/basecoat-1.1.0.min.css",
    "static/fonts/manrope.ttf",
    "static/fonts/ibm-plex-mono.ttf",
    "examples/advanced.jsonl",
    "examples/media.jsonl",
    "examples/media/checkout.png",
    "examples/media/appointment_en.wav",
)
# ponytail: this repository uses a literal package-data array; use tomllib when minimum Python reaches 3.11.
_PACKAGE_DATA = re.search(r"(?m)^basal_ui\s*=\s*(\[[\s\S]*?\])", (ROOT / "pyproject.toml").read_text())
if _PACKAGE_DATA is None:
    raise ValueError("could not read basal_ui package-data patterns from pyproject.toml")
PACKAGE_FILES = tuple(
    sorted(
        set(PACKAGE_FILES)
        | {
            path.relative_to(ROOT / "basal_ui").as_posix()
            for pattern in ast.literal_eval(_PACKAGE_DATA.group(1))
            for path in (ROOT / "basal_ui").glob(pattern)
            if path.is_file()
        }
    )
)


def _metadata(contents, expected_version):
    metadata = email.parser.Parser().parsestr(contents)
    if metadata.get("Name", "").lower().replace("_", "-") != "basal-ui":
        raise ValueError("distribution metadata name is not basal-ui")
    if metadata.get("Version") != expected_version:
        raise ValueError(f"distribution version {metadata.get('Version')!r} != {expected_version!r}")


def validate_artifacts(dist, expected_version):
    """Validate wheel/sdist identity and the resources users need at runtime."""
    entries = sorted(path for path in dist.iterdir() if not (path.name == ".gitignore" and path.is_file()))
    if any(not path.is_file() for path in entries):
        raise ValueError("dist may contain only the wheel and sdist files")
    artifacts = entries
    wheels = [path for path in artifacts if path.suffix == ".whl"]
    sdists = [path for path in artifacts if path.name.endswith(".tar.gz")]
    if len(artifacts) != 2 or len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("dist must contain exactly one wheel and one .tar.gz sdist")

    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise ValueError("wheel must contain one dist-info/METADATA")
        _metadata(wheel.read(metadata_names[0]).decode(), expected_version)
        missing = [f"basal_ui/{name}" for name in PACKAGE_FILES if f"basal_ui/{name}" not in names]
        if missing:
            raise ValueError(f"wheel is missing packaged resources: {', '.join(missing)}")
        html = wheel.read("basal_ui/static/index.html").decode()
        asset_tags = re.findall(r"<(?:script|link)\b[^>]*(?:src|href)=['\"]([^'\"]+)", html, re.I)
        if any(re.match(r"(?:https?:)?//", asset) for asset in asset_tags):
            raise ValueError("index.html depends on a remote runtime asset")
        for name in names:
            if name.startswith("basal_ui/static/") and name.endswith(".css"):
                css = wheel.read(name).decode()
                if re.search(r"@import\s+(?:url\(\s*)?['\"]?(?:https?:)?//|url\(\s*['\"]?(?:https?:)?//", css, re.I):
                    raise ValueError(f"{name} depends on a remote CSS resource")

    with tarfile.open(sdists[0], "r:gz") as source:
        files = [member for member in source.getmembers() if member.isfile()]
        roots = {PurePosixPath(member.name).parts[0] for member in files if PurePosixPath(member.name).parts}
        if len(roots) != 1:
            raise ValueError("sdist must contain one top-level directory")
        root = next(iter(roots))
        metadata = [member for member in files if PurePosixPath(member.name).parts == (root, "PKG-INFO")]
        if len(metadata) != 1:
            raise ValueError("sdist must contain one top-level PKG-INFO")
        _metadata(source.extractfile(metadata[0]).read().decode(), expected_version)
        missing = [
            name
            for name in PACKAGE_FILES
            if not any(path.endswith(f"/basal_ui/{name}") for path in (m.name for m in files))
        ]
        if missing:
            raise ValueError(f"sdist is missing packaged resources: {', '.join(missing)}")
    return [path.name for path in artifacts], wheels[0]


def validate_import_origin(module_file, venv):
    """Reject imports from the checkout, user site, or another environment."""
    origin = Path(module_file).resolve()
    if not origin.is_relative_to(Path(venv).resolve()):
        raise ValueError(f"basal_ui imported outside the smoke venv: {origin}")


def _run(command, *, cwd, env, timeout=900):
    result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(map(str, command))}\n{detail}")
    return result


def _wait_for_app(process, port):
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"basal-ui exited during startup ({process.returncode})")
        try:
            with urllib.request.urlopen(f"{url}/api/status", timeout=2) as response:
                if response.status != 200 or not isinstance(json.load(response), dict):
                    raise RuntimeError("/api/status did not return a JSON object")
            for path in (
                "/",
                "/static/app.js",
                "/static/app.css",
                "/static/vendor/basecoat-1.1.0.min.css",
                "/static/fonts/manrope.ttf",
            ):
                with urllib.request.urlopen(f"{url}{path}", timeout=5) as response:
                    body = response.read()
                    if response.status != 200 or not body:
                        raise RuntimeError(f"packaged asset failed: {path}")
                    if path == "/" and b"<html" not in body.lower():
                        raise RuntimeError("/ did not return the browser HTML page")
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.25)
    raise RuntimeError("basal-ui did not become ready within 60 seconds")


def _stop_app(process, timeout=10):
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            process.kill()
        process.wait()
        raise RuntimeError("basal-ui did not stop after termination; force-killed") from None


def smoke(dist):
    version_match = re.search(r'(?m)^version\s*=\s*[\'"]([^\'"]+)[\'"]\s*$', (ROOT / "pyproject.toml").read_text())
    if not version_match:
        raise ValueError("could not read project version from pyproject.toml")
    version = version_match.group(1)
    if dist.exists() and any(dist.iterdir()):
        raise ValueError(f"dist directory must be empty: {dist}")
    dist.mkdir(parents=True, exist_ok=True)
    _run(["uv", "build", "--out-dir", str(dist)], cwd=ROOT, env=os.environ.copy())
    artifact_names, wheel = validate_artifacts(dist, version)
    uv_cache = _run(["uv", "cache", "dir"], cwd=ROOT, env=os.environ.copy()).stdout.strip()
    if not uv_cache:
        raise RuntimeError("uv did not report its existing package cache directory")

    with tempfile.TemporaryDirectory(prefix="basal-ui-package-smoke-") as temporary:
        private = Path(temporary)
        venv = private / "venv"
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
            env.pop(key, None)
        _run(["uv", "venv", "--python", sys.executable, str(venv)], cwd=private, env=env)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        console = venv / ("Scripts/basal-ui.exe" if os.name == "nt" else "bin/basal-ui")
        env.pop("BASAL_UI_ENGINE_UNCHECKED", None)
        env.update(
            {
                "PYTHONNOUSERSITE": "1",
                "HOME": str(private / "home"),
                "XDG_CONFIG_HOME": str(private / "config"),
                "XDG_CACHE_HOME": str(private / "cache"),
                "UV_CACHE_DIR": uv_cache,
                "HF_HOME": str(private / "hf"),
                "HF_HUB_CACHE": str(private / "hf" / "hub"),
                "HUGGINGFACE_HUB_CACHE": str(private / "hf" / "hub"),
                "TORCH_HOME": str(private / "torch"),
                "TRANSFORMERS_CACHE": str(private / "hf" / "transformers"),
                "BASAL_UI_CONFIG": str(private / "config" / "settings.json"),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
        for name in ("home", "config", "cache", "hf", "hf/hub", "hf/transformers", "torch"):
            (private / name).mkdir(parents=True, exist_ok=True)
        _run(["uv", "pip", "install", "--python", str(python), str(wheel)], cwd=private, env=env)
        origin = _run(
            [str(python), "-I", "-c", "import basal_ui; print(basal_ui.__file__)"], cwd=private, env=env
        ).stdout.strip()
        validate_import_origin(origin, venv)

        refused = subprocess.run(
            [str(console), "--help"], cwd=private, env=env, text=True, capture_output=True, timeout=30
        )
        refusal = refused.stderr + refused.stdout
        if refused.returncode == 0 or "needs the basal engine" not in refusal or "Install it:" not in refusal:
            raise RuntimeError("console entry did not refuse a missing Engine with install guidance")

        engine_install = ["uv", "pip", "install", "--python", str(python)]
        if sys.platform.startswith("linux"):
            engine_install += ["--torch-backend", "cpu"]
        engine_install += [
            f"basal @ https://github.com/rkinas/basal/archive/refs/tags/v{_pinned_engine_version()}.tar.gz"
        ]
        _run(engine_install, cwd=private, env=env)
        help_result = _run([str(console), "--help"], cwd=private, env=env, timeout=60)
        if "--host" not in help_result.stdout or "--port" not in help_result.stdout:
            raise RuntimeError("installed console help does not expose --host and --port")

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        process = subprocess.Popen(
            [str(console), "--host", "127.0.0.1", "--port", str(port)],
            cwd=private,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            _wait_for_app(process, port)
        finally:
            _stop_app(process)
        return {
            "version": version,
            "engine": _pinned_engine_version(),
            "artifacts": artifact_names,
            "import": origin,
            "checks": ["resources", "missing-engine-refusal", "console-help", "loopback-status-html-assets"],
        }


def _pinned_engine_version():
    source = (ROOT / "basal_ui/engine.py").read_text()
    match = re.search(r"(?m)^PINNED_RELEASE\s*=\s*TESTED_RELEASES\[-1\]", source)
    releases = re.search(r"(?m)^TESTED_RELEASES\s*=\s*\(([^)]*)\)", source)
    if not match or not releases:
        raise ValueError("could not read pinned Engine release from basal_ui/engine.py")
    values = re.findall(r"['\"]([^'\"]+)['\"]", releases.group(1))
    if not values:
        raise ValueError("basal_ui/engine.py has no tested Engine releases")
    return values[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", required=True, type=Path, help="empty output directory for wheel and sdist")
    parser.add_argument("--report", type=Path, help="optional JSON evidence file outside --dist")
    args = parser.parse_args(argv)
    dist = args.dist.resolve()
    report = args.report.resolve() if args.report else None
    if report and (report == dist or dist in report.parents):
        parser.error("--report must be outside --dist")
    if report and report.exists():
        parser.error(f"report already exists: {report}")
    payload = {"status": "passed"}
    try:
        payload.update(smoke(dist))
    except Exception as error:
        payload = {"status": "failed", "error": str(error)}
        print(f"package smoke failed: {error}", file=sys.stderr)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
