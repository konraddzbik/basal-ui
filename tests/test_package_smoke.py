import io
import os
import subprocess
import sys
import tarfile
import zipfile

import pytest

from scripts.package_smoke import PACKAGE_FILES, _stop_app, validate_artifacts, validate_import_origin


def _distribution(
    tmp_path,
    *,
    version="0.2.0",
    omit=None,
    remote_asset=False,
    remote_css=False,
    root_metadata=True,
    duplicate_root_metadata=False,
):
    dist = tmp_path / "dist"
    dist.mkdir()
    metadata = f"Metadata-Version: 2.1\nName: basal-ui\nVersion: {version}\n\n"
    wheel = dist / "basal_ui-0.2.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("basal_ui-0.2.0.dist-info/METADATA", metadata)
        for name in PACKAGE_FILES:
            if name != omit:
                href = "https://cdn.example/app.css" if remote_asset else "/static/app.css"
                contents = f'<link href="{href}">' if name == "static/index.html" else "resource"
                if name == "static/app.css" and remote_css:
                    contents = "@font-face{src:url('https://cdn.example/font.woff2')}"
                archive.writestr(f"basal_ui/{name}", contents)

    sdist = dist / "basal_ui-0.2.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        names = [f"basal_ui/{item}" for item in PACKAGE_FILES]
        if root_metadata:
            names.insert(0, "PKG-INFO")
        names.append("basal_ui.egg-info/PKG-INFO")
        if duplicate_root_metadata:
            names.append("PKG-INFO")
        for name in names:
            if omit and name == f"basal_ui/{omit}":
                continue
            content = metadata if name.endswith("PKG-INFO") else "resource"
            info = tarfile.TarInfo(f"basal-ui-0.2.0/{name}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content.encode()))
    return dist


def test_validates_wheel_and_sdist_resources(tmp_path):
    names, wheel = validate_artifacts(_distribution(tmp_path), "0.2.0")

    assert len(names) == 2
    assert wheel.name.endswith(".whl")


def test_uv_build_marker_is_not_a_distribution(tmp_path):
    dist = _distribution(tmp_path)
    (dist / ".gitignore").write_text("*")

    names, _ = validate_artifacts(dist, "0.2.0")

    assert ".gitignore" not in names


def test_rejects_missing_top_level_sdist_metadata(tmp_path):
    with pytest.raises(ValueError, match="one top-level PKG-INFO"):
        validate_artifacts(_distribution(tmp_path, root_metadata=False), "0.2.0")


def test_rejects_ambiguous_top_level_sdist_metadata(tmp_path):
    with pytest.raises(ValueError, match="one top-level PKG-INFO"):
        validate_artifacts(_distribution(tmp_path, duplicate_root_metadata=True), "0.2.0")


def test_rejects_wrong_package_version(tmp_path):
    with pytest.raises(ValueError, match="distribution version"):
        validate_artifacts(_distribution(tmp_path, version="9.9.9"), "0.2.0")


@pytest.mark.parametrize("missing", ["static/fonts/manrope.ttf", "static/dashboard.js", "examples/advanced.jsonl"])
def test_rejects_missing_runtime_resource(tmp_path, missing):
    with pytest.raises(ValueError, match=missing):
        validate_artifacts(_distribution(tmp_path, omit=missing), "0.2.0")


def test_rejects_remote_runtime_asset(tmp_path):
    with pytest.raises(ValueError, match="remote runtime asset"):
        validate_artifacts(_distribution(tmp_path, remote_asset=True), "0.2.0")


def test_rejects_remote_css_font_resource(tmp_path):
    with pytest.raises(ValueError, match="remote CSS resource"):
        validate_artifacts(_distribution(tmp_path, remote_css=True), "0.2.0")


def test_rejects_import_outside_private_venv(tmp_path):
    venv = tmp_path / "venv"
    with pytest.raises(ValueError, match="imported outside"):
        validate_import_origin(tmp_path / "checkout/basal_ui.py", venv)

    validate_import_origin(venv / "lib/python3.13/site-packages/basal_ui.py", venv)


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM-ignore lifecycle proof requires POSIX signals")
def test_force_killed_app_is_a_shutdown_failure():
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "ready"
        with pytest.raises(RuntimeError, match="did not stop"):
            _stop_app(process, timeout=0.1)
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
