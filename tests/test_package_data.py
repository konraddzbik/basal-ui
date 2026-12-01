import zipfile
from pathlib import Path

import pytest


def test_package_data_audit_checks_every_declared_file(tmp_path):
    pytest.importorskip("tomllib")
    from scripts.check_package_data import check_package_data, package_data_files

    root = Path(__file__).parents[1]
    files = package_data_files(root)
    assert "basal_ui/static/index.html" in files

    complete = tmp_path / "complete.whl"
    with zipfile.ZipFile(complete, "w") as archive:
        for path in files:
            archive.write(root / path, path)
    check_package_data(root, complete)

    missing = tmp_path / "missing.whl"
    with zipfile.ZipFile(missing, "w") as archive:
        for path in files - {"basal_ui/static/index.html"}:
            archive.write(root / path, path)
    with pytest.raises(ValueError, match="basal_ui/static/index.html"):
        check_package_data(root, missing)
