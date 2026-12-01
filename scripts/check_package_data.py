"""Check that every declared setuptools package-data file is present in a built wheel."""

import importlib.resources
import sys
import zipfile
from pathlib import Path


def package_data_files(root: Path) -> set[str]:
    """Expand each declared package-data glob against the checkout."""
    import tomllib

    config = tomllib.loads((root / "pyproject.toml").read_text())
    package_data = config["tool"]["setuptools"]["package-data"]
    files = set()
    for package, patterns in package_data.items():
        package_path = Path(package.replace(".", "/"))
        package_root = root / package_path
        for pattern in patterns:
            matches = [path for path in package_root.glob(pattern) if path.is_file()]
            if not matches:
                raise ValueError(f"package-data pattern {package}/{pattern} matches no source files")
            files.update((package_path / path.relative_to(package_root)).as_posix() for path in matches)
    return files


def check_package_data(root: Path, wheel: Path) -> None:
    expected = package_data_files(root)
    with zipfile.ZipFile(wheel) as archive:
        missing = expected - set(archive.namelist())
    if missing:
        raise ValueError(f"wheel is missing package-data files: {', '.join(sorted(missing))}")


def check_installed_package_data(root: Path) -> None:
    expected = package_data_files(root)
    package = importlib.resources.files("basal_ui")
    missing = [path for path in expected if not package.joinpath(*Path(path).parts[1:]).is_file()]
    if missing:
        raise ValueError(f"installed basal_ui is missing package-data files: {', '.join(sorted(missing))}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    try:
        if sys.argv[1:] == ["--installed"]:
            check_installed_package_data(root)
        elif len(sys.argv) == 2:
            check_package_data(root, Path(sys.argv[1]))
        else:
            raise SystemExit("usage: python scripts/check_package_data.py WHEEL | --installed")
    except (ImportError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
