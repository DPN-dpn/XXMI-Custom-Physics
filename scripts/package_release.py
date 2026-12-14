"""Build the Blender addon and each game runtime as separate release assets."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
ADDON_NAME = "XXMI-Custom-Physics"

EXCLUDED_DIRS = {
    "__pycache__",
    ".git",
    ".github",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".md", ".bak", ".tmp", ".log"}
EXCLUDED_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
ADDON_ALLOWED_SUFFIXES = {".py", ".hlsl", ".ini", ".json", ".txt"}
RUNTIME_ALLOWED_SUFFIXES = {".ini", ".hlsl", ".json", ".buf", ".txt"}


def _is_excluded(path: Path) -> bool:
    if path.name in EXCLUDED_NAMES or path.name.startswith("."):
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return any(part in EXCLUDED_DIRS or part.startswith(".") for part in path.parts)


def package_zip(destination, files, base, prefix=""):
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            relative = path.relative_to(base)
            archive.write(path, (Path(prefix) / relative).as_posix())


def addon_source_files():
    files = [
        path
        for path in (ROOT / "source").rglob("*")
        if path.is_file()
        and not _is_excluded(path.relative_to(ROOT))
        and path.suffix.lower() in ADDON_ALLOWED_SUFFIXES
    ]
    for root_file in ("__init__.py", "LICENSE"):
        candidate = ROOT / root_file
        if candidate.is_file():
            files.append(candidate)
    return files


def runtime_files(game_dir):
    return [
        path
        for ini in game_dir.glob("*/*.ini")
        for path in ini.parent.iterdir()
        if path.is_file()
        and not _is_excluded(path.relative_to(game_dir))
        and path.suffix.lower() in RUNTIME_ALLOWED_SUFFIXES
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    package_zip(output / f"{ADDON_NAME}.zip", addon_source_files(), ROOT, "XXMI_Custom_Physics")

    for game_dir in sorted((ROOT / "runtime-mods").iterdir()):
        if not game_dir.is_dir():
            continue
        files = set(runtime_files(game_dir))
        if not files:
            raise ValueError(f"No runtime INI found for {game_dir.name}")
        package_zip(output / f"{ADDON_NAME}-Runtime-{game_dir.name}.zip", files, game_dir)


if __name__ == "__main__":
    main()
