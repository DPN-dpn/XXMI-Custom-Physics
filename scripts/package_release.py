"""Build the Blender addon and each game runtime as separate release assets."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
ADDON_NAME = "XXMI-Custom-Physics"


def package_zip(destination, files, base, prefix=""):
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            relative = path.relative_to(base)
            archive.write(path, (Path(prefix) / relative).as_posix())


def runtime_files(game_dir):
    return [
        path
        for ini in game_dir.glob("*/*.ini")
        for path in ini.parent.iterdir()
        if path.is_file() and path.suffix.lower() in {".ini", ".hlsl", ".json", ".buf", ".txt"}
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    addon_files = [
        path
        for path in (ROOT / "source").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    addon_files.extend(ROOT / name for name in ("__init__.py", "LICENSE", "README.md"))
    package_zip(output / f"{ADDON_NAME}.zip", addon_files, ROOT, "XXMI_Custom_Physics")

    for game_dir in sorted((ROOT / "runtime-mods").iterdir()):
        if not game_dir.is_dir():
            continue
        files = set(runtime_files(game_dir))
        if not files:
            raise ValueError(f"No runtime INI found for {game_dir.name}")
        package_zip(output / f"{ADDON_NAME}-Runtime-{game_dir.name}.zip", files, game_dir)


if __name__ == "__main__":
    main()
