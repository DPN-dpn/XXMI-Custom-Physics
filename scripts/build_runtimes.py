"""Regenerate the checked-in ZZMI and SRMI libraries using Blender.

Run from the repository root with blender --background --python scripts/build_runtimes.py.
"""

import importlib
from pathlib import Path
import sys

import bpy


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parent))
    addon = importlib.import_module(root.name)
    injector = root.name + ".source.injector."
    zzmi = importlib.import_module(injector + "zzmi")
    srmi = importlib.import_module(injector + "srmi")
    shared = importlib.import_module(injector + "shared_runtime")
    addon.register()
    try:
        props = bpy.context.scene.xxmi_custom_physics_props
        for game, stages in (
            ("ZZMI", (zzmi.export_physics_motion_config_zzmi(None, 0, None, props),
                      zzmi.export_vertex_physics_config_zzmi(None, 0, 0, props))),
            ("SRMI", srmi.export_vertex_physics_config_srmi(None, 0, 0, props)),
        ):
            namespace = shared.namespace(game)
            output = root / "runtime-mods" / game / f"CustomPhysicsLib({game})"
            output.mkdir(parents=True, exist_ok=True)
            for name, source in zip(("Motion", "Deform"), stages):
                (output / f"{name}.hlsl").write_text(source, encoding="utf-8")
            track_source = root / "source" / "injector" / "templates" / "actor_track.hlsl"
            track = track_source.read_text(encoding="utf-8")
            if game == "ZZMI":
                track = "#define XXMI_TRACK_OBJECT_FRAME 1\n" + track
            (output / "Track.hlsl").write_text(track, encoding="utf-8")
            travel_ini = ""
            if game == "SRMI":
                travel_ini = (
                    "\n[CustomShaderTravel]\ncs = Travel.hlsl\ncs-cb12 = ref vs-cb2\n"
                    "cs-cb13 = ref vs-cb1\ncs-t120 = IniParams\nDispatch = 1, 1, 1\n"
                )
            (output / "Runtime.ini").write_text(
                f"namespace = {namespace}\n\n"
                "[Constants]\nglobal $available = 1\n\n"
                "[CustomShaderTrack]\ncs = Track.hlsl\nDispatch = 1, 1, 1\n\n"
                "[CustomShaderMotion]\ncs = Motion.hlsl\nDispatch = 1, 1, 1\n\n"
                f"[CustomShaderDeform]\ncs = Deform.hlsl\nDispatch = {shared.DEFORM_GROUPS}, 1, 1\n{travel_ini}",
                encoding="utf-8",
            )
    finally:
        addon.unregister()


if __name__ == "__main__":
    main()
