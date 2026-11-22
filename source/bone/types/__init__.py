"""
XXMI Custom Physics - Bone Type Plugins Package (Auto-Discovery)
이 폴더(`source/bone/types/`) 아래의 모든 하위 패키지(폴더)를 자동으로 탐색·임포트합니다.
특정 본 폴더를 삭제하면 해당 본 종류는 애드온에서 자동으로 사라지며, 새 본 폴더를 추가하면 자동 등록됩니다.
"""

import importlib
import pkgutil

for _finder, _mod_name, _ispkg in pkgutil.iter_modules(__path__):
    if _ispkg and not _mod_name.startswith("_"):
        importlib.import_module(f"{__name__}.{_mod_name}")

from ...core.bone_plugin import (
    BoneTypePlugin,
    register_bone_plugin,
    get_bone_plugin,
    has_bone_plugin,
    get_all_bone_plugins,
    get_bone_type_enum_items,
)


def get_all_bone_plugin_operators():
    """등록된 모든 본 플러그인이 제공하는 Blender Operator 클래스 목록을 중복 없이 반환합니다."""
    seen = set()
    ops = []
    for plugin in get_all_bone_plugins():
        for cls in plugin.get_operator_classes():
            if cls not in seen:
                seen.add(cls)
                ops.append(cls)
    return ops


__all__ = [
    "BoneTypePlugin",
    "register_bone_plugin",
    "get_bone_plugin",
    "has_bone_plugin",
    "get_all_bone_plugins",
    "get_bone_type_enum_items",
    "get_all_bone_plugin_operators",
]
