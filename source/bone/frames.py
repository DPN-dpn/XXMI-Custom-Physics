"""Authored rest frames for root-pivot deformation."""

import bpy
import numpy as np

from ..core import get_bone_plugin
from .rig import PHYSICS_RIG_NAME
from .data import get_bone_params


def physics_rig(props):
    return props.anchor_obj or bpy.data.objects.get(PHYSICS_RIG_NAME) or bpy.data.objects.get("XXMI_Breast_Rig")


def morph_rest_frames(props, names):
    selected = [name for name in names if get_bone_plugin(
        get_bone_params(props, name)["bone_type"]
    ).supports_root_rotation]
    if not selected:
        return {}
    rig = physics_rig(props)
    if not rig or rig.type != "ARMATURE":
        raise ValueError("모핑 본의 회전 중심을 읽으려면 물리 리그를 먼저 배치해 주세요.")
    frames = {}
    for name in selected:
        bone = rig.data.bones.get(name)
        if bone is None:
            raise ValueError(f"물리 리그에서 본을 찾지 못했습니다: {name}")
        points = np.asarray([rig.matrix_world @ bone.head_local, rig.matrix_world @ bone.tail_local])
        if not np.isfinite(points).all() or np.linalg.norm(points[1] - points[0]) <= 1e-5:
            raise ValueError(f"본의 뿌리와 끝 위치를 확인해 주세요: {name}")
        frames[name] = points
    return frames


def swing_frame(points):
    head, tail = points
    length = np.linalg.norm(tail - head)
    return np.r_[head, length, (tail - head) / length, 1.0]


def to_game_axes(points):
    return points[..., [0, 2, 1]] * (1, 1, -1)


def authored_chains(props, names):
    """Read actual connected rest bones, independent from vertex weight values."""
    selected = [
        name for name in names
        if get_bone_plugin(get_bone_params(props, name)["bone_type"]).follows_authored_chain
    ]
    if not selected:
        return {}
    rig = physics_rig(props)
    if rig is None or rig.type != "ARMATURE":
        raise ValueError("체인 물리에 사용할 물리 리그를 먼저 배치해 주세요.")

    slot_names = set(names)
    chains = {}
    for name in selected:
        bone = rig.data.bones.get(name)
        if bone is None:
            raise ValueError(f"물리 리그에서 체인 시작 본을 찾지 못했습니다: {name}")
        names_in_chain = []
        nodes = [rig.matrix_world @ bone.head_local]
        while bone is not None:
            names_in_chain.append(bone.name)
            nodes.append(rig.matrix_world @ bone.tail_local)
            children = [child for child in bone.children if child.use_connect and child.name not in slot_names]
            if len(children) > 1 or len(names_in_chain) > 8:
                raise ValueError(f"체인은 분기 없이 최대 8개 마디를 지원합니다: {name}")
            bone = children[0] if children else None
        points = np.asarray(nodes, dtype=np.float64)
        if not np.isfinite(points).all() or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1e-5):
            raise ValueError(f"체인 본의 뿌리와 끝 위치를 확인해 주세요: {name}")
        chains[name] = names_in_chain, points
    return chains
