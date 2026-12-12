"""Detect when mesh or rig edits invalidate explicitly calculated weights."""

from ..bone.data import physical_bone_items
from hashlib import blake2b

import bpy
import numpy as np

from ..utils import RIG_DEFAULT_NAME, mesh_edge_arrays, world_vertex_positions
from .bone_plugin import get_bone_plugin


_SCENE_KEY = "xxmi_weight_input_signature"
_WEIGHT_SETTINGS = ("peak_weight", "falloff_power", "smooth_iterations", "lock_registered_verts")


def _input_signature(context, props):
    digest = blake2b(digest_size=16)
    digest.update(repr(tuple(getattr(props, key, None) for key in _WEIGHT_SETTINGS)).encode())
    group_names = {"XXMI_Role_Rigid", "XXMI_Breast_L", "XXMI_Breast_R"}
    for slot in physical_bone_items(props):
        plugin = get_bone_plugin(slot.bone_type)
        keys = _WEIGHT_SETTINGS + plugin.weight_input_fields
        digest.update(repr((slot.name, slot.bone_type, slot.data_json,
                            tuple(getattr(slot, key, None) for key in keys))).encode())
        group_names.add(f"XXMI_{slot.name}")
    for slot in props.rigid_items:
        digest.update(repr((slot.name, slot.data_json, slot.weight_scale)).encode())

    rig = props.anchor_obj or bpy.data.objects.get(RIG_DEFAULT_NAME) or bpy.data.objects.get("XXMI_Breast_Rig")
    if rig and rig.type == 'ARMATURE':
        digest.update(np.asarray(rig.matrix_world).tobytes())
        for bone in rig.data.bones:
            digest.update(repr((bone.name, tuple(bone.head_local), tuple(bone.tail_local),
                                bone.head_radius, bone.tail_radius, bone.envelope_distance,
                                bone.get("xxmi_base_radius"))).encode())
    from . import weight_storage
    for obj in sorted(context.scene.objects, key=lambda item: item.name):
        if obj.type != 'MESH' or not any(weight_storage.has_group(obj, gname) for gname in group_names):
            continue
        digest.update(obj.name.encode())
        digest.update(world_vertex_positions(obj).tobytes())
        start, end = mesh_edge_arrays(obj.data)
        digest.update(start.tobytes())
        digest.update(end.tobytes())
        obj.data.calc_loop_triangles()
        triangles = np.empty(len(obj.data.loop_triangles) * 3, dtype=np.int32)
        obj.data.loop_triangles.foreach_get("vertices", triangles)
        digest.update(triangles.tobytes())
    return digest.hexdigest()


def remember_weight_inputs(context, props):
    context.scene[_SCENE_KEY] = _input_signature(context, props)


def require_current_weights(context, props):
    saved = context.scene.get(_SCENE_KEY)
    if saved and saved != _input_signature(context, props):
        raise ValueError("웨이트 계산 후 적용 영역, 리그 또는 메쉬가 바뀌었습니다. 블렌딩을 다시 실행해주세요.")
