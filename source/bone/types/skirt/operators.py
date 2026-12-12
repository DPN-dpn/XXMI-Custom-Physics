"""
Skirt ('SKIRT') - 치마 물리 본 일괄 생성 오퍼레이터 (허리 전체 / 앞·뒤 패널)
"""

import json
from uuid import uuid4

import bpy
import numpy as np

from ....utils import (
    ensure_all_objects_in_object_mode,
    world_vertex_positions,
    get_target_mesh_objects,
)
from ...data import (
    set_bone_data,
    apply_bone_type_defaults,
)
from ...rig import (
    sync_slot_bone_to_rig,
)
from .weighting import layout_skirt_sectors


def split_skirt_sectors(obj_sel_map, n_sectors, layout_mode="RING"):
    """Split selected skirt vertices into n_sectors angular zones."""
    if not obj_sel_map or not any(indices for indices, _ in obj_sel_map.values()):
        return [{} for _ in range(n_sectors)]

    flat_pts = []
    flat_refs = []
    for obj, (sel_indices, w_arr) in obj_sel_map.items():
        for vi in sel_indices:
            if vi < len(w_arr):
                flat_pts.append(w_arr[vi])
                flat_refs.append((obj.name, int(vi)))
    if len(flat_pts) < n_sectors * 2:
        return [{} for _ in range(n_sectors)]

    pts_np = np.asarray(flat_pts, dtype=np.float64)
    center = pts_np.mean(axis=0)
    blend = layout_skirt_sectors(pts_np, center, n_sectors, layout_mode)

    sectors = []
    for si in range(n_sectors):
        col = blend[:, si]
        members = np.flatnonzero(col > 0.12)
        sec_data = {}
        for idx in members:
            obj_name, vi = flat_refs[int(idx)]
            sec_data.setdefault(obj_name, []).append(vi)
        sectors.append(sec_data)
    return sectors


def _init_skirt_slot(item, props):
    from .. import get_bone_plugin

    segs = max(1, min(8, int(getattr(props, "chain_segments", 2))))
    plugin = get_bone_plugin("SKIRT")
    type_prefix = getattr(plugin, "default_prefix", "치마")
    idx_num = len(props.bone_items)
    try:
        item._suppress_plugin_update = True
        item.bone_type = "SKIRT"
        item.chain_segments = segs
        item.skirt_layout = getattr(props, "skirt_layout", "RING")
        item.name = f"{type_prefix} {idx_num}"
        item.prev_name = item.name
        item.radius_scale = getattr(props, "radius_scale", 1.20)
        apply_bone_type_defaults(item, "SKIRT", segs)
    finally:
        item._suppress_plugin_update = False


class XXMI_OT_bone_item_add_skirt(bpy.types.Operator):
    bl_idname = "object.xxmi_bone_item_add_skirt"
    bl_label = "치마 물리 본 생성"
    bl_description = "선택한 치마 정점을 둘레 구역과 다관절 체인으로 자동 분할해 치마 물리 슬롯을 생성합니다"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        n_sectors = max(4, min(12, int(getattr(props, "skirt_sectors", 6))))
        layout_mode = getattr(props, "skirt_layout", "RING")
        was_edit = context.mode == "EDIT_MESH"
        target_objs = get_target_mesh_objects(context)
        if not target_objs:
            self.report({"ERROR"}, "선택된 메쉬 오브젝트가 없습니다.")
            return {"CANCELLED"}

        if was_edit:
            ensure_all_objects_in_object_mode(context)

        obj_sel_map = {}
        total_sel = 0
        for obj in target_objs:
            mesh = obj.data
            n_verts = len(mesh.vertices)
            if n_verts == 0:
                continue
            sel_mask = np.zeros(n_verts, dtype=bool)
            mesh.vertices.foreach_get("select", sel_mask)
            sel_indices = np.nonzero(sel_mask)[0].tolist()
            if sel_indices:
                w_arr = world_vertex_positions(obj)
                obj_sel_map[obj] = (sel_indices, w_arr)
                total_sel += len(sel_indices)

        if total_sel < n_sectors * 3:
            if was_edit:
                for obj in target_objs:
                    context.view_layer.objects.active = obj
                    bpy.ops.object.mode_set(mode="EDIT")
            self.report({"WARNING"}, "에디트 모드에서 허리부터 밑단까지 치마 정점을 충분히 선택해주세요.")
            return {"CANCELLED"}

        sectors = [sec for sec in split_skirt_sectors(obj_sel_map, n_sectors, layout_mode) if sum(map(len, sec.values())) >= 3]
        if len(sectors) < 2:
            if was_edit:
                bpy.ops.object.mode_set(mode="EDIT")
            self.report({"WARNING"}, "치마 구역을 나눌 정점이 부족합니다. 구역 수를 줄이거나 선택 영역을 확인해주세요.")
            return {"CANCELLED"}

        item = props.bone_items.add()
        _init_skirt_slot(item, props)
        item.skirt_group_id = uuid4().hex
        records = [
            {"name": f"Skirt_{item.skirt_group_id[:12]}.sec_{i + 1:02d}", "vertices": sec}
            for i, sec in enumerate(sectors)
        ]
        set_bone_data(item, {obj.name: indices for obj, (indices, _) in obj_sel_map.items()})
        item.skirt_sectors_json = json.dumps(records)
        for sec in records:
            vg_name = f"XXMI_{sec['name']}"
            for obj_name, v_indices in sec["vertices"].items():
                obj = bpy.data.objects.get(obj_name)
                if obj and obj.type == "MESH":
                    vg = obj.vertex_groups.get(vg_name) or obj.vertex_groups.new(name=vg_name)
                    vg.add(v_indices, 1.0, "REPLACE")

        props.bone_item_index = len(props.bone_items) - 1
        sync_slot_bone_to_rig(context, item, is_initial_create=True)

        if was_edit:
            bpy.ops.object.mode_set(mode="EDIT")
        layout_label = "허리 전체" if layout_mode == "RING" else "앞·뒤 패널"
        self.report(
            {"INFO"},
            f"치마 '{item.name}' 생성 완료 ({layout_label} · {len(records)}구역 × {item.chain_segments}관절).",
        )
        return {"FINISHED"}


from ....core.weight_storage import protected_execute
XXMI_OT_bone_item_add_skirt.execute = protected_execute(XXMI_OT_bone_item_add_skirt.execute)

OPERATOR_CLASSES = (XXMI_OT_bone_item_add_skirt,)
