"""
Hair Sheet ('HAIR_SHEET') - N줄 분할 와이드 헤어 생성 오퍼레이터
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


def split_columns(obj_sel_map, n_cols):
    if not obj_sel_map or not any(indices for indices, _ in obj_sel_map.values()):
        return [{} for _ in range(n_cols)]
    pts_np = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for indices, coords in obj_sel_map.values() for p in coords[indices]], dtype=np.float64)
    x_min, x_max = float(pts_np[:, 0].min()), float(pts_np[:, 0].max())
    x_span = max(1e-4, x_max - x_min)
    col_width = x_span / n_cols
    seam_overlap = col_width * 0.06

    columns = []
    for ci in range(n_cols):
        hi_x = x_max - ci * col_width + (seam_overlap if ci > 0 else 1e-4)
        lo_x = x_max - (ci + 1) * col_width - (seam_overlap if ci < n_cols - 1 else 1e-4)
        col_data = {}
        for obj, (sel_indices, w_arr) in obj_sel_map.items():
            vis_col = [
                vi for vi in sel_indices
                if vi < len(w_arr) and (lo_x <= float(w_arr[vi][0]) <= hi_x)
            ]
            if vis_col:
                col_data[obj.name] = vis_col


        columns.append(col_data)

    return columns


def _init_sheet_slot(item, props):
    from .. import get_bone_plugin
    segs = max(1, min(8, int(getattr(props, "chain_segments", 3))))
    plugin = get_bone_plugin("HAIR_SHEET")
    type_prefix = getattr(plugin, "default_prefix", "와이드헤어")
    idx_num = len(props.bone_items)
    try:
        item._suppress_plugin_update = True
        item.bone_type = "HAIR_SHEET"
        item.chain_segments = segs
        item.name = f"{type_prefix} {idx_num}"
        item.prev_name = item.name
        item.radius_scale = getattr(props, "radius_scale", 1.15)
        apply_bone_type_defaults(item, "HAIR_SHEET", segs)
    finally:
        item._suppress_plugin_update = False


class XXMI_OT_bone_item_add_hair_sheet(bpy.types.Operator):
    bl_idname = "object.xxmi_bone_item_add_hair_sheet"
    bl_label = "선택 영역을 N줄로 분할해 와이드 헤어 추가"
    bl_description = "갈래가 나뉘지 않은 넓은 통짜 뒷머리/장발을 지정된 줄 수(가로 분할 줄 수)만큼 나란히 분할하여 물결치듯 연동되는 다관절 헤어 체인 본들을 생성합니다"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        n_cols = max(2, min(8, int(getattr(props, "sheet_columns", 3))))
        was_edit = (context.mode == 'EDIT_MESH')
        target_objs = get_target_mesh_objects(context)
        if not target_objs:
            self.report({'ERROR'}, "선택된 메쉬 오브젝트가 없습니다.")
            return {'CANCELLED'}

        if was_edit:
            ensure_all_objects_in_object_mode(context)

        obj_sel_map = {}
        all_sel_pts = []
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
                for vi in sel_indices:
                    if vi < len(w_arr):
                        all_sel_pts.append(w_arr[vi])

        if len(all_sel_pts) < n_cols * 4:
            if was_edit:
                for obj in target_objs:
                    context.view_layer.objects.active = obj
                    bpy.ops.object.mode_set(mode='EDIT')
            self.report({'WARNING'}, "에디트 모드에서 분할할 넓은 헤어 영역의 정점들을 충분히 선택해주세요.")
            return {'CANCELLED'}

        columns = [col for col in split_columns(obj_sel_map, n_cols)
                   if sum(map(len, col.values())) >= 4]
        if not columns:
            self.report({'WARNING'}, "각 가로 줄에 본을 만들 정점이 부족합니다.")
            if was_edit:
                bpy.ops.object.mode_set(mode='EDIT')
            return {'CANCELLED'}

        item = props.bone_items.add()
        _init_sheet_slot(item, props)
        item.sheet_group_id = uuid4().hex
        # Stable column identifiers survive slot renames and are used by exported buffers.
        records = [{"name": f"Wide_{item.sheet_group_id[:12]}.col_{i+1:02d}", "vertices": col}
                   for i, col in enumerate(columns)]
        set_bone_data(item, {obj.name: indices for obj, (indices, _) in obj_sel_map.items()})
        item.sheet_columns_json = json.dumps(records)
        for col in records:
            for oname, indices in col["vertices"].items():
                obj = bpy.data.objects[oname]
                vg = obj.vertex_groups.new(name=f"XXMI_{col['name']}")
                vg.add(indices, 0.05, 'REPLACE')
        sync_slot_bone_to_rig(context, item)
        props.bone_item_index = len(props.bone_items) - 1

        if was_edit:
            for obj in target_objs:
                context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode='EDIT')

        self.report({'INFO'}, f"와이드 헤어를 {len(columns)}줄로 분할하여 다관절 체인 본들을 생성했습니다!")
        return {'FINISHED'}


OPERATOR_CLASSES = [XXMI_OT_bone_item_add_hair_sheet]
