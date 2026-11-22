"""
Hair Strand ('HAIR_STRAND') - 연결된 갈래별 자동 분리 생성 오퍼레이터
"""

import bpy
import numpy as np
from mathutils.kdtree import KDTree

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


def _init_strand_slot(item, props):
    from .. import get_bone_plugin
    segs = max(1, min(8, int(getattr(props, "chain_segments", 3))))
    plugin = get_bone_plugin("HAIR_STRAND")
    type_prefix = getattr(plugin, "default_prefix", "헤어갈래")
    idx_num = len(props.bone_items)
    try:
        item._suppress_plugin_update = True
        item.bone_type = "HAIR_STRAND"
        item.chain_segments = segs
        item.name = f"{type_prefix} {idx_num}"
        item.prev_name = item.name
        item.radius_scale = getattr(props, "radius_scale", 1.15)
        apply_bone_type_defaults(item, "HAIR_STRAND", segs)
    finally:
        item._suppress_plugin_update = False


class XXMI_OT_bone_item_add_hair_islands(bpy.types.Operator):
    bl_idname = "object.xxmi_bone_item_add_hair_islands"
    bl_label = "연결된 갈래별로 자동 분리해 추가"
    bl_description = "여러 가닥의 앞머리, 옆머리, 트윈테일 등을 한 번에 선택했을 때 연결된 메쉬 갈래(Island)마다 독립된 갈래형 헤어 본을 자동으로 분리 생성합니다"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        was_edit = (context.mode == 'EDIT_MESH')
        target_objs = get_target_mesh_objects(context)
        if not target_objs:
            self.report({'ERROR'}, "선택된 메쉬 오브젝트가 없습니다.")
            return {'CANCELLED'}

        if was_edit:
            ensure_all_objects_in_object_mode(context)

        flat_nodes = []
        obj_vi_to_flat = {}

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
                for vi in sel_indices:
                    if vi < len(w_arr):
                        f_idx = len(flat_nodes)
                        flat_nodes.append((obj.name, vi, w_arr[vi]))
                        obj_vi_to_flat[(obj.name, vi)] = f_idx

        n_flat = len(flat_nodes)
        if n_flat < 4:
            if was_edit:
                for obj in target_objs:
                    context.view_layer.objects.active = obj
                    bpy.ops.object.mode_set(mode='EDIT')
            self.report({'WARNING'}, "에디트 모드에서 헤어 갈래 정점들을 먼저 선택해주세요.")
            return {'CANCELLED'}

        parent = list(range(n_flat))
        def find_p(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        def union_p(i, j):
            pi, pj = find_p(i), find_p(j)
            if pi != pj:
                parent[pi] = pj

        for obj in target_objs:
            oname = obj.name
            for e in obj.data.edges:
                f0 = obj_vi_to_flat.get((oname, e.vertices[0]))
                f1 = obj_vi_to_flat.get((oname, e.vertices[1]))
                if f0 is not None and f1 is not None:
                    union_p(f0, f1)

        kd = KDTree(n_flat)
        for fi, (_, _, pt) in enumerate(flat_nodes):
            kd.insert(pt, fi)
        kd.balance()
        for fi, (_, _, pt) in enumerate(flat_nodes):
            for _, hj, _ in kd.find_range(pt, 0.002):
                union_p(fi, hj)

        clusters = {}
        for fi in range(n_flat):
            r = find_p(fi)
            clusters.setdefault(r, []).append(fi)

        raw_clusters = [c for c in clusters.values() if len(c) >= 4]
        if not raw_clusters:
            raw_clusters = [list(range(n_flat))]

        n_c = len(raw_clusters)
        c_meta = []
        for c_list in raw_clusters:
            pts_c = np.asarray([[float(flat_nodes[fi][2][0]), float(flat_nodes[fi][2][1]), float(flat_nodes[fi][2][2])] for fi in c_list], dtype=np.float64)
            z_max = float(pts_c[:, 2].max())
            z_min = float(pts_c[:, 2].min())
            z_span = max(1e-4, z_max - z_min)
            root_mask = pts_c[:, 2] >= (z_max - max(0.015, z_span * 0.20))
            root_pts = pts_c[root_mask] if np.any(root_mask) else pts_c
            root_cent = 0.5 * (root_pts.min(axis=0) + root_pts.max(axis=0))
            bmin_c = pts_c.min(axis=0)
            bmax_c = pts_c.max(axis=0)
            cent_c = pts_c.mean(axis=0)
            c_meta.append((root_cent, cent_c, bmin_c, bmax_c))

        c_parent = list(range(n_c))
        def find_cp(i):
            while c_parent[i] != i:
                c_parent[i] = c_parent[c_parent[i]]
                i = c_parent[i]
            return i

        for i in range(n_c):
            rc_i, cc_i, bmin_i, bmax_i = c_meta[i]
            for j in range(i + 1, n_c):
                if find_cp(i) == find_cp(j):
                    continue
                rc_j, cc_j, bmin_j, bmax_j = c_meta[j]
                if (rc_i[0] * rc_j[0]) < -0.001:
                    continue
                root_dist = float(np.linalg.norm(rc_i - rc_j))
                xy_cent_dist = float(np.linalg.norm(cc_i[:2] - cc_j[:2]))
                overlap_box = np.all((bmin_i - 0.015) <= bmax_j) and np.all((bmin_j - 0.015) <= bmax_i)
                if root_dist <= 0.040 or (overlap_box and xy_cent_dist <= 0.045):
                    c_parent[find_cp(i)] = find_cp(j)

        merged_map = {}
        for i, c_list in enumerate(raw_clusters):
            merged_map.setdefault(find_cp(i), []).extend(c_list)
        valid_clusters = list(merged_map.values())

        valid_clusters.sort(
            key=lambda c_list: sum(float(flat_nodes[fi][2][0]) for fi in c_list) / len(c_list),
            reverse=True
        )

        created_names = []
        for c_list in valid_clusters:
            slot_data = {}
            for fi in c_list:
                oname, vi, _ = flat_nodes[fi]
                slot_data.setdefault(oname, []).append(vi)

            item = props.bone_items.add()
            _init_strand_slot(item, props)
            vg_target_name = f"XXMI_{item.name}"
            for oname, vis in slot_data.items():
                o = bpy.data.objects.get(oname)
                if o and o.type == 'MESH' and vis:
                    vg = o.vertex_groups.get(vg_target_name) or o.vertex_groups.new(name=vg_target_name)
                    vg.add(vis, 0.05, 'REPLACE')
            set_bone_data(item, slot_data)
            sync_slot_bone_to_rig(context, item, is_initial_create=True)
            created_names.append(item.name)

        props.bone_item_index = len(props.bone_items) - 1

        if was_edit:
            for obj in target_objs:
                context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode='EDIT')

        self.report({'INFO'}, f"선택된 헤어를 {len(created_names)}개의 독립 갈래 본({', '.join(created_names)})으로 자동 분리 생성했습니다!")
        return {'FINISHED'}


OPERATOR_CLASSES = [XXMI_OT_bone_item_add_hair_islands]
