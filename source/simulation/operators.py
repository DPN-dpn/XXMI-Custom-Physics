import re
from ..bone.data import physical_bone_items
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from ..utils import (
    PREVIEW_SK_NAME,
    PREVIEW_BASIS_TAG,
    ensure_object_visible,
    ensure_all_objects_in_object_mode,
    get_local_axes,
    read_vertex_group_arrays,
)
from ..bone.frames import authored_chains, morph_rest_frames, physics_rig
from ..core.chain_skinning import bind_chain
from ..bone.regions import PhysicsRegions
from .pose import capture_pose
from .engine import (
    _PREVIEW_CACHE,
    preview_frame_handler,
    stop_physics_preview,
)

# 하위 호환용 별칭
_preview_frame_handler = preview_frame_handler


class XXMI_OT_preview_physics(bpy.types.Operator):
    bl_idname = "object.xxmi_preview_physics"
    bl_label = "뷰포트 실시간 물리 프리뷰"
    bl_description = "뷰포트에서 물리 본의 움직임을 실시간으로 미리 확인합니다"

    @classmethod
    def poll(cls, context):
        from ..core import weight_storage
        return any(weight_storage.has_any_xxmi_group(o) for o in bpy.data.objects)

    def execute(self, context):
        from ..core import weight_storage
        props = context.scene.xxmi_custom_physics_props

        if props.is_preview_running:
            stop_physics_preview(context)
            self.report({'INFO'}, "물리 프리뷰가 중지되었으며 메쉬들이 원상 복구되었습니다.")
            return {'FINISHED'}

        ensure_all_objects_in_object_mode(context)

        # 1. 활성 본 슬롯 목록 추출
        active_bones = []
        if props and hasattr(props, "bone_items") and len(props.bone_items) > 0:
            active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]

        if not active_bones:
            # 씬 내 메쉬의 버텍스 그룹(및 보관 속성)에서 탐색
            bone_set = set()
            for o in bpy.data.objects:
                if o.type == 'MESH':
                    for vg_name in weight_storage.group_names(o):
                        if vg_name.startswith("XXMI_") and vg_name not in ("XXMI_Role_Rigid", "XXMI_Role_Static", "XXMI_Physics"):
                            bone_set.add(vg_name[5:])
            active_bones = sorted(list(bone_set))

        if not active_bones:
            self.report({'ERROR'}, "등록된 모핑 본 슬롯이나 가중치 버텍스 그룹이 없습니다. 먼저 1패널에서 슬롯을 생성하세요.")
            return {'CANCELLED'}

        try:
            morph_frames = morph_rest_frames(props, active_bones)
            chains = authored_chains(props, active_bones)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        # 2. 관련 메쉬 오브젝트 탐색
        active_vg_names = [f"XXMI_{bn}" for bn in active_bones]
        legacy_vg_names = ["XXMI_Breast_L", "XXMI_Breast_R"]
        all_candidate_vgs = set(active_vg_names + legacy_vg_names + ["XXMI_Role_Rigid"])

        mesh_objs = [
            o for o in bpy.data.objects
            if o.type == 'MESH' and any(weight_storage.has_group(o, vgn) for vgn in all_candidate_vgs)
        ]

        if not mesh_objs:
            self.report({'ERROR'}, "물리 가중치가 적용된 메쉬 오브젝트를 찾을 수 없습니다.")
            return {'CANCELLED'}

        regions = PhysicsRegions(props, active_bones)
        objects_data = []

        for obj in mesh_objs:
            ensure_object_visible(context, obj)
            mesh = obj.data
            n_verts = len(mesh.vertices)

            req_names = {}
            for name in active_bones:
                vg_name = f"XXMI_{name}"
                if not weight_storage.has_group(obj, vg_name):
                    if name.lower() in ("breast.l", "l") and weight_storage.has_group(obj, "XXMI_Breast_L"):
                        vg_name = "XXMI_Breast_L"
                    elif name.lower() in ("breast.r", "r") and weight_storage.has_group(obj, "XXMI_Breast_R"):
                        vg_name = "XXMI_Breast_R"
                req_names[name] = vg_name
            req_names["rigid"] = "XXMI_Role_Rigid"
            raw_weights = weight_storage.read_weights(obj, set(req_names.values()))
            zero = np.zeros(n_verts, dtype=np.float32)
            columns, rigid = regions.mask(
                obj,
                [raw_weights.get(req_names[name], zero) for name in active_bones],
                raw_weights.get("XXMI_Role_Rigid", zero),
            )
            weights_by_bone = {name: col.tolist() for name, col in zip(active_bones, columns)}
            rigid_flags = rigid.tolist()
            has_any_weights = any(np.any(col > 1e-4) for col in columns)
            if not has_any_weights:
                continue

            up_local, right_local, fwd_local = get_local_axes(obj)

            if not mesh.shape_keys:
                obj.shape_key_add(name="Basis", from_mix=False)
                obj[PREVIEW_BASIS_TAG] = True
            elif PREVIEW_SK_NAME in mesh.shape_keys.key_blocks:
                obj.shape_key_remove(mesh.shape_keys.key_blocks[PREVIEW_SK_NAME])

            sk = obj.shape_key_add(name=PREVIEW_SK_NAME, from_mix=False)
            sk.value = 1.0
            reference = sk.relative_key.data
            base_coords = [point.co.copy() for point in reference]
            coordinates = np.empty(n_verts * 3, dtype=np.float32)
            reference.foreach_get("co", coordinates)
            sk.data.foreach_set("co", coordinates)

            active_indices = [
                i for i in range(n_verts)
                if any(weights_by_bone[bn][i] > 1e-4 for bn in active_bones) or rigid_flags[i]
            ]

            chain_bindings = {}
            if chains:
                matrix = np.asarray(obj.matrix_world)
                local = coordinates.reshape(-1, 3)
                world = local @ matrix[:3, :3].T + matrix[:3, 3]
                for name, (_, rest) in chains.items():
                    weights = np.asarray(weights_by_bone[name])
                    indices = np.flatnonzero((weights > 1e-4) & ~rigid)
                    if len(indices):
                        chain_bindings[name] = (indices, world[indices], bind_chain(world[indices], rest), weights[indices])

            objects_data.append({
                "obj_name": obj.name,
                "chain_bindings": chain_bindings,
                "active_indices": active_indices,
                "weights_by_bone": weights_by_bone,
                "rigid_flags": rigid_flags,
                "base_coords": base_coords,
                "up_vec": up_local,
                "right_vec": right_local,
                "fwd_vec": fwd_local,
            })

        if not objects_data:
            self.report({'ERROR'}, "물리 가중치가 계산되지 않았습니다. 먼저 3패널에서 [가중치 자동 계산 & 블렌딩]을 진행해주세요.")
            return {'CANCELLED'}

        global_peak_w = 0.0
        for odata in objects_data:
            for bn in active_bones:
                w_arr = odata["weights_by_bone"].get(bn, [])
                if w_arr:
                    m = max(w_arr)
                    if m > global_peak_w:
                        global_peak_w = m

        _PREVIEW_CACHE["objects_data"] = objects_data
        _PREVIEW_CACHE["active_bones"] = active_bones
        _PREVIEW_CACHE["morph_frames"] = morph_frames
        _PREVIEW_CACHE["chains"] = chains
        if chains and getattr(props, "enable_hair_body_collision", True):
            from ..core.hair_colliders import fit_hair_colliders
            _PREVIEW_CACHE["hair_colliders"] = fit_hair_colliders(context, props, chains)
        else:
            _PREVIEW_CACHE["hair_colliders"] = []
        if morph_frames or chains:
            _PREVIEW_CACHE["pose_snapshot"] = capture_pose(context, physics_rig(props), morph_frames)
        _PREVIEW_CACHE["norm_factor"] = (1.0 / global_peak_w) if global_peak_w > 0.05 else 1.0
        _PREVIEW_CACHE["ode_state"] = {
            "bones": {},
            "prev_t": None,
        }
        props.is_preview_running = True

        if preview_frame_handler not in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.append(preview_frame_handler)

        preview_frame_handler(context.scene)

        try:
            if context.screen and not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
        except Exception:
            pass

        self.report({'INFO'}, f"물리 프리뷰 시작 ({len(objects_data)}개 메쉬 오브젝트, 본 {len(active_bones)}개)")
        return {'FINISHED'}


class XXMI_OT_copy_physics_params_to_all(bpy.types.Operator):
    bl_idname = "object.xxmi_copy_physics_params_to_all"
    bl_label = "본 설정 일괄 복사"
    bl_description = "선택된 본의 가중치 및 물리 파라미터를 동일 종류의 전체 본 또는 이름 앞부분이 같은 본들에 일괄 복사합니다"
    bl_options = {'REGISTER', 'UNDO'}

    copy_all: bpy.props.BoolProperty(
        name="동일 종류 전체 본에 복사",
        description="끄면 아래 이름 앞부분이 일치하는 본에만 복사합니다",
        default=True,
        options={'SKIP_SAVE'},
    )
    prefix: bpy.props.StringProperty(
        name="이름 앞부분",
        description="복사할 대상 본 이름의 앞부분 (예: 1, 머리카락, Breast)",
        default="",
    )
    source_name: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        props = context.scene.xxmi_custom_physics_props
        return len(props.bone_items) > 1 and (0 <= props.bone_item_index < len(props.bone_items))

    def _resolve_targets(self, props, source):
        from ..core import get_bone_plugin
        src_plugin = get_bone_plugin(getattr(source, "bone_type", "MORPH"))
        prefix = self.prefix.strip()
        targets = []
        for item in props.bone_items:
            if item == source:
                continue
            item_plugin = get_bone_plugin(getattr(item, "bone_type", "MORPH"))
            if item_plugin.type_id != src_plugin.type_id:
                continue
            if self.copy_all or (prefix and item.name.startswith(prefix)):
                targets.append(item)
        return targets

    def invoke(self, context, event):
        props = context.scene.xxmi_custom_physics_props
        source = props.bone_items[props.bone_item_index]
        self.source_name = source.name
        digits = re.match(r'[0-9]+', source.name)
        if digits:
            self.prefix = digits.group()
            self.copy_all = False
        else:
            self.prefix = ""
            self.copy_all = True
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        layout = self.layout
        props = context.scene.xxmi_custom_physics_props
        source = props.bone_items.get(self.source_name)
        layout.label(text=f"원본 본: {self.source_name}", icon='BONE_DATA')
        layout.prop(self, "copy_all")
        row = layout.row()
        row.enabled = not self.copy_all
        row.prop(self, "prefix")
        targets = self._resolve_targets(props, source) if source is not None else []
        layout.separator()
        layout.label(text=f"복사 대상 {len(targets)}개")
        for item in targets[:6]:
            layout.label(text=f"• {item.name}")
        if len(targets) > 6:
            layout.label(text=f"… 외 {len(targets) - 6}개")

    def execute(self, context):
        from ..core import get_bone_plugin
        props = context.scene.xxmi_custom_physics_props
        source = (
            props.bone_items.get(self.source_name)
            if self.source_name
            else props.bone_items[props.bone_item_index]
        )
        if source is None:
            self.report({'WARNING'}, "원본 본을 찾을 수 없습니다.")
            return {'CANCELLED'}
        if not self.copy_all and not self.prefix.strip():
            self.report({'WARNING'}, "이름 앞부분을 입력하거나 '동일 종류 전체 본에 복사'를 켜주세요.")
            return {'CANCELLED'}

        curr_plugin = get_bone_plugin(getattr(source, "bone_type", "MORPH"))
        targets = self._resolve_targets(props, source)
        if not targets:
            self.report({'WARNING'}, "조건에 맞는 복사 대상 본이 없습니다.")
            return {'CANCELLED'}

        for item in targets:
            curr_plugin.copy_params(source, item)

        self.report({'INFO'}, f"본 '{source.name}'의 설정을 {len(targets)}개 본에 복사했습니다.")
        return {'FINISHED'}


class XXMI_OT_reset_physics_params(bpy.types.Operator):
    bl_idname = "object.xxmi_reset_physics_params"
    bl_label = "기본값으로 초기화"
    bl_description = "현재 선택된 본 종류 및 (헤어 부위 × 마디 수)에 맞는 권장 기본값으로 가중치 및 물리 파라미터를 초기화합니다"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from ..bone.data import apply_bone_type_defaults
        from ..core import get_bone_plugin
        props = context.scene.xxmi_custom_physics_props

        if 0 <= props.bone_item_index < len(props.bone_items):
            curr = props.bone_items[props.bone_item_index]
            btype = getattr(curr, "bone_type", 'MORPH')
            apply_bone_type_defaults(curr, btype)
            apply_bone_type_defaults(props, btype)
            plugin = get_bone_plugin(btype)
            type_label = plugin.format_list_tag(curr)
            self.report({'INFO'}, f"본 '{curr.name}'의 가중치 및 물리 파라미터가 [{type_label}] 기본값으로 초기화되었습니다.")
        else:
            btype = getattr(props, "bone_type", 'MORPH')
            apply_bone_type_defaults(props, btype)
            self.report({'INFO'}, "가중치 및 물리 파라미터가 기본값으로 초기화되었습니다.")
        return {'FINISHED'}


classes = (
    XXMI_OT_preview_physics,
    XXMI_OT_copy_physics_params_to_all,
    XXMI_OT_reset_physics_params,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    if _PREVIEW_CACHE["objects_data"]:
        stop_physics_preview(bpy.context)
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
