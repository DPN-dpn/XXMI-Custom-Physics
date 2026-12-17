"""Operators for authoring 2-vertex-tracked body collision capsules."""

import bmesh
import bpy

from .data import MAX_BODY_COLLIDERS


def _selected_two_anchors(context):
    mesh = context.edit_object
    if not mesh or mesh.type != "MESH":
        raise ValueError("메쉬 편집 모드(Edit Mode)에서 기준 정점 두 개를 선택해주세요.")
    edit_mesh = bmesh.from_edit_mesh(mesh.data)
    edit_mesh.verts.index_update()
    points = [v for v in edit_mesh.verts if v.select and not v.hide]
    if len(points) != 2:
        raise ValueError("한 메쉬에서 충돌체 기준 정점 정확히 두 개를 선택해주세요.")
    a, b = (mesh.matrix_world @ v.co for v in points)
    if (a - b).length < 0.001:
        raise ValueError("서로 다른 위치에 있는 기준 정점 두 개를 선택해주세요.")
    return mesh, [int(v.index) for v in points], a, b


class XXMI_OT_body_collider_add(bpy.types.Operator):
    bl_idname = "object.xxmi_body_collider_add"
    bl_label = "선택 정점으로 충돌 캡슐 추가"
    bl_description = "편집 모드에서 선택한 정점 두 개를 가로지르며 스키닝을 따라가는 신체 충돌 캡슐을 생성합니다"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        if len(props.body_colliders) >= MAX_BODY_COLLIDERS:
            self.report({"ERROR"}, f"신체 충돌 캡슐은 최대 {MAX_BODY_COLLIDERS}개까지 등록할 수 있습니다.")
            return {"CANCELLED"}
        try:
            mesh, ids, a, b = _selected_two_anchors(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        handle = bpy.data.objects.new("XXMI_Collider", None)
        context.collection.objects.link(handle)
        handle.empty_display_type = "PLAIN_AXES"
        handle.empty_display_size = 0.025
        handle.show_in_front = True
        handle.show_name = True
        handle.location = (a + b) * 0.5
        handle.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()

        item = props.body_colliders.add()
        item.name = handle.name
        item.handle = handle
        item.anchor_mesh = mesh
        item.anchor_vertices = ids
        item.axis_length = float((b - a).length)
        props.body_collider_index = len(props.body_colliders) - 1
        self.report({"INFO"}, f"충돌 캡슐 '{item.name}' 생성 완료 (기준 정점: {ids[0]}, {ids[1]})")
        return {"FINISHED"}


class XXMI_OT_body_collider_rebind(bpy.types.Operator):
    bl_idname = "object.xxmi_body_collider_rebind"
    bl_label = "기준 정점 두 개 재지정"
    bl_description = "캡슐의 현재 위치와 크기는 유지하고, 추적할 기준 정점 두 개만 현재 선택한 정점으로 교체합니다"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "xxmi_custom_physics_props", None)
        return bool(props and 0 <= props.body_collider_index < len(props.body_colliders))

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        item = props.body_colliders[props.body_collider_index]
        try:
            mesh, ids, _, _ = _selected_two_anchors(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        item.anchor_mesh = mesh
        item.anchor_vertices = ids
        self.report({"INFO"}, f"'{item.name}' 기준 정점 재지정 완료: {mesh.name} ({ids[0]}, {ids[1]})")
        return {"FINISHED"}


class XXMI_OT_body_collider_remove(bpy.types.Operator):
    bl_idname = "object.xxmi_body_collider_remove"
    bl_label = "충돌 캡슐 제거"
    bl_description = "선택한 신체 충돌 캡슐 슬롯과 연결된 핸들 오브젝트를 제거합니다"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "xxmi_custom_physics_props", None)
        return bool(props and 0 <= props.body_collider_index < len(props.body_colliders))

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        idx = props.body_collider_index
        item = props.body_colliders[idx]
        handle = item.handle
        name = item.name
        props.body_colliders.remove(idx)
        props.body_collider_index = min(max(0, idx - 1), max(0, len(props.body_colliders) - 1))
        if handle and handle.type == "EMPTY" and handle.users <= 1:
            try:
                bpy.data.objects.remove(handle, do_unlink=True)
            except Exception:
                pass
        self.report({"INFO"}, f"충돌 캡슐 '{name}' 제거됨")
        return {"FINISHED"}


class XXMI_OT_refresh_auto_colliders(bpy.types.Operator):
    bl_idname = "object.xxmi_refresh_auto_colliders"
    bl_label = "자동 충돌 범위 새로고침"
    bl_description = "현재 메쉬와 헤어 본 기준으로 자동 충돌 구체를 다시 계산해 뷰포트에 표시합니다"

    def execute(self, context):
        from .display import refresh_auto_colliders

        props = context.scene.xxmi_custom_physics_props
        props.show_auto_collider_gizmo = True
        count = refresh_auto_colliders(context)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        if count > 0:
            self.report({"INFO"}, f"자동 충돌 구체 {count}개를 뷰포트에 표시했습니다.")
        else:
            self.report({"WARNING"}, "표시할 자동 충돌 구체가 없습니다. 먼저 헤어 본(갈래형·와이드)을 생성해주세요.")
        return {"FINISHED"}


classes = (
    XXMI_OT_body_collider_add,
    XXMI_OT_body_collider_rebind,
    XXMI_OT_body_collider_remove,
    XXMI_OT_refresh_auto_colliders,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
