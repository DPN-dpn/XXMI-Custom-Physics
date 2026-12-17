"""Dedicated Blender N-panel for Body Collision Capsules."""

import bpy
from ..utils import draw_help_button


class XXMI_UL_body_colliders(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.use_property_split = False
            row.use_property_decorate = False
            row.prop(item, "enabled", text="")
            row.prop(item, "name", text="", emboss=False, icon="MESH_CAPSULE")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text="", icon="MESH_CAPSULE")


class XXMI_PHYS_PT_colliders(bpy.types.Panel):
    """XXMI Custom Physics - 신체 충돌 캡슐 별도 패널"""
    bl_label = ""
    bl_idname = "XXMI_PHYS_PT_colliders"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XXMI Physics"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        self.layout.label(text="신체 충돌 설정", icon="MESH_CAPSULE")

    def draw(self, context):
        layout = self.layout
        props = context.scene.xxmi_custom_physics_props

        draw_help_button(
            layout,
            (
                "[신체 충돌 설정 가이드]\n\n"
                "• [헤어-바디 자동 충돌 판정]: 비-헤어 메쉬에서 머리·목·척추 충돌 구체를 자동 생성해 헤어가 몸통을 뚫지 않게 합니다.\n"
                "• [수동 신체 충돌 캡슐]: 치마 허벅지 충돌이나, 자동 충돌이 못 막는 팔·어깨·가슴 장식 관통을 직접 보강할 때 사용합니다.\n"
                "• 메쉬 편집 모드에서 정점 2개를 선택하고 [+]를 누르면 두 정점을 가로지르는 캡슐이 생성됩니다.\n"
                "• 생성된 캡슐 핸들(Empty)은 뷰포트에서 자유롭게 이동·회전할 수 있으며 반경과 축 길이도 조절할 수 있습니다.\n"
                "• 인게임에서는 수동 캡슐이 최우선 적용되고 남은 슬롯(총 12개)에 자동 충돌 구체가 채워집니다."
            ),
        )

        layout.use_property_split = False
        layout.use_property_decorate = False

        box_auto = layout.box()
        box_auto.use_property_split = False
        box_auto.use_property_decorate = False
        box_auto.prop(props, "enable_hair_body_collision", text="헤어-바디 자동 충돌 판정")
        row_vis = box_auto.row(align=True)
        row_vis.enabled = bool(props.enable_hair_body_collision)
        row_vis.prop(props, "show_auto_collider_gizmo", text="뷰포트 자동 충돌 범위 표시")
        row_vis.operator("object.xxmi_refresh_auto_colliders", text="", icon="FILE_REFRESH")

        layout.separator()
        layout.label(text="수동 신체 충돌 캡슐:", icon="MESH_CAPSULE")

        row = layout.row()
        row.template_list(
            "XXMI_UL_body_colliders",
            "",
            props,
            "body_colliders",
            props,
            "body_collider_index",
            rows=3,
        )
        col_btns = row.column(align=True)
        col_btns.operator("object.xxmi_body_collider_add", text="", icon="ADD")
        col_btns.operator("object.xxmi_body_collider_remove", text="", icon="REMOVE")

        if 0 <= props.body_collider_index < len(props.body_colliders):
            item = props.body_colliders[props.body_collider_index]
            box = layout.box()
            box.use_property_split = True
            box.use_property_decorate = False
            box.prop(item, "enabled")
            box.prop(item, "name")
            box.prop(item, "handle")
            box.prop(item, "radius")
            box.prop(item, "axis_length")
            if item.anchor_mesh:
                v0, v1 = tuple(item.anchor_vertices)
                box.label(text=f"{item.anchor_mesh.name} · 정점 {v0}, {v1}", icon="VERTEXSEL")
            box.operator("object.xxmi_body_collider_rebind", icon="VERTEXSEL")
        else:
            layout.label(text="편집 모드에서 정점 2개를 선택 후 [+]를 누르세요.", icon="INFO")


classes = (
    XXMI_UL_body_colliders,
    XXMI_PHYS_PT_colliders,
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
