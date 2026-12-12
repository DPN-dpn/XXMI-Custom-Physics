"""Dedicated Blender N-panel for Body Collision Capsules."""

import bpy
from ..utils import draw_help_button


class XXMI_UL_body_colliders(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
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
        self.layout.label(text="신체 충돌 캡슐 (치마·헤어 관통 방지)", icon="MESH_CAPSULE")

    def draw(self, context):
        layout = self.layout
        props = context.scene.xxmi_custom_physics_props

        draw_help_button(
            layout,
            (
                "[신체 충돌 캡슐 가이드]\n\n"
                "• 치마가 허벅지를 뚫거나, 머리카락/꼬리가 팔·몸통을 관통할 때 신체 충돌 캡슐을 추가합니다.\n"
                "• 메쉬 편집 모드에서 정점 2개를 선택하고 [+]를 누르면 두 정점을 가로지르는 캡슐이 생성됩니다.\n"
                "• 생성된 캡슐 핸들(Empty)은 뷰포트에서 자유롭게 이동·회전할 수 있으며 반경과 축 길이도 조절할 수 있습니다.\n"
                "• 인게임에서는 처음 지정한 기준 정점 2개의 움직임을 따라갑니다. 기준 정점만 바꾸고 싶으면 [기준 정점 두 개 재지정]을 사용하세요.\n"
                "• 치마 물리에서는 좌·우 허벅지 캡슐을 지정하면 다리를 들 때 치마가 자연스럽게 열립니다."
            ),
        )

        layout.use_property_split = True
        layout.use_property_decorate = False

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
