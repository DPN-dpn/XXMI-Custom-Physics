"""Move UI slots without renaming bones or changing named weight bindings."""

import bpy


class XXMI_OT_bone_item_move(bpy.types.Operator):
    bl_idname = "object.xxmi_bone_item_move"
    bl_label = "물리 본 슬롯 순서 이동"
    bl_description = "선택한 슬롯을 위아래로 이동합니다. 본 연결·웨이트·파라미터는 유지됩니다"
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(
        name="이동 방향",
        items=[
            ("UP", "위로", "슬롯을 한 칸 위로 이동"),
            ("DOWN", "아래로", "슬롯을 한 칸 아래로 이동"),
        ],
        default="UP",
    )

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "xxmi_custom_physics_props", None)
        return bool(
            props
            and len(props.bone_items) > 1
            and 0 <= props.bone_item_index < len(props.bone_items)
        )

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        index = props.bone_item_index
        target = index + (-1 if self.direction == "UP" else 1)
        if not (0 <= index < len(props.bone_items) and 0 <= target < len(props.bone_items)):
            return {"CANCELLED"}
        props.bone_items.move(index, target)
        props.bone_item_index = target
        return {"FINISHED"}


def draw_move_buttons(column, props):
    index, count = props.bone_item_index, len(props.bone_items)
    for direction, icon, enabled in (
        ("UP", "TRIA_UP", 0 < index < count),
        ("DOWN", "TRIA_DOWN", 0 <= index < count - 1),
    ):
        row = column.row(align=True)
        row.enabled = enabled
        row.operator("object.xxmi_bone_item_move", text="", icon=icon).direction = direction


classes = (XXMI_OT_bone_item_move,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
