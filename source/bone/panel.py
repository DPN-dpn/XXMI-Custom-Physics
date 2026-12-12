import bpy
from ..utils import draw_help_button


class XXMI_PHYS_PT_bone(bpy.types.Panel):
    """XXMI Custom Physics - 1. 물리 본 & 영역 설정 패널"""
    bl_label = ""
    bl_idname = "XXMI_PHYS_PT_bone"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'XXMI Physics'
    bl_order = 0
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.label(text="1. 물리 본 & 영역 설정", icon='BONE_DATA')

    def draw(self, context):
        layout = self.layout
        props = context.scene.xxmi_custom_physics_props

        # 도움말 툴팁 버튼
        draw_help_button(
            layout,
            (
                "[1단계: 물리 본 & 영역 설정 가이드]\n\n"
                "• 에디트 모드에서 물리(흔들림/모핑) 효과를 줄 부위의 정점들을 선택하고 [+]를 누르면 슬롯과 가상 물리 본이 즉시 생성됩니다.\n"
                "• 가슴 전체처럼 좌/우가 이어진 의상이나 신체 부위는 한 번에 전체를 선택한 뒤 [선택 영역을 분할해 본 2개 추가]를 누르면 좌/우 독립 본 2개로 깔끔하게 분할 생성됩니다.\n"
                "• '본 반경'을 조절하면 스켈레톤 본의 감지 반경과 두 본 사이의 중앙 겹침(Cross-Blending) 폭을 직관적으로 조절할 수 있습니다.\n"
                "• 단추, 브로치, 무전기 등 강체가 붙어있는 경우, 일단 통째로 포함해서 본 슬롯을 생성하세요.\n"
                "• 그 후 2패널에서 강체를 등록하고, [강체 정점 자동 제외]를 누르면 본 표면과 맞닿아 있는 접합 경계 버텍스는 유지하면서 돌출된 강체 정점만 깔끔하게 제외됩니다!\n"
                "• 본 배치가 완료되면 [2. 강체 설정]으로 넘어가거나 바로 [3. 물리 파라미터 & 프리뷰]로 이동하세요."
            ),
        )

        layout.use_property_split = True
        layout.use_property_decorate = False

        # 1. 새 본 생성 옵션
        layout.prop(props, "bone_family", text="본 종류 선택")
        if props.bone_family == 'MORPH':
            layout.prop(props, "morph_preset")
        elif props.bone_family == 'HAIR':
            layout.prop(props, "hair_preset")

        from ..core import get_bone_plugin
        sel_plugin = get_bone_plugin(props.bone_type)
        sel_plugin.draw_creation_buttons(layout, props)

        layout.separator()

        # 2. 다중 물리 본 슬롯 목록 (UIList)
        layout.label(text="물리 본 슬롯 목록:", icon='ARMATURE_DATA')
        row = layout.row()
        row.template_list(
            "XXMI_UL_bone_items", "",
            props, "bone_items",
            props, "bone_item_index",
            rows=3
        )
        col_btns = row.column(align=True)
        col_btns.operator("object.xxmi_bone_item_add", text="", icon='ADD')
        col_btns.operator("object.xxmi_bone_item_remove", text="", icon='REMOVE')
        col_btns.separator()
        from .reorder import draw_move_buttons
        draw_move_buttons(col_btns, props)

        # 3. 선택된 본 슬롯 상세 설정
        if 0 <= props.bone_item_index < len(props.bone_items):
            item = props.bone_items[props.bone_item_index]
            box_item = layout.box()
            box_item.use_property_split = True
            box_item.use_property_decorate = False

            box_item.prop(item, "name", text="본 이름")
            box_item.prop(item, "bone_family", text="본 종류")
            if item.bone_family == 'MORPH':
                box_item.prop(item, "morph_preset")
            elif item.bone_family == 'HAIR':
                box_item.prop(item, "hair_preset")
            box_item.prop(item, "radius_scale", text="본 반경")
            box_item.prop(props, "show_envelope_gizmo", text="뷰포트 본 반경 표시")

            item_plugin = get_bone_plugin(item.bone_type)
            if item_plugin.is_chain:
                box_chain = box_item.box()
                box_chain.use_property_split = True
                box_chain.use_property_decorate = False
                box_chain.label(text="마디 구조 (변경 시 파라미터 자동 세팅):", icon='CONSTRAINT_BONE')
                box_chain.prop(item, "chain_segments", text="마디(관절) 수")
                box_chain.prop(item, "stiffness", text="관절 뻣뻣함")

            row_acts = box_item.row(align=True)
            row_acts.operator("object.xxmi_bone_item_assign", text="선택 정점 재할당", icon='FILE_REFRESH')
            row_acts.operator("object.xxmi_bone_item_select_verts", text="확인", icon='RESTRICT_SELECT_OFF')

            # 모핑 슬롯에서 강체 정점 자동 제외 (경계 버텍스 유지)
            row_sub = box_item.row(align=True)
            row_sub.operator(
                "object.xxmi_bone_item_subtract_rigid_verts",
                text="강체 정점 자동 제외",
                icon='SELECT_SUBTRACT'
            )

            # 접이식 고급 설정 (뿌리 기준점 자동/수동 3정점)
            adv_box = box_item.box()
            adv_box.prop(
                props,
                "show_bone_advanced",
                emboss=False,
                icon='TRIA_DOWN' if props.show_bone_advanced else 'TRIA_RIGHT',
            )
            if props.show_bone_advanced:
                adv_box.use_property_split = True
                adv_box.use_property_decorate = False
                adv_box.prop(item, "root_anchor_mode")
                if item.root_anchor_mode == 'MANUAL':
                    adv_box.operator("object.xxmi_root_anchor_from_selection", icon='VERTEXSEL')
                    if item.root_anchor_mesh:
                        v0, v1, v2 = tuple(item.root_anchor_vertices)
                        adv_box.label(text=f"{item.root_anchor_mesh.name}: {v0}, {v1}, {v2}", icon='MESH_DATA')
        else:
            layout.label(text="등록된 본이 없습니다. 에디트 모드에서 정점 선택 후 [+]를 누르세요.", icon='INFO')

        layout.separator()

        # 4. 보조 도구 (전체 본 재배치 및 전체 초기화)
        box_tools = layout.box()
        col_t = box_tools.column(align=True)
        col_t.operator("object.xxmi_generate_breast_rig", text="모든 물리 본 위치/크기 일괄 재배치", icon='ARMATURE_DATA')
        col_t.operator("object.xxmi_clear_breast_physics", text="물리 본 & 가중치 전체 초기화", icon='TRASH')


class XXMI_PHYS_PT_weight_tools(bpy.types.Panel):
    """XXMI Custom Physics - 물리 가중치 보호 & 정규화 서브패널"""
    bl_label = ""
    bl_idname = "XXMI_PHYS_PT_weight_tools"
    bl_parent_id = "XXMI_PHYS_PT_bone"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'XXMI Physics'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.label(text="물리 가중치 보호 & 정규화", icon='FAKE_USER_ON')

    def draw(self, context):
        layout = self.layout
        draw_help_button(
            layout,
            (
                "[물리 가중치 보호 & 정규화]\n\n"
                "• [모델 편집용으로 보관]: XXMI_* 가중치를 메쉬 속성으로 별도 보관해 Blender의 Normalize All 등 일반 본 웨이트 편집 시 물리 가중치가 망가지지 않게 보호합니다.\n"
                "• 보관된 상태 그대로 프리뷰와 모드 주입이 동작합니다.\n"
                "• [물리 웨이트 직접 편집]: 보관된 물리 그룹을 임시로 꺼내 웨이트 페인트합니다. 완료 후 다시 보관을 누르세요.\n"
                "• [커스텀 피직스만 노멀라이즈]: 등록된 물리 본끼리만 정점별 합계를 1로 맞추거나 1 초과분만 줄입니다. 일반 본·강체·잠긴 물리 그룹은 유지됩니다."
            ),
        )

        layout.use_property_split = True
        layout.use_property_decorate = False

        from ..core import weight_storage
        col = layout.column(align=True)
        if context.scene.get(weight_storage.EDIT, False):
            col.label(text="물리 웨이트 직접 편집 중", icon='BRUSH_DATA')
            col.label(text="일반 정규화 전에 편집을 완료하세요.")
            col.operator("object.xxmi_store_physics_weights", text="편집 완료 · 다시 보관", icon='LOCKED')
        else:
            exposed = any(
                obj.type == 'MESH' and any(g.name.startswith("XXMI_") for g in obj.vertex_groups)
                for obj in context.scene.objects
            )
            parked = weight_storage.is_parked_mode(context.scene)
            if parked and not exposed:
                col.label(text="보관 중 (프리뷰·내보내기 정상 동작)", icon='LOCKED')
            elif exposed:
                col.label(text="일반 본 정규화 전에 보관할 수 있습니다.", icon='UNLOCKED')
            col.operator("object.xxmi_store_physics_weights", icon='LOCKED')
            if parked or any(weight_storage.has_stored_weights(o) for o in context.scene.objects):
                col.operator("object.xxmi_edit_physics_weights", icon='BRUSH_DATA')

        layout.separator()
        layout.operator("object.xxmi_normalize_physics_weights", text="커스텀 피직스만 노멀라이즈", icon='MOD_VERTEX_WEIGHT')


classes = (
    XXMI_PHYS_PT_bone,
    XXMI_PHYS_PT_weight_tools,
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
