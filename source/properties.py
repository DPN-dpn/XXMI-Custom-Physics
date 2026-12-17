import bpy
from .bone.types import get_bone_type_enum_items, get_bone_plugin, get_all_bone_plugins
from .collider.data import XXMI_PG_body_collider


BONE_TYPE_ITEMS = get_bone_type_enum_items()


def _bone_family_id(type_id):
    return get_bone_plugin(type_id).family_id or type_id


_FAMILY_DEFAULTS = {}
BONE_FAMILY_ITEMS = []
for type_id, label, description, icon, value in sorted(
    BONE_TYPE_ITEMS, key=lambda item: get_bone_plugin(item[0]).shader_type_id
):
    family = _bone_family_id(type_id)
    if family not in _FAMILY_DEFAULTS:
        _FAMILY_DEFAULTS[family] = type_id
        BONE_FAMILY_ITEMS.append((family, label, description, icon, value))
_FAMILY_BY_VALUE = {item[4]: item[0] for item in BONE_FAMILY_ITEMS}
_FAMILY_VALUES = {name: value for value, name in _FAMILY_BY_VALUE.items()}


def _get_bone_family(owner):
    return _FAMILY_VALUES[_bone_family_id(owner.bone_type)]


def _set_bone_family(owner, value):
    family = _FAMILY_BY_VALUE[value]
    if family != _bone_family_id(owner.bone_type):
        owner.bone_type = _FAMILY_DEFAULTS[family]


def _bone_family_property():
    # Keep the original persisted enum values so old .blend slots retain their behavior.
    return bpy.props.EnumProperty(
        name="본 종류", items=BONE_FAMILY_ITEMS, get=_get_bone_family, set=_set_bone_family,
        options={'SKIP_SAVE'},
    )


def _preset_property(family, label):
    presets = {
        value: get_bone_plugin(type_id)
        for type_id, _, _, _, value in BONE_TYPE_ITEMS
        if get_bone_plugin(type_id).family_id == family
    }
    ordered = sorted(presets.items(), key=lambda entry: entry[1].shader_type_id)
    items = [
        (plugin.preset_id, plugin.preset_label, plugin.description, plugin.icon, value)
        for value, plugin in ordered
    ]
    values_by_type = {plugin.type_id: value for value, plugin in ordered}

    def get(owner):
        return values_by_type.get(owner.bone_type, values_by_type[_FAMILY_DEFAULTS[family]])

    def set(owner, value):
        selected = presets[value].type_id
        if owner.bone_type != selected:
            owner.bone_type = selected

    return bpy.props.EnumProperty(
        name=label, items=items, get=get, set=set, options={'SKIP_SAVE'},
    )


def on_bone_item_name_update(self, context):
    try:
        from .bone.data import handle_bone_item_rename
        handle_bone_item_rename(self, context)
    except Exception:
        pass


def on_bone_item_type_update(self, context):
    try:
        from .bone.data import apply_bone_type_defaults
        from .bone.rig import sync_slot_bone_to_rig
        apply_bone_type_defaults(self, self.bone_type)
        if context is not None:
            sync_slot_bone_to_rig(context, self, is_initial_create=False)
    except Exception:
        pass


def on_chain_config_update(self, context):
    try:
        if getattr(self, "_suppress_plugin_update", False):
            return
        from .bone.data import apply_bone_type_defaults
        from .bone.rig import sync_slot_bone_to_rig
        btype = getattr(self, "bone_type", 'MORPH')
        if get_bone_plugin(btype).is_chain:
            apply_bone_type_defaults(self, btype)
        if context is not None:
            sync_slot_bone_to_rig(context, self, is_initial_create=False)
    except Exception:
        pass


def on_bone_radius_update(self, context):
    try:
        from .bone.rig import update_rig_bone_radius_from_slot
        update_rig_bone_radius_from_slot(context, self)
    except Exception:
        pass


def on_show_envelope_update(self, context):
    try:
        from .bone.rig import PHYSICS_RIG_NAME
        rig = getattr(self, "anchor_obj", None) or bpy.data.objects.get(PHYSICS_RIG_NAME)
        if rig and rig.type == 'ARMATURE':
            rig.data.display_type = 'ENVELOPE' if self.show_envelope_gizmo else 'OCTAHEDRAL'
    except Exception:
        pass


def on_show_auto_collider_update(self, context):
    try:
        from .collider.display import refresh_auto_colliders, clear_auto_colliders
        if self.show_auto_collider_gizmo and self.enable_hair_body_collision:
            refresh_auto_colliders(context)
        else:
            clear_auto_colliders()
        if context and context.screen:
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    except Exception:
        pass


class XXMI_PG_bone_item(bpy.types.PropertyGroup):
    """개별 물리/모핑 본을 독립 슬롯으로 관리하며 고유한 가중치 및 파라미터를 보관합니다."""
    name: bpy.props.StringProperty(
        name="본 이름",
        default="새 모핑 본",
        description="모핑 본의 식별 이름입니다 (예: LeftChest, RightChest, Ponytail, Cape 등)",
        update=on_bone_item_name_update
    )
    prev_name: bpy.props.StringProperty(
        name="이전 본 이름",
        default=""
    )
    bone_type: bpy.props.EnumProperty(
        name="본 종류",
        items=BONE_TYPE_ITEMS,
        default='MORPH',
        update=on_bone_item_type_update,
        options={'HIDDEN'},
    )
    bone_family: _bone_family_property()
    morph_preset: _preset_property("MORPH", "모핑 프리셋")
    hair_preset: _preset_property("HAIR", "헤어 프리셋")
    preserve_native_skinning: bpy.props.BoolProperty(
        name="바닐라 웨이트 영향",
        description="켜면 기존 스키닝에 물리를 더합니다. 끄면 커스텀 물리가 켜진 동안 이 슬롯의 정점이 뿌리 지지 본을 따라갑니다",
        default=True,
    )
    # JSON 인코딩 문자열: {"오브젝트이름": [정점인덱스, ...], ...}
    data_json: bpy.props.StringProperty(
        name="정점 데이터",
        default="{}",
        description="오브젝트별 등록된 정점 인덱스 목록(JSON)"
    )
    vert_count: bpy.props.IntProperty(
        name="정점 수",
        default=0,
        description="이 본 슬롯에 등록된 총 정점 개수입니다"
    )

    # ── 다관절 체인 본 공통 구조 파라미터 ──
    chain_segments: bpy.props.IntProperty(
        name="마디(관절) 수",
        description="다관절 체인의 마디(관절) 개수입니다 (1~8)",
        default=3,
        min=1,
        max=8,
        update=on_chain_config_update
    )
    stiffness: bpy.props.FloatProperty(
        name="마디 굽힘 강성",
        description="관절 마디 간의 굽힘 저항력입니다",
        default=0.35,
        min=0.0,
        max=1.0,
        step=5,
        precision=2
    )
    gravity_factor: bpy.props.FloatProperty(
        name="중력 계수",
        description="월드 아래 방향으로 자연스럽게 늘어지는 중력 무게감입니다 (0.0이면 무중력)",
        default=0.0,
        min=0.0,
        max=2.0,
        step=5,
        precision=2
    )

    # ── 개별 본 가중치(웨이트) 설정 ──
    radius_scale: bpy.props.FloatProperty(
        name="본 반경 배율",
        description="스켈레톤 본의 반경(원통 두께) 및 인접 본과의 가중치 중첩 범위를 조절합니다. 값을 키우면 두 본 사이의 중앙 경계가 넓게 겹쳐 일체형 의상이 자연스럽게 움직입니다 (기본값: 1.15)",
        default=1.15,
        min=0.3,
        max=3.0,
        step=5,
        precision=2,
        update=on_bone_radius_update
    )
    peak_weight: bpy.props.FloatProperty(
        name="최대 가중치 (끝단 강도)",
        description="이 본의 꼭짓점 최대 가중치입니다 (기본값: 0.40)",
        default=0.40,
        min=0.01,
        max=1.0,
        step=5,
        precision=2
    )
    falloff_power: bpy.props.FloatProperty(
        name="가중치 퍼짐",
        description="가중치가 퍼지는 감쇠 곡선 지수입니다 (기본값: 1.0)",
        default=1.0,
        min=0.1,
        max=4.0,
        step=10,
        precision=2
    )
    smooth_iterations: bpy.props.IntProperty(
        name="경계 부드러움",
        description="메쉬 표면을 따라 가중치를 부드럽게 블렌딩하는 횟수입니다 (기본값: 2)",
        default=2,
        min=0,
        max=8
    )
    lock_registered_verts: bpy.props.BoolProperty(
        name="등록된 영역만 유지",
        description="가중치를 다시 계산할 때 등록된 정점 영역만 유지합니다",
        default=True
    )

    # ── 개별 본 물리 거동 파라미터 ──
    strength: bpy.props.FloatProperty(
        name="흔들림 크기",
        description="이 본의 흔들리는 전체적인 움직임 폭 배율입니다 (기본값: 1.0)",
        default=1.0,
        min=0.0,
        max=3.0,
        step=5,
        precision=2
    )
    vertical_strength: bpy.props.FloatProperty(
        name="상하 강도",
        description="이 본의 상하(수직) 방향 흔들림 배율입니다 (기본값: 1.0)",
        default=1.0,
        min=0.0,
        max=3.0,
        step=5,
        precision=2
    )
    lateral_strength: bpy.props.FloatProperty(
        name="좌우 강도",
        description="이 본의 좌우(수평) 방향 흔들림 배율입니다 (기본값: 1.0)",
        default=1.0,
        min=0.0,
        max=3.0,
        step=5,
        precision=2
    )
    directional_3d_inertia: bpy.props.BoolProperty(
        name="본 방향 3D 관성",
        description="켜면 본의 실제 방향(뿌리→끝)에 수직인 3차원 관성 굽힘을 적용합니다. 대각선 가슴 본이나 장식 모핑에 유용합니다",
        default=True
    )
    root_anchor_mode: bpy.props.EnumProperty(
        name="뿌리 기준점",
        description="인게임에서 이 본의 이동을 추적할 기준 삼각형 지정 방식입니다",
        items=[
            ('AUTO', "뿌리 주변 자동", "주입 시 본 뿌리 주변의 비-물리 정점을 자동으로 찾습니다"),
            ('MANUAL', "정점 3개 수동 지정", "메쉬에서 직접 선택한 정점 3개를 이 본의 기준 삼각형으로 사용합니다"),
        ],
        default='AUTO'
    )
    root_anchor_mesh: bpy.props.PointerProperty(
        name="기준점 메쉬",
        type=bpy.types.Object,
        description="수동 기준 정점 3개가 속한 메쉬 오브젝트입니다",
    )
    root_anchor_vertices: bpy.props.IntVectorProperty(
        name="기준 정점 3개",
        size=3,
        default=(-1, -1, -1),
        description="수동 지정된 기준 삼각형의 메쉬 정점 인덱스 3개",
    )
    speed: bpy.props.FloatProperty(
        name="탄력 속도",
        description="흔들릴 때 튕겨오르는 속도감입니다 (기본값: 1.1)",
        default=1.1,
        min=0.2,
        max=3.0,
        step=5,
        precision=2
    )
    damping: bpy.props.FloatProperty(
        name="출렁임 멈춤 (감쇠)",
        description="흔들린 뒤 제자리로 멈추는 빠르기입니다 (기본값: 0.85)",
        default=0.85,
        min=0.1,
        max=2.5,
        step=5,
        precision=2
    )
    inertia: bpy.props.FloatProperty(
        name="이동 관성 반응",
        description="캐릭터 이동 시 관성에 반응하는 정도입니다 (기본값: 1.2)",
        default=1.2,
        min=0.0,
        max=3.0,
        step=5,
        precision=2
    )
    idle_motion: bpy.props.FloatProperty(
        name="숨쉬기 미동",
        description="정지 상태에서 숨 쉬듯 미세하게 움직이는 정도입니다 (기본값: 0.4)",
        default=0.4,
        min=0.0,
        max=2.0,
        step=5,
        precision=2
    )


class XXMI_PG_rigid_item(bpy.types.PropertyGroup):
    """개별 강체 부품(단추, 무전기, 리본 등)을 독립 슬롯으로 관리하는 데이터 구조입니다."""
    name: bpy.props.StringProperty(
        name="강체 이름",
        default="새 강체",
        description="강체 부품의 식별 이름입니다"
    )
    # JSON 인코딩 문자열: {"오브젝트이름": [정점인덱스, ...], ...}
    data_json: bpy.props.StringProperty(
        name="정점 데이터",
        default="{}",
        description="오브젝트별 등록된 정점 인덱스 목록(JSON)"
    )
    vert_count: bpy.props.IntProperty(
        name="정점 수",
        default=0,
        description="이 강체 슬롯에 등록된 총 정점 개수입니다"
    )
    weight_scale: bpy.props.FloatProperty(
        name="간접 영향력 배율",
        default=1.0,
        min=0.1,
        max=2.0,
        step=5,
        precision=2,
        description="부착된 메쉬 표면 대비 강체의 흔들림 간접 영향력 배율입니다 (기본값: 1.0)"
    )
    follow_mode: bpy.props.EnumProperty(
        name="추종 방식",
        items=(
            ('AUTO', "자동 (같은 오브젝트 우선)", "강체가 속한 오브젝트의 물리 본을 우선으로 가장 가까운 표면을 자동 추종합니다"),
            ('CUSTOM', "지정 본 슬롯만", "아래에서 체크한 물리 본 슬롯들의 영향만 받아 움직입니다"),
        ),
        default='AUTO',
        description="이 강체 슬롯이 어떤 물리 본의 영향을 받을지 결정합니다"
    )
    target_bones_json: bpy.props.StringProperty(
        name="추종 본 슬롯 목록",
        default="[]",
        options={'HIDDEN'},
        description="이 강체 슬롯이 추종할 본 슬롯 이름 목록(JSON)"
    )


class XXMI_PG_custom_physics_props(bpy.types.PropertyGroup):
    # ── 1. 대상 메쉬 및 물리 본 ──
    target_obj: bpy.props.PointerProperty(
        name="대상 메쉬",
        type=bpy.types.Object,
        description="물리를 적용할 캐릭터 모드 메쉬 오브젝트입니다",
        poll=lambda self, obj: obj.type == 'MESH'
    )

    anchor_obj: bpy.props.PointerProperty(
        name="가상 물리 리그",
        type=bpy.types.Object,
        description="모핑 물리 움직임의 중심이 되는 본 오브젝트(XXMI_Physics_Rig)입니다",
        poll=lambda self, obj: obj.type == 'ARMATURE'
    )

    # ── 본 종류 선택 ──
    bone_type: bpy.props.EnumProperty(
        name="본 종류",
        description="새로 생성할 물리 본의 종류입니다",
        items=BONE_TYPE_ITEMS,
        default='MORPH',
        options={'HIDDEN'},
    )
    bone_family: _bone_family_property()
    morph_preset: _preset_property("MORPH", "모핑 프리셋")
    hair_preset: _preset_property("HAIR", "헤어 프리셋")
    chain_segments: bpy.props.IntProperty(
        name="마디(관절) 수",
        description="새로 생성할 헤어 본의 마디(관절) 개수입니다 (1~8, 기본값: 3)",
        default=3,
        min=1,
        max=8
    )
    sheet_columns: bpy.props.IntProperty(
        name="가로 분할 줄 수",
        description="와이드 헤어 본 생성 시 넓은 통짜 머리를 좌우 몇 줄의 독립 체인으로 나누어 생성할지 지정합니다 (기본값: 3)",
        default=3,
        min=2,
        max=8
    )
    skirt_sectors: bpy.props.IntProperty(
        name="치마 둘레 구역 수",
        description="치마 물리 본 생성 시 허리 둘레를 몇 개의 구역 체인으로 분할할지 지정합니다 (기본값: 6)",
        default=6,
        min=4,
        max=12
    )
    skirt_layout: bpy.props.EnumProperty(
        name="치마 형태",
        description="허리 전체가 이어진 통치마인지, 옆트임이 있는 앞·뒤 패널인지 선택합니다",
        items=[
            ('RING', "허리 전체", "양 끝이 이어진 통치마"),
            ('PANELS', "앞·뒤 패널", "옆트임(슬릿)을 유지하는 앞·뒤 패널 치마"),
        ],
        default='RING'
    )

    # ── 다중 물리 본 목록 ──
    bone_items: bpy.props.CollectionProperty(
        type=XXMI_PG_bone_item,
        name="물리 본 목록"
    )
    bone_item_index: bpy.props.IntProperty(
        name="활성 본 인덱스",
        default=0
    )

    # ── 다중 강체 목록 ──
    rigid_items: bpy.props.CollectionProperty(
        type=XXMI_PG_rigid_item,
        name="강체 부품 목록"
    )
    rigid_item_index: bpy.props.IntProperty(
        name="활성 강체 인덱스",
        default=0
    )

    # ── 2. 물리 가중치 감쇠 옵션 ──
    radius_scale: bpy.props.FloatProperty(
        name="본 반경 배율",
        description="새로 생성할 물리 본의 기본 반경 배율입니다 (기본값: 1.15)",
        default=1.15,
        min=0.3,
        max=3.0,
        step=5,
        precision=2
    )

    show_envelope_gizmo: bpy.props.BoolProperty(
        name="뷰포트 본 반경 기즈모 표시",
        description="3D 뷰포트에서 물리 본의 실제 원통/캡슐 반경(Envelope)을 눈으로 보면서 조절할 수 있도록 표시 방식을 전환합니다",
        default=False,
        update=on_show_envelope_update
    )
    show_bone_advanced: bpy.props.BoolProperty(
        name="고급 설정 (뿌리 기준점)",
        description="본별 뿌리 기준점 수동 지정 등 고급 설정을 펼칩니다",
        default=False
    )

    peak_weight: bpy.props.FloatProperty(
        name="최대 가중치 (끝단 강도)",
        description="물리 본 끝단의 최대 가중치입니다. 0.35~0.45(초록~파란색)으로 유지하면 부드럽고 유연하게 움직입니다 (기본값: 0.40)",
        default=0.40,
        min=0.1,
        max=1.0,
        step=5,
        precision=2
    )

    smooth_iterations: bpy.props.IntProperty(
        name="경계 부드러움",
        description="경계선이 각지거나 접히지 않도록 메쉬 표면을 따라 가중치를 부드럽게 블렌딩합니다 (0이면 스무딩 끔, 기본값: 2)",
        default=2,
        min=0,
        max=8,
    )

    falloff_power: bpy.props.FloatProperty(
        name="가중치 퍼짐 정도",
        description="물리 가중치가 퍼지는 범위입니다. 기본값 1.0이며, 낮추면 전체로 부드럽게 퍼지고, 높이면 끝쪽으로 집중됩니다",
        default=1.0,
        min=0.3,
        max=3.0,
        step=10,
        precision=2
    )

    lock_registered_verts: bpy.props.BoolProperty(
        name="등록된 영역만 유지",
        description="가중치를 다시 계산할 때 처음에 등록한 정점 영역만 유지합니다",
        default=True
    )

    # ── 3. 전역 물리 거동 파라미터 ──
    strength: bpy.props.FloatProperty(
        name="흔들림 크기",
        description="파츠가 흔들리는 전체적인 움직임 폭입니다 (0.0이면 정지, 1.0이 기본)",
        default=1.0,
        min=0.0,
        max=3.0,
        step=5,
        precision=2
    )

    speed: bpy.props.FloatProperty(
        name="탄력 속도",
        description="흔들릴 때 튕겨오르는 속도감입니다",
        default=1.1,
        min=0.2,
        max=3.0,
        step=5,
        precision=2
    )

    damping: bpy.props.FloatProperty(
        name="출렁임 멈춤 (감쇠)",
        description="흔들린 뒤 제자리로 멈추는 빠르기입니다 (낮을수록 오래 출렁이고, 높을수록 빨리 멈춤)",
        default=0.85,
        min=0.1,
        max=2.5,
        step=5,
        precision=2
    )

    inertia: bpy.props.FloatProperty(
        name="이동 관성 반응",
        description="달리거나 멈출 때 캐릭터 움직임에 가슴이 반응하는 정도입니다",
        default=1.2,
        min=0.0,
        max=3.0,
        step=5,
        precision=2
    )

    idle_motion: bpy.props.FloatProperty(
        name="숨쉬기 미동",
        description="가만히 서 있을 때 숨 쉬듯 미세하게 움직이는 정도입니다",
        default=0.4,
        min=0.0,
        max=2.0,
        step=5,
        precision=2
    )

    is_preview_running: bpy.props.BoolProperty(
        name="프리뷰 실행 중",
        default=False,
        options={'SKIP_SAVE'}
    )

    # ── 4. 인게임 주입 및 디버그 ──
    target_game: bpy.props.EnumProperty(
        name="대상 게임",
        description="물리를 적용할 모드의 대상 게임입니다",
        items=[
            ('ZZMI', "젠레스 존 제로 (ZZMI)", "젠레스 존 제로 모드 전용으로 최적화하여 주입합니다"),
            ('SRMI', "붕괴: 스타레일 (SRMI)", "붕괴: 스타레일 모드 전용으로 최적화하여 주입합니다"),
        ],
        default='ZZMI'
    )

    target_mod_dir: bpy.props.StringProperty(
        name="모드 폴더",
        description="물리를 적용할 모드 폴더 경로입니다",
        subtype='NONE'
    )

    merge_existing: bpy.props.BoolProperty(
        name="기존 물리 설정 유지",
        description="이미 적용된 다른 물리 데이터가 있다면 지우지 않고 가슴 물리를 함께 주입합니다",
        default=True
    )

    enable_hair_body_collision: bpy.props.BoolProperty(
        name="헤어-바디 충돌 판정",
        description="머리카락이 몸통·머리·어깨를 뚫지 않도록 충돌 구체를 생성해 프리뷰와 인게임 물리에 적용합니다",
        default=True,
        update=on_show_auto_collider_update
    )

    show_auto_collider_gizmo: bpy.props.BoolProperty(
        name="뷰포트 자동 충돌 구체 표시",
        description="자동 생성된 헤어-바디 충돌 구체의 위치와 크기를 3D 뷰포트에 연두색 와이어프레임으로 표시합니다",
        default=False,
        update=on_show_auto_collider_update
    )

    body_colliders: bpy.props.CollectionProperty(
        type=XXMI_PG_body_collider,
        name="신체 충돌 캡슐 목록",
    )
    body_collider_index: bpy.props.IntProperty(
        name="선택된 충돌 캡슐 인덱스",
        default=0,
    )

    debug_mode: bpy.props.BoolProperty(
        name="인게임 ON/OFF 토글 사용",
        description="게임 실행 중 단축키를 눌러 물리 적용 전/후를 실시간으로 비교할 수 있습니다",
        default=False
    )

    debug_toggle_key: bpy.props.StringProperty(
        name="토글 단축키",
        description="인게임에서 물리를 켜고 끌 키를 입력하세요 (기본: h)",
        default="h"
    )


classes = (
    XXMI_PG_bone_item,
    XXMI_PG_rigid_item,
    XXMI_PG_body_collider,
    XXMI_PG_custom_physics_props,
)


def register():
    for plugin in get_all_bone_plugins():
        extra_ann = plugin.get_bone_item_annotations()
        if extra_ann:
            XXMI_PG_bone_item.__annotations__.update(extra_ann)
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.xxmi_custom_physics_props = bpy.props.PointerProperty(
        type=XXMI_PG_custom_physics_props
    )


def unregister():
    if hasattr(bpy.types.Scene, "xxmi_custom_physics_props"):
        del bpy.types.Scene.xxmi_custom_physics_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
