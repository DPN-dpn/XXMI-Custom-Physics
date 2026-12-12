"""
XXMI Custom Physics - Core Bone Type Plugin API & Registry
새로운 물리 본 종류를 추가할 때 `BoneTypePlugin`을 상속하여 `source/bone/types/`에 등록하면
UI, 기본 파라미터, 리그 본 생성, 가중치 계산, 뷰포트 프리뷰, 인게임 셰이더 앵커 매칭이 자동으로 연동됩니다.
"""

from collections import OrderedDict

_BONE_PLUGIN_REGISTRY = OrderedDict()


class BoneTypePlugin:
    """모든 물리 본 종류 플러그인의 기반 클래스 (Core Plugin Interface)"""

    # --- 1. 플러그인 식별자 및 UI 메타데이터 ---
    type_id: str = "MORPH"
    label: str = "기본 물리 본"
    description: str = ""
    icon: str = "BONE_DATA"
    short_tag: str = "물리본"
    default_prefix: str = "물리 본"
    weight_box_title: str = "가중치(웨이트) 설정"
    physics_box_title: str = "물리 거동 파라미터"

    # --- 2. 구조적 특성 및 인젝터/프리뷰 정책 플래그 ---
    shader_type_id: int = 0         # 인게임 HLSL 셰이더 BONE_TYPE ID
    is_chain: bool = False          # 다관절 체인(.001, .002...) 생성 여부
    preview_uses_shader_coordinates: bool = False
    supports_root_rotation: bool = False
    family_id = None
    preset_id = None
    preset_label = None
    follows_authored_chain: bool = False
    shader_chain_motion_call = ""
    scale_authored_chain_drive: bool = False
    weight_input_fields = ()
    is_morph_shell: bool = False    # 다층 쉘 방사형 비침투 배리어(속살-겉옷) 적용 대상 여부
    supports_pair_bridge: bool = False      # 대칭/인접 쌍(좌·우 가슴, 좌·우 엉덩이) 브릿지 블렌딩 여부
    @classmethod
    def update_registered_region(cls, item, data):
        pass

    @classmethod
    def physical_items(cls, item):
        return (item,)

    @classmethod
    def curtain_group_key(cls, item):
        return None

    supports_sheet_curtain: bool = False    # 다중 줄(Column) 연속 커튼 Partition of Unity 블렌딩 여부
    auto_split_lr_on_add: bool = False      # [+] 추가 시 좌/우 양쪽 선택이면 자동으로 2개 분할 여부
    redirect_add_operator_idname: str = ""  # [+] 추가 시 대신 실행할 전용 오퍼레이터 bl_idname
    boundary_taper_max_delta: float = 0.07  # 경계면 테이퍼 최대 편차
    boundary_taper_passes: int = 5          # 경계면 테이퍼 패스 횟수
    ib_taper_max_diff: float = 0.12         # 인게임 IB 엣지 테이퍼 최대 편차
    requires_custom_blend_remapping: bool = False  # 인게임 vb2(Blend.buf) 전용 재매핑 필요 여부
    requires_head_tracking: bool = False           # 인게임 두부(고개 회전) 추적 필요 여부
    preview_max_disp_scale: float = 0.035          # 뷰포트 프리뷰 최대 변위 한계(strength=1 기준)
    ingame_max_disp_scale: float = 0.035           # 인게임 셰이더 최대 변위 한계(strength=1 기준)
    shader_motion_call: str = "SimulateBust(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);"
    srmi_motion_call = None
    shader_vertex_call: str = "ApplyDisp_Bust(b, w, v_pos)"

    # --- 3. UI 리스트 태그 포맷 ---
    @classmethod
    def format_list_tag(cls, item) -> str:
        return cls.short_tag

    # --- 4. 기본 파라미터 산출 및 패널 UI 렌더링 ---
    @classmethod
    def apply_defaults(cls, target) -> None:
        """슬롯(XXMI_PG_bone_item) 또는 씬 속성(props)에 본 종류별 최적 기본값을 설정합니다."""
        pass

    @classmethod
    def get_operator_classes(cls) -> list:
        """이 본 종류 폴더가 제공하는 Blender Operator 클래스 목록을 반환합니다."""
        return []

    @classmethod
    def get_bone_item_annotations(cls) -> dict:
        """이 본 종류가 XXMI_PG_bone_item에 추가할 Blender PropertyGroup 어노테이션 딕셔너리를 반환합니다."""
        return {}

    @classmethod
    def serialize_item(cls, item) -> dict:
        """슬롯(XXMI_PG_bone_item)에서 본 종류 전용 JSON 직렬화 필드를 반환합니다."""
        return {}

    @classmethod
    def deserialize_item(cls, item, data: dict) -> None:
        """JSON 딕셔너리에서 본 종류 전용 필드를 슬롯(XXMI_PG_bone_item)으로 복원합니다."""
        pass

    @classmethod
    def extract_extra_params(cls, source) -> dict:
        """해당 본 종류가 사용하는 추가 파라미터를 source(슬롯 또는 씬 속성)에서 추출합니다."""
        return {}

    @classmethod
    def copy_params(cls, src, dst) -> None:
        """동일 본 종류 슬롯 간 파라미터를 복사합니다."""
        dst.peak_weight = src.peak_weight
        dst.falloff_power = src.falloff_power
        dst.smooth_iterations = src.smooth_iterations
        dst.lock_registered_verts = src.lock_registered_verts
        dst.strength = src.strength
        if hasattr(src, "vertical_strength") and hasattr(dst, "vertical_strength"):
            dst.vertical_strength = src.vertical_strength
        if hasattr(src, "lateral_strength") and hasattr(dst, "lateral_strength"):
            dst.lateral_strength = src.lateral_strength
        if hasattr(src, "directional_3d_inertia") and hasattr(dst, "directional_3d_inertia"):
            dst.directional_3d_inertia = src.directional_3d_inertia
        dst.speed = src.speed
        dst.damping = src.damping
        dst.inertia = src.inertia
        dst.idle_motion = src.idle_motion

    @classmethod
    def get_effective_strength(cls, params: dict) -> float:
        """이 본 종류의 유효 물리 강도(strength)를 반환합니다."""
        return max(0.0, float(params.get("strength", 1.0)))

    @classmethod
    def chain_root_transition(cls, params, segment_lengths):
        return 0.0

    @classmethod
    def draw_creation_buttons(cls, layout, props) -> None:
        """1패널(새 본 생성 옵션)에 본 종류별 생성/분할 버튼을 그립니다."""
        row_split = layout.row(align=True)
        row_split.operator(
            "object.xxmi_bone_item_add_split_lr",
            text="선택 영역을 분할해 본 2개 추가",
            icon='MOD_MIRROR',
        )

    @classmethod
    def draw_weight_params(cls, layout, target) -> None:
        """3패널(가중치 설정 박스)에 본 종류별 전용 가중치 파라미터 UI를 그립니다."""
        layout.prop(target, "peak_weight")
        layout.prop(target, "falloff_power")
        layout.prop(target, "smooth_iterations")
        layout.prop(target, "lock_registered_verts")

    @classmethod
    def draw_physics_params(cls, layout, target) -> None:
        """3패널(물리 거동 파라미터 박스)에 본 종류별 전용 물리 파라미터 UI를 그립니다."""
        layout.prop(target, "strength")
        if hasattr(target, "vertical_strength") and hasattr(target, "lateral_strength"):
            row = layout.row(align=True)
            row.prop(target, "vertical_strength", text="상하")
            row.prop(target, "lateral_strength", text="좌우")
        if hasattr(target, "directional_3d_inertia"):
            layout.prop(target, "directional_3d_inertia")
        layout.prop(target, "speed")
        layout.prop(target, "damping")
        layout.prop(target, "inertia")
        layout.prop(target, "idle_motion")

    # --- 5. 리그(XXMI_Physics_Rig) 본 배치 ---
    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        """
        선택 정점들의 월드 좌표(pts)를 바탕으로
        ebones 내에 단일 본 또는 다관절 체인 본을 생성/갱신하고 대표 본 이름을 반환합니다.
        """
        raise NotImplementedError

    # --- 6. 단일 본 가중치 계산 ---
    @classmethod
    def compute_single_weights(cls, world_pts, bentry, b_params):
        """단독 본 슬롯의 후보 정점들에 대한 가중치 배열(np.ndarray)을 반환합니다."""
        raise NotImplementedError

    # --- 7. 뷰포트 실시간 프리뷰 ODE Step ---
    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        """블렌더 뷰포트 프리뷰의 프레임당 4-Substep ODE 적분 및 변위 벡터(Vector)를 반환합니다."""
        raise NotImplementedError

    # --- 8. 인게임 HLSL 셰이더 타입 ID, 파라미터 패킹, 전용 셰이더 코드 및 앵커 목표점 ---
    @classmethod
    def resolve_shader_type_id(cls, params, is_pelvis_fallback: bool = False) -> int:
        """인게임 HLSL 셰이더의 BONE_TYPE 상수 ID를 반환합니다."""
        return cls.shader_type_id

    @classmethod
    def pack_shader_motion_config(cls, params) -> dict:
        """Pass 1(CustomPhysicsMotion)용 본별 정규화된 물리 상수를 딕셔너리로 반환합니다."""
        import math
        sp = max(0.2, float(params.get("speed", 1.0)))
        damp = max(0.1, float(params.get("damping", 0.85)))
        ine = max(0.0, float(params.get("inertia", 1.0)))
        idl = max(0.0, float(params.get("idle_motion", 0.25)))
        st = max(0.0, float(params.get("strength", 1.0)))
        omg = 12.0 * sp
        return {
            "stiff_k": omg * omg,
            "damp_c": 2.0 * omg * (damp * 0.55),
            "inertia": ine,
            "idle": idl,
            "speed": sp,
            "whip": 0.0,
            "gravity": 0.0,
            "head_cancel": 0.0,
            "strength": st,
        }

    @classmethod
    def pack_shader_vertex_params(cls, params) -> tuple:
        """Pass 2(CustomPhysics)용 본별 범용 float4 파라미터(BONE_PARAM0)를 반환합니다."""
        return (
            float(params.get("vertical_strength", 1.0)),
            float(params.get("lateral_strength", 1.0)),
            1.0 if params.get("directional_3d_inertia", True) else 0.0,
            0.0,
        )

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        """Pass 1(CustomPhysicsMotion)에 삽입될 본 종류 전용 HLSL 시뮬레이션 함수를 반환합니다."""
        return ""

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        """Pass 2(CustomPhysics)에 삽입될 본 종류 전용 HLSL 정점 변위 함수를 반환합니다."""
        return ""

    @classmethod
    def apply_preview_vertex_displacement(cls, u_raw: float, b_st: dict, params: dict, right_vec=None, fwd_vec=None, up_vec=None):
        """블렌더 뷰포트 프리뷰 시 가중치(u_raw)에 따른 정점 변위(Vector)를 반환합니다."""
        disp_local = b_st["disp"]
        if right_vec is not None and fwd_vec is not None and up_vec is not None:
            disp_vec = right_vec * disp_local.x + fwd_vec * disp_local.y + up_vec * disp_local.z
        else:
            disp_vec = disp_local
        return disp_vec * u_raw

    @classmethod
    def build_custom_blend_buffer(cls, orig_blend_path: str, out_blend_path: str) -> int:
        """필요 시 본 종류 전용으로 원본 Blend.buf(vb2)를 재매핑하여 저장하고 수정된 정점 수를 반환합니다."""
        return 0

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        """
        인게임 LiveMesh(vb0) 내에서 관성을 추적할 비물리 정점 목표 좌표
        (target_root_w, target_aux_w, btype_id)를 반환합니다.
        """
        raise NotImplementedError


def register_bone_plugin(plugin_cls):
    """데코레이터 또는 함수 호출로 본 종류 플러그인을 코어 레지스트리에 등록합니다."""
    if not getattr(plugin_cls, "type_id", None):
        raise ValueError("BoneTypePlugin requires a valid 'type_id'")
    _BONE_PLUGIN_REGISTRY[plugin_cls.type_id] = plugin_cls
    return plugin_cls


def get_bone_plugin(bone_type: str) -> type[BoneTypePlugin]:
    """등록된 본 종류 플러그인 클래스를 반환합니다. 미등록/레거시 코드는 등록된 기본 플러그인으로 매핑합니다."""
    if bone_type in _BONE_PLUGIN_REGISTRY:
        return _BONE_PLUGIN_REGISTRY[bone_type]
    return _BONE_PLUGIN_REGISTRY.get("MORPH") or next(iter(_BONE_PLUGIN_REGISTRY.values()))


def has_bone_plugin(bone_type: str) -> bool:
    """해당 type_id를 가진 본 플러그인이 등록되어 있는지 확인합니다."""
    return bone_type in _BONE_PLUGIN_REGISTRY


def get_all_bone_plugins():
    """등록된 모든 본 종류 플러그인 클래스 목록을 반환합니다."""
    return list(_BONE_PLUGIN_REGISTRY.values())


def get_bone_type_enum_items():
    """Blender EnumProperty(BONE_TYPE_ITEMS)에 사용할 튜플 리스트를 반환합니다."""
    return [
        (cls.type_id, cls.label, cls.description, cls.icon, idx)
        for idx, cls in enumerate(_BONE_PLUGIN_REGISTRY.values())
    ]
