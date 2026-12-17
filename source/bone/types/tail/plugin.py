"""
XXMI Custom Physics - Tail Bone Plugin ('TAIL')
동물 꼬리·리본·촉수 등을 위한 독립 다관절 본 플러그인.
바람과 무관한 자율 S자 헤엄침(Swim S-Wave), 형태 복원, 비대칭 U/V 각도 제한, 신체 충돌 캡슐을 지원합니다.
"""

import bpy
import numpy as np
from mathutils import Vector

from ....core import BoneTypePlugin, register_bone_plugin
from ....core.blend_remap import remap_blend_buffer_bones
from ....core.math_weights import calculate_chain_polyline_weights
from .ode import simulate_tail_nodes
from .hlsl import SIMULATE_TAIL_HLSL, APPLY_TAIL_HLSL


@register_bone_plugin
class TailBonePlugin(BoneTypePlugin):
    type_id = "TAIL"
    label = "꼬리 본"
    family_id = "TAIL"
    preset_id = "TAIL"
    preset_label = "꼬리"
    description = "동물 꼬리·리본·촉수용 다관절 본입니다. 바람과 무관한 자율 헤엄침(S자 흔들림)과 좌우/상하 비대칭 각도 제한을 지원합니다"
    icon = "CURVE_BEZCURVE"
    short_tag = "꼬리"
    default_prefix = "꼬리"
    weight_box_title = "꼬리 가중치 설정"
    physics_box_title = "꼬리 물리 파라미터"

    shader_type_id = 7
    follows_authored_chain = True
    scale_authored_chain_drive = True
    is_chain = True
    weight_input_fields = ("stiffness", "tail_root_pin")
    is_morph_shell = False
    supports_pair_bridge = False
    supports_sheet_curtain = False
    auto_split_lr_on_add = False
    boundary_taper_max_delta = 0.08
    boundary_taper_passes = 3
    ib_taper_max_diff = 0.12
    requires_head_tracking = False
    preview_max_disp_scale = 0.55
    ingame_max_disp_scale = 0.80
    shader_chain_motion_call = "SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset);"
    shader_motion_call = "SimulateTail(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);"
    shader_vertex_call = "ApplyDisp_Tail(b, w, v_pos)"

    @classmethod
    def format_list_tag(cls, item) -> str:
        segs = getattr(item, "chain_segments", 4)
        return f"꼬리({segs}관절)"

    @classmethod
    def draw_creation_buttons(cls, layout, props) -> None:
        box = layout.box()
        box.use_property_split = True
        box.use_property_decorate = False
        box.prop(props, "chain_segments", text="마디(관절) 수")
        row = box.row(align=True)
        row.operator("object.xxmi_bone_item_add", text="선택 영역으로 꼬리 본 추가", icon="CURVE_BEZCURVE")

    @classmethod
    def draw_weight_params(cls, layout, target) -> None:
        layout.prop(target, "tail_root_pin")
        layout.prop(target, "stiffness", text="마디 굽힘 강성")
        layout.prop(target, "peak_weight", text="끝단 가중치 강도")
        layout.prop(target, "smooth_iterations", text="경계 부드러움")
        layout.prop(target, "lock_registered_verts")

    @classmethod
    def draw_physics_params(cls, layout, target) -> None:
        layout.prop(target, "chain_segments", text="마디(관절) 수")
        layout.separator()
        layout.prop(target, "tail_swim_amp", text="자율 흔들림 세기")
        if getattr(target, "tail_swim_amp", 0.0) > 0.001:
            layout.prop(target, "tail_swim_speed", text="자율 흔들림 속도")
            layout.prop(target, "tail_swim_wave", text="S자 파동 꼬임")
        layout.separator()
        layout.prop(target, "tail_return", text="형태 복원")
        layout.prop(target, "tail_drag", text="공기 저항")
        layout.prop(target, "tail_inertia", text="이동 관성")
        layout.prop(target, "tail_running_flutter", text="달리기 펄럭임")
        layout.prop(target, "gravity_factor", text="중력 (처짐)")
        layout.separator()
        layout.prop(target, "tail_limit_angles", text="각도 제한 사용")
        if getattr(target, "tail_limit_angles", False):
            row = layout.row(align=True)
            row.prop(target, "tail_limit_u", text="좌우(U)")
            row.prop(target, "tail_limit_v", text="상하(V)")

    @classmethod
    def get_bone_item_annotations(cls) -> dict:
        return {
            "tail_root_pin": bpy.props.FloatProperty(
                name="뿌리 고정 구간",
                description="꼬리 뿌리 접합부가 찢어지지 않도록 고정하는 비율입니다",
                default=0.06,
                min=0.0,
                max=0.50,
                step=1,
                precision=2,
            ),
            "tail_swim_amp": bpy.props.FloatProperty(
                name="자율 흔들림 세기",
                description="바람과 무관하게 꼬리가 스스로 헤엄치듯 살랑이는 세기입니다 (0.0이면 순수 관성 꼬리)",
                default=0.65,
                min=0.0,
                max=3.0,
                step=5,
                precision=2,
            ),
            "tail_swim_speed": bpy.props.FloatProperty(
                name="자율 흔들림 속도",
                description="꼬리가 스스로 흔들리는 주기 속도 배율입니다",
                default=1.0,
                min=0.2,
                max=4.0,
                step=5,
                precision=2,
            ),
            "tail_swim_wave": bpy.props.FloatProperty(
                name="S자 파동 꼬임",
                description="뿌리에서 끝단으로 전달되는 S자 위상 지연 크기입니다 (높을수록 헤엄치듯 출렁임)",
                default=0.80,
                min=0.0,
                max=2.0,
                step=5,
                precision=2,
            ),
            "tail_return": bpy.props.FloatProperty(
                name="형태 복원",
                description="원래 꼬리 곡선으로 탄력 있게 되돌아오는 강도입니다",
                default=1.35,
                min=0.2,
                max=4.0,
                step=5,
                precision=2,
            ),
            "tail_drag": bpy.props.FloatProperty(
                name="공기 저항",
                description="움직임이 부드럽게 가라앉는 감쇠 저항입니다",
                default=0.85,
                min=0.1,
                max=3.0,
                step=5,
                precision=2,
            ),
            "tail_inertia": bpy.props.FloatProperty(
                name="이동 관성",
                description="캐릭터 이동·회전·점프에 반응하는 관성 크기입니다",
                default=1.00,
                min=0.0,
                max=3.0,
                step=5,
                precision=2,
            ),
            "tail_running_flutter": bpy.props.FloatProperty(
                name="달리기 펄럭임",
                description="빠르게 달릴 때 꼬리 끝이 물결치듯 펄럭이는 세기입니다",
                default=0.45,
                min=0.0,
                max=2.0,
                step=5,
                precision=2,
            ),
            "tail_limit_angles": bpy.props.BoolProperty(
                name="각도 제한 사용",
                description="꼬리의 좌우(U)와 상하(V) 최대 꺾임 각도를 독립적으로 제한합니다",
                default=False,
            ),
            "tail_limit_u": bpy.props.FloatProperty(
                name="좌우(U) 각도 제한",
                description="좌우 방향 최대 꺾임 각도 (도)",
                default=45.0,
                min=5.0,
                max=85.0,
                step=100,
                precision=0,
            ),
            "tail_limit_v": bpy.props.FloatProperty(
                name="상하(V) 각도 제한",
                description="상하 방향 최대 꺾임 각도 (도)",
                default=25.0,
                min=5.0,
                max=85.0,
                step=100,
                precision=0,
            ),
        }

    @classmethod
    def serialize_item(cls, item) -> dict:
        return {
            "chain_segments": int(getattr(item, "chain_segments", 4)),
            "stiffness": float(getattr(item, "stiffness", 0.30)),
            "tail_root_pin": float(getattr(item, "tail_root_pin", 0.06)),
            "tail_swim_amp": float(getattr(item, "tail_swim_amp", 0.65)),
            "tail_swim_speed": float(getattr(item, "tail_swim_speed", 1.0)),
            "tail_swim_wave": float(getattr(item, "tail_swim_wave", 0.80)),
            "tail_return": float(getattr(item, "tail_return", 1.35)),
            "tail_drag": float(getattr(item, "tail_drag", 0.85)),
            "tail_inertia": float(getattr(item, "tail_inertia", 1.0)),
            "tail_running_flutter": float(getattr(item, "tail_running_flutter", 0.45)),
            "gravity_factor": float(getattr(item, "gravity_factor", 0.15)),
            "tail_limit_angles": bool(getattr(item, "tail_limit_angles", False)),
            "tail_limit_u": float(getattr(item, "tail_limit_u", 45.0)),
            "tail_limit_v": float(getattr(item, "tail_limit_v", 25.0)),
        }

    @classmethod
    def deserialize_item(cls, item, data: dict) -> None:
        for key in (
            "chain_segments",
            "stiffness",
            "tail_root_pin",
            "tail_swim_amp",
            "tail_swim_speed",
            "tail_swim_wave",
            "tail_return",
            "tail_drag",
            "tail_inertia",
            "tail_running_flutter",
            "gravity_factor",
            "tail_limit_angles",
            "tail_limit_u",
            "tail_limit_v",
        ):
            if key in data and hasattr(item, key):
                val = data[key]
                if key == "chain_segments":
                    val = int(val)
                elif key == "tail_limit_angles":
                    val = bool(val)
                else:
                    val = float(val)
                setattr(item, key, val)

    @classmethod
    def extract_extra_params(cls, source) -> dict:
        return {
            "tail_root_pin": float(getattr(source, "tail_root_pin", 0.06)),
            "tail_swim_amp": float(getattr(source, "tail_swim_amp", 0.65)),
            "tail_swim_speed": float(getattr(source, "tail_swim_speed", 1.0)),
            "tail_swim_wave": float(getattr(source, "tail_swim_wave", 0.80)),
            "tail_return": float(getattr(source, "tail_return", 1.35)),
            "tail_drag": float(getattr(source, "tail_drag", 0.85)),
            "tail_inertia": float(getattr(source, "tail_inertia", 1.0)),
            "tail_running_flutter": float(getattr(source, "tail_running_flutter", 0.45)),
            "gravity_factor": float(getattr(source, "gravity_factor", 0.15)),
            "tail_limit_angles": bool(getattr(source, "tail_limit_angles", False)),
            "tail_limit_u": float(getattr(source, "tail_limit_u", 45.0)),
            "tail_limit_v": float(getattr(source, "tail_limit_v", 25.0)),
        }

    @classmethod
    def copy_params(cls, src, dst) -> None:
        super().copy_params(src, dst)
        for field in (
            "chain_segments",
            "stiffness",
            "tail_root_pin",
            "tail_swim_amp",
            "tail_swim_speed",
            "tail_swim_wave",
            "tail_return",
            "tail_drag",
            "tail_inertia",
            "tail_running_flutter",
            "gravity_factor",
            "tail_limit_angles",
            "tail_limit_u",
            "tail_limit_v",
        ):
            if hasattr(src, field) and hasattr(dst, field):
                setattr(dst, field, getattr(src, field))

    @classmethod
    def get_effective_strength(cls, params: dict) -> float:
        return 1.0

    @classmethod
    def chain_root_transition(cls, params, segment_lengths):
        total = sum(segment_lengths)
        return max(0.0, float(params.get("tail_root_pin", 0.06)) * total)

    @classmethod
    def apply_defaults(cls, target, chain_segments=None) -> None:
        if chain_segments is None:
            chain_segments = max(1, min(8, int(getattr(target, "chain_segments", 4))))
        target.peak_weight = 0.95
        target.falloff_power = 1.05
        target.smooth_iterations = 2
        target.lock_registered_verts = True
        target.strength = 1.0
        target.speed = 1.0
        target.damping = 0.85
        target.inertia = 1.0
        target.idle_motion = 0.65
        if hasattr(target, "chain_segments"):
            target.chain_segments = chain_segments
        if hasattr(target, "stiffness"):
            target.stiffness = 0.30
        if hasattr(target, "gravity_factor"):
            target.gravity_factor = 0.15

    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        """선택된 꼬리 정점들의 주축(PCA)을 따라 뿌리(캐릭터 중심에 가까운 끝)→꼬리 끝으로 N관절 체인을 배치합니다."""
        pts_np = np.asarray([[float(p.x), float(p.y), float(p.z)] for p in pts], dtype=np.float64)
        mean = pts_np.mean(axis=0)
        centered = pts_np - mean
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        proj = centered @ principal
        p_min = pts_np[int(np.argmin(proj))]
        p_max = pts_np[int(np.argmax(proj))]

        # 캐릭터 중심축(X=0, Y=0)에 더 가까운 끝을 꼬리 뿌리로 선택
        d_min = float(p_min[0] ** 2 + p_min[1] ** 2)
        d_max = float(p_max[0] ** 2 + p_max[1] ** 2)
        if d_min <= d_max:
            lo_q, hi_q = np.percentile(proj, [8.0, 92.0])
            head_np = pts_np[proj <= lo_q].mean(axis=0) if np.any(proj <= lo_q) else p_min
            tail_np = pts_np[proj >= hi_q].mean(axis=0) if np.any(proj >= hi_q) else p_max
        else:
            lo_q, hi_q = np.percentile(proj, [8.0, 92.0])
            head_np = pts_np[proj >= hi_q].mean(axis=0) if np.any(proj >= hi_q) else p_max
            tail_np = pts_np[proj <= lo_q].mean(axis=0) if np.any(proj <= lo_q) else p_min

        head = Vector((float(head_np[0]), float(head_np[1]), float(head_np[2])))
        tail = Vector((float(tail_np[0]), float(tail_np[1]), float(tail_np[2])))
        if (tail - head).length < 0.02:
            tail = head + Vector((0.0, 0.25, -0.05))

        span = max(0.025, float(np.linalg.norm(pts_np.max(axis=0) - pts_np.min(axis=0))) * 0.25)
        n_segs = max(1, min(8, int(getattr(item, "chain_segments", 4))))
        chain_pts = [head.lerp(tail, i / n_segs) for i in range(n_segs + 1)]

        prefix_dot = f"{item.name}."
        for old_eb in list(ebones):
            if old_eb.name == item.name or old_eb.name.startswith(prefix_dot):
                ebones.remove(old_eb)

        parent_eb = None
        bone_radius = span * r_scale
        for si in range(n_segs):
            bname = item.name if si == 0 else f"{item.name}.{si:03d}"
            eb = ebones.new(bname)
            eb.head = chain_pts[si]
            eb.tail = chain_pts[si + 1]
            eb["xxmi_base_radius"] = float(span)
            eb.head_radius = bone_radius
            eb.tail_radius = bone_radius * 0.85
            eb.envelope_distance = bone_radius * 1.15
            eb["xxmi_bone_type"] = cls.type_id
            if parent_eb is not None:
                eb.parent = parent_eb
                eb.use_connect = True
            parent_eb = eb
        return item.name

    @classmethod
    def compute_single_weights(cls, world_pts, bentry, b_params):
        c_pts = bentry.get("chain_pts") or [bentry["head"], bentry["tail"]]
        eff_r = max(0.025, float(bentry["radius"]) * 1.45)
        return calculate_chain_polyline_weights(
            world_pts=world_pts,
            chain_pts=c_pts,
            eff_radius=eff_r,
            falloff_p=b_params.get("falloff_power", 1.05),
            peak_w=b_params.get("peak_weight", 0.95),
            stiffness=b_params.get("stiffness", 0.30),
            root_pin=b_params.get("tail_root_pin", 0.06),
            blend_z_span=False,
        )

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        if "authored_chain" in params:
            return simulate_tail_nodes(
                b_st,
                params["authored_chain"],
                anim_vel,
                t,
                sub_dt * 4,
                params,
                head_turn=Vector((roll_rate, 0.0, yaw_rate)) * (sub_dt * 4),
                capsules=params.get("body_colliders"),
            )
        return Vector((0.0, 0.0, 0.0))

    @classmethod
    def pack_shader_motion_config(cls, params: dict) -> dict:
        tail_return = max(0.2, float(params.get("tail_return", 1.35)))
        tail_drag = max(0.1, float(params.get("tail_drag", 0.85)))
        tail_inertia = max(0.0, float(params.get("tail_inertia", 1.0)))
        swim_amp = max(0.0, float(params.get("tail_swim_amp", 0.65)))
        swim_speed = max(0.2, float(params.get("tail_swim_speed", 1.0)))
        flutter = max(0.0, float(params.get("tail_running_flutter", 0.45)))
        gravity = max(0.0, float(params.get("gravity_factor", 0.15)))
        # Encode asymmetric U/V degree limits losslessly into head_cancel: int(U)*1000 + int(V), 0 if disabled
        if params.get("tail_limit_angles", False):
            lu = int(round(max(5.0, min(85.0, float(params.get("tail_limit_u", 45.0))))))
            lv = int(round(max(5.0, min(85.0, float(params.get("tail_limit_v", 25.0))))))
            packed_limits = float(lu * 1000 + lv)
        else:
            packed_limits = 0.0
        return {
            "stiff_k": min(98.0, max(12.0, 24.0 * tail_return)),
            "damp_c": min(18.0, max(1.6, 4.6 * tail_drag)),
            "inertia": tail_inertia,
            "idle": swim_amp,
            "speed": swim_speed,
            "whip": flutter,
            "gravity": gravity,
            "head_cancel": packed_limits,
        }

    @classmethod
    def pack_shader_vertex_params(cls, params: dict) -> tuple:
        return (
            float(params.get("tail_swim_amp", 0.65)),
            float(params.get("tail_swim_speed", 1.0)),
            float(params.get("tail_swim_wave", 0.80)),
            float(params.get("tail_running_flutter", 0.45)),
        )

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_TAIL_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_TAIL_HLSL

    @classmethod
    def remap_blend_buffer(cls, blend_buf_path, vertex_count, physics_mask, root_v_indices, target_game):
        return remap_blend_buffer_bones(blend_buf_path, vertex_count, physics_mask, root_v_indices, target_game)

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        target_root_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2])], dtype=np.float64)
        target_aux_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2]) + 0.12], dtype=np.float64)
        return target_root_w, target_aux_w, cls.shader_type_id
