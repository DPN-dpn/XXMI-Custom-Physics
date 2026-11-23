"""
XXMI Custom Physics - Hair Bun / Volume Tuft Bone Plugin ('HAIR_BUN')
"""

import numpy as np
from mathutils import Vector

from ....utils import compute_density_invariant_geometric_center
from ....core import BoneTypePlugin, register_bone_plugin
from ....core.blend_remap import remap_blend_buffer_bones
from .weighting import compute_bun_weights
from .ode import simulate_bun_ode
from .hlsl import SIMULATE_HAIR_BUN_HLSL, APPLY_HAIR_BUN_HLSL


@register_bone_plugin
class HairBunBonePlugin(BoneTypePlugin):
    type_id = "HAIR_BUN"
    label = "헤어 본"
    family_id = "HAIR"
    preset_id = "BUN"
    preset_label = "롤빵"
    description = "만두머리, 롤빵, 짧은 뭉치 헤어처럼 찰랑이지 않고 덩어리째 탄성 있게 흔들리는 헤어 파츠용 물리 본입니다"
    icon = "META_BALL"
    short_tag = "롤빵헤어"
    default_prefix = "롤빵헤어"
    weight_box_title = "롤빵/덩어리 가중치 설정"
    physics_box_title = "롤빵/덩어리 탄성 파라미터"

    shader_type_id = 4
    follows_authored_chain = True
    is_chain = False
    is_morph_shell = False
    supports_pair_bridge = False
    supports_sheet_curtain = False
    auto_split_lr_on_add = True
    boundary_taper_max_delta = 0.10
    boundary_taper_passes = 4
    ib_taper_max_diff = 0.14
    requires_head_tracking = True
    preview_max_disp_scale = 0.035
    ingame_max_disp_scale = 0.035
    shader_motion_call = "SimulateHairBun(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);"
    shader_vertex_call = "ApplyDisp_HairBun(b, w, v_pos)"

    @classmethod
    def draw_weight_params(cls, layout, target) -> None:
        layout.prop(target, "peak_weight", text="덩어리 가중치 강도")
        layout.prop(target, "falloff_power", text="뿌리 감쇠 곡률")
        layout.prop(target, "smooth_iterations", text="경계 부드러움")
        layout.prop(target, "lock_registered_verts")

    @classmethod
    def draw_physics_params(cls, layout, target) -> None:
        layout.prop(target, "strength", text="탄성 흔들림 폭")
        layout.prop(target, "speed", text="복원 탄성 속도")
        layout.prop(target, "damping", text="감쇠 (안정화)")
        layout.prop(target, "inertia", text="이동·고개 관성")
        layout.prop(target, "idle_motion", text="대기 미세 반동")

    @classmethod
    def apply_defaults(cls, target) -> None:
        target.peak_weight = 0.55
        target.falloff_power = 1.10
        target.smooth_iterations = 3
        target.strength = 0.65
        target.speed = 1.60
        target.damping = 0.85
        target.inertia = 1.15
        target.idle_motion = 0.15
        target.gravity_factor = 0.0

    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        center, bmin, bmax = compute_density_invariant_geometric_center(pts)
        span_x = max(0.03, bmax.x - bmin.x)
        span_y = max(0.03, bmax.y - bmin.y)
        span_z = max(0.03, bmax.z - bmin.z)
        base_radius = max(0.03, max(span_x, span_y, span_z) * 0.55)
        bone_radius = base_radius * r_scale

        sign_x = 1.0 if center.x >= 0.0 else -1.0
        inner_x = bmin.x if sign_x > 0 else bmax.x
        head = Vector((inner_x, center.y, center.z))
        tail = Vector((center.x + sign_x * max(0.02, span_x * 0.25), center.y, center.z))
        if (tail - head).length < 0.03:
            tail = head + Vector((sign_x * 0.03, 0.0, 0.0))

        prefix_dot = f"{item.name}."
        for old_eb in list(ebones):
            if old_eb.name.startswith(prefix_dot):
                ebones.remove(old_eb)

        eb = ebones.get(item.name) or ebones.new(item.name)
        eb.head = head
        eb.tail = tail
        eb["xxmi_base_radius"] = float(base_radius)
        eb.head_radius = bone_radius
        eb.tail_radius = bone_radius * 0.85
        eb.envelope_distance = bone_radius * 1.15
        eb["xxmi_bone_type"] = cls.type_id
        return eb.name

    @classmethod
    def compute_single_weights(cls, world_pts, bentry, b_params):
        head = np.array(bentry["head"], dtype=np.float64)
        tail = np.array(bentry["tail"], dtype=np.float64)
        eff_radius = max(0.02, float(bentry["radius"]))
        peak_w = max(0.05, float(b_params.get("peak_weight", 0.55)))
        falloff_p = max(0.2, float(b_params.get("falloff_power", 1.10)))
        return compute_bun_weights(world_pts, head, tail, eff_radius, falloff_p=falloff_p, peak_w=peak_w)

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        return simulate_bun_ode(
            b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt, stiff, damp, inertia, idle, speed
        )

    @classmethod
    def apply_preview_vertex_displacement(cls, u_raw: float, b_st: dict, params: dict, right_vec=None, fwd_vec=None, up_vec=None):
        st = max(0.0, float(params.get("strength", 0.65)))
        return b_st["disp"] * (u_raw * st)

    @classmethod
    def pack_shader_motion_config(cls, params) -> dict:
        sp = max(0.2, float(params.get("speed", 1.60)))
        damp = max(0.1, float(params.get("damping", 0.85)))
        ine = max(0.0, float(params.get("inertia", 1.15)))
        idl = max(0.0, float(params.get("idle_motion", 0.15)))
        st = max(0.0, float(params.get("strength", 0.65)))
        omg = 11.0 * sp
        return {
            "stiff_k": omg * omg,
            "damp_c": 2.0 * omg * (damp * 0.58),
            "inertia": ine,
            "idle": idl,
            "speed": sp,
            "whip": 0.0,
            "gravity": 0.0,
            "head_cancel": 0.0,
            "strength": st,
        }

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_HAIR_BUN_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_HAIR_BUN_HLSL

    @classmethod
    def build_custom_blend_buffer(cls, orig_blend_path: str, out_blend_path: str) -> int:
        return remap_blend_buffer_bones(orig_blend_path, out_blend_path, source_bones=(1, 12, 13), target_bone=0)

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        lat_x = sign_x * max(0.06, abs(float(c_w[0]))) if abs(float(c_w[0])) > 0.01 else 0.05 * (1.0 if bi % 2 == 0 else -1.0)
        target_root_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2])], dtype=np.float64)
        target_aux_w = np.array([lat_x, float(c_w[1]) - 0.04, float(c_w[2]) - 0.04], dtype=np.float64)
        return target_root_w, target_aux_w, cls.shader_type_id
