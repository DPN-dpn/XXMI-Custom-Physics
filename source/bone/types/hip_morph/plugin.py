"""
XXMI Custom Physics - Hip Morph Bone Plugin ('HIP_MORPH')
"""

import numpy as np
from mathutils import Vector

from ....utils import compute_density_invariant_geometric_center
from ....core import BoneTypePlugin, register_bone_plugin
from .weighting import calculate_hip_weights
from .ode import simulate_hip_ode
from .hlsl import SIMULATE_HIP_HLSL, APPLY_HIP_HLSL


@register_bone_plugin
class HipMorphBonePlugin(BoneTypePlugin):
    type_id = "HIP_MORPH"
    label = "모핑 본"
    family_id = "MORPH"
    preset_id = "HIP"
    preset_label = "힙"
    description = "엉덩이·골반 파츠에 보행/점프 시 절제되고 탱탱한 체적 보존 리프트 탄성을 부여하는 모핑 본입니다"
    icon = "SURFACE_NSPHERE"
    short_tag = "힙모핑"
    default_prefix = "힙 본"

    shader_type_id = 1
    is_chain = False
    preview_uses_shader_coordinates = True
    supports_root_rotation = True
    is_morph_shell = True
    supports_pair_bridge = True
    supports_sheet_curtain = False
    shader_motion_call = "SimulateHip(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);"
    shader_vertex_call = "ApplyDisp_Hip(b, w, v_pos)"

    @classmethod
    def apply_defaults(cls, target) -> None:
        target.peak_weight = 0.28
        target.falloff_power = 1.35
        target.smooth_iterations = 3
        target.strength = 0.55
        target.speed = 1.45
        target.damping = 0.92
        target.inertia = 0.80
        target.idle_motion = 0.10

    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        center, bmin, bmax = compute_density_invariant_geometric_center(pts)
        span_x = max(0.04, bmax.x - bmin.x)
        span_z = max(0.04, bmax.z - bmin.z)
        base_radius = max(0.045, span_x * 0.50, span_z * 0.50)
        bone_radius = base_radius * r_scale

        dx_out = 0.05 * center.x if abs(center.x) > 0.02 else 0.0
        head = Vector((center.x, bmin.y, center.z))
        tail = Vector((center.x + dx_out, bmax.y, center.z))
        if (tail - head).length < 0.04:
            tail = Vector((center.x + dx_out, head.y + 0.04, center.z))

        prefix_dot = f"{item.name}."
        for old_eb in list(ebones):
            if old_eb.name.startswith(prefix_dot):
                ebones.remove(old_eb)

        eb = ebones.get(item.name) or ebones.new(item.name)
        eb.head = head
        eb.tail = tail
        eb["xxmi_base_radius"] = float(base_radius)
        eb.head_radius = bone_radius
        eb.tail_radius = bone_radius * 0.75
        eb.envelope_distance = bone_radius * 1.05
        eb["xxmi_bone_type"] = cls.type_id
        return eb.name

    @classmethod
    def compute_single_weights(cls, world_pts, bentry, b_params):
        head = np.array(bentry["head"], dtype=np.float64)
        tail = np.array(bentry["tail"], dtype=np.float64)
        eff_radius = max(0.02, float(bentry["radius"]))
        return calculate_hip_weights(
            world_pts, head, tail, eff_radius, b_params["falloff_power"], b_params["peak_weight"]
        )

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        disp = simulate_hip_ode(
            b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt, stiff, damp, inertia, idle, speed, params=params
        )
        v_scale = float(params.get("vertical_strength", 1.0)) if params else 1.0
        l_scale = float(params.get("lateral_strength", 1.0)) if params else 1.0
        return Vector((disp.x * l_scale, disp.y, disp.z * v_scale))

    @classmethod
    def resolve_shader_type_id(cls, params, is_pelvis_fallback: bool = False) -> int:
        return 1

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_HIP_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_HIP_HLSL

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        lat_x = sign_x * max(0.10, abs(float(c_w[0]))) if abs(float(c_w[0])) > 0.01 else 0.0
        target_root_w = np.array([lat_x, float(c_w[1]) * 0.4, float(c_w[2]) - 0.15], dtype=np.float64)
        target_aux_w = np.array([lat_x, float(c_w[1]) * 0.4, float(c_w[2]) + 0.28], dtype=np.float64)
        return target_root_w, target_aux_w, 1
