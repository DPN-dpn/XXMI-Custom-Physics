"""
XXMI Custom Physics - Bust Morph Bone Plugin ('MORPH')
"""

import numpy as np
from mathutils import Vector

from ....utils import compute_density_invariant_geometric_center
from ....core import BoneTypePlugin, register_bone_plugin
from .weighting import calculate_bust_weights
from .ode import simulate_bust_ode
from .hlsl import SIMULATE_BUST_HLSL, APPLY_BUST_HLSL


@register_bone_plugin
class BustMorphBonePlugin(BoneTypePlugin):
    type_id = "MORPH"
    label = "모핑 본"
    family_id = "MORPH"
    preset_id = "BUST"
    preset_label = "가슴"
    description = "리그의 뿌리를 중심으로 파츠를 회전시키는 물리 본입니다"
    icon = "SPHERE"
    short_tag = "바스트"
    default_prefix = "바스트 본"

    shader_type_id = 0
    is_chain = False
    preview_uses_shader_coordinates = True
    supports_root_rotation = True
    gimi_runtime_kind = "MORPH"
    is_morph_shell = True
    supports_pair_bridge = True
    supports_sheet_curtain = False

    @classmethod
    def apply_defaults(cls, target) -> None:
        target.peak_weight = 0.40
        target.falloff_power = 1.00
        target.smooth_iterations = 2
        target.strength = 1.00
        target.speed = 1.10
        target.damping = 0.85
        target.inertia = 1.20
        target.idle_motion = 0.40

    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        center, bmin, bmax = compute_density_invariant_geometric_center(pts)
        span_x = max(0.04, bmax.x - bmin.x)
        span_z = max(0.04, bmax.z - bmin.z)
        base_radius = max(0.045, span_x * 0.50, span_z * 0.50)
        bone_radius = base_radius * r_scale

        dx_out = 0.05 * center.x if abs(center.x) > 0.02 else 0.0
        head = Vector((center.x, bmax.y, center.z))
        tail = Vector((center.x + dx_out, bmin.y, center.z))
        if (tail - head).length < 0.04:
            tail = Vector((center.x + dx_out, head.y - 0.04, center.z))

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
        return calculate_bust_weights(
            world_pts, head, tail, eff_radius, b_params["falloff_power"], b_params["peak_weight"]
        )

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        return simulate_bust_ode(
            b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt, stiff, damp, inertia, idle, speed
        )

    @classmethod
    def resolve_shader_type_id(cls, params, is_pelvis_fallback: bool = False) -> int:
        return 1 if is_pelvis_fallback else 0

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_BUST_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_BUST_HLSL

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        z_rel = (float(c_w[2]) - char_z_min) / char_height
        is_pelvis_fallback = (is_back_bone and z_rel < 0.75) or (0.35 <= z_rel <= 0.66)
        if is_pelvis_fallback:
            lat_x = sign_x * max(0.10, abs(float(c_w[0]))) if abs(float(c_w[0])) > 0.01 else 0.0
            target_root_w = np.array([lat_x, float(c_w[1]) * 0.4, float(c_w[2]) - 0.15], dtype=np.float64)
            target_aux_w = np.array([lat_x, float(c_w[1]) * 0.4, float(c_w[2]) + 0.28], dtype=np.float64)
            return target_root_w, target_aux_w, 1

        lat_x = sign_x * max(0.08, abs(float(c_w[0]))) if abs(float(c_w[0])) > 0.015 else float(c_w[0])
        target_root_w = np.array([lat_x, float(c_w[1]), float(c_w[2])], dtype=np.float64)
        target_aux_w = np.array([lat_x, float(c_w[1]), float(c_w[2]) - 0.08], dtype=np.float64)
        return target_root_w, target_aux_w, 0
