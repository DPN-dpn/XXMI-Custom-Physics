"""
Bust Morph ('MORPH') - 블렌더 뷰포트 프리뷰 4-Substep ODE 적분기
"""

import math
from mathutils import Vector


def simulate_bust_ode(
    b_st, raw_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt, stiff, damp, inertia, idle, speed, params=None
):
    """바스트 모핑 본(가슴·장식) 전용 4-Substep ODE 물리 적분 (본 방향 3D 관성 + 축별 강도 지원)"""
    bone_vel = Vector((
        raw_vel.x,
        raw_vel.y - side_sign * yaw_rate * 0.45,
        raw_vel.z + side_sign * roll_rate * 0.35,
    ))
    bone_vel /= 1.0 + bone_vel.length * 0.5

    ext_force = Vector((
        -bone_vel.x * 12.0 * inertia,
        -bone_vel.y * 12.0 * inertia,
        -bone_vel.z * 12.0 * inertia,
    ))

    # 본 방향 3D 관성: 본의 실제 휴지 축(뿌리→끝)에 수직인 굽힘 성분으로 투영해 대각선 가슴/장식 모핑 지원
    if params and params.get("directional_3d_inertia", True):
        r_root = params.get("rest_root")
        r_tip = params.get("rest_tip")
        if r_root is not None and r_tip is not None:
            axis = Vector(r_tip) - Vector(r_root)
            if axis.length > 1e-4:
                axis.normalize()
                axial = ext_force.dot(axis)
                # 축 방향 압축은 약하게(0.25), 수직 굽힘 성분은 온전히 반영
                ext_force = (ext_force - axis * axial) + axis * (axial * 0.25)

    if idle > 0.001:
        breath_phase = t * (2.8 * speed) + idx * 0.785398
        ext_force.y += math.sin(breath_phase) * 1.5 * idle
        ext_force.z += math.cos(breath_phase) * 1.0 * idle

    disp = b_st["disp"]
    vel = b_st["vel"]

    active_factor = min(1.0, raw_vel.length / 0.18)
    damp_eff = damp * (1.0 + 0.85 * (1.0 - active_factor))

    for _ in range(4):
        kx_mul = 1.85 if (disp.x * side_sign < 0.0) else 1.0
        kz_mul = 0.88 if (disp.z < 0.0) else 1.15
        accel_x = ext_force.x - disp.x * (stiff * kx_mul) - vel.x * damp_eff
        accel_y = ext_force.y - disp.y * stiff - vel.y * damp_eff
        accel_z = ext_force.z - disp.z * (stiff * kz_mul) - vel.z * damp_eff

        vel.x = max(-2.5, min(2.5, vel.x + accel_x * sub_dt))
        vel.y = max(-2.5, min(2.5, vel.y + accel_y * sub_dt))
        vel.z = max(-2.5, min(2.5, vel.z + accel_z * sub_dt))

        disp.x = max(-0.035, min(0.035, disp.x + vel.x * sub_dt))
        disp.y = max(-0.035, min(0.035, disp.y + vel.y * sub_dt))
        disp.z = max(-0.035, min(0.035, disp.z + vel.z * sub_dt))

    b_st["disp"] = disp
    b_st["vel"] = vel
    v_scale = float(params.get("vertical_strength", 1.0)) if params else 1.0
    l_scale = float(params.get("lateral_strength", 1.0)) if params else 1.0
    return Vector((disp.x * l_scale, disp.y, disp.z * v_scale))
