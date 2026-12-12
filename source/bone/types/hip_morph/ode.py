"""
Hip Morph ('HIP_MORPH') - 블렌더 뷰포트 프리뷰 4-Substep ODE 적분기
"""

import math
from mathutils import Vector


def simulate_hip_ode(
    b_st, raw_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt, stiff, damp, inertia, idle, speed, params=None
):
    """힙 모핑 본(엉덩이) 전용 4-Substep ODE 물리 적분 (비선형 조직 경화 + 비압축 체적 보존 곡면 호)"""
    bone_vel = Vector((
        raw_vel.x,
        raw_vel.y - side_sign * yaw_rate * 0.45,
        raw_vel.z + side_sign * roll_rate * 0.35,
    ))
    bone_vel /= 1.0 + bone_vel.length * 0.65

    ext_force = Vector((
        (-bone_vel.x * 0.75 + side_sign * bone_vel.y * 0.20) * 8.5 * inertia,
        (-bone_vel.y * 0.08) * 8.5 * inertia,
        (-bone_vel.z * 0.85 + bone_vel.y * 0.55) * 8.5 * inertia,
    ))

    if idle > 0.001:
        sway_phase = t * (2.0 * speed) + idx * 1.570796
        ext_force.x += math.sin(sway_phase) * 0.35 * idle
        ext_force.z += math.cos(sway_phase) * 0.60 * idle

    disp = b_st["disp"]
    vel = b_st["vel"]

    stiff_base = stiff * 1.35
    damp_base = damp * 1.25
    stiff_y = stiff * 2.4
    damp_y = damp * 1.8

    for _ in range(4):
        nonlin = 1.0 + disp.length_squared * 2200.0
        accel_x = ext_force.x - disp.x * (stiff_base * nonlin) - vel.x * damp_base
        accel_y = ext_force.y - disp.y * (stiff_y * nonlin) - vel.y * damp_y
        accel_z = ext_force.z - disp.z * (stiff_base * nonlin) - vel.z * damp_base

        vel.x = max(-1.5, min(1.5, vel.x + accel_x * sub_dt))
        vel.y = max(-0.6, min(0.6, vel.y + accel_y * sub_dt))
        vel.z = max(-1.8, min(1.8, vel.z + accel_z * sub_dt))

        disp.x = max(-0.012, min(0.012, disp.x + vel.x * sub_dt))
        disp.y = max(-0.002, min(0.005, disp.y + vel.y * sub_dt))
        disp.z = max(-0.016, min(0.016, disp.z + vel.z * sub_dt))

    raw_len = disp.length
    sat_disp = disp.copy()
    if raw_len > 1e-5:
        max_hip_disp = 0.015
        sat_len = max_hip_disp * (raw_len / (raw_len + max_hip_disp * 0.85))
        sat_disp = disp * (sat_len / raw_len)

    arc_disp = Vector((
        sat_disp.x,
        max(0.0, sat_disp.y * 0.25) + abs(sat_disp.z) * 0.16 - sat_disp.z * 0.08,
        sat_disp.z,
    ))
    b_st["disp"] = disp
    b_st["vel"] = vel
    return arc_disp
