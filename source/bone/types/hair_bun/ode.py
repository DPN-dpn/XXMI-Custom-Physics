"""
Hair Bun ('HAIR_BUN') - 블렌더 뷰포트 프리뷰 탄성 덩어리 ODE 적분기
"""

import math
from mathutils import Vector


def simulate_bun_ode(b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt, stiff, damp, inertia, idle, speed):
    bone_vel = Vector((
        anim_vel.x,
        anim_vel.y - side_sign * yaw_rate * 0.45,
        anim_vel.z + side_sign * roll_rate * 0.35,
    ))
    ext_force = Vector((
        -bone_vel.x * 11.0 * inertia,
        -bone_vel.y * 11.0 * inertia,
        -bone_vel.z * 11.0 * inertia,
    ))
    if idle > 0.001:
        phase = t * (3.2 * speed) + idx * 1.15
        ext_force.x += math.sin(phase) * 0.45 * idle
        ext_force.z += math.cos(phase * 1.1) * 0.65 * idle

    disp = b_st["disp"]
    vel = b_st["vel"]
    bun_stiff = stiff * 1.45
    bun_damp = damp * 1.15
    for _ in range(4):
        accel = ext_force - disp * bun_stiff - vel * bun_damp
        vel.x = max(-2.5, min(2.5, vel.x + accel.x * sub_dt))
        vel.y = max(-2.5, min(2.5, vel.y + accel.y * sub_dt))
        vel.z = max(-2.5, min(2.5, vel.z + accel.z * sub_dt))
        disp.x = max(-0.028, min(0.028, disp.x + vel.x * sub_dt))
        disp.y = max(-0.028, min(0.028, disp.y + vel.y * sub_dt))
        disp.z = max(-0.028, min(0.028, disp.z + vel.z * sub_dt))
    b_st["disp"] = disp
    b_st["vel"] = vel
    return disp
