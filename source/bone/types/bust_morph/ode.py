"""
Bust Morph ('MORPH') - 블렌더 뷰포트 프리뷰 4-Substep ODE 적분기
"""

import math
from mathutils import Vector


def simulate_bust_ode(b_st, raw_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt, stiff, damp, inertia, idle, speed):
    """바스트 모핑 본(가슴) 전용 4-Substep ODE 물리 적분"""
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

    if idle > 0.001:
        breath_phase = t * (2.8 * speed) + idx * 0.785398
        ext_force.y += math.sin(breath_phase) * 1.5 * idle
        ext_force.z += math.cos(breath_phase) * 1.0 * idle

    disp = b_st["disp"]
    vel = b_st["vel"]

    for _ in range(4):
        accel = ext_force - disp * stiff - vel * damp

        vel.x = max(-2.5, min(2.5, vel.x + accel.x * sub_dt))
        vel.y = max(-2.5, min(2.5, vel.y + accel.y * sub_dt))
        vel.z = max(-2.5, min(2.5, vel.z + accel.z * sub_dt))

        disp.x = max(-0.035, min(0.035, disp.x + vel.x * sub_dt))
        disp.y = max(-0.035, min(0.035, disp.y + vel.y * sub_dt))
        disp.z = max(-0.035, min(0.035, disp.z + vel.z * sub_dt))

    b_st["disp"] = disp
    b_st["vel"] = vel
    return disp
