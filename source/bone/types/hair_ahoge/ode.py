"""
Hair Ahoge ('HAIR_AHOGE') - 블렌더 뷰포트 프리뷰 바보털/안테나 ODE 적분기
인게임 HLSL(SimulateHairAhoge, ApplyDisp_HairAhoge)과 100% 동일한 수식을 적용합니다.
"""

import math
from mathutils import Vector


def simulate_ahoge_ode(
    b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
    stiff, damp, inertia, idle, speed, hair_part='AHOGE', chain_segments=2, stiffness=0.65,
    hair_tension=None, hair_drag=None, hair_inertia=None, hair_wind=None, hair_whip=1.15, gravity_factor=0.0
):
    """바보털 본 뷰포트 프리뷰 고탄성 안테나 줄기 + 통통 튀는 끝단 ODE 적분"""
    n_segs = min(8, max(1, int(chain_segments)))
    tension_val = max(0.2, float(hair_tension if hair_tension is not None else speed))
    drag_val = max(0.1, float(hair_drag if hair_drag is not None else 0.42))
    inertia_val = max(0.0, float(hair_inertia if hair_inertia is not None else inertia))
    wind_val = max(0.0, float(hair_wind if hair_wind is not None else idle))
    whip_val = max(0.0, float(hair_whip))
    stiff_c = max(0.0, min(1.0, float(stiffness)))

    omega_chain = (7.5 * tension_val) * (0.80 + 0.50 * stiff_c)
    eff_stiff = omega_chain * omega_chain
    drag_1 = 2.0 * omega_chain * (0.70 * drag_val)

    k_1 = eff_stiff * 4.50
    k_2 = eff_stiff * 2.60
    k_3 = eff_stiff * 1.45
    damp_k = max(6.0, drag_1 * 1.40)
    whip_boost = 1.0 + 0.30 * whip_val

    rot_vx = anim_vel.x * 0.60 + yaw_rate * 0.30
    rot_vy = anim_vel.y * 0.60 - side_sign * yaw_rate * 0.25
    rot_vz = anim_vel.z * 0.50 + side_sign * roll_rate * 0.20

    raw_vel = Vector((rot_vx, rot_vy, rot_vz))
    sv = raw_vel / (1.0 + raw_vel.length * 0.35)

    d1 = b_st.setdefault("disp", Vector((0.0, 0.0, 0.0)))
    v1 = b_st.setdefault("vel", Vector((0.0, 0.0, 0.0)))
    d2 = b_st.setdefault("tip_disp", Vector((0.0, 0.0, 0.0)))
    v2 = b_st.setdefault("tip_vel", Vector((0.0, 0.0, 0.0)))
    d3 = b_st.setdefault("d3", Vector((0.0, 0.0, 0.0)))
    v3 = b_st.setdefault("v3", Vector((0.0, 0.0, 0.0)))

    default_phase = 0.0 if side_sign >= 0.0 else 1.7
    wave_phase = float(b_st.get("wave_phase", default_phase))

    dt_full = sub_dt * 4.0
    wave_phase = (wave_phase + dt_full * tension_val * 2.20) % 628.3185
    wind_amp = 0.025 * wind_val

    f_wind = Vector((math.sin(wave_phase) * 0.75, math.cos(wave_phase * 1.15) * 0.55, math.sin(wave_phase * 1.6) * 0.30)) * wind_amp
    inertia_t = Vector((-sv.x * 0.60, -sv.y * 0.60, -sv.z * 0.50)) * (6.5 * inertia_val)

    for _ in range(4):
        a1 = inertia_t * 0.65 + f_wind * 0.45 - d1 * k_1 - v1 * damp_k
        v1.x = max(-3.5, min(3.5, v1.x + a1.x * sub_dt))
        v1.y = max(-3.5, min(3.5, v1.y + a1.y * sub_dt))
        v1.z = max(-3.5, min(3.5, v1.z + a1.z * sub_dt))
        d1.x = max(-0.150, min(0.150, d1.x + v1.x * sub_dt))
        d1.y = max(-0.150, min(0.150, d1.y + v1.y * sub_dt))
        d1.z = max(-0.150, min(0.150, d1.z + v1.z * sub_dt))

        a2 = inertia_t * (0.95 * whip_boost) + f_wind * 0.85 + (d1 - d2) * k_2 - v2 * damp_k
        v2.x = max(-4.5, min(4.5, v2.x + a2.x * sub_dt))
        v2.y = max(-4.5, min(4.5, v2.y + a2.y * sub_dt))
        v2.z = max(-4.5, min(4.5, v2.z + a2.z * sub_dt))
        d2.x = max(-0.250, min(0.250, d2.x + v2.x * sub_dt))
        d2.y = max(-0.250, min(0.250, d2.y + v2.y * sub_dt))
        d2.z = max(-0.250, min(0.250, d2.z + v2.z * sub_dt))

        a3 = inertia_t * (1.30 * whip_boost) + f_wind * 1.25 + (d2 - d3) * k_3 - v3 * damp_k
        v3.x = max(-5.5, min(5.5, v3.x + a3.x * sub_dt))
        v3.y = max(-5.5, min(5.5, v3.y + a3.y * sub_dt))
        v3.z = max(-5.5, min(5.5, v3.z + a3.z * sub_dt))
        d3.x = max(-0.350, min(0.350, d3.x + v3.x * sub_dt))
        d3.y = max(-0.350, min(0.350, d3.y + v3.y * sub_dt))
        d3.z = max(-0.350, min(0.350, d3.z + v3.z * sub_dt))

    b_st["disp"] = d1
    b_st["vel"] = v1
    b_st["tip_disp"] = d2
    b_st["tip_vel"] = v2
    b_st["d3"] = d3
    b_st["v3"] = v3
    b_st["wave_phase"] = wave_phase
    return d1


def eval_ahoge_vertex_disp(
    u_raw, b_st, hair_part='AHOGE', chain_segments=2, strength=1.0,
    hair_whip=1.15, hair_wave=0.55, hair_root_pin=0.30, stiffness=0.65, gravity_factor=0.0,
    right_vec=None, fwd_vec=None, up_vec=None
):
    """C1 연속 스무스스텝 바보털 정점 변위 계산 (인게임 HLSL ApplyDisp_HairAhoge와 100% 수식 일치)"""
    u_c = max(0.0, min(1.0, float(u_raw)))
    if u_c <= 1e-4:
        return Vector((0.0, 0.0, 0.0))

    disp_1 = b_st.get("disp", Vector((0.0, 0.0, 0.0)))
    disp_2 = b_st.get("tip_disp", disp_1)
    disp_3 = b_st.get("d3", disp_2)

    r_pin = max(0.0, min(0.65, float(hair_root_pin)))
    u = max(0.0, min(1.0, (u_c - r_pin) / max(0.05, 1.0 - r_pin))) if r_pin > 0.001 else u_c

    whip_gain = max(0.2, min(1.8, float(hair_whip)))
    d_stage3 = disp_3 * (0.85 + 0.30 * whip_gain)

    # C1 연속 구분적 스무스스텝(Smoothstep) 체인 보간
    if u <= 0.333333:
        t = u * 3.0
        s = t * t * (3.0 - 2.0 * t)
        d_blend = disp_1 * s
    elif u <= 0.666667:
        t = (u - 0.333333) * 3.0
        s = t * t * (3.0 - 2.0 * t)
        d_blend = disp_1.lerp(disp_2, s)
    else:
        t = (u - 0.666667) * 3.0
        s = t * t * (3.0 - 2.0 * t)
        d_blend = disp_2.lerp(d_stage3, s)

    st = float(strength)
    return d_blend * st
