"""
Hair Sheet ('HAIR_SHEET') - 블렌더 뷰포트 프리뷰 와이드 헤어 커튼 ODE 적분기
인게임 HLSL(SimulateHairSheet, ApplyDisp_HairSheet)과 100% 동일한 수치 적분 및 길이 불변(Inextensible) 제약을 적용합니다.
"""

import math
from mathutils import Vector


def simulate_sheet_ode(
    b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
    stiff, damp, inertia, idle, speed, hair_part='BACK', chain_segments=3, stiffness=0.35,
    hair_tension=None, hair_drag=None, hair_inertia=None, hair_wind=None, hair_whip=0.65, gravity_factor=0.0,
    rest_root=None, rest_tip=None
):
    """와이드 헤어 본 뷰포트 프리뷰 줄별 위상차 커튼 웨이브 + PBD 체인 ODE 적분"""
    n_segs = min(8, max(1, int(chain_segments)))
    tension_val = max(0.2, float(hair_tension if hair_tension is not None else speed))
    drag_val = max(0.1, float(hair_drag if hair_drag is not None else 0.65))
    inertia_val = max(0.0, float(hair_inertia if hair_inertia is not None else inertia))
    wind_val = max(0.0, float(hair_wind if hair_wind is not None else idle))
    whip_val = max(0.3, min(1.8, float(hair_whip)))
    stiff_c = max(0.0, min(1.0, float(stiffness)))

    # Rest 체인 기하 좌표
    R0 = Vector(rest_root) if rest_root is not None else Vector((0.10 * side_sign, 0.10, 1.50))
    R3 = Vector(rest_tip) if rest_tip is not None else Vector((0.20 * side_sign, 0.30, 0.50))
    chain_vec = R3 - R0
    total_len = chain_vec.length
    if total_len < 0.05:
        total_len = 0.80
    seg_len = total_len / 3.0
    dir_rest = chain_vec.normalized() if chain_vec.length > 1e-4 else Vector((0.0, 0.0, -1.0))

    R1 = R0 + dir_rest * seg_len
    R2 = R0 + dir_rest * (seg_len * 2.0)

    seg_len_factor = max(1.0, float(n_segs) / 3.0) ** 0.30
    omega_chain = (4.8 * tension_val / seg_len_factor) * (0.80 + 0.35 * stiff_c)
    eff_stiff = omega_chain * omega_chain
    drag_1 = 2.0 * omega_chain * (0.75 * drag_val)

    k_1 = eff_stiff * 1.50
    k_2 = eff_stiff * 1.00
    k_3 = eff_stiff * 0.70
    damp_k = max(5.0, drag_1 * 1.20)

    rot_vx = anim_vel.x * 0.45 + yaw_rate * 0.25
    rot_vy = anim_vel.y * 0.70 - side_sign * yaw_rate * 0.20
    rot_vz = anim_vel.z * 0.30 + side_sign * roll_rate * 0.15

    raw_vel = Vector((rot_vx, rot_vy, rot_vz))
    sv = raw_vel / (1.0 + raw_vel.length * 0.35)

    d1 = b_st.setdefault("disp", Vector((0.0, 0.0, 0.0)))
    v1 = b_st.setdefault("vel", Vector((0.0, 0.0, 0.0)))
    d2 = b_st.setdefault("tip_disp", Vector((0.0, 0.0, 0.0)))
    v2 = b_st.setdefault("tip_vel", Vector((0.0, 0.0, 0.0)))
    d3 = b_st.setdefault("d3", Vector((0.0, 0.0, 0.0)))
    v3 = b_st.setdefault("v3", Vector((0.0, 0.0, 0.0)))

    col_shift = float(idx) * 0.85
    default_phase = (0.0 if side_sign >= 0.0 else 1.7) + col_shift
    wave_phase = float(b_st.get("wave_phase", default_phase))

    dt_full = sub_dt * 4.0
    wave_phase = (wave_phase + dt_full * tension_val * 1.40) % 628.3185
    wind_amp = 0.018 * wind_val

    ph1 = wave_phase
    ph2 = wave_phase - 0.90
    ph3 = wave_phase - 1.80

    f_wind1 = Vector((math.sin(ph1) * 0.45, math.cos(ph1 * 0.90) * 0.35, 0.0)) * wind_amp
    f_wind2 = Vector((math.sin(ph2) * 0.65, math.cos(ph2 * 0.90) * 0.45, 0.0)) * wind_amp
    f_wind3 = Vector((math.sin(ph3) * 0.85, math.cos(ph3 * 0.90) * 0.55, 0.0)) * wind_amp

    inertia_t = Vector((-sv.x * 0.45, -sv.y * 0.70, -sv.z * 0.30)) * (5.5 * inertia_val)
    f_gravity = Vector((0.0, 0.0, -3.5 * max(0.5, gravity_factor + 0.85)))

    P1 = R1 + d1
    P2 = R2 + d2
    P3 = R3 + d3

    for _ in range(4):
        P1_old = Vector(P1)
        P2_old = Vector(P2)
        P3_old = Vector(P3)

        T1 = R1
        d01_c = P1 - R0
        dir01_c = d01_c.normalized() if d01_c.length > 1e-4 else dir_rest
        T2 = P1 + (dir_rest.lerp(dir01_c, 0.45)).normalized() * seg_len

        d12_c = P2 - P1
        dir12_c = d12_c.normalized() if d12_c.length > 1e-4 else dir01_c
        T3 = P2 + (dir_rest.lerp(dir12_c, 0.50)).normalized() * seg_len

        a1 = inertia_t * 0.65 + f_gravity + f_wind1 * 0.50 + (T1 - P1) * k_1 - v1 * damp_k
        a2 = inertia_t * (0.85 * whip_val) + f_gravity + f_wind2 * 0.75 + (T2 - P2) * k_2 - v2 * damp_k
        a3 = inertia_t * (1.10 * whip_val) + f_gravity + f_wind3 * 1.00 + (T3 - P3) * k_3 - v3 * damp_k

        v1 += a1 * sub_dt
        v2 += a2 * sub_dt
        v3 += a3 * sub_dt

        v1 = Vector((max(-4.0, min(4.0, v1.x)), max(-4.0, min(4.0, v1.y)), max(-4.0, min(4.0, v1.z))))
        v2 = Vector((max(-5.0, min(5.0, v2.x)), max(-5.0, min(5.0, v2.y)), max(-5.0, min(5.0, v2.z))))
        v3 = Vector((max(-6.0, min(6.0, v3.x)), max(-6.0, min(6.0, v3.y)), max(-6.0, min(6.0, v3.z))))

        P1 += v1 * sub_dt
        P2 += v2 * sub_dt
        P3 += v3 * sub_dt

        # PBD 국소 상대 각도 제약 & 세그먼트 길이 불변 제약
        d01 = P1 - R0
        dir01 = d01.normalized() if d01.length > 1e-5 else dir_rest
        if dir01.dot(dir_rest) < 0.55:
            dir01 = (dir01.lerp(dir_rest, 0.40)).normalized()
        P1 = R0 + dir01 * seg_len

        d12 = P2 - P1
        dir12 = d12.normalized() if d12.length > 1e-5 else dir01
        if dir12.dot(dir01) < 0.55:
            dir12 = (dir12.lerp(dir01, 0.40)).normalized()
        P2 = P1 + dir12 * seg_len

        d23 = P3 - P2
        dir23 = d23.normalized() if d23.length > 1e-5 else dir12
        if dir23.dot(dir12) < 0.55:
            dir23 = (dir23.lerp(dir12, 0.40)).normalized()
        P3 = P2 + dir23 * seg_len

        inv_dt = 1.0 / max(1e-4, sub_dt)
        v1 = (P1 - P1_old) * inv_dt
        v2 = (P2 - P2_old) * inv_dt
        v3 = (P3 - P3_old) * inv_dt

    d1 = P1 - R1
    d2 = P2 - R2
    d3 = P3 - R3

    b_st["disp"] = d1
    b_st["vel"] = v1
    b_st["tip_disp"] = d2
    b_st["tip_vel"] = v2
    b_st["d3"] = d3
    b_st["v3"] = v3
    b_st["wave_phase"] = wave_phase
    return d1


def eval_sheet_vertex_disp(
    u_raw, b_st, hair_part='BACK', chain_segments=3, strength=1.0,
    hair_whip=0.65, hair_wave=0.45, hair_root_pin=0.08, stiffness=0.35, gravity_factor=0.0,
    right_vec=None, fwd_vec=None, up_vec=None
):
    """C1 연속 스무스스텝 와이드 헤어 정점 변위 계산 (인게임 HLSL ApplyDisp_HairSheet와 100% 수식 일치)"""
    u_c = max(0.0, min(1.0, float(u_raw)))
    if u_c <= 1e-4:
        return Vector((0.0, 0.0, 0.0))

    disp_1 = b_st.get("disp", Vector((0.0, 0.0, 0.0)))
    disp_2 = b_st.get("tip_disp", disp_1)
    disp_3 = b_st.get("d3", disp_2)

    r_pin = max(0.0, min(0.65, float(hair_root_pin)))
    u = max(0.0, min(1.0, (u_c - r_pin) / max(0.05, 1.0 - r_pin))) if r_pin > 0.001 else u_c

    whip_gain = max(0.2, min(1.8, float(hair_whip)))
    d_stage3 = disp_3 * (0.85 + 0.25 * whip_gain)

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
