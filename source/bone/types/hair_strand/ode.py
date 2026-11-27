"""
Hair Strand ('HAIR_STRAND') - 블렌더 뷰포트 프리뷰 갈래형 체인 ODE 적분기
[A+C 융합] 인게임 HLSL(SimulateHairStrand, ApplyDisp_HairStrand)과 100% 동일한 수치 적분 및 아케이드 물리 적용
"""

import math
from mathutils import Vector


def simulate_hair_ode(
    b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
    stiff, damp, inertia, idle, speed, hair_part='BACK', chain_segments=3, stiffness=0.35,
    hair_tension=None, hair_drag=None, hair_inertia=None, hair_wind=None, hair_whip=0.90, gravity_factor=0.0,
    rest_root=None, rest_tip=None
):
    """
    갈래형 헤어 본 뷰포트 프리뷰 PBD 체인 ODE 적분기
    인게임 HLSL(SimulateHairStrand)과 100% 동일한 수치 적분 및 날개/양력/바운스 아케이드 물리를 적용합니다.
    """
    R0 = Vector(rest_root) if rest_root is not None else Vector((0.12 * side_sign, 0.10, 1.50))
    R3 = Vector(rest_tip) if rest_tip is not None else Vector((0.25 * side_sign, 0.35, 0.45))
    chain_len = (R3 - R0).length
    if chain_len < 0.10:
        chain_len = 0.90
    L1 = chain_len * 0.333
    L2 = chain_len * 0.333
    L3 = chain_len * 0.334

    d1 = b_st.setdefault("disp", Vector((0.0, 0.0, 0.0)))
    v1 = b_st.setdefault("vel", Vector((0.0, 0.0, 0.0)))
    d2 = b_st.setdefault("tip_disp", Vector((0.0, 0.0, 0.0)))
    v2 = b_st.setdefault("tip_vel", Vector((0.0, 0.0, 0.0)))
    d3 = b_st.setdefault("d3", Vector((0.0, 0.0, 0.0)))
    v3 = b_st.setdefault("v3", Vector((0.0, 0.0, 0.0)))

    speed_val = max(0.4, float(hair_tension if hair_tension is not None else speed))
    wind_val = max(0.3, float(hair_wind if hair_wind is not None else idle))
    ine_val = max(0.4, float(hair_inertia if hair_inertia is not None else inertia))

    side = float(side_sign)

    # 1. 날개형 기본 실루엣 (Wing Silhouette)
    f_wing1 = Vector((side * 0.06, 0.015, 0.015)) * wind_val
    f_wing2 = Vector((side * 0.14, 0.035, 0.035)) * wind_val
    f_wing3 = Vector((side * 0.24, 0.060, 0.060)) * wind_val

    # 2. 이동 속도 및 공기역학 양력 (Lift & Drag)
    s = 0.0
    v_dir = Vector((0.0, 1.0, 0.0))
    if anim_vel is not None and anim_vel.length > 1e-4:
        s = min(1.0, anim_vel.length * 1.8)
        v_dir = -anim_vel.normalized()

    f_trail = v_dir * (s * 0.35 * ine_val)
    f_trail.y = max(0.0, f_trail.y)

    lift_power = (s * s) * 0.22 * ine_val
    f_lift = Vector((0.0, 0.0, lift_power))
    f_spread = Vector((side * (s * 0.10), 0.0, 0.0))
    f_aero = f_trail + f_lift + f_spread

    # 3. 노면 진동 바운스 (주행 시 5~6Hz 공진)
    bounce_wave = math.sin(t * 36.0) * (s * 0.035) if s > 0.05 else 0.0
    f_bounce = Vector((0.0, 0.0, bounce_wave))

    # 4. 회전 원심력 (Roll/Yaw rate)
    f_turn = Vector((-float(yaw_rate or 0.0) * 0.15, 0.0, 0.0))

    # 5. 펄럭임 파동 (Flapping wave)
    wave_freq = (2.2 + s * 2.5) * speed_val
    t_flapp = t * wave_freq
    p1 = t_flapp + side * 0.50
    p2 = p1 - 0.90
    p3 = p1 - 1.80

    flapp_amp = (0.012 + s * 0.028) * wind_val
    flapp1 = Vector((math.sin(p1) * 0.40, math.cos(p1 * 0.80) * 0.50, math.sin(p1 * 1.20) * 0.30)) * flapp_amp
    flapp2 = Vector((math.sin(p2) * 0.80, math.cos(p2 * 0.80) * 1.00, math.sin(p2 * 1.20) * 0.60)) * flapp_amp
    flapp3 = Vector((math.sin(p3) * 1.40, math.cos(p3 * 0.80) * 1.60, math.sin(p3 * 1.20) * 1.00)) * flapp_amp

    # 6. 각 마디별 목표 변위
    target_disp1 = f_wing1 + f_aero * 0.25 + f_bounce * 0.25 + flapp1 + f_turn * 0.25
    target_disp2 = f_wing2 + f_aero * 0.65 + f_bounce * 0.65 + flapp2 + f_turn * 0.65
    target_disp3 = f_wing3 + f_aero * 1.20 + f_bounce * 1.35 + flapp3 + f_turn * 1.00

    # 7. 구면 호(Arc) 곡률 보정
    h1 = math.sqrt(target_disp1.x * target_disp1.x + target_disp1.y * target_disp1.y)
    h2 = math.sqrt(target_disp2.x * target_disp2.x + target_disp2.y * target_disp2.y)
    h3 = math.sqrt(target_disp3.x * target_disp3.x + target_disp3.y * target_disp3.y)

    target_disp1.z += (h1 * h1) / (2.0 * max(0.20, L1))
    target_disp2.z += (h2 * h2) / (2.0 * max(0.40, L1 + L2))
    target_disp3.z += (h3 * h3) / (2.0 * max(0.60, chain_len))

    # 8. 2차 스프링-감쇠 물리 적분
    omega = 12.0
    k_spring = omega * omega
    c_damp = 2.0 * omega * 0.65

    for _ in range(4):
        bend2 = d2 - d1
        bend3 = d3 - d2

        a1 = (target_disp1 - d1) * k_spring + bend2 * (k_spring * 0.35) - v1 * c_damp
        a2 = (target_disp2 - d2) * k_spring - bend2 * (k_spring * 0.35) + bend3 * (k_spring * 0.35) - v2 * c_damp
        a3 = (target_disp3 - d3) * k_spring - bend3 * (k_spring * 0.35) - v3 * c_damp

        v1 += a1 * sub_dt
        v2 += a2 * sub_dt
        v3 += a3 * sub_dt

        d1 += v1 * sub_dt
        d2 += v2 * sub_dt
        d3 += v3 * sub_dt

        max_d1 = L1 * 0.75
        max_d2 = (L1 + L2) * 0.85
        max_d3 = chain_len * 0.95

        len1 = d1.length
        if len1 > max_d1 and len1 > 1e-5:
            d1 = (d1 / len1) * max_d1
        len2 = d2.length
        if len2 > max_d2 and len2 > 1e-5:
            d2 = (d2 / len2) * max_d2
        len3 = d3.length
        if len3 > max_d3 and len3 > 1e-5:
            d3 = (d3 / len3) * max_d3

    b_st["disp"] = d1
    b_st["vel"] = v1
    b_st["tip_disp"] = d2
    b_st["tip_vel"] = v2
    b_st["d3"] = d3
    b_st["v3"] = v3

    return Vector(d1)


def eval_hair_chain_vertex_disp(
    u_raw: float,
    b_st: dict,
    hair_part='BACK',
    chain_segments=3,
    strength=1.0,
    hair_whip=0.90,
    hair_wave=0.65,
    hair_root_pin=0.08,
    stiffness=0.35,
    gravity_factor=0.0,
    right_vec=None,
    fwd_vec=None,
    up_vec=None,
    **kwargs
):
    """
    버텍스 단위의 스키닝 변위 평가 (Smoothstep C1 보간)
    인게임 HLSL(ApplyDisp_HairStrand)과 100% 동일
    """
    disp_1 = b_st.get("disp", Vector((0.0, 0.0, 0.0)))
    disp_2 = b_st.get("tip_disp", Vector((0.0, 0.0, 0.0)))
    disp_3 = b_st.get("d3", Vector((0.0, 0.0, 0.0)))

    u = max(0.0, min(1.0, float(u_raw)))

    if u <= 0.333333:
        t = u * 3.0
        s = t * t * (3.0 - 2.0 * t)
        d_local = disp_1 * s
    elif u <= 0.666667:
        t = (u - 0.333333) * 3.0
        s = t * t * (3.0 - 2.0 * t)
        d_local = disp_1.lerp(disp_2, s)
    else:
        t = (u - 0.666667) * 3.0
        s = t * t * (3.0 - 2.0 * t)
        d_local = disp_2.lerp(disp_3, s)

    if right_vec is not None and fwd_vec is not None and up_vec is not None:
        return right_vec * d_local.x + fwd_vec * d_local.y + up_vec * d_local.z
    return d_local


def simulate_strand_nodes(state, points, world_velocity, time, dt, config, head_turn=(0., 0., 0.), *, wide=False):
    """Integrate one spring per authored node using the same coefficients as HLSL."""
    import numpy as np

    def limit(vector, limit_length):
        return vector * min(1.0, limit_length / max(float(np.linalg.norm(vector)), 1e-8))

    edges = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(edges, axis=1)
    axes = edges / segment_lengths[:, None]
    lengths = np.cumsum(segment_lengths)
    input_velocity = limit(np.asarray(world_velocity, dtype=np.float64), 8.0)
    previous = state.get("filtered_chain_velocity", input_velocity)
    filtered = previous + (input_velocity - previous) * (1.0 - math.exp(-14.0 * dt))
    acceleration = limit((filtered - previous) / dt, 18.0)
    state["filtered_chain_velocity"] = filtered
    speed = np.linalg.norm(filtered)
    movement = float(np.clip((speed - 0.15) / (3.5 - 0.15), 0.0, 1.0))
    movement = movement * movement * (3.0 - 2.0 * movement)
    up = np.array((0.0, 0.0, 1.0))
    airflow = -filtered / (1.0 + speed / 3.5)
    wind = (airflow * 0.72 + up * (1.6 * movement)) * config["inertia"]
    if not wide:
        air_time = time % 12.5
        lateral = points[0, 0]
        pressure = sum(
            math.sin(air_time * (math.tau / 12.5) * (k * k + 4.0) + k * (1.7 + 4.0 * lateral)) / (k + 1.0)
            for k in range(1, 4)
        )
        wind += (up * 3.3 + airflow * 0.43) * (pressure * movement * config["idle"])
    fresh = "chain_angles" not in state
    angles = state.setdefault("chain_angles", np.zeros_like(edges))
    angular_velocities = state.setdefault("chain_angular_velocities", np.zeros_like(edges))
    if not fresh:
        turn = limit(np.asarray(head_turn, dtype=np.float64), 0.35) * min(1.0, config["inertia"])
        depth = lengths / lengths[-1]
        share = segment_lengths / lengths[-1]
        bend_turn = turn - axes * (axes @ turn)[:, None]
        angles -= bend_turn * (share * depth * 1.65)[:, None]
    authored_omega = max(1.0, math.sqrt(config["stiff_k"]))
    base = np.clip(authored_omega * 1.65, 7.0, 22.0)
    damping = np.clip(config["damp_c"] / (2.0 * authored_omega), 0.52, 1.15)
    inertia = config["inertia"]
    sub_dt = dt * 0.25
    for _ in range(4):
        for index in range(len(lengths) - 1, -1, -1):
            u = lengths[index] / lengths[-1]
            share = segment_lengths[index] / lengths[-1]
            omega = np.clip(base * (1.22 - 0.72 * u), 3.0, 22.0)
            parent = angles[index - 1] if index else np.zeros(3)
            axis = axes[index]
            idle = np.array((math.sin(time * 3.2 - u * 2.5), -math.cos(time * 2.1 - u * 2.5), 0.0))
            bend = np.cross(axis, wind + idle * (0.04 * config["idle"]))
            midpoint = u - 0.5 * share
            phase = time * 12.0 - midpoint * 4.8 + points[0, 0] * 2.0
            pitch_axis = np.cross(axis, up)
            pitch_axis /= max(np.linalg.norm(pitch_axis), 0.45)
            wave = math.sin(phase) + 0.28 * math.sin(phase * 2.0 + 0.6)
            wave_angle = min(0.40, 4.8 * share * movement * config["idle"] * (0.8 + 2.2 * midpoint)) if wide else 0.0
            target = (bend * (0.40 * share) + pitch_axis * (wave * wave_angle)
                      + (parent - axis * np.dot(parent, axis)) * 0.24)
            torque = np.cross(axis, -acceleration) * inertia * share * 0.85
            force = (target - angles[index]) * omega ** 2 - angular_velocities[index] * (2.0 * omega * damping) + torque
            angular_velocities[index] = limit(angular_velocities[index] + force * sub_dt, 4.0)
            predicted = angles[index] + angular_velocities[index] * sub_dt
            max_angle = min(0.44, share * 1.8)
            angles[index] = limit(predicted, max_angle)
            magnitude = np.linalg.norm(predicted)
            if magnitude > max_angle:
                outward = predicted / magnitude
                angular_velocities[index] -= outward * max(0.0, np.dot(outward, angular_velocities[index]))
    return Vector((0.0, 0.0, 0.0))
