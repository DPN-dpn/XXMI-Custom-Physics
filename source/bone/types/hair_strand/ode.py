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


def simulate_strand_nodes(state, points, world_velocity, time, dt, config, head_turn=(0., 0., 0.), *, wide=False, colliders=None, capsules=None):
    """Root-centered XPBD hair chain solver matching HLSL SimulateStrandNodes."""
    import numpy as np
    from ....core.root_rotation import quaternion_product, rotate_vectors

    def limit(vector, limit_length):
        norm = float(np.linalg.norm(vector))
        return vector * min(1.0, limit_length / max(norm, 1e-8))

    def from_to_quat(a, b):
        d = float(np.dot(a, b))
        if d < -0.9999:
            ortho = np.array((1.0, 0.0, 0.0)) if abs(a[0]) < 0.9 else np.array((0.0, 1.0, 0.0))
            axis = np.cross(a, ortho)
            axis /= max(float(np.linalg.norm(axis)), 1e-8)
            return np.array((axis[0], axis[1], axis[2], 0.0), dtype=np.float64)
        q = np.r_[np.cross(a, b), 1.0 + d]
        return q / max(float(np.linalg.norm(q)), 1e-8)

    def clamp_cone(direction, ref_dir, max_angle):
        cos_max = math.cos(max_angle)
        c = float(np.dot(direction, ref_dir))
        if c >= cos_max:
            return direction
        perp = direction - ref_dir * c
        perp_len = float(np.linalg.norm(perp))
        if perp_len < 1e-6:
            return ref_dir
        out = ref_dir * cos_max + (perp / perp_len) * math.sin(max_angle)
        return out / max(float(np.linalg.norm(out)), 1e-8)

    def log_angle(q):
        if q[3] < 0.0:
            q = -q
        r = float(np.linalg.norm(q[:3]))
        if r < 1e-6:
            return q[:3] * 2.0
        return q[:3] * (2.0 * math.atan2(r, float(q[3])) / r)

    rest = np.asarray(points, dtype=np.float64)
    edges = np.diff(rest, axis=0)
    count = len(edges)
    if count == 0:
        return Vector((0.0, 0.0, 0.0))

    seg_lens = np.maximum(np.linalg.norm(edges, axis=1), 1e-5)
    rest_axes = edges / seg_lens[:, None]
    arc_lens = np.cumsum(seg_lens)
    total_len = float(arc_lens[-1])
    world_up = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    world_rest_pos = np.zeros((count + 1, 3), dtype=np.float64)
    for i in range(count):
        world_rest_pos[i + 1] = world_rest_pos[i] + rest_axes[i] * seg_lens[i]

    fresh = "xpbd_pos" not in state or len(state["xpbd_pos"]) != count + 1
    if fresh:
        P = world_rest_pos.copy()
        V = np.zeros((count + 1, 3), dtype=np.float64)
        state["xpbd_pos"] = P
        state["xpbd_vel"] = V
    else:
        P = state["xpbd_pos"]
        V = state["xpbd_vel"]

    vel_in = limit(np.asarray(world_velocity, dtype=np.float64), 22.0)
    prev_vel = vel_in if fresh else state.get("filtered_chain_velocity", vel_in)
    filt_vel = prev_vel + (vel_in - prev_vel) * (1.0 - math.exp(-10.0 * dt))
    accel_root = limit((filt_vel - prev_vel) / max(dt, 1e-4), 32.0)
    state["filtered_chain_velocity"] = filt_vel

    inertia_scale = float(np.clip(config.get("inertia", 1.0), 0.0, 2.5))
    wind_scale = float(np.clip(config.get("idle", 0.35), 0.0, 2.5))
    swing_gain = float(np.clip(config.get("strength", 1.0), 0.0, 2.5))
    authored_omega = max(1.0, math.sqrt(float(config.get("stiff_k", 36.0))))
    damp_param = float(np.clip(float(config.get("damp_c", 8.0)) / (2.0 * authored_omega), 0.12, 2.0))
    gravity_accel = float(np.clip(config.get("gravity", 0.35), 0.0, 2.5)) * 5.5

    omega_base = float(np.clip(authored_omega * 1.60, 4.5, 18.0))
    damp_ratio = float(np.clip(damp_param * 0.95, 0.45, 1.35))
    run_aero_base = 0.45
    fall_drag_coeff = float(np.clip(damp_param * 0.90, 0.22, 1.8))
    root_seed = float(np.dot(rest[0], np.array((7.3, 5.1, 3.7))))

    raw_spin = np.zeros(3, dtype=np.float64)
    if not fresh:
        turn = limit(np.asarray(head_turn, dtype=np.float64), 0.35) * min(1.0, inertia_scale)
        raw_spin = limit(turn / max(dt, 1e-4), 16.0)
        for i in range(count):
            V[i + 1] -= np.cross(raw_spin, P[i + 1]) * 0.35

    root_colliders = []
    if colliders:
        root_origin = rest[0]
        for cx, cy, cz, radius in colliders[:12]:
            r_val = float(radius)
            if r_val > 1e-5:
                root_colliders.append((
                    np.array((float(cx), float(cy), float(cz)), dtype=np.float64) - root_origin,
                    r_val,
                ))

    root_capsules = []
    if capsules:
        from ....collider.data import project_point_outside_capsule
        root_origin = rest[0]
        for _, c_start, c_end, c_rad in capsules[:8]:
            r_val = float(c_rad)
            if r_val > 1e-5:
                root_capsules.append((
                    np.asarray(c_start, dtype=np.float64) - root_origin,
                    np.asarray(c_end, dtype=np.float64) - root_origin,
                    r_val,
                ))

    substeps = 6
    h = dt / float(substeps)
    inv_h = 1.0 / max(h, 1e-5)

    for _ in range(substeps):
        P_old = P.copy()

        target_dirs = np.empty((count, 3), dtype=np.float64)
        local_rests = np.empty((count, 3), dtype=np.float64)
        prev_seg_dir = rest_axes[0]
        for i in range(count):
            if i == 0:
                local_rests[i] = rest_axes[0]
                target_dirs[i] = rest_axes[0]
            else:
                parent_delta = from_to_quat(rest_axes[i - 1], prev_seg_dir)
                local_rest = rotate_vectors(rest_axes[i], parent_delta)
                local_rests[i] = local_rest
                blended = local_rest * 0.65 + rest_axes[i] * 0.35
                target_dirs[i] = blended / max(float(np.linalg.norm(blended)), 1e-8)
            seg_vec = P[i + 1] - P[i]
            seg_l = float(np.linalg.norm(seg_vec))
            prev_seg_dir = (seg_vec / seg_l) if seg_l > 1e-6 else target_dirs[i]

        V_pred = V.copy()
        for i in range(count):
            u = float(arc_lens[i]) / max(total_len, 1e-5)
            P_local = P[i] + target_dirs[i] * seg_lens[i]
            global_blend = 0.36 + (0.05 - 0.36) * u
            P_target = P_local * (1.0 - global_blend) + world_rest_pos[i + 1] * global_blend

            omega = float(np.clip(omega_base * (1.20 - 0.60 * u), 2.4, 18.0))
            k_spring = omega * omega
            c_damp = 2.0 * omega * damp_ratio

            to_target = P_target - P[i + 1]
            r_old_h = P[i + 1] - world_up * float(np.dot(P[i + 1], world_up))
            r_tgt_h = P_target - world_up * float(np.dot(P_target, world_up))
            r_old_len = float(np.linalg.norm(r_old_h))
            r_tgt_len = float(np.linalg.norm(r_tgt_h))
            if r_old_len > 0.04 and r_tgt_len > 0.04:
                horiz_align = float(np.dot(r_old_h / r_old_len, r_tgt_h / r_tgt_len))
                if horiz_align < 0.15:
                    turn_factor = float(np.clip((0.15 - horiz_align) / 1.15, 0.0, 1.0))
                    out_h = r_old_h / r_old_len
                    side_dir = np.cross(world_up, out_h)
                    spin_sign = float(np.dot(raw_spin, world_up))
                    if abs(spin_sign) > 0.25:
                        side_dir *= 1.0 if spin_sign >= 0.0 else -1.0
                    else:
                        side_dir *= 1.0 if float(np.dot(side_dir, r_tgt_h)) >= 0.0 else -1.0
                    to_target_h = to_target - world_up * float(np.dot(to_target, world_up))
                    inward = max(0.0, -float(np.dot(to_target_h, out_h)))
                    to_target = to_target + (out_h * 0.45 + side_dir * 0.70) * (inward * turn_factor)

            f_stiff = to_target * k_spring - V[i + 1] * c_damp
            a_mag = float(np.linalg.norm(accel_root))
            am = float(np.clip((a_mag - 1.8) / (7.5 - 1.8), 0.0, 1.0))
            a_mask = am * am * (3.0 - 2.0 * am)
            f_inertia = -accel_root * (a_mask * inertia_scale * 0.65 * (0.30 + 0.70 * u))
            f_gravity = -world_up * (gravity_accel * (0.35 + 0.65 * u))

            f_centrifugal = np.zeros(3, dtype=np.float64)
            spin_speed = float(np.linalg.norm(raw_spin))
            sm = float(np.clip((spin_speed - 2.5) / (9.0 - 2.5), 0.0, 1.0))
            spin_mask = sm * sm * (3.0 - 2.0 * sm)
            if spin_mask > 0.001:
                spin_axis = raw_spin / max(spin_speed, 1e-5)
                r_perp = P[i + 1] - spin_axis * float(np.dot(P[i + 1], spin_axis))
                r_len = float(np.linalg.norm(r_perp))
                fb_perp = world_rest_pos[i + 1] - spin_axis * float(np.dot(world_rest_pos[i + 1], spin_axis))
                fb_len = float(np.linalg.norm(fb_perp))
                if r_len > 0.02:
                    out_dir = r_perp / r_len
                elif fb_len > 1e-4:
                    out_dir = fb_perp / fb_len
                else:
                    out_dir = np.zeros(3, dtype=np.float64)
                cent_mag = min(spin_speed * spin_speed * max(r_len, 0.16) * 0.75, 9.0) * spin_mask * inertia_scale * (0.25 + 0.75 * u)
                f_centrifugal = out_dir * cent_mag

            v_air = filt_vel * min(inertia_scale, 1.5) + V[i + 1] * 0.35
            air_speed = float(np.linalg.norm(v_air))
            drag_factor = (0.55 + 0.16 * air_speed) * (0.25 + 0.75 * u) * run_aero_base
            f_aero = -v_air * drag_factor

            v_fall = float(np.dot(V[i + 1], -world_up))
            if v_fall > 0.0:
                f_aero = f_aero + world_up * (v_fall * (2.5 + 1.8 * u) * fall_drag_coeff)

            f_wind = np.zeros(3, dtype=np.float64)
            if wind_scale > 0.001:
                ph1 = time * 1.9 + root_seed - u * 2.2
                ph2 = time * 3.1 + root_seed * 1.7 - u * 3.4
                breeze = np.array((
                    math.sin(ph1) * 0.65 + math.cos(ph2) * 0.35,
                    math.cos(ph1 * 0.85) * 0.65 + math.sin(ph2 * 0.9) * 0.35,
                    math.sin(ph1 * 0.7 + 1.1) * 0.15,
                ), dtype=np.float64)
                f_wind += breeze * (0.35 * wind_scale * (0.30 + 0.70 * u))
                tm = float(np.clip((air_speed - 0.6) / (4.0 - 0.6), 0.0, 1.0))
                turb_mask = tm * tm * (3.0 - 2.0 * tm)
                if turb_mask > 0.001:
                    t_turb = time * 7.0 + root_seed * 2.3 - u * 4.2
                    turb_dir = np.array((
                        math.sin(t_turb),
                        math.sin(t_turb * 0.83 + 1.9),
                        math.cos(t_turb * 1.27 + 0.7) * 0.45,
                    ), dtype=np.float64)
                    air_dir = v_air / max(air_speed, 1e-5)
                    turb_dir -= air_dir * float(np.dot(turb_dir, air_dir))
                    f_wind += turb_dir * (turb_mask * min(air_speed, 10.0) * 0.16 * wind_scale * (0.20 + 0.80 * u))

            accel = f_stiff + f_inertia + f_gravity + f_centrifugal + f_aero + f_wind
            V_pred[i + 1] = limit(V[i + 1] + accel * h, 10.0)
            P[i + 1] += V_pred[i + 1] * h

            if root_colliders:
                for col_c, col_r in root_colliders:
                    to_p = P[i + 1] - col_c
                    dist = float(np.linalg.norm(to_p))
                    if dist < col_r and dist > 1e-6:
                        n = to_p / dist
                        P[i + 1] = col_c + n * col_r
                        vn = float(np.dot(V_pred[i + 1], n))
                        if vn < 0.0:
                            V_pred[i + 1] = V_pred[i + 1] - n * vn
            if root_capsules:
                for cap_a, cap_b, cap_r in root_capsules:
                    new_p, n = project_point_outside_capsule(P[i + 1], cap_a, cap_b, cap_r)
                    if n is not None:
                        P[i + 1] = new_p
                        vn = float(np.dot(V_pred[i + 1], n))
                        if vn < 0.0:
                            V_pred[i + 1] = V_pred[i + 1] - n * vn

        for i in range(count):
            u = float(arc_lens[i]) / max(total_len, 1e-5)
            share = float(seg_lens[i]) / max(total_len, 1e-5)
            diff = P[i + 1] - P[i]
            d = float(np.linalg.norm(diff))
            direction = (diff / d) if d > 1e-6 else target_dirs[i]
            cone_ref = rest_axes[0] if i == 0 else local_rests[i]
            if i == 0:
                max_cone = float(np.clip(0.72 * swing_gain, 0.0, 1.05))
            else:
                max_cone = float(np.clip(share * (1.70 + 0.50 * u) * swing_gain, 0.0, 0.48))
            clamped_dir = clamp_cone(direction, cone_ref, max_cone)
            hit_cone = float(np.dot(direction, clamped_dir)) < 0.9999
            direction = clamped_dir
            p_final = P[i] + direction * seg_lens[i]
            if root_colliders:
                for col_c, col_r in root_colliders:
                    to_p = p_final - col_c
                    dist = float(np.linalg.norm(to_p))
                    if dist < col_r and dist > 1e-6:
                        n = to_p / dist
                        p_final = col_c + n * col_r
                        pushed = p_final - P[i]
                        p_len = float(np.linalg.norm(pushed))
                        if p_len > 1e-6:
                            direction = pushed / p_len
                            p_final = P[i] + direction * seg_lens[i]
                        vn = float(np.dot(V_pred[i + 1], n))
                        if vn < 0.0:
                            V_pred[i + 1] = V_pred[i + 1] - n * vn
                    # Segment midpoint collision check so long segments don't cut across shoulders/back.
                    p_mid = 0.5 * (P[i] + p_final)
                    to_m = p_mid - col_c
                    dist_m = float(np.linalg.norm(to_m))
                    if dist_m < col_r and dist_m > 1e-6:
                        nm = to_m / dist_m
                        p_final = p_final + nm * (2.0 * (col_r - dist_m))
                        pushed = p_final - P[i]
                        p_len = float(np.linalg.norm(pushed))
                        if p_len > 1e-6:
                            direction = pushed / p_len
                            p_final = P[i] + direction * seg_lens[i]
                        vn = float(np.dot(V_pred[i + 1], nm))
                        if vn < 0.0:
                            V_pred[i + 1] = V_pred[i + 1] - nm * vn
            if root_capsules:
                for cap_a, cap_b, cap_r in root_capsules:
                    new_p, n = project_point_outside_capsule(p_final, cap_a, cap_b, cap_r)
                    if n is not None:
                        pushed = new_p - P[i]
                        p_len = float(np.linalg.norm(pushed))
                        if p_len > 1e-6:
                            direction = pushed / p_len
                            p_final = P[i] + direction * seg_lens[i]
                        vn = float(np.dot(V_pred[i + 1], n))
                        if vn < 0.0:
                            V_pred[i + 1] = V_pred[i + 1] - n * vn
                    p_mid = 0.5 * (P[i] + p_final)
                    new_m, nm = project_point_outside_capsule(p_mid, cap_a, cap_b, cap_r)
                    if nm is not None:
                        p_final = p_final + (new_m - p_mid) * 2.0
                        pushed = p_final - P[i]
                        p_len = float(np.linalg.norm(pushed))
                        if p_len > 1e-6:
                            direction = pushed / p_len
                            p_final = P[i] + direction * seg_lens[i]
                        vn = float(np.dot(V_pred[i + 1], nm))
                        if vn < 0.0:
                            V_pred[i + 1] = V_pred[i + 1] - nm * vn
            P[i + 1] = p_final
            v_tan = V_pred[i + 1] - direction * float(np.dot(V_pred[i + 1], direction))
            if hit_cone:
                out_wall = direction - cone_ref * float(np.dot(direction, cone_ref))
                ow_len = float(np.linalg.norm(out_wall))
                if ow_len > 1e-5:
                    out_wall /= ow_len
                    v_tan -= out_wall * max(0.0, float(np.dot(v_tan, out_wall)))
            V[i + 1] = limit(v_tan, 8.0)

    # Build posed points & twist-free local quaternions for preview skinning.
    posed = np.empty_like(rest)
    posed[0] = rest[0]
    rotations = np.empty((count, 4), dtype=np.float64)
    angles = np.empty((count, 3), dtype=np.float64)
    parent_q = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
    gain_out = max(swing_gain, 1e-4)

    for s in range(count):
        seg_vec = P[s + 1] - P[s]
        seg_l = float(np.linalg.norm(seg_vec))
        direction = (seg_vec / seg_l) if seg_l > 1e-6 else rest_axes[s]
        expected = rotate_vectors(rest_axes[s], parent_q)
        delta_q = from_to_quat(expected, direction)
        next_q = quaternion_product(delta_q, parent_q)
        next_q /= max(float(np.linalg.norm(next_q)), 1e-8)

        parent_inv = np.array((-parent_q[0], -parent_q[1], -parent_q[2], parent_q[3]), dtype=np.float64)
        rel_q = quaternion_product(parent_inv, next_q)
        angles[s] = log_angle(rel_q) / gain_out
        rotations[s] = next_q
        posed[s + 1] = posed[s] + rotate_vectors(edges[s], next_q)
        parent_q = next_q

    state["chain_posed"] = posed
    state["chain_rotations"] = rotations
    state["chain_angles"] = angles
    return Vector((0.0, 0.0, 0.0))
