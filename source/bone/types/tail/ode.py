"""
Tail ('TAIL') - 꼬리·리본·촉수 전용 XPBD 다관절 시뮬레이터
바람과 무관한 자율 S자 헤엄침(Swim S-Wave), 형태 복원, 달리기 펄럭임,
비대칭 좌우(U)/상하(V) 각도 제한, 수동 신체 충돌 캡슐 투영을 지원합니다.
"""

import math
import numpy as np
from mathutils import Vector

from ....core.root_rotation import quaternion_product, rotate_vectors


def _build_uv_basis(ref_dir, world_up):
    """Build an orthonormal (ref_dir, u_side, v_up) frame for asymmetric U/V angle clamping."""
    ref = np.asarray(ref_dir, dtype=np.float64)
    r_len = float(np.linalg.norm(ref))
    ref = (ref / r_len) if r_len > 1e-8 else np.array((0.0, 1.0, 0.0), dtype=np.float64)

    up = np.asarray(world_up, dtype=np.float64)
    side = np.cross(ref, up)
    s_len = float(np.linalg.norm(side))
    if s_len < 1e-4:
        alt = np.array((1.0, 0.0, 0.0), dtype=np.float64) if abs(ref[0]) < 0.9 else np.array((0.0, 1.0, 0.0), dtype=np.float64)
        side = np.cross(ref, alt)
        s_len = float(np.linalg.norm(side))
    u_side = side / max(s_len, 1e-8)
    v_up = np.cross(u_side, ref)
    v_up /= max(float(np.linalg.norm(v_up)), 1e-8)
    return ref, u_side, v_up


def clamp_direction_uv(direction, ref_dir, world_up, limit_u_deg, limit_v_deg):
    """Clamp direction independently along horizontal U (side) and vertical V (up/down) angles."""
    ref, u_side, v_up = _build_uv_basis(ref_dir, world_up)
    d = np.asarray(direction, dtype=np.float64)
    d_len = float(np.linalg.norm(d))
    if d_len < 1e-8:
        return ref
    d = d / d_len

    along = max(1e-4, float(np.dot(d, ref)))
    tan_u = math.tan(math.radians(max(1.0, min(85.0, float(limit_u_deg)))))
    tan_v = math.tan(math.radians(max(1.0, min(85.0, float(limit_v_deg)))))

    du = float(np.dot(d, u_side)) / along
    dv = float(np.dot(d, v_up)) / along
    du_c = float(np.clip(du, -tan_u, tan_u))
    dv_c = float(np.clip(dv, -tan_v, tan_v))

    out = ref + u_side * du_c + v_up * dv_c
    return out / max(float(np.linalg.norm(out)), 1e-8)


def simulate_tail_nodes(
    state,
    points,
    world_velocity,
    time,
    dt,
    params,
    head_turn=(0.0, 0.0, 0.0),
    capsules=None,
):
    """Root-centered XPBD tail chain solver with autonomous S-wave swim and U/V angle limits."""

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
        if max_angle <= 1e-4:
            return ref_dir
        cos_max = math.cos(max_angle)
        d = float(np.dot(direction, ref_dir))
        if d >= cos_max:
            return direction
        perp = direction - ref_dir * d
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

    P = state.get("tail_P")
    V = state.get("tail_V")
    filt_vel = state.get("tail_filt_vel")
    fresh = P is None or len(P) != count + 1
    if fresh:
        P = world_rest_pos.copy()
        V = np.zeros((count + 1, 3), dtype=np.float64)
        filt_vel = np.zeros(3, dtype=np.float64)
        state["tail_P"] = P
        state["tail_V"] = V
        state["tail_filt_vel"] = filt_vel

    vel_in = limit(np.asarray(world_velocity, dtype=np.float64), 22.0)
    alpha = 1.0 - math.exp(-dt * 12.0)
    prev_vel = filt_vel.copy()
    filt_vel[:] = filt_vel + (vel_in - filt_vel) * alpha
    a_root = np.zeros(3, dtype=np.float64) if fresh else limit((filt_vel - prev_vel) / max(dt, 1e-4), 32.0)

    tail_return = max(0.2, float(params.get("tail_return", 1.35)))
    tail_drag = max(0.1, float(params.get("tail_drag", 0.85)))
    tail_inertia = max(0.0, float(params.get("tail_inertia", 1.0)))
    swim_amp = max(0.0, float(params.get("tail_swim_amp", 0.65)))
    swim_speed = max(0.2, float(params.get("tail_swim_speed", 1.0)))
    swim_wave = max(0.0, float(params.get("tail_swim_wave", 0.80)))
    running_flutter = max(0.0, float(params.get("tail_running_flutter", 0.45)))
    gravity_accel = max(0.0, float(params.get("gravity_factor", 0.15))) * 5.0
    use_uv_limits = bool(params.get("tail_limit_angles", False))
    limit_u = float(params.get("tail_limit_u", 45.0))
    limit_v = float(params.get("tail_limit_v", 25.0))

    stiff_base = 24.0 * tail_return
    damp_base = 4.6 * tail_drag
    root_seed = float(np.dot(rest[0], np.array((5.7, 3.9, 2.3))))

    raw_spin = np.zeros(3, dtype=np.float64)
    if not fresh:
        turn = limit(np.asarray(head_turn, dtype=np.float64), 0.35) * min(1.2, tail_inertia)
        raw_spin = limit(turn / max(dt, 1e-4), 16.0)
        for i in range(count):
            V[i + 1] -= np.cross(raw_spin, P[i + 1]) * 0.35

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

    for _ in range(substeps):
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
                blended = local_rest * 0.72 + rest_axes[i] * 0.28
                target_dirs[i] = blended / max(float(np.linalg.norm(blended)), 1e-8)
            seg_vec = P[i + 1] - P[i]
            seg_l = float(np.linalg.norm(seg_vec))
            prev_seg_dir = (seg_vec / seg_l) if seg_l > 1e-6 else target_dirs[i]

        V_pred = V.copy()
        for i in range(count):
            u = float(arc_lens[i]) / max(total_len, 1e-5)
            p_local = P[i] + target_dirs[i] * seg_lens[i]
            global_blend = 0.42 * (1.0 - 0.65 * u)
            p_target = p_local * (1.0 - global_blend) + world_rest_pos[i + 1] * global_blend

            k_spring = stiff_base * (1.15 - 0.45 * u)
            c_damp = damp_base * (0.90 + 0.35 * u)
            f_stiff = (p_target - P[i + 1]) * k_spring - V[i + 1] * c_damp
            f_inertia = -a_root * (tail_inertia * 0.55 * (0.25 + 0.75 * u))
            f_gravity = -world_up * (gravity_accel * (0.30 + 0.70 * u))

            # Autonomous swimming / wagging S-wave (independent of wind!)
            f_swim = np.zeros(3, dtype=np.float64)
            if swim_amp > 0.001:
                _, u_side, v_up = _build_uv_basis(rest_axes[i], world_up)
                phase = time * (2.6 * swim_speed) + root_seed - u * (3.2 * swim_wave)
                # Primary horizontal wag + secondary harmonic + gentle vertical undulation
                sway_u = math.sin(phase) + 0.22 * math.sin(2.0 * phase + 0.6)
                sway_v = 0.24 * math.sin(phase * 1.5 + 1.1)
                amp = swim_amp * (1.45 + 2.15 * u) * (0.28 + 0.72 * u)
                f_swim = (u_side * sway_u + v_up * sway_v) * amp

            # Running flutter when moving fast
            v_air = filt_vel * min(tail_inertia, 1.5) + V[i + 1] * 0.30
            air_speed = float(np.linalg.norm(v_air))
            f_aero = -v_air * ((0.45 + 0.14 * air_speed) * (0.25 + 0.75 * u))
            if running_flutter > 0.001 and air_speed > 0.4:
                _, u_side, v_up = _build_uv_basis(rest_axes[i], world_up)
                fl_phase = time * 8.5 + root_seed - u * 4.5
                fl_mag = min(air_speed, 8.0) * 0.28 * running_flutter * (0.20 + 0.80 * u)
                f_aero = f_aero + (u_side * math.sin(fl_phase) + v_up * 0.4 * math.cos(fl_phase * 1.3)) * fl_mag

            accel = f_stiff + f_inertia + f_gravity + f_swim + f_aero
            V_pred[i + 1] = limit(V[i + 1] + accel * h, 10.0)
            P[i + 1] += V_pred[i + 1] * h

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

            if use_uv_limits:
                seg_scale = 1.0 if i == 0 else max(0.35, min(1.0, share * 2.2))
                clamped_dir = clamp_direction_uv(direction, cone_ref, world_up, limit_u * seg_scale, limit_v * seg_scale)
            else:
                max_cone = 0.85 if i == 0 else float(np.clip(share * (2.1 + 0.6 * u), 0.15, 0.65))
                clamped_dir = clamp_cone(direction, cone_ref, max_cone)
            direction = clamped_dir
            p_final = P[i] + direction * seg_lens[i]

            if root_capsules:
                for cap_a, cap_b, cap_r in root_capsules:
                    new_p, n = project_point_outside_capsule(p_final, cap_a, cap_b, cap_r)
                    if n is not None:
                        pushed = new_p - P[i]
                        p_len = float(np.linalg.norm(pushed))
                        if p_len > 1e-6:
                            direction = pushed / p_len
                            if use_uv_limits:
                                seg_scale = 1.0 if i == 0 else max(0.35, min(1.0, share * 2.2))
                                direction = clamp_direction_uv(direction, cone_ref, world_up, limit_u * seg_scale, limit_v * seg_scale)
                            p_final = P[i] + direction * seg_lens[i]
                        vn = float(np.dot(V_pred[i + 1], n))
                        if vn < 0.0:
                            V_pred[i + 1] = V_pred[i + 1] - n * vn
            P[i + 1] = p_final
            v_tan = V_pred[i + 1] - direction * float(np.dot(V_pred[i + 1], direction))
            V[i + 1] = limit(v_tan, 8.0)

    posed = np.empty_like(rest)
    posed[0] = rest[0]
    rotations = np.empty((count, 4), dtype=np.float64)
    angles = np.empty((count, 3), dtype=np.float64)
    parent_q = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float64)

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
        angles[s] = log_angle(rel_q)
        rotations[s] = next_q
        posed[s + 1] = posed[s] + rotate_vectors(edges[s], next_q)
        parent_q = next_q

    state["chain_posed"] = posed
    state["chain_rotations"] = rotations
    state["chain_angles"] = angles
    return Vector((0.0, 0.0, 0.0))
