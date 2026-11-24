"""
XXMI Custom Physics - Core Mathematical Weighting APIs
플러그인(본 종류)들이 공통으로 호출하는 3D 기하 투영 및 가중치 감쇠 수학 엔진:
- 해부학적 돔 감쇠 (Hann Cosine + 전방 깊이 램프)
- 대칭/인접 쌍 리본 로프트 크로스 블렌딩 (Lofted Capsule + Partition of Unity)
- 다관절 폴리라인 체인 호 길이 감쇠 (Arc-Length + Root Pinning + Stiffness Curvature)
- 다중 줄 연속 커튼 분할 블렌딩 (Multi-Column Sheet Partition of Unity)
"""

import math
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


def sync_coincident_1d(world_pts, w_arr, tol=0.0005):
    """동일 3D 좌표(UV 심/하드 엣지) tol 이내 정점들의 1D 가중치 배열을 최대값으로 동기화합니다."""
    if len(world_pts) <= 1:
        return w_arr
    kd = KDTree(len(world_pts))
    for k, pt in enumerate(world_pts.tolist()):
        kd.insert(Vector(pt), k)
    kd.balance()
    for idx in range(len(world_pts)):
        co = Vector(world_pts[idx])
        hits = kd.find_range(co, tol)
        if len(hits) > 1:
            max_w = max(w_arr[h_idx] for _, h_idx, _ in hits)
            for _, h_idx, _ in hits:
                w_arr[h_idx] = max_w
    return w_arr


def calculate_anatomical_dome_weights(world_pts, head, tail_or_fwd, eff_radius, falloff_p=1.0, peak_w=0.80):
    """
    해부학적 앵커 본 세그먼트[Head -> Tail] 기반 3D 이중 감쇠(전방 깊이 Smoothstep + 방사형 Hann Cosine):
    1. 전방 깊이 감쇠: 기저면(0.0)에서 꼭짓점(1.0)으로 매끄럽게 증가
    2. 방사형 감쇠: 중심축(0.0)에서 외곽 둘레(1.0)로 매끄럽게 감소하는 Raised Cosine(Hann) 곡선 적용
    """
    if len(world_pts) == 0:
        return np.array([], dtype=np.float64)

    head_arr = np.array(head, dtype=np.float64)
    tail_arr = np.array(tail_or_fwd, dtype=np.float64)
    norm3 = float(np.linalg.norm(tail_arr))

    if abs(norm3 - 1.0) < 1e-3:
        fwd_u = tail_arr / norm3
        tail_arr = head_arr + fwd_u * float(eff_radius)

    bone_vec = tail_arr - head_arr
    bone_len = float(np.linalg.norm(bone_vec))
    if bone_len < 1e-6:
        bone_u = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        bone_len = max(1e-4, float(eff_radius))
    else:
        bone_u = bone_vec / bone_len

    pts_rel = world_pts - head_arr

    t_proj = pts_rel @ bone_u
    t_clamped = np.clip(t_proj / bone_len, 0.0, 1.0)
    w_depth = 0.5 * (1.0 - np.cos(np.pi * t_clamped))
    w_depth = np.where(t_proj > 0.0, w_depth, 0.0)

    proj_pts = head_arr + np.outer(t_clamped, bone_vec)
    d_perp = np.linalg.norm(world_pts - proj_pts, axis=1)

    radius = max(0.02, float(eff_radius))
    max_radius = radius * 1.30
    rho_norm = np.clip(d_perp / max_radius, 0.0, 1.0)
    w_radial = np.where(d_perp < max_radius, 0.5 * (1.0 + np.cos(np.pi * rho_norm)), 0.0)

    eff_power = 0.35 * max(0.05, float(falloff_p))
    w_comb = peak_w * np.power(np.maximum(0.0, w_depth * w_radial), eff_power)
    w_arr = np.where((w_radial > 0.0) & (w_depth > 0.0), np.clip(w_comb, 0.001, 1.0), 0.0)

    return sync_coincident_1d(world_pts, w_arr, tol=0.0005)


_generic_dome_weights = calculate_anatomical_dome_weights


def calculate_chain_polyline_weights(
    world_pts,
    chain_pts,
    eff_radius,
    falloff_p=1.0,
    peak_w=0.65,
    stiffness=0.35,
    root_pin=0.035,
    blend_z_span=True,
    lock_registered=True,
    return_axial_and_radial=False,
    z_top_override=None,
    z_bot_override=None,
    axial_falloff=True,
):
    """
    다관절 체인 폴리라인 [P_0 -> P_1 -> ... -> P_K]을 따라
    정규화 호 길이(Arc-Length s in [0, 1])와 수직 반경 거리를 계산하여
    뿌리 고정(Root Pinning) 및 강성(Stiffness)·감쇠(Falloff) 곡률이 반영된
    연속 체인 가중치를 벡터화 산출합니다.
    """
    n_pts = len(world_pts)
    if n_pts == 0:
        empty = np.array([], dtype=np.float64)
        if return_axial_and_radial:
            return empty, empty, empty
        return empty

    pts_chain = np.array(chain_pts, dtype=np.float64)
    if pts_chain.ndim != 2 or len(pts_chain) < 2:
        pts_chain = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.1]], dtype=np.float64)

    seg_starts = pts_chain[:-1]
    seg_ends = pts_chain[1:]
    seg_vecs = seg_ends - seg_starts
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    safe_lens = np.maximum(1e-6, seg_lens)
    cum_lens = np.concatenate([[0.0], np.cumsum(safe_lens)])
    total_len = float(max(1e-5, cum_lens[-1]))

    n_segs = len(seg_starts)
    best_d_perp = np.full(n_pts, 1e9, dtype=np.float64)
    best_s = np.zeros(n_pts, dtype=np.float64)

    for k in range(n_segs):
        a_k = seg_starts[k]
        v_k = seg_vecs[k]
        l_k = safe_lens[k]
        u_k = v_k / l_k

        rel = world_pts - a_k[None, :]
        t_raw = (rel @ u_k) / l_k
        t_c = np.clip(t_raw, 0.0, 1.0)
        proj = a_k[None, :] + t_c[:, None] * v_k[None, :]
        d_k = np.linalg.norm(world_pts - proj, axis=1)

        if k == 0:
            s_k = (cum_lens[k] + np.maximum(-0.15, t_raw) * l_k) / total_len
        elif k == n_segs - 1:
            s_k = (cum_lens[k] + np.minimum(1.05, np.maximum(0.0, t_raw)) * l_k) / total_len
        else:
            s_k = (cum_lens[k] + t_c * l_k) / total_len

        better = d_k < best_d_perp
        best_d_perp = np.where(better, d_k, best_d_perp)
        best_s = np.where(better, s_k, best_s)

    if blend_z_span and len(world_pts) >= 2:
        own_z_top = max(float(pts_chain[0, 2]), float(world_pts[:, 2].max()))
        own_z_bot = min(float(pts_chain[-1, 2]), float(world_pts[:, 2].min()))
        own_z_span = max(1e-4, own_z_top - own_z_bot)
        z_top = float(z_top_override) if z_top_override is not None else own_z_top
        z_bot = float(z_bot_override) if z_bot_override is not None else own_z_bot
        z_span = max(1e-4, z_top - z_bot)
        s_z = np.clip((z_top - world_pts[:, 2]) / z_span, 0.0, 1.0)
        if z_top_override is not None and z_bot_override is not None and z_span > own_z_span * 1.03:
            span_ratio = min(1.0, own_z_span / z_span)
            best_s = 0.40 * (best_s * span_ratio) + 0.60 * s_z
        else:
            best_s = 0.65 * best_s + 0.35 * s_z

    best_s = np.clip(best_s, 0.0, 1.0)
    r_pin = float(np.clip(root_pin if root_pin is not None else 0.035, 0.0, 0.65))
    u = np.clip((best_s - r_pin) / max(1e-4, 1.0 - r_pin), 0.0, 1.0)

    if axial_falloff:
        stiff_c = float(np.clip(stiffness, 0.0, 1.0))
        gamma = 1.0 + 1.8 * (stiff_c ** 1.35)
        w_axial = np.power(u, gamma)
    else:
        u = best_s
        w_axial = np.ones_like(best_s)

    r_eff = max(0.015, float(eff_radius))
    r_mult = 1.0 + 0.35 * u
    r_taper = r_eff * r_mult
    rho = np.clip(best_d_perp / np.maximum(1e-4, r_taper), 0.0, 1.0)
    w_radial = 0.5 * (1.0 + np.cos(np.pi * rho))

    if return_axial_and_radial:
        w_ax_ret = np.clip(float(peak_w) * w_axial, 0.0, 1.0)
        return None, w_ax_ret, w_radial

    if lock_registered:
        # 단면 형태 보존(Cross-sectional Coherence): 등록된 헤어 가닥 내부의 버텍스들이
        # 반경 방향 잘림으로 인해 단면이 비틀리거나 찢어지지 않도록,
        # 선택된 가닥의 모든 버텍스가 일관된 축 방향 가중치를 공유합니다.
        w_comb = float(peak_w) * w_axial
    else:
        pwr = 0.40 * max(0.10, float(falloff_p))
        w_comb = float(peak_w) * w_axial * np.power(w_radial, pwr)
        w_comb = np.where(best_d_perp > r_taper, 0.0, w_comb)

    if axial_falloff:
        w_arr = np.where(u > 0.001, np.clip(w_comb, 0.001, 1.0), 0.0)
    else:
        w_arr = np.clip(w_comb, 0.0, 1.0)
    return sync_coincident_1d(world_pts, w_arr, tol=0.0005)


def calculate_bridged_pair_weights(
    world_pts,
    head_a, tail_a, radius_a, falloff_a, peak_a,
    head_b, tail_b, radius_b, falloff_b, peak_b,
):
    """
    인접한 두 모핑 본(예: 좌/우 가슴, 좌/우 엉덩이) 사이의 중첩/브릿지 영역에서
    3D Lofted Capsule(리본 엔벨로프)과 Raised-Cosine Partition of Unity를 결합하여
    중앙이 꺼지거나 부자연스럽게 꺾이지 않고 일체감 있게 연동되도록 (w_a, w_b)를 계산합니다.
    """
    if len(world_pts) == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty

    w_a_indiv = _generic_dome_weights(
        world_pts, head_a, tail_a, radius_a, falloff_a, peak_a
    )
    w_b_indiv = _generic_dome_weights(
        world_pts, head_b, tail_b, radius_b, falloff_b, peak_b
    )

    ha = np.array(head_a, dtype=np.float64)
    ta = np.array(tail_a, dtype=np.float64)
    hb = np.array(head_b, dtype=np.float64)
    tb = np.array(tail_b, dtype=np.float64)

    u_ab = hb - ha
    d_ab = float(np.linalg.norm(u_ab))
    if d_ab < 1e-4:
        return w_a_indiv, w_b_indiv

    u_dir = u_ab / d_ab
    ra = max(0.02, float(radius_a))
    rb = max(0.02, float(radius_b))

    s = ((world_pts - ha) @ u_dir) / d_ab
    s_c = np.clip(s, 0.0, 1.0)

    h_s = (1.0 - s_c)[:, None] * ha[None, :] + s_c[:, None] * hb[None, :]
    t_s = (1.0 - s_c)[:, None] * ta[None, :] + s_c[:, None] * tb[None, :]
    r_s = (1.0 - s_c) * ra + s_c * rb
    peak_s = (1.0 - s_c) * float(peak_a) + s_c * float(peak_b)
    falloff_s = (1.0 - s_c) * float(falloff_a) + s_c * float(falloff_b)

    vec_s = t_s - h_s
    len_s = np.linalg.norm(vec_s, axis=1)
    safe_len_s = np.maximum(1e-5, len_s)
    unit_s = vec_s / safe_len_s[:, None]

    pts_rel = world_pts - h_s
    t_proj = np.sum(pts_rel * unit_s, axis=1)
    t_clamped = np.clip(t_proj / safe_len_s, 0.0, 1.0)
    w_depth = np.where(t_proj > 0.0, 0.5 * (1.0 - np.cos(np.pi * t_clamped)), 0.0)

    proj_pts = h_s + t_clamped[:, None] * vec_s
    d_perp = np.linalg.norm(world_pts - proj_pts, axis=1)
    max_r_s = r_s * 1.30
    rho_norm = np.clip(d_perp / np.maximum(1e-5, max_r_s), 0.0, 1.0)
    w_radial = np.where(d_perp < max_r_s, 0.5 * (1.0 + np.cos(np.pi * rho_norm)), 0.0)

    eff_power = 0.35 * np.maximum(0.05, falloff_s)
    w_loft = peak_s * np.power(np.maximum(0.0, w_depth * w_radial), eff_power)
    w_loft = np.where((w_radial > 0.0) & (w_depth > 0.0), np.clip(w_loft, 0.0, 1.0), 0.0)

    reach_ratio = (1.30 * (ra + rb)) / d_ab
    bridge_strength = float(np.clip((reach_ratio - 0.85) / 0.55, 0.0, 1.0))

    w_indiv_sum = np.minimum(peak_s, w_a_indiv + w_b_indiv)
    w_total = (1.0 - bridge_strength) * w_indiv_sum + bridge_strength * np.maximum(w_indiv_sum, w_loft)

    sigma = float(np.clip(0.42 * ((ra + rb) / d_ab), 0.12, 0.90))
    tau = np.clip((s - (0.5 - sigma)) / max(1e-4, 2.0 * sigma), 0.0, 1.0)
    alpha_b = 0.5 * (1.0 - np.cos(np.pi * tau))
    alpha_a = 1.0 - alpha_b

    w_a_out = np.where(w_total > 0.0005, alpha_a * w_total, 0.0)
    w_b_out = np.where(w_total > 0.0005, alpha_b * w_total, 0.0)

    if len(world_pts) > 1:
        kd = KDTree(len(world_pts))
        for k, pt in enumerate(world_pts.tolist()):
            kd.insert(Vector(pt), k)
        kd.balance()
        for idx in range(len(world_pts)):
            co = Vector(world_pts[idx])
            hits = kd.find_range(co, 0.0005)
            if len(hits) > 1:
                max_wa = max(w_a_out[h_idx] for _, h_idx, _ in hits)
                max_wb = max(w_b_out[h_idx] for _, h_idx, _ in hits)
                for _, h_idx, _ in hits:
                    w_a_out[h_idx] = max_wa
                    w_b_out[h_idx] = max_wb

    return w_a_out, w_b_out


def eval_bone_weight_at_point(pt, bname, bone_info, props=None, falloff_p=1.0, peak_w=0.40):
    """3D 월드 상의 한 점(강체 중심점 등)에서 해당 물리 본(bname)에 의한 해부학적 가중치를 평가합니다."""
    if not bone_info:
        return 0.0

    entry = bone_info.get(bname)
    if not entry:
        if bname in ("L", "R"):
            entry = bone_info.get(bname)
        elif f"Breast.{bname}" in bone_info:
            entry = bone_info.get(f"Breast.{bname}")

    if not entry:
        return 0.0

    head = Vector(entry["head"])
    tail = Vector(entry["tail"])
    bone_vec = tail - head
    bone_len = bone_vec.length
    fwd_u = bone_vec.normalized() if bone_len > 1e-4 else Vector((0.0, -1.0, 0.0))
    radius = max(0.02, entry["radius"])

    v = pt - head
    t = v.dot(fwd_u)
    t_norm = max(0.0, min(1.0, t / max(1e-4, bone_len)))
    proj_pt = head + bone_vec * t_norm
    d_perp = (pt - proj_pt).length

    if d_perp >= radius:
        return 0.0

    rho_norm = d_perp / radius
    w_radial = 0.5 * (1.0 + math.cos(math.pi * rho_norm))
    w_depth = 0.5 * (1.0 - math.cos(math.pi * t_norm)) if t > 0.0 else 0.0

    if props:
        from ..bone.data import get_bone_params
        b_params = get_bone_params(props, bname)
        peak_w = b_params["peak_weight"]
        falloff_p = b_params["falloff_power"]

    eff_power = 0.35 * max(0.05, float(falloff_p))
    w = peak_w * math.pow(max(0.0, w_depth * w_radial), eff_power)
    return max(0.001, min(1.0, w))
