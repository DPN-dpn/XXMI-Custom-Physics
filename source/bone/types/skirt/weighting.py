"""
Skirt ('SKIRT') - 허리 전체(통치마) 및 앞·뒤 패널(슬릿) 각도 기반 구역 분할 및 커튼 가중치 계산
"""

import math
import numpy as np
from ....core.math_weights import calculate_chain_polyline_weights


def layout_skirt_sectors(points, center, count, layout="RING"):
    """
    허리 중심(center) 기준으로 치마 정점들을 count개 구역에 연속 블렌딩합니다.
    - RING: 둘레 전체를 이어주는 통치마 (0번과 count-1번이 연결됨)
    - PANELS: 앞(-Y)과 뒤(+Y) 패널로 분리해 옆트임(슬릿)을 유지
    """
    pts = np.asarray(points, dtype=np.float64)
    offsets = pts[:, :2] - np.asarray(center, dtype=np.float64)[:2]
    theta = np.arctan2(offsets[:, 0], -offsets[:, 1])
    blend = np.zeros((len(pts), count), dtype=np.float64)

    if layout == "RING":
        step = 2.0 * math.pi / count
        position = (theta / step + 0.5) % count
        left = np.floor(position).astype(int) % count
        fraction = position - np.floor(position)
        idx = np.arange(len(pts))
        blend[idx, left] = 1.0 - fraction
        blend[idx, (left + 1) % count] = fraction
    else:
        leading = offsets[:, 1] <= 0.0
        front_w = (count + 1) // 2
        back_w = count // 2
        for is_front, start, width in ((True, 0, front_w), (False, front_w, back_w)):
            if width <= 0:
                continue
            ids = np.flatnonzero(leading == is_front)
            if not len(ids):
                continue
            angle = theta[ids] if is_front else np.arctan2(offsets[ids, 0], offsets[ids, 1])
            if width == 1:
                blend[ids, start] = 1.0
            else:
                position = np.clip((angle / math.pi + 0.5) * width - 0.5, 0.0, width - 1.0)
                left = np.floor(position).astype(int)
                fraction = position - left
                right = np.minimum(left + 1, width - 1)
                blend[ids, start + left] += 1.0 - fraction
                blend[ids, start + right] += fraction
    return blend


def compute_skirt_curtain_weights(cand_pts, active_skirt_bns, resolved_bones):
    """
    치마(SKIRT) 다중 구역 그룹의 후보 정점들에 대해
    허리(루트) 고정 → 밑단 점진적 증가 + 인접 구역 간 부드러운 Partition of Unity 가중치 행렬(N, M)을 반환합니다.
    """
    col_axials = []
    col_affinities = []
    for bn in active_skirt_bns:
        info_s = resolved_bones[bn]
        bentry_s = info_s["entry"]
        bparams_s = info_s["params"]
        c_pts = bentry_s.get("chain_pts") or [bentry_s["head"], bentry_s["tail"]]
        eff_r = max(0.035, float(bentry_s["radius"]) * 1.65)
        _, w_ax, w_rad = calculate_chain_polyline_weights(
            world_pts=cand_pts,
            chain_pts=c_pts,
            eff_radius=eff_r,
            falloff_p=bparams_s.get("falloff_power", 1.15),
            peak_w=bparams_s.get("peak_weight", 0.90),
            stiffness=bparams_s.get("stiffness", 0.30),
            root_pin=bparams_s.get("skirt_root_pin", 0.12),
            blend_z_span=True,
            return_axial_and_radial=True,
        )
        col_axials.append(w_ax)
        col_affinities.append(np.power(np.maximum(1e-4, w_rad), 1.5))

    aff_mat = np.stack(col_affinities, axis=0)
    aff_sum = np.maximum(1e-6, np.sum(aff_mat, axis=0, keepdims=True))
    alpha_mat = aff_mat / aff_sum
    axial_mat = np.stack(col_axials, axis=0)
    return alpha_mat * axial_mat
