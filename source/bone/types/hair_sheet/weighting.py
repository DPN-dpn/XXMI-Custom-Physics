"""
Hair Sheet ('HAIR_SHEET') - 다중 줄 연속 커튼(Partition of Unity) 가중치 계산
"""

import numpy as np
from ....core.math_weights import calculate_chain_polyline_weights


def compute_sheet_curtain_weights(cand_pts, active_sheet_bns, resolved_bones):
    """
    와이드 헤어(HAIR_SHEET) 다중 줄 그룹의 후보 정점들에 대해
    인접 줄 간 단차나 골짜기가 전혀 생기지 않는 연속 커튼(Partition of Unity) 가중치 행렬(M, N)을 반환합니다.
    """
    col_axials = []
    col_affinities = []
    for bn in active_sheet_bns:
        info_s = resolved_bones[bn]
        bentry_s = info_s["entry"]
        bparams_s = info_s["params"]
        c_pts = bentry_s.get("chain_pts") or [bentry_s["head"], bentry_s["tail"]]
        eff_r = max(0.025, float(bentry_s["radius"]) * 1.35)
        _, w_ax, w_rad = calculate_chain_polyline_weights(
            world_pts=cand_pts,
            chain_pts=c_pts,
            eff_radius=eff_r,
            falloff_p=bparams_s["falloff_power"],
            peak_w=bparams_s["peak_weight"],
            stiffness=bparams_s.get("stiffness", 0.35),
            root_pin=bparams_s.get("hair_root_pin", 0.035),
            blend_z_span=True,
            return_axial_and_radial=True,
        )
        col_axials.append(w_ax)
        col_affinities.append(np.power(np.maximum(1e-4, w_rad), 1.35))

    aff_mat = np.stack(col_affinities, axis=0)
    aff_sum = np.maximum(1e-6, np.sum(aff_mat, axis=0, keepdims=True))
    alpha_mat = aff_mat / aff_sum
    axial_mat = np.stack(col_axials, axis=0)
    return alpha_mat * axial_mat
