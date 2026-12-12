"""
Skirt ('SKIRT') - 블렌더 프리뷰용 치마 ODE 및 폴백 변위
"""

import math
import numpy as np


def simulate_skirt_ode(b_params, state, accel_vec, time_val, sub_dt, b_idx, max_disp):
    """치마 구역의 기본 탄성 변위 시뮬레이션 (체인 노드 미사용 폴백)."""
    swing = float(b_params.get("skirt_lift", 1.0))
    spin = float(b_params.get("skirt_spin", 1.0))
    recovery = max(0.04, float(b_params.get("skirt_recovery", 0.28)))
    stiff_k = min(90.0, max(12.0, 14.0 / recovery))
    damp_c = min(18.0, max(2.5, 4.5 / max(0.2, math.sqrt(recovery))))

    dx, dy, dz = state["disp"]
    vx, vy, vz = state["vel"]

    ax, ay, az = float(accel_vec[0]), float(accel_vec[1]), float(accel_vec[2])
    # 회전/이동 자극에 따른 치마 플레어 + 관성
    fx = (-ax * (0.35 + 0.25 * spin) - stiff_k * dx - damp_c * vx) * max(0.2, swing)
    fy = (-ay * (0.35 + 0.25 * spin) - stiff_k * dy - damp_c * vy) * max(0.2, swing)
    fz = (-az * 0.20 - stiff_k * dz - damp_c * vz)

    vx = max(-6.0, min(6.0, vx + fx * sub_dt))
    vy = max(-6.0, min(6.0, vy + fy * sub_dt))
    vz = max(-6.0, min(6.0, vz + fz * sub_dt))
    dx = max(-max_disp, min(max_disp, dx + vx * sub_dt))
    dy = max(-max_disp, min(max_disp, dy + vy * sub_dt))
    dz = max(-max_disp, min(max_disp, dz + vz * sub_dt))

    state["disp"] = [dx, dy, dz]
    state["vel"] = [vx, vy, vz]


def eval_skirt_vertex_disp(w, w_arr, disp_vec, up_vec, right_vec, fwd_vec, b_params, extra):
    """폴백 변위 평가."""
    return (
        right_vec * (disp_vec[0] * w)
        + fwd_vec * (disp_vec[1] * w)
        + up_vec * (disp_vec[2] * w)
    )
