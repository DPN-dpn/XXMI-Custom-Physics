"""
Hair Bun ('HAIR_BUN') - 덩어리/롤빵 헤어 가중치 계산
"""

import math
import numpy as np


def compute_bun_weights(world_pts, head, tail, eff_radius, falloff_p=1.10, peak_w=0.55):
    axis = tail - head
    axis_len = float(np.linalg.norm(axis))
    if axis_len < 1e-5:
        axis_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        axis_len = eff_radius
    else:
        axis_dir = axis / axis_len

    rel = world_pts - head
    proj = np.clip((rel @ axis_dir) / max(eff_radius, axis_len * 1.4), 0.0, 1.0)
    dist = np.linalg.norm(world_pts - tail, axis=1)
    radial = np.clip(1.0 - (dist / (eff_radius * 1.6)), 0.0, 1.0)
    w_axial = np.power(0.5 - 0.5 * np.cos(math.pi * proj), falloff_p * 0.65)
    w_rad = 0.5 - 0.5 * np.cos(math.pi * radial)
    return peak_w * np.clip(w_axial * (0.45 + 0.55 * w_rad), 0.0, 1.0)
