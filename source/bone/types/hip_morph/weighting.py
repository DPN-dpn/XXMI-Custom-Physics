"""
Hip Morph ('HIP_MORPH') - 해부학적 돔 가중치 계산
"""

from ....core.math_weights import calculate_anatomical_dome_weights


def calculate_hip_weights(world_pts, head, tail_or_fwd, eff_radius, falloff_p=1.0, peak_w=0.80):
    """
    해부학적 앵커 본 세그먼트[Head -> Tail] 기반 3D 이중 감쇠(전방 깊이 Smoothstep + 방사형 Hann Cosine)
    """
    return calculate_anatomical_dome_weights(
        world_pts, head, tail_or_fwd, eff_radius, falloff_p=falloff_p, peak_w=peak_w
    )


__all__ = ["calculate_hip_weights"]
