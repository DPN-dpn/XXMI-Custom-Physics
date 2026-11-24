"""
Hair Strand ('HAIR_STRAND') - 다관절 폴리라인 체인 가중치 계산
"""

from ....core.math_weights import calculate_chain_polyline_weights


def calculate_hair_chain_weights_vectorized(
    world_pts,
    chain_pts,
    eff_radius,
    falloff_p=1.0,
    peak_w=0.65,
    lock_registered=True,
):
    """
    다관절 체인 폴리라인 [P_0 -> P_1 -> ... -> P_K]을 따라
    선택된 가닥의 웨이트에는 길이 방향 감쇠를 적용하지 않습니다.
    """
    return calculate_chain_polyline_weights(
        world_pts=world_pts,
        chain_pts=chain_pts,
        eff_radius=eff_radius,
        falloff_p=falloff_p,
        peak_w=peak_w,
        blend_z_span=False,
        lock_registered=lock_registered,
        axial_falloff=False,
    )
