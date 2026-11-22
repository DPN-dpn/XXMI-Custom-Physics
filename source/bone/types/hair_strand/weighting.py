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
    stiffness=0.35,
    hair_part='BACK',
    root_pin=None,
    lock_registered=True,
    return_axial_and_radial=False,
    z_top_override=None,
    z_bot_override=None,
):
    """
    다관절 체인 폴리라인 [P_0 -> P_1 -> ... -> P_K]을 따라
    두피/매듭 루트 고정(Root Pinning) 및 강성(Stiffness)·감쇠(Falloff) 곡률이 반영된
    연속 체인 가중치를 산출합니다.
    """
    r_pin = float(root_pin) if root_pin is not None else 0.035
    return calculate_chain_polyline_weights(
        world_pts=world_pts,
        chain_pts=chain_pts,
        eff_radius=eff_radius,
        falloff_p=falloff_p,
        peak_w=peak_w,
        stiffness=stiffness,
        root_pin=r_pin,
        blend_z_span=True,
        lock_registered=lock_registered,
        return_axial_and_radial=return_axial_and_radial,
        z_top_override=z_top_override,
        z_bot_override=z_bot_override,
    )
