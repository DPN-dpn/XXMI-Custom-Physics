"""
Skirt ('SKIRT') - 인게임 HLSL 모션/변형 셰이더 조각
"""

SIMULATE_SKIRT_HLSL = """
void SimulateSkirt(BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b, inout float3 prev_disp, inout float3 spring_vel)
{
    float3 ext_f = float3(-raw_vel.x, -raw_vel.y * 0.5, -raw_vel.z) * cfg.inertia_scale;
    float3 f = ext_f - cfg.stiff_k * prev_disp - cfg.damp_c * spring_vel;
    spring_vel = clamp(spring_vel + f * sub_dt, -8.0, 8.0);
    prev_disp = clamp(prev_disp + spring_vel * sub_dt, -0.8, 0.8);
}
"""

APPLY_SKIRT_HLSL = """
float3 ApplyDisp_Skirt(uint b, float w, float3 v_pos)
{
    return PhysState[b * 8].xyz * (BONE_SCALE(b) * w);
}
"""
