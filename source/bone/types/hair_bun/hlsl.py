"""
Hair Bun ('HAIR_BUN') - 인게임 ZZMI Compute Shader HLSL 코드
"""

SIMULATE_HAIR_BUN_HLSL = """// 5. 롤빵/덩어리 헤어 본 전용 (단일 탄성 덩어리 스프링 - 찰랑임 없이 통통 튀는 복원)
void SimulateHairBun(BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b, inout float3 prev_disp, inout float3 spring_vel) {
    float3 anim_vel = raw_vel / (1.0 + length(raw_vel) * 0.50);
    float3 ext_force = -anim_vel * (11.0 * cfg.inertia_scale);

    if (cfg.idle_scale > 0.001) {
        float ph = time * (3.2 * cfg.speed) + float(b) * 1.15;
        ext_force += float3(sin(ph) * 0.45, sin(ph * 0.7) * 0.35, cos(ph * 1.1) * 0.65) * cfg.idle_scale;
    }

    float bun_stiff = cfg.stiff_k * 1.45;
    float bun_damp  = cfg.damp_c * 1.15;

    [unroll]
    for (int step = 0; step < 4; step++) {
        float nonlin = 1.0 + dot(prev_disp, prev_disp) * 1200.0;
        float3 accel = ext_force - (bun_stiff * nonlin) * prev_disp - bun_damp * spring_vel;
        spring_vel = clamp(spring_vel + accel * sub_dt, -2.5, 2.5);
        prev_disp  = clamp(prev_disp + spring_vel * sub_dt, -0.028, 0.028);
    }
}
"""

APPLY_HAIR_BUN_HLSL = """float3 ApplyDisp_HairBun(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    return disp_1 * (w * BONE_SCALE(b));
}
"""
