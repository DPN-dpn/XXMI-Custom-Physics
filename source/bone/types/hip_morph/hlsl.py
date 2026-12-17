"""
Hip Morph ('HIP_MORPH') - 인게임 ZZMI Compute Shader HLSL 코드
"""

SIMULATE_HIP_HLSL = """// 2. 힙 모핑 본(엉덩이) 전용 물리 적분: 절제된 진폭 + 비선형 콜라겐 경화(과도한 압축·인장 방지) + 보행 스윙->상하 리프트 변환
void SimulateHip(BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b, inout float3 prev_disp, inout float3 spring_vel) {
    float3 anim_vel = raw_vel / (1.0 + length(raw_vel) * 0.65);
    float side_sign = cfg.side_sign;

    float3 hip_drive = float3(
        -anim_vel.x * 0.75 + side_sign * anim_vel.y * 0.20,
        -anim_vel.y * 0.08,
        -anim_vel.z * 0.85 + anim_vel.y * 0.55
    );
    float3 ext_force = hip_drive * (8.5 * cfg.inertia_scale);

    if (cfg.idle_scale > 0.001) {
        float sway_t = time * (2.0 * cfg.speed) + float(b) * 1.570796;
        ext_force += float3(sin(sway_t) * 0.35, 0.0, cos(sway_t) * 0.60) * cfg.idle_scale;
    }

    float active_factor = saturate(length(raw_vel) / 0.18);
    float damp_mul = 1.0 + 0.85 * (1.0 - active_factor);

    float3 stiff_base = float3(cfg.stiff_k * 1.35, cfg.stiff_k * 2.4, cfg.stiff_k * 1.35);
    float3 damp_vec   = float3(cfg.damp_c * 1.25,  cfg.damp_c * 1.8,  cfg.damp_c * 1.25) * damp_mul;

    [unroll]
    for (int step = 0; step < 4; step++) {
        float nonlin = 1.0 + dot(prev_disp, prev_disp) * 2200.0;
        float kx_mul = (prev_disp.x * side_sign < 0.0) ? 2.10 : 1.0;
        float kz_mul = (prev_disp.z < 0.0) ? 0.88 : 1.15;
        float3 stiff_vec = float3(stiff_base.x * kx_mul, stiff_base.y, stiff_base.z * kz_mul);
        float3 accel = ext_force - (stiff_vec * nonlin) * prev_disp - damp_vec * spring_vel;
        spring_vel = clamp(spring_vel + accel * sub_dt, float3(-1.5, -0.6, -1.8), float3(1.5, 0.6, 1.8));
        prev_disp  = clamp(prev_disp + spring_vel * sub_dt, float3(-0.012, -0.002, -0.016), float3(0.012, 0.005, 0.016));
    }
}
"""

APPLY_HIP_HLSL = """float3 ApplyDisp_Hip(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float3 raw_disp = disp_1;
    float raw_len = length(raw_disp);
    if (raw_len > 1e-5) {
        float max_hip_disp = 0.015;
        float sat_len = max_hip_disp * (raw_len / (raw_len + max_hip_disp * 0.85));
        raw_disp *= (sat_len / raw_len);
    }
    float3 hip_arc = float3(
        raw_disp.x,
        max(0.0, raw_disp.y * 0.25) + abs(raw_disp.z) * 0.16 - raw_disp.z * 0.08,
        raw_disp.z
    );
    float4 p0 = BONE_PARAM0(b);
    float v_scale = (p0.x > 0.0001 || p0.y > 0.0001) ? p0.x : 1.0;
    float l_scale = (p0.x > 0.0001 || p0.y > 0.0001) ? p0.y : 1.0;
    hip_arc = float3(hip_arc.x * l_scale, hip_arc.y, hip_arc.z * v_scale);
    return hip_arc * (w * BONE_SCALE(b));
}
"""
