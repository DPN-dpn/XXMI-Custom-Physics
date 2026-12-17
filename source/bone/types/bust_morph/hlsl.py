"""
Bust Morph ('MORPH') - 인게임 ZZMI Compute Shader HLSL 코드
"""

SIMULATE_BUST_HLSL = """// 1. 바스트 모핑 본(가슴·장식) 전용 물리 적분: 본 방향 3D 관성 + 전후·상하 탄성 및 흉부 호흡
void SimulateBust(BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b, inout float3 prev_disp, inout float3 spring_vel) {
    float3 anim_vel = raw_vel / (1.0 + length(raw_vel) * 0.5);
    float3 ext_force = -anim_vel * (12.0 * cfg.inertia_scale);

    float3 bone_axis = BONE_REST_TIP(b) - BONE_REST_ROOT(b);
    float axis_len = length(bone_axis);
    if (axis_len > 1e-4) {
        bone_axis /= axis_len;
        float axial = dot(ext_force, bone_axis);
        ext_force = (ext_force - bone_axis * axial) + bone_axis * (axial * 0.25);
    }

    if (cfg.idle_scale > 0.001) {
        float breath_t = time * (2.8 * cfg.speed) + float(b) * 0.785398;
        ext_force += float3(0.0, sin(breath_t) * 1.5, cos(breath_t) * 1.0) * cfg.idle_scale;
    }

    float active_factor = saturate(length(raw_vel) / 0.18);
    float damp_eff = cfg.damp_c * (1.0 + 0.85 * (1.0 - active_factor));

    [unroll]
    for (int step = 0; step < 4; step++) {
        float kx_mul = (prev_disp.x * cfg.side_sign < 0.0) ? 1.85 : 1.0;
        float kz_mul = (prev_disp.z < 0.0) ? 0.88 : 1.15;
        float3 stiff_vec = float3(cfg.stiff_k * kx_mul, cfg.stiff_k, cfg.stiff_k * kz_mul);
        float3 accel = ext_force - stiff_vec * prev_disp - damp_eff * spring_vel;
        spring_vel = clamp(spring_vel + accel * sub_dt, -2.5, 2.5);
        prev_disp = clamp(prev_disp + spring_vel * sub_dt, -0.035, 0.035);
    }
}
"""

APPLY_BUST_HLSL = """float3 ApplyDisp_Bust(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float4 p0 = BONE_PARAM0(b);
    float v_scale = (p0.x > 0.0001 || p0.y > 0.0001) ? p0.x : 1.0;
    float l_scale = (p0.x > 0.0001 || p0.y > 0.0001) ? p0.y : 1.0;
    disp_1 = float3(disp_1.x * l_scale, disp_1.y, disp_1.z * v_scale);
    return disp_1 * (w * BONE_SCALE(b));
}
"""
