"""
Hair Ahoge ('HAIR_AHOGE') - 인게임 ZZMI Compute Shader HLSL 코드
"""

SIMULATE_HAIR_AHOGE_HLSL = """// 6. 바보털 본 전용 (고탄성 안테나 줄기 + 통통 튀는 끝단 채찍)
void SimulateHairAhoge(
    BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b,
    inout float3 d1, inout float3 v1,
    inout float3 d2, inout float3 v2,
    inout float3 d3, inout float3 v3,
    inout float wave_phase
) {
    float3 R0 = BONE_REST_ROOT(b);
    float3 R3 = BONE_REST_TIP(b);
    float3 chain_vec = R3 - R0;
    float total_len = length(chain_vec);
    if (total_len < 0.02) total_len = 0.18;
    float seg_len = total_len / 3.0;
    float3 dir_rest = (length(chain_vec) > 1e-4) ? normalize(chain_vec) : float3(0.0, 0.0, 1.0);

    float3 R1 = R0 + dir_rest * seg_len;
    float3 R2 = R0 + dir_rest * (seg_len * 2.0);

    float3 P1 = R1 + d1;
    float3 P2 = R2 + d2;
    float3 P3 = R3 + d3;

    float3 anim_vel = raw_vel / (1.0 + length(raw_vel) * 0.35);
    float3 f_inertia = float3(-anim_vel.x * 0.60, -anim_vel.y * 0.60, -anim_vel.z * 0.50) * (6.5 * cfg.inertia_scale);

    float dt_full = sub_dt * 4.0;
    wave_phase = fmod(wave_phase + dt_full * cfg.speed * 2.20, 628.3185);
    float wind_amp = 0.025 * cfg.idle_scale;
    float3 f_wind = float3(sin(wave_phase) * 0.75, cos(wave_phase * 1.15) * 0.55, sin(wave_phase * 1.6) * 0.30) * wind_amp;

    float k_bend1 = cfg.stiff_k * 4.50;
    float k_bend2 = cfg.stiff_k * 2.60;
    float k_bend3 = cfg.stiff_k * 1.45;
    float damp_k = max(6.0, cfg.damp_c * 1.40);
    float whip_gain = 1.0 + 0.30 * cfg.whip_extra;

    [unroll]
    for (int step = 0; step < 4; step++) {
        float3 P1_old = P1;
        float3 P2_old = P2;
        float3 P3_old = P3;

        float3 T1 = R1;
        float3 d01_c = P1 - R0;
        float3 dir01_c = (length(d01_c) > 1e-4) ? normalize(d01_c) : dir_rest;
        float3 T2 = P1 + normalize(lerp(dir_rest, dir01_c, 0.45)) * seg_len;

        float3 d12_c = P2 - P1;
        float3 dir12_c = (length(d12_c) > 1e-4) ? normalize(d12_c) : dir01_c;
        float3 T3 = P2 + normalize(lerp(dir_rest, dir12_c, 0.50)) * seg_len;

        float3 a1 = f_inertia * 0.65 + f_wind * 0.45 + (T1 - P1) * k_bend1 - v1 * damp_k;
        float3 a2 = f_inertia * (0.95 * whip_gain) + f_wind * 0.85 + (T2 - P2) * k_bend2 - v2 * damp_k;
        float3 a3 = f_inertia * (1.30 * whip_gain) + f_wind * 1.25 + (T3 - P3) * k_bend3 - v3 * damp_k;

        v1 = clamp(v1 + a1 * sub_dt, float3(-3.5, -3.5, -3.5), float3(3.5, 3.5, 3.5));
        v2 = clamp(v2 + a2 * sub_dt, float3(-4.5, -4.5, -4.5), float3(4.5, 4.5, 4.5));
        v3 = clamp(v3 + a3 * sub_dt, float3(-5.5, -5.5, -5.5), float3(5.5, 5.5, 5.5));

        P1 += v1 * sub_dt;
        P2 += v2 * sub_dt;
        P3 += v3 * sub_dt;

        [unroll]
        for (int it = 0; it < 3; it++) {
            float3 d01 = P1 - R0;
            float l01 = length(d01);
            P1 = R0 + ((l01 > 1e-5) ? (d01 / l01) : dir_rest) * seg_len;

            float3 d12 = P2 - P1;
            float l12 = length(d12);
            P2 = P1 + ((l12 > 1e-5) ? (d12 / l12) : dir_rest) * seg_len;

            float3 d23 = P3 - P2;
            float l23 = length(d23);
            P3 = P2 + ((l23 > 1e-5) ? (d23 / l23) : dir_rest) * seg_len;
        }

        float inv_dt = 1.0 / max(1e-4, sub_dt);
        v1 = (P1 - P1_old) * inv_dt;
        v2 = (P2 - P2_old) * inv_dt;
        v3 = (P3 - P3_old) * inv_dt;
    }

    d1 = P1 - R1;
    d2 = P2 - R2;
    d3 = P3 - R3;
}
"""

APPLY_HAIR_AHOGE_HLSL = """float3 ApplyDisp_HairAhoge(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float4 p0 = BONE_PARAM0(b); // .x=whip, .y=wave, .z=root_pin, .w=stiff
    float u_raw = saturate(w / PEAK_WEIGHT(b));
    float r_pin = p0.z;
    float u = (r_pin > 0.001) ? saturate((u_raw - r_pin) / max(0.05, 1.0 - r_pin)) : u_raw;

    float3 disp_2 = PhysState[base_slot + 3].xyz;
    float3 disp_3 = PhysState[base_slot + 5].xyz;

    float whip_gain = clamp(p0.x, 0.2, 1.8);
    float3 d_stage3 = disp_3 * (0.85 + 0.30 * whip_gain);

    // C1 연속 구분적 스무스스텝(Smoothstep) 체인 보간
    float3 d_blend;
    if (u <= 0.333333) {
        float t = u * 3.0;
        float s = t * t * (3.0 - 2.0 * t);
        d_blend = disp_1 * s;
    } else if (u <= 0.666667) {
        float t = (u - 0.333333) * 3.0;
        float s = t * t * (3.0 - 2.0 * t);
        d_blend = lerp(disp_1, disp_2, s);
    } else {
        float t = (u - 0.666667) * 3.0;
        float s = t * t * (3.0 - 2.0 * t);
        d_blend = lerp(disp_2, d_stage3, s);
    }

    float st = clamp(BONE_SCALE(b) * PEAK_WEIGHT(b), 0.5, 1.35);
    return d_blend * st;
}
"""
