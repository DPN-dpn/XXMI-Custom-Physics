"""
Hair Sheet ('HAIR_SHEET') - 인게임 ZZMI Compute Shader HLSL 코드
"""

SIMULATE_HAIR_SHEET_HLSL = """// 4. 와이드 헤어 본 전용 (자연스러운 커튼 웨이브 + PBD 길이 불변 보존)
void SimulateHairSheet(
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
    if (total_len < 0.05) total_len = 0.80;
    float seg_len = total_len / 3.0;
    float3 dir_rest = (length(chain_vec) > 1e-4) ? normalize(chain_vec) : float3(0.0, 0.0, -1.0);

    float3 R1 = R0 + dir_rest * seg_len;
    float3 R2 = R0 + dir_rest * (seg_len * 2.0);

    float3 P1 = R1 + d1;
    float3 P2 = R2 + d2;
    float3 P3 = R3 + d3;

    float t_wave = time * (1.80 * max(0.4, cfg.speed));
    float col_shift = float(b) * 0.85;
    float base_phase = t_wave + col_shift;

    float ph1 = base_phase;
    float ph2 = base_phase - 1.20;
    float ph3 = base_phase - 2.40;

    float w1_x = sin(ph1) * 0.70 + sin(ph1 * 2.1) * 0.20;
    float w1_y = cos(ph1 * 0.85 + 0.4) * 0.45 + cos(ph1 * 1.8) * 0.15;

    float w2_x = sin(ph2) * 1.10 + sin(ph2 * 2.1) * 0.40;
    float w2_y = cos(ph2 * 0.85 + 0.4) * 0.80 + cos(ph2 * 1.8) * 0.30;

    float w3_x = sin(ph3) * 1.60 + sin(ph3 * 2.1) * 0.65;
    float w3_y = cos(ph3 * 0.85 + 0.4) * 1.20 + cos(ph3 * 1.8) * 0.50;

    float wave_amp = 0.030 * max(0.3, cfg.idle_scale) * max(0.5, cfg.whip_extra);
    float3 f_wave1 = float3(w1_x, w1_y, 0.0) * (wave_amp * 1.0);
    float3 f_wave2 = float3(w2_x, w2_y, 0.0) * (wave_amp * 1.8);
    float3 f_wave3 = float3(w3_x, w3_y, 0.0) * (wave_amp * 2.8);

    float3 f_gravity = float3(0.0, 0.0, -1.8 * max(0.3, cfg.gravity_factor + 0.5));

    float k1 = 14.0;
    float k2 = 9.0;
    float k3 = 5.5;
    float damp_k = 1.95;
    float k_wave = 5.0;

    [unroll]
    for (int step = 0; step < 4; step++) {
        float3 P1_old = P1;
        float3 P2_old = P2;
        float3 P3_old = P3;

        float3 wave_c1 = (d2 - d1) * k_wave;
        float3 wave_c2 = (d1 - d2) * k_wave + (d3 - d2) * k_wave;
        float3 wave_c3 = (d2 - d3) * (k_wave * 1.3);

        float3 a1 = (R1 - P1) * k1 + f_wave1 + wave_c1 + f_gravity * 0.50 - v1 * damp_k;
        float3 a2 = (R2 - P2) * k2 + f_wave2 + wave_c2 + f_gravity * 0.75 - v2 * damp_k;
        float3 a3 = (R3 - P3) * k3 + f_wave3 + wave_c3 + f_gravity * 1.00 - v3 * damp_k;

        v1 += a1 * sub_dt;
        v2 += a2 * sub_dt;
        v3 += a3 * sub_dt;

        P1 += v1 * sub_dt;
        P2 += v2 * sub_dt;
        P3 += v3 * sub_dt;

        // PBD 세그먼트 길이 불변 투영
        float3 d01 = P1 - R0;
        float l01 = length(d01);
        float3 dir01 = (l01 > 1e-5) ? (d01 / l01) : dir_rest;
        P1 = R0 + dir01 * seg_len;

        float3 d12 = P2 - P1;
        float l12 = length(d12);
        float3 dir12 = (l12 > 1e-5) ? (d12 / l12) : dir01;
        P2 = P1 + dir12 * seg_len;

        float3 d23 = P3 - P2;
        float l23 = length(d23);
        float3 dir23 = (l23 > 1e-5) ? (d23 / l23) : dir12;
        P3 = P2 + dir23 * seg_len;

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

APPLY_HAIR_SHEET_HLSL = """float3 ApplyDisp_HairSheet(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float3 disp_2 = PhysState[base_slot + 3].xyz;
    float3 disp_3 = PhysState[base_slot + 5].xyz;

    float u = saturate(w / PEAK_WEIGHT(b));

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
        d_blend = lerp(disp_2, disp_3, s);
    }

    return d_blend;
}
"""
