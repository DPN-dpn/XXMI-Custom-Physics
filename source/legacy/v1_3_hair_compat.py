"""
[Legacy Compat: < v1.3.0]
v1.3 이전(Pre-XPBD) 구버전 헤어 3노드 HLSL 폴백(SimulateHairStrand / SimulateHairSheet) 및
구 .blend 파일 호환용 hair_whip / hair_wave 속성 정의.
v1.3 미만으로 주입된 모드의 공용 런타임 폴백 지원을 중단할 때 이 파일을 제거합니다.
"""

import bpy


def legacy_hair_whip_wave_annotations():
    """Hidden Blender PropertyGroup annotations kept so pre-v1.3 .blend files load cleanly."""
    return {
        "hair_whip": bpy.props.FloatProperty(
            name="끝단 채찍 휘어짐",
            description="레거시 호환용 파라미터 (< v1.3)",
            default=0.90,
            min=0.0,
            max=3.0,
            step=5,
            precision=2,
        ),
        "hair_wave": bpy.props.FloatProperty(
            name="S자 웨이브 파동",
            description="레거시 호환용 파라미터 (< v1.3)",
            default=0.65,
            min=0.0,
            max=3.0,
            step=5,
            precision=2,
        ),
    }


LEGACY_SIMULATE_HAIR_STRAND_HLSL = """// [Legacy < v1.3] 3. 갈래형 헤어 본 폴백
void SimulateHairStrand(
    BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b,
    float3 vanilla_dir, float vanilla_stimulus, float road_bounce, float turn_rate,
    inout float3 d1, inout float3 v1,
    inout float3 d2, inout float3 v2,
    inout float3 d3, inout float3 v3,
    inout float wave_phase
) {
    float3 R0 = BONE_REST_ROOT(b);
    float3 R3 = BONE_REST_TIP(b);
    float chain_len = length(R3 - R0);
    if (chain_len < 0.10) chain_len = 0.90;
    float L1 = chain_len * 0.333;
    float L2 = chain_len * 0.333;
    float L3 = chain_len * 0.334;

    float side = cfg.side_sign;
    float s = vanilla_stimulus;

    float wing_idle = max(0.40, cfg.idle_scale);
    float3 f_wing1 = float3(side * 0.06, 0.015, 0.015) * wing_idle;
    float3 f_wing2 = float3(side * 0.14, 0.035, 0.035) * wing_idle;
    float3 f_wing3 = float3(side * 0.24, 0.060, 0.060) * wing_idle;

    float3 f_trail = vanilla_dir * (s * 0.35 * max(0.4, cfg.inertia_scale));
    f_trail.y = max(0.0, f_trail.y);

    float lift_power = (s * s) * 0.22 * max(0.5, cfg.inertia_scale);
    float3 f_lift = float3(0.0, 0.0, lift_power);
    float3 f_spread = float3(side * (s * 0.10), 0.0, 0.0);
    float3 f_aero = f_trail + f_lift + f_spread;

    float3 f_bounce = float3(0.0, 0.0, road_bounce);
    float3 f_turn = float3(-turn_rate * 0.15, 0.0, 0.0);

    float wave_freq = (2.2 + s * 2.5) * max(0.4, cfg.speed);
    float t_flapp = time * wave_freq;
    float p1 = t_flapp + side * 0.50;
    float p2 = p1 - 0.90;
    float p3 = p1 - 1.80;

    float flapp_amp = (0.012 + s * 0.028) * max(0.3, cfg.idle_scale);
    float3 flapp1 = float3(sin(p1) * 0.40, cos(p1 * 0.80) * 0.50, sin(p1 * 1.20) * 0.30) * flapp_amp;
    float3 flapp2 = float3(sin(p2) * 0.80, cos(p2 * 0.80) * 1.00, sin(p2 * 1.20) * 0.60) * flapp_amp;
    float3 flapp3 = float3(sin(p3) * 1.40, cos(p3 * 0.80) * 1.60, sin(p3 * 1.20) * 1.00) * flapp_amp;

    float3 target_disp1 = f_wing1 + f_aero * 0.25 + f_bounce * 0.25 + flapp1 + f_turn * 0.25;
    float3 target_disp2 = f_wing2 + f_aero * 0.65 + f_bounce * 0.65 + flapp2 + f_turn * 0.65;
    float3 target_disp3 = f_wing3 + f_aero * 1.20 + f_bounce * 1.35 + flapp3 + f_turn * 1.00;

    float h1 = length(target_disp1.xy);
    float h2 = length(target_disp2.xy);
    float h3 = length(target_disp3.xy);

    target_disp1.z += (h1 * h1) / (2.0 * max(0.20, L1));
    target_disp2.z += (h2 * h2) / (2.0 * max(0.40, L1 + L2));
    target_disp3.z += (h3 * h3) / (2.0 * max(0.60, chain_len));

    float omega = 12.0;
    float k_spring = omega * omega;
    float c_damp = 2.0 * omega * 0.65;

    [unroll]
    for (int step = 0; step < 4; step++) {
        float3 bend2 = d2 - d1;
        float3 bend3 = d3 - d2;

        float3 a1 = (target_disp1 - d1) * k_spring + bend2 * (k_spring * 0.35) - v1 * c_damp;
        float3 a2 = (target_disp2 - d2) * k_spring - bend2 * (k_spring * 0.35) + bend3 * (k_spring * 0.35) - v2 * c_damp;
        float3 a3 = (target_disp3 - d3) * k_spring - bend3 * (k_spring * 0.35) - v3 * c_damp;

        v1 += a1 * sub_dt;
        v2 += a2 * sub_dt;
        v3 += a3 * sub_dt;

        d1 += v1 * sub_dt;
        d2 += v2 * sub_dt;
        d3 += v3 * sub_dt;

        float max_d1 = L1 * 0.75;
        float max_d2 = (L1 + L2) * 0.85;
        float max_d3 = chain_len * 0.95;

        float len1 = length(d1);
        if (len1 > max_d1 && len1 > 1e-5) d1 = (d1 / len1) * max_d1;
        float len2 = length(d2);
        if (len2 > max_d2 && len2 > 1e-5) d2 = (d2 / len2) * max_d2;
        float len3 = length(d3);
        if (len3 > max_d3 && len3 > 1e-5) d3 = (d3 / len3) * max_d3;
    }
}
"""

LEGACY_APPLY_HAIR_STRAND_HLSL = """float3 ApplyDisp_HairStrand(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float3 disp_2 = PhysState[base_slot + 3].xyz;
    float3 disp_3 = PhysState[base_slot + 5].xyz;

    float u = saturate(w / PEAK_WEIGHT(b));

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

LEGACY_SIMULATE_HAIR_SHEET_HLSL = """// [Legacy < v1.3] 4. 와이드 헤어 본 폴백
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

LEGACY_APPLY_HAIR_SHEET_HLSL = """float3 ApplyDisp_HairSheet(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float3 disp_2 = PhysState[base_slot + 3].xyz;
    float3 disp_3 = PhysState[base_slot + 5].xyz;

    float u = saturate(w / PEAK_WEIGHT(b));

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
