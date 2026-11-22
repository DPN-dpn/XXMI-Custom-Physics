"""
Hair Strand ('HAIR_STRAND') - 인게임 ZZMI Compute Shader HLSL 코드
[A+C 융합] 범용 숏컷 역학 추출 + 다관절 아케이드 게임풍 물리 합성
"""

SIMULATE_HAIR_STRAND_HLSL = """// 3. 갈래형 헤어 본 전용 (아케이드 날개 실루엣 + 속도 양력 + 노면 진동 바운스 + 코너링 원심력)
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

    // [모듈 C] 1. 아케이드 날개형 기본 실루엣 (Wing Silhouette: 양옆 25~35도 시원한 볼륨 전개)
    // 얌전하게 밑으로 축 처지지 않고, 가만히 서 있거나 저속 주행 시에도 풍성하고 예쁜 A-to-Wing 자세 유지
    float wing_idle = max(0.40, cfg.idle_scale);
    float3 f_wing1 = float3(side * 0.06, 0.015, 0.015) * wing_idle;
    float3 f_wing2 = float3(side * 0.14, 0.035, 0.035) * wing_idle;
    float3 f_wing3 = float3(side * 0.24, 0.060, 0.060) * wing_idle;

    // [모듈 C] 2. 속도 비례 공기역학 양력 (Aerodynamic Lift & Air Trail)
    // 달릴 때 뒤로 밀리는 힘 + 위쪽(+Z)으로 활짝 솟구쳐 떠오르는 양력(Lift) + 익폭 확장(Spread)
    float3 f_trail = vanilla_dir * (s * 0.35 * max(0.4, cfg.inertia_scale));
    f_trail.y = max(0.0, f_trail.y); // 몸통 전방 파고듦 원천 차단

    float lift_power = (s * s) * 0.22 * max(0.5, cfg.inertia_scale);
    float3 f_lift = float3(0.0, 0.0, lift_power);
    float3 f_spread = float3(side * (s * 0.10), 0.0, 0.0);
    float3 f_aero = f_trail + f_lift + f_spread;

    // [모듈 A 융합] 3. 노면 진동 바운스 연동 (Road Bounce Resonance: 스쿠터 덜컹거림에 맞춰 통통 튐)
    float3 f_bounce = float3(0.0, 0.0, road_bounce);

    // [모듈 A 융합] 4. 코너링 횡방향 원심력 (Centrifugal Sway)
    float3 f_turn = float3(-turn_rate * 0.15, 0.0, 0.0);

    // 5. 다관절 펄럭임 파동 (Flapping Flutter Wave)
    float wave_freq = (2.2 + s * 2.5) * max(0.4, cfg.speed);
    float t_flapp = time * wave_freq;
    float p1 = t_flapp + side * 0.50;
    float p2 = p1 - 0.90;
    float p3 = p1 - 1.80;

    float flapp_amp = (0.012 + s * 0.028) * max(0.3, cfg.idle_scale);
    float3 flapp1 = float3(sin(p1) * 0.40, cos(p1 * 0.80) * 0.50, sin(p1 * 1.20) * 0.30) * flapp_amp;
    float3 flapp2 = float3(sin(p2) * 0.80, cos(p2 * 0.80) * 1.00, sin(p2 * 1.20) * 0.60) * flapp_amp;
    float3 flapp3 = float3(sin(p3) * 1.40, cos(p3 * 0.80) * 1.60, sin(p3 * 1.20) * 1.00) * flapp_amp;

    // 6. 각 마디별 점진적 목표 변위 합성 (뿌리는 탄탄하게, 끝단으로 갈수록 크게 증폭)
    float3 target_disp1 = f_wing1 + f_aero * 0.25 + f_bounce * 0.25 + flapp1 + f_turn * 0.25;
    float3 target_disp2 = f_wing2 + f_aero * 0.65 + f_bounce * 0.65 + flapp2 + f_turn * 0.65;
    float3 target_disp3 = f_wing3 + f_aero * 1.20 + f_bounce * 1.35 + flapp3 + f_turn * 1.00;

    // 7. 구면 호(Arc) 곡률 보정 (수평으로 날리는 만큼 위로 들려 길이가 절대 늘어나지 않음: Zero Stretch)
    float h1 = length(target_disp1.xy);
    float h2 = length(target_disp2.xy);
    float h3 = length(target_disp3.xy);

    target_disp1.z += (h1 * h1) / (2.0 * max(0.20, L1));
    target_disp2.z += (h2 * h2) / (2.0 * max(0.40, L1 + L2));
    target_disp3.z += (h3 * h3) / (2.0 * max(0.60, chain_len));

    // 8. 2차 스프링-감쇠 물리 적분 (마디 간 굽힘 탄성으로 각목화 원천 방지 및 우아한 포물선 형성)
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

        // 마디별 최대 회절각 안전 클램프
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

APPLY_HAIR_STRAND_HLSL = """float3 ApplyDisp_HairStrand(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float3 disp_2 = PhysState[base_slot + 3].xyz;
    float3 disp_3 = PhysState[base_slot + 5].xyz;

    float u = saturate(w / PEAK_WEIGHT(b));

    // C1 연속 구분적 스무스스텝(Smoothstep) 체인 보간 (단면 수축 및 비틀림 100% 방지)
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
