// ============================================================================
// XXMI Custom Physics - SRMI Compute Shader (Modular Plugin Architecture)
#define XXMI_WORLD_CHAIN_FOLLOW 1
#define XXMI_SRMI_DRAW_FRAME 1
#define XXMI_VERTEX_STRIDE_56 1
// ============================================================================
struct Vertex {
    float3 position;
    float3 normal;
    float4 tangent;
    float4 tangent1;
};

Texture1D<float4> IniParams : register(t120);
StructuredBuffer<Vertex> LiveMesh : register(t50);
StructuredBuffer<Vertex> BaseMesh : register(t52);
StructuredBuffer<float> Weights : register(t53);
RWStructuredBuffer<Vertex> Output : register(u5);
RWStructuredBuffer<float4> PhysState : register(u6);

StructuredBuffer<uint> PhysicsConfig : register(t55);
struct BoneConfig {
    uint root_idx;
    uint aux_idx;
    uint bone_type;
    uint chain_segs;
    float stiff_k;
    float damp_c;
    float inertia_scale;
    float idle_scale;
    float speed;
    float whip_extra;
    float gravity_factor;
    float side_sign;
    float head_cancel;
};
#define NUM_BONES (PhysicsConfig[0 + 0])
#define VERTEX_COUNT (PhysicsConfig[1 + 0])
#define MAX_DISP (asfloat(PhysicsConfig[2 + 0]))
float BONE_SCALE(uint b) { return asfloat(PhysicsConfig[3 + NUM_BONES * 0 + b * 1 + 0]); }
float PEAK_WEIGHT(uint b) { return asfloat(PhysicsConfig[3 + NUM_BONES * 1 + b * 1 + 0]); }
uint BONE_TYPE(uint b) { return PhysicsConfig[3 + NUM_BONES * 2 + b * 1 + 0]; }
float4 BONE_PARAM0(uint b) { return float4(asfloat(PhysicsConfig[3 + NUM_BONES * 3 + b * 4 + 0]), asfloat(PhysicsConfig[3 + NUM_BONES * 3 + b * 4 + 1]), asfloat(PhysicsConfig[3 + NUM_BONES * 3 + b * 4 + 2]), asfloat(PhysicsConfig[3 + NUM_BONES * 3 + b * 4 + 3])); }
float3 BONE_REST_ROOT(uint b) { return float3(asfloat(PhysicsConfig[3 + NUM_BONES * 7 + b * 3 + 0]), asfloat(PhysicsConfig[3 + NUM_BONES * 7 + b * 3 + 1]), asfloat(PhysicsConfig[3 + NUM_BONES * 7 + b * 3 + 2])); }
float3 BONE_REST_TIP(uint b) { return float3(asfloat(PhysicsConfig[3 + NUM_BONES * 10 + b * 3 + 0]), asfloat(PhysicsConfig[3 + NUM_BONES * 10 + b * 3 + 1]), asfloat(PhysicsConfig[3 + NUM_BONES * 10 + b * 3 + 2])); }
BoneConfig BONES(uint b) { BoneConfig cfg; cfg.root_idx = PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 0]; cfg.aux_idx = PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 1]; cfg.bone_type = PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 2]; cfg.chain_segs = PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 3]; cfg.stiff_k = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 4]); cfg.damp_c = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 5]); cfg.inertia_scale = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 6]); cfg.idle_scale = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 7]); cfg.speed = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 8]); cfg.whip_extra = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 9]); cfg.gravity_factor = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 10]); cfg.side_sign = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 11]); cfg.head_cancel = asfloat(PhysicsConfig[3 + NUM_BONES * 13 + b * 13 + 12]); return cfg; }


StructuredBuffer<float4> ChainFrames : register(t58);

uint ChainSegmentCount(uint bone, uint boneCount)
{
    uint rows, stride;
    ChainFrames.GetDimensions(rows, stride);
    if (rows < boneCount * 9 + 1 || ChainFrames[0].x != 31711.0)
        return 0;
    return min(8u, (uint)ChainFrames[1 + bone * 9].w);
}

uint ChainColliderCount(uint boneCount)
{
    uint rows, stride;
    ChainFrames.GetDimensions(rows, stride);
    if (rows < boneCount * 9 + 1 || ChainFrames[0].x != 31711.0)
        return 0;
    uint count = min(12u, (uint)ChainFrames[0].y);
    return (rows >= boneCount * 9 + 1 + count) ? count : 0;
}



uint ChainNodeStateBase(uint bone)
{
    return NUM_BONES * 8 + 24 + bone * 17;
}

bool HasChainNodeState(uint bone)
{
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    return rows >= ChainNodeStateBase(bone) + 17;
}

float3 ChainNodeOffset(uint bone, uint node)
{
    return PhysState[ChainNodeStateBase(bone) + 1 + node * 2].xyz;
}


// 1. 바스트 모핑 본(가슴·장식) 전용 물리 적분: 본 방향 3D 관성 + 전후·상하 탄성 및 흉부 호흡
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

// 6. 바보털 본 전용 (고탄성 안테나 줄기 + 통통 튀는 끝단 채찍)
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

// 5. 롤빵/덩어리 헤어 본 전용 (단일 탄성 덩어리 스프링 - 찰랑임 없이 통통 튀는 복원)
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

// 4. 와이드 헤어 본 전용 (자연스러운 커튼 웨이브 + PBD 길이 불변 보존)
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

// 3. 갈래형 헤어 본 전용 (아케이드 날개 실루엣 + 속도 양력 + 노면 진동 바운스 + 코너링 원심력)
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

float3 LimitStrandVector(float3 value, float maxLength)
{
    return value * min(1.0, maxLength / max(length(value), 1e-8));
}

float4 StrandQuatProd(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

float4 StrandQuatInv(float4 q)
{
    return float4(-q.xyz, q.w);
}

float3 StrandRotateVec(float3 v, float4 q)
{
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

float4 StrandExpAngle(float3 a)
{
    float r = length(a);
    return float4(a * (r < 1e-6 ? 0.5 : sin(r * 0.5) / r), cos(r * 0.5));
}

float3 StrandLogAngle(float4 q)
{
    if (q.w < 0.0) q = -q;
    float r = length(q.xyz);
    return q.xyz * (r < 1e-6 ? 2.0 : 2.0 * atan2(r, q.w) / r);
}

float4 StrandFromToQuat(float3 a, float3 b)
{
    float d = dot(a, b);
    if (d < -0.9999) {
        float3 ortho = abs(a.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        return float4(normalize(cross(a, ortho)), 0.0);
    }
    return normalize(float4(cross(a, b), 1.0 + d));
}

float3 StrandClampCone(float3 dir, float3 refDir, float maxAngle)
{
    float cosMax = cos(maxAngle);
    float c = dot(dir, refDir);
    if (c >= cosMax)
        return dir;
    float3 perp = dir - refDir * c;
    float perpLen = length(perp);
    if (perpLen < 1e-6)
        return refDir;
    return normalize(refDir * cosMax + (perp / perpLen) * sin(maxAngle));
}

float4 StrandFrameQuat(float3x3 m)
{
    float4 d = float4(
        1.0 + m[0][0] - m[1][1] - m[2][2],
        1.0 - m[0][0] + m[1][1] - m[2][2],
        1.0 - m[0][0] - m[1][1] + m[2][2],
        1.0 + m[0][0] + m[1][1] + m[2][2]
    );
    float3 s = float3(m[0][1] + m[1][0], m[0][2] + m[2][0], m[1][2] + m[2][1]);
    float3 a = float3(m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]);
    float k = max(max(d.x, d.y), max(d.z, d.w));
    return normalize(
        k == d.w ? float4(a, d.w) :
        k == d.x ? float4(d.x, s.x, s.y, a.x) :
        k == d.y ? float4(s.x, d.y, s.z, a.y) :
                   float4(s.y, s.z, d.z, a.z)
    );
}

float3 StrandClampUV(float3 dir, float3 refDir, float3 worldUp, float limitUDeg, float limitVDeg)
{
    float3 side = cross(refDir, worldUp);
    float sLen = length(side);
    if (sLen < 1e-4) {
        float3 alt = (abs(refDir.x) < 0.9) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        side = cross(refDir, alt);
        sLen = length(side);
    }
    float3 uSide = side / max(sLen, 1e-6);
    float3 vUp = normalize(cross(uSide, refDir));
    float along = max(1e-4, dot(dir, refDir));
    float tanU = tan(radians(clamp(limitUDeg, 1.0, 85.0)));
    float tanV = tan(radians(clamp(limitVDeg, 1.0, 85.0)));
    float du = clamp(dot(dir, uSide) / along, -tanU, tanU);
    float dv = clamp(dot(dir, vUp) / along, -tanV, tanV);
    return normalize(refDir + uSide * du + vUp * dv);
}

void SimulateStrandNodes(BoneConfig cfg, uint bone, float3 inputVelocity, float3 headTurn, float time,
                         float dt, bool reset)
{
    uint count = ChainSegmentCount(bone, NUM_BONES);
    if (count == 0 || !HasChainNodeState(bone))
        return;

    uint base = 1 + bone * 9;
    uint state = ChainNodeStateBase(bone);
    float4 last = PhysState[state];

#ifdef XXMI_ZZMI_Z_UP
    float3 restUp = float3(0.0, 0.0, 1.0);
#else
    float3 restUp = float3(0.0, 1.0, 0.0);
#endif

    // Resolve Rest -> World attachment rotation matrix when world tracking is available.
    bool useWorld = false;
    uint extra = 0;
    uint stateRows = 0;
    float3x3 M_rest_to_world = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    float3x3 restBasis = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    float3x3 liveHead = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    float3x3 worldMat = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    float3 worldUp = restUp;
    float4 headQuat = float4(0.0, 0.0, 0.0, 1.0);

    bool objectDiscontinuous = false;
#ifdef XXMI_WORLD_CHAIN_FOLLOW
    uint headSlot = 25 * NUM_BONES + 24;
    uint objectSlot = 8 * NUM_BONES + 13;
    uint restSlot = 8 * NUM_BONES + 21;
    extra = headSlot + 3 + 25 * bone;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    stateRows = rows;
    if (rows >= extra + 25) {
#ifdef XXMI_SRMI_DRAW_FRAME
        objectSlot++;
        bool sampleValid = PhysState[objectSlot].w > 0.0
                        && PhysState[headSlot + 1].w > 0.5 && PhysState[restSlot].w == 2.0;
        if (!sampleValid)
            return;
#else
        bool sampleValid = PhysState[headSlot + 1].w > 0.5 && PhysState[restSlot].w == 2.0;
        if (!sampleValid)
            PhysState[extra].w = 0.0;
        if (PhysState[objectSlot - 1].w > 0.5 && PhysState[objectSlot - 1].z < 0.5)
            objectDiscontinuous = true;
#endif
        if (sampleValid) {
            float3 hx = PhysState[headSlot].xyz;
            float3 hy = PhysState[headSlot + 1].xyz;
            restBasis = float3x3(PhysState[restSlot].xyz, PhysState[restSlot + 1].xyz, PhysState[restSlot + 2].xyz);
            liveHead = float3x3(hx, hy, cross(hx, hy));
            worldMat = float3x3(PhysState[objectSlot].xyz, PhysState[objectSlot + 1].xyz, PhysState[objectSlot + 2].xyz);
            M_rest_to_world = mul(mul(transpose(restBasis), liveHead), worldMat);
            // Both ZZMI and SRMI run in Unity world space (+Y up).
            worldUp = float3(0.0, 1.0, 0.0);
            headQuat = StrandFrameQuat(transpose(M_rest_to_world));
            useWorld = true;
        }
    }
#endif

    // Read authored rest chain geometry into a single packed array: xyz = world rest axis, w = segment length.
    float4 worldRest[8];
    float totalLen = 0.0;
    for (uint i = 0; i < count; ++i) {
        float3 edge = ChainFrames[base + i + 1].xyz - ChainFrames[base + i].xyz;
        float segLen = max(length(edge), 1e-5);
        worldRest[i] = float4(normalize(mul(edge / segLen, M_rest_to_world)), segLen);
        totalLen += segLen;
    }

    // Load or initialize root-centered particle positions & velocities.
    bool fresh = reset || last.w != 2.0 || (useWorld && PhysState[extra].w < 0.5);
    float3 P[9];
    float3 V[9];
    P[0] = float3(0.0, 0.0, 0.0);
    V[0] = float3(0.0, 0.0, 0.0);

    float3 rawSpin = float3(0.0, 0.0, 0.0);
    if (fresh) {
        for (uint i = 0; i < count; ++i) {
            P[i + 1] = P[i] + worldRest[i].xyz * worldRest[i].w;
            V[i + 1] = float3(0.0, 0.0, 0.0);
        }
    } else if (useWorld) {
        for (uint i = 0; i < count; ++i) {
            P[i + 1] = PhysState[extra + 1 + i].xyz;
            V[i + 1] = PhysState[extra + 9 + i].xyz;
        }
        // Measure head/body angular velocity for centrifugal flare; transport without shock on cutscene/slot discontinuities.
        float4 prevHead = StrandExpAngle(PhysState[extra].xyz);
        float3 stepAngle = StrandLogAngle(StrandQuatProd(headQuat, StrandQuatInv(prevHead)));
        float mag = length(stepAngle);
        if (objectDiscontinuous) {
            float4 transport = StrandExpAngle(stepAngle);
            for (uint i = 0; i < count; ++i) {
                P[i + 1] = StrandRotateVec(P[i + 1], transport);
                V[i + 1] = StrandRotateVec(V[i + 1], transport) * 0.5;
            }
            rawSpin = float3(0.0, 0.0, 0.0);
        } else {
            float allowance = max(1.2, 50.0 * dt);
            if (mag > allowance) {
                float4 transport = StrandExpAngle(stepAngle * (1.0 - allowance / mag));
                for (uint i = 0; i < count; ++i) {
                    P[i + 1] = StrandRotateVec(P[i + 1], transport);
                    V[i + 1] = StrandRotateVec(V[i + 1], transport);
                }
                rawSpin = LimitStrandVector((stepAngle * (allowance / mag)) / max(dt, 1e-4), 16.0);
            } else {
                rawSpin = LimitStrandVector(stepAngle / max(dt, 1e-4), 16.0);
            }
        }
    } else {
        // Fallback: reconstruct rest-space particle positions from stored joint angles.
        float gain = max(ChainFrames[base + 1].w, 1e-4);
        float4 qAcc = float4(0.0, 0.0, 0.0, 1.0);
        for (uint i = 0; i < count; ++i) {
            float3 edge = ChainFrames[base + i + 1].xyz - ChainFrames[base + i].xyz;
            qAcc = normalize(StrandQuatProd(qAcc, StrandExpAngle(ChainNodeOffset(bone, i) * gain)));
            P[i + 1] = P[i] + StrandRotateVec(edge, qAcc);
            V[i + 1] = PhysState[state + 2 + i * 2].xyz;
        }
        rawSpin = LimitStrandVector(headTurn / max(dt, 1e-4), 16.0);
    }

    // Root world velocity & true world-space inertial acceleration.
    // MUST filter & differentiate in WORLD space so turning 180 deg never rotates stored velocity with the head!
    float3 velWorldRaw = mul(LimitStrandVector(inputVelocity, 22.0), M_rest_to_world);
    float3 prevVelWorld = (fresh || objectDiscontinuous) ? velWorldRaw : last.xyz;
    float3 vRootWorld = lerp(prevVelWorld, velWorldRaw, 1.0 - exp(-10.0 * dt));
    float3 aRootWorld = (fresh || objectDiscontinuous) ? float3(0.0, 0.0, 0.0) : LimitStrandVector((vRootWorld - prevVelWorld) / max(dt, 1e-4), 32.0);

    // Physical parameters mapped 1:1 from BoneConfig & ChainFrames.
    float inertiaScale = clamp(cfg.inertia_scale, 0.0, 2.5);
    float windScale = clamp(cfg.idle_scale, 0.0, 2.5);
    float swingGain = clamp(ChainFrames[base + 1].w, 0.0, 2.5);
    float authoredOmega = max(1.0, sqrt(cfg.stiff_k));
    float dampParam = clamp(cfg.damp_c / (2.0 * authoredOmega), 0.12, 2.0);
    float gravityAccel = clamp(cfg.gravity_factor, 0.0, 2.5) * 5.5;

    float omegaBase = clamp(authoredOmega * 1.60, 4.5, 18.0);
    float dampRatio = clamp(dampParam * 0.95, 0.45, 1.35);
    // Keep running wind-stream strength independent of damping so raising hair_drag only calms motion.
    float runAeroBase = 0.78;
    float fallDragCoeff = clamp(dampParam * 0.90, 0.22, 1.8);
    float rootSeed = dot(ChainFrames[base].xyz, float3(7.3, 5.1, 3.7));
    float invTotalLen = 1.0 / max(totalLen, 1e-5);

    // When world head-frame tracking is unavailable, inject head-turn angular impulse directly.
    if (!useWorld && !fresh) {
        float3 turn = LimitStrandVector(headTurn, 0.35) * min(1.0, inertiaScale);
        for (uint i = 0; i < count; ++i) {
            V[i + 1] -= cross(turn / max(dt, 1e-4), P[i + 1]) * 0.35;
        }
    }

    // Load body collision spheres: prefer live skinned positions from PhysState (tracks animation 1:1),
    // falling back to rest-pose ChainFrames spheres transformed by M_rest_to_world.
    uint colliderCount = ChainColliderCount(NUM_BONES);
    float4 colliders[12];
    uint colliderBase = 1 + NUM_BONES * 9;
    float3 rootRestPos = ChainFrames[base].xyz;

    bool hasLiveCol = false;
    bool hasRootWorld = false;
    uint liveColBase = 50 * NUM_BONES + 27;
    float3 rootLivePos = float3(0.0, 0.0, 0.0);
    float3 rootWorldPos = float3(0.0, 0.0, 0.0);
#ifdef XXMI_WORLD_CHAIN_FOLLOW
    if (useWorld && stateRows >= liveColBase + 14 && PhysState[liveColBase + 1].w > 0.5) {
        float3 hLive = PhysState[liveColBase + 0].xyz;
        float3 hRest = PhysState[liveColBase + 1].xyz;
        rootLivePos = hLive + mul(mul(rootRestPos - hRest, transpose(restBasis)), liveHead);
        hasLiveCol = true;
        float4 hairOriginW = PhysState[objectSlot + 3];
        if (hairOriginW.w > 0.5 && all(isfinite(hairOriginW.xyz))) {
            rootWorldPos = mul(rootLivePos, worldMat) + hairOriginW.xyz;
            hasRootWorld = true;
        }
    }
#endif

    for (uint ci0 = 0; ci0 < colliderCount; ++ci0) {
        float4 rawCol = ChainFrames[colliderBase + ci0];
        float3 colWorld = mul(rawCol.xyz - rootRestPos, M_rest_to_world);
        float colRad = rawCol.w;
#ifdef XXMI_WORLD_CHAIN_FOLLOW
        if (hasLiveCol) {
            float4 liveCol = PhysState[liveColBase + 2 + ci0];
            if (liveCol.w > 0.0) {
                // Same-buffer (Hair-local skinned space) collider
                colWorld = mul(liveCol.xyz - rootLivePos, worldMat);
                colRad = liveCol.w;
            } else if (liveCol.w < 0.0 && hasRootWorld) {
                // Split-buffer (Body/Head World-space) collider: exact world-space difference!
                colWorld = liveCol.xyz - rootWorldPos;
                colRad = -liveCol.w;
            }
        }
#endif
        colliders[ci0] = float4(colWorld, colRad);
    }

    const uint SUBSTEPS = 6;
    float h = dt / float(SUBSTEPS);
    float invH = 1.0 / max(h, 1e-5);

    [loop]
    for (uint step = 0; step < SUBSTEPS; ++step) {
        float3 prevSegDir = worldRest[0].xyz;
        float3 restPosAcc = float3(0.0, 0.0, 0.0);
        float arcAcc = 0.0;

        // Integrated root-to-tip XPBD pass: predict, constrain length & cone, and update velocity per segment.
        for (uint j = 0; j < count; ++j) {
            float3 wAxis = worldRest[j].xyz;
            float segLen = worldRest[j].w;
            arcAcc += segLen;
            float u = arcAcc * invTotalLen;
            float share = segLen * invTotalLen;
            restPosAcc += wAxis * segLen;

            float3 vAir = vRootWorld * min(inertiaScale, 1.5) + V[j + 1] * 0.35;
            float airSpeed = length(vAir);
            float runStreamMask = smoothstep(1.2, 5.0, airSpeed);

            float3 localRest = wAxis;
            float3 targetDir = wAxis;
            float3 coneRef = wAxis;
            if (j > 0) {
                float4 parentDelta = StrandFromToQuat(worldRest[j - 1].xyz, prevSegDir);
                localRest = StrandRotateVec(wAxis, parentDelta);
                float liftFactor = saturate(1.0 - max(0.0, dot(prevSegDir, -worldUp)));
                float streamRelax = saturate(max(runStreamMask * 0.80, liftFactor * 0.55));
                float3 naturalFollow = normalize(lerp(localRest, prevSegDir, streamRelax));
                targetDir = normalize(lerp(naturalFollow, wAxis, 0.35 * (1.0 - 0.65 * streamRelax)));
                coneRef = naturalFollow;
            }

            float3 P_old = P[j + 1];
            float3 P_local = P[j] + targetDir * segLen;
            float globalBlend = lerp(0.36, 0.05, u) * (1.0 - 0.65 * runStreamMask);
            float3 P_target = lerp(P_local, restPosAcc, globalBlend);

            float omega = clamp(omegaBase * (1.15 - 0.35 * u), 3.2, 18.0);
            float kSpring = omega * omega * (1.0 - 0.55 * runStreamMask * (0.30 + 0.70 * u));
            float cDamp = 2.0 * omega * dampRatio;

            float3 toTarget = P_target - P_old;
            // During sharp 90-180 deg turns, the straight chord (P_target - P_old) cuts through the neck/spine,
            // forcing the chain straight down the bottom of the pendulum sphere.
            // Deflect the pull tangentially around the outside of the turn instead of pulling through the center.
            float3 rOldH = P_old - worldUp * dot(P_old, worldUp);
            float3 rTgtH = P_target - worldUp * dot(P_target, worldUp);
            float rOldHLen = length(rOldH);
            float rTgtHLen = length(rTgtH);
            if (rOldHLen > 0.04 && rTgtHLen > 0.04) {
                float horizAlign = dot(rOldH / rOldHLen, rTgtH / rTgtHLen);
                if (horizAlign < 0.15) {
                    float turnFactor = saturate((0.15 - horizAlign) / 1.15);
                    float3 outH = rOldH / rOldHLen;
                    float3 sideDir = cross(worldUp, outH);
                    // Pick the side consistent with spin direction (or target side if spin is small).
                    float spinSign = dot(rawSpin, worldUp);
                    if (abs(spinSign) > 0.25) {
                        sideDir *= (spinSign >= 0.0) ? 1.0 : -1.0;
                    } else {
                        sideDir *= (dot(sideDir, rTgtH) >= 0.0) ? 1.0 : -1.0;
                    }
                    float3 toTargetH = toTarget - worldUp * dot(toTarget, worldUp);
                    float inward = max(0.0, -dot(toTargetH, outH));
                    // Redirect inward spine-cutting pull gently around the shoulder without launching upward.
                    toTarget += (outH * 0.45 + sideDir * 0.70) * (inward * turnFactor);
                }
            }

            float3 fStiff = toTarget * kSpring - V[j + 1] * cDamp;
            // Quiet down mild curved-running accelerations while keeping full sharp-turn & brake inertia.
            float aMag = length(aRootWorld);
            float aMask = smoothstep(1.8, 7.5, aMag);
            float3 fInertia = -aRootWorld * (aMask * inertiaScale * 0.45 * (0.30 + 0.70 * u));
            float3 fGravity = -worldUp * (gravityAccel * (0.35 + 0.65 * u) * (1.0 - 0.50 * runStreamMask));

            // Natural horizontal centrifugal flare only on genuine sharp turns (smooth ramp 2.5..9 rad/s).
            float3 fCentrifugal = float3(0.0, 0.0, 0.0);
            float spinSpeed = length(rawSpin);
            float spinMask = smoothstep(2.5, 9.0, spinSpeed);
            if (spinMask > 0.001) {
                float3 spinAxis = rawSpin / max(spinSpeed, 1e-5);
                float3 rPerp = P_old - spinAxis * dot(P_old, spinAxis);
                float rLen = length(rPerp);
                float3 fallbackPerp = restPosAcc - spinAxis * dot(restPosAcc, spinAxis);
                float fbLen = length(fallbackPerp);
                float3 outDir = (rLen > 0.02) ? (rPerp / rLen) : ((fbLen > 1e-4) ? (fallbackPerp / fbLen) : float3(0.0, 0.0, 0.0));
                float centMag = min(spinSpeed * spinSpeed * max(rLen, 0.16) * 0.45, 5.5) * spinMask * inertiaScale * (0.25 + 0.75 * u);
                fCentrifugal = outDir * centMag;
            }

            // Aerodynamic drag against still world air (driven by inertiaScale; damping controlled by dampRatio/fallDragCoeff).
            float dragFactor = (0.55 + 0.16 * airSpeed) * (0.25 + 0.75 * u) * runAeroBase;
            float3 fAero = -vAir * dragFactor;

            // Gentle air buoyancy when hair drifts downward after being lifted.
            float vFall = dot(V[j + 1], -worldUp);
            if (vFall > 0.0) {
                fAero += worldUp * (vFall * (2.5 + 1.8 * u) * fallDragCoeff);
            }

            // Optional organic ambient breeze (hair) OR autonomous S-wave swimming/wagging (tail, bone_type == 7).
            float3 fWind = float3(0.0, 0.0, 0.0);
            if (cfg.bone_type == 7u) {
                float3 sideRaw = cross(wAxis, worldUp);
                float sideLen = length(sideRaw);
                if (sideLen < 1e-4) {
                    float3 alt = (abs(wAxis.x) < 0.9) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
                    sideRaw = cross(wAxis, alt);
                    sideLen = length(sideRaw);
                }
                float3 uSide = sideRaw / max(sideLen, 1e-6);
                float3 vUp = normalize(cross(uSide, wAxis));
                if (windScale > 0.001) {
                    float swimSpeed = max(0.2, cfg.speed);
                    float phase = time * (2.6 * swimSpeed) + rootSeed - u * 2.6;
                    float swayU = sin(phase) + 0.22 * sin(2.0 * phase + 0.6);
                    float swayV = 0.24 * sin(phase * 1.5 + 1.1);
                    float amp = windScale * (1.45 + 2.15 * u) * (0.28 + 0.72 * u);
                    fWind += (uSide * swayU + vUp * swayV) * amp;
                }
                if (cfg.whip_extra > 0.001 && airSpeed > 0.4) {
                    float flPhase = time * 8.5 + rootSeed - u * 4.5;
                    float flMag = min(airSpeed, 8.0) * 0.28 * cfg.whip_extra * (0.20 + 0.80 * u);
                    fWind += (uSide * sin(flPhase) + vUp * (0.4 * cos(flPhase * 1.3))) * flMag;
                }
            } else if (windScale > 0.001) {
                float ph1 = time * 1.9 + rootSeed - u * 2.2;
                float ph2 = time * 3.1 + rootSeed * 1.7 - u * 3.4;
                float3 breeze = float3(
                    sin(ph1) * 0.65 + cos(ph2) * 0.35,
                    sin(ph1 * 0.7 + 1.1) * 0.15,
                    cos(ph1 * 0.85) * 0.65 + sin(ph2 * 0.9) * 0.35
                );
                fWind += breeze * (0.35 * windScale * (0.30 + 0.70 * u));
                float turbMask = smoothstep(0.6, 4.0, airSpeed);
                if (turbMask > 0.001) {
                    float tTurb = time * 7.0 + rootSeed * 2.3 - u * 4.2;
                    float3 turbDir = float3(sin(tTurb), cos(tTurb * 1.27 + 0.7) * 0.45, sin(tTurb * 0.83 + 1.9));
                    float3 airDir = vAir / max(airSpeed, 1e-5);
                    turbDir -= airDir * dot(turbDir, airDir);
                    fWind += turbDir * (turbMask * min(airSpeed, 10.0) * 0.06 * windScale * (0.20 + 0.80 * u));
                }
            }

            float3 vPred = LimitStrandVector(V[j + 1] + (fStiff + fInertia + fGravity + fCentrifugal + fAero + fWind) * h, 10.0);
            float3 pPred = P_old + vPred * h;

            // Body/mesh sphere collision before length/cone projection.
            for (uint ci1 = 0; ci1 < colliderCount; ++ci1) {
                float4 sph = colliders[ci1];
                float3 toP = pPred - sph.xyz;
                float dist = length(toP);
                if (dist < sph.w && dist > 1e-6) {
                    float3 n = toP / dist;
                    pPred = sph.xyz + n * sph.w;
                    vPred -= n * min(0.0, dot(vPred, n));
                }
            }

            // Exact distance constraint + balanced root swing cone & relative child bend limit.
            float3 diff = pPred - P[j];
            float d = length(diff);
            float3 dir = (d > 1e-6) ? (diff / d) : targetDir;
            float3 clampedDir = dir;
            if (cfg.bone_type == 7u && cfg.head_cancel > 500.0) {
                float limU = floor(cfg.head_cancel / 1000.0);
                float limV = cfg.head_cancel - limU * 1000.0;
                float segScale = (j == 0) ? 1.0 : clamp(share * 2.2, 0.35, 1.0);
                clampedDir = StrandClampUV(dir, coneRef, worldUp, limU * segScale, limV * segScale);
            } else {
                float maxCone = (j == 0)
                    ? clamp(0.72 * swingGain, 0.0, 1.05)
                    : clamp(share * (1.70 + 0.50 * u) * swingGain, 0.0, 0.48);
                clampedDir = StrandClampCone(dir, coneRef, maxCone);
            }
            bool hitCone = dot(dir, clampedDir) < 0.9999;
            dir = clampedDir;

            float3 pFinal = P[j] + dir * segLen;
            // Re-enforce body collision on both endpoint and segment midpoint while preserving exact segment length.
            for (uint ci2 = 0; ci2 < colliderCount; ++ci2) {
                float4 sph = colliders[ci2];
                float3 toP = pFinal - sph.xyz;
                float dist = length(toP);
                if (dist < sph.w && dist > 1e-6) {
                    float3 n = toP / dist;
                    pFinal = sph.xyz + n * sph.w;
                    float3 pushed = pFinal - P[j];
                    float pLen = length(pushed);
                    if (pLen > 1e-6) {
                        dir = pushed / pLen;
                        pFinal = P[j] + dir * segLen;
                    }
                    vPred -= n * min(0.0, dot(vPred, n));
                }
                float3 pMid = 0.5 * (P[j] + pFinal);
                float3 toM = pMid - sph.xyz;
                float distM = length(toM);
                if (distM < sph.w && distM > 1e-6) {
                    float3 nm = toM / distM;
                    pFinal += nm * (sph.w - distM);
                    float3 pushedM = pFinal - P[j];
                    float pmLen = length(pushedM);
                    if (pmLen > 1e-6) {
                        dir = pushedM / pmLen;
                        pFinal = P[j] + dir * segLen;
                    }
                    vPred -= nm * min(0.0, dot(vPred, nm));
                }
            }
            P[j + 1] = pFinal;
            // Project velocity onto tangent plane of rigid segment; on cone rim only strip outward normal velocity
            // so hair slides freely around the shoulder instead of stalling.
            float3 vTan = vPred - dir * dot(vPred, dir);
            if (hitCone) {
                float3 outWall = dir - coneRef * dot(dir, coneRef);
                float owLen = length(outWall);
                if (owLen > 1e-5) {
                    outWall /= owLen;
                    vTan -= outWall * max(0.0, dot(vTan, outWall));
                }
            }
            V[j + 1] = LimitStrandVector(vTan, 8.0);
            prevSegDir = dir;
        }
    }

    // Convert world-space posed segments into twist-free local quaternions for Deform.hlsl.
    float3x3 M_world_to_rest = transpose(M_rest_to_world);
    float4 parentQ = float4(0.0, 0.0, 0.0, 1.0);
    float gainOut = max(ChainFrames[base + 1].w, 1e-4);

    for (uint s = 0; s < count; ++s) {
        float3 restEdge = ChainFrames[base + s + 1].xyz - ChainFrames[base + s].xyz;
        float3 restAxis = restEdge / max(length(restEdge), 1e-5);
        float3 segWorld = P[s + 1] - P[s];
        float segL = length(segWorld);
        float3 dirWorld = (segL > 1e-6) ? (segWorld / segL) : worldRest[s].xyz;
        float3 dirRest = normalize(mul(dirWorld, M_world_to_rest));

        float3 expectedRest = StrandRotateVec(restAxis, parentQ);
        float4 deltaQ = StrandFromToQuat(expectedRest, dirRest);
        float4 nextQ = normalize(StrandQuatProd(deltaQ, parentQ));

        // Relative joint angle for RigidChainDisplacement / fallback path.
        float4 relQ = StrandQuatProd(StrandQuatInv(parentQ), nextQ);
        float3 relAngle = StrandLogAngle(relQ) / gainOut;

        PhysState[state + 1 + s * 2] = float4(relAngle, 0.0);
        PhysState[state + 2 + s * 2] = float4(V[s + 1], 0.0);

        if (useWorld) {
            PhysState[extra + 1 + s] = float4(P[s + 1], 0.0);
            PhysState[extra + 9 + s] = float4(V[s + 1], 0.0);
            PhysState[extra + 17 + s] = nextQ;
        }
        parentQ = nextQ;
    }

    if (useWorld) {
        PhysState[extra] = float4(StrandLogAngle(headQuat), 1.0);
    }
    PhysState[state] = float4(vRootWorld, 2.0);
}

// 2. 힙 모핑 본(엉덩이) 전용 물리 적분: 절제된 진폭 + 비선형 콜라겐 경화(과도한 압축·인장 방지) + 보행 스윙->상하 리프트 변환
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


void SimulateSkirt(BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b, inout float3 prev_disp, inout float3 spring_vel)
{
    float3 ext_f = float3(-raw_vel.x, -raw_vel.y * 0.5, -raw_vel.z) * cfg.inertia_scale;
    float3 f = ext_f - cfg.stiff_k * prev_disp - cfg.damp_c * spring_vel;
    spring_vel = clamp(spring_vel + f * sub_dt, -8.0, 8.0);
    prev_disp = clamp(prev_disp + spring_vel * sub_dt, -0.8, 0.8);
}


void SimulateTail(BoneConfig cfg, float3 raw_vel, float time, float sub_dt, uint b, inout float3 prev_disp, inout float3 spring_vel)
{
    float3 ext_f = float3(-raw_vel.x, -raw_vel.y * 0.5, -raw_vel.z) * cfg.inertia_scale;
    float3 f = ext_f - cfg.stiff_k * prev_disp - cfg.damp_c * spring_vel;
    spring_vel = clamp(spring_vel + f * sub_dt, -8.0, 8.0);
    prev_disp = clamp(prev_disp + spring_vel * sub_dt, -0.8, 0.8);
}



float3 LiveToRestVector(float3 v, float time, uint boneCount)
{
    uint actor = boneCount * 8;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < actor + 24)
        return v;
    float4 live = PhysState[actor + 2];
    float4 restX = PhysState[actor + 21];
    if (restX.w < 0.5 || live.w < 0.5 || abs(time - live.x) > 0.04)
        return v;
    uint head = boneCount * (8 + 17) + 24;
    bool headBasis = restX.w > 1.5 && rows >= head + 3;
    float3 x = PhysState[headBasis ? head : actor + 4].xyz;
    float3 y = PhysState[headBasis ? head + 1 : actor + 5].xyz;
    return restX.xyz * dot(v, x) + PhysState[actor + 22].xyz * dot(v, y)
         + PhysState[actor + 23].xyz * dot(v, cross(x, y));
}

float3 HeadTurnInRestFrame(float time, uint boneCount)
{
    uint head = boneCount * (8 + 17) + 24;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < head + 3)
        return 0;
    float4 turn = PhysState[head + 2];
    return abs(time - turn.w) <= 0.0001 ? turn.xyz : 0;
}

// The tracker writes current and previous orthonormal frames after validating the sample.
float3 StabilizeActorDelta(float3 measured, float3 root, float time, float dt, uint boneCount)
{
    uint slot = boneCount * 8 + 2;
    float4 sample = PhysState[slot];
    if (sample.z < 0.5 || abs(time - sample.x) > 0.0001 ||
            abs(sample.y - dt) > 0.002)
        return measured;

    float3 center = PhysState[slot + 1].xyz;
    float3 offset = root - center;
    float3 x = PhysState[slot + 2].xyz;
    float3 y = PhysState[slot + 3].xyz;
    float3 z = cross(x, y);
    float3 oldX = PhysState[slot + 5].xyz;
    float3 oldY = PhysState[slot + 6].xyz;
    float3 previous = PhysState[slot + 4].xyz +
        oldX * dot(offset, x) + oldY * dot(offset, y) + cross(oldX, oldY) * dot(offset, z);
    float3 bodyDelta = root - previous;
    float3 localDelta = measured - bodyDelta;
    float3 smoothBody = (PhysState[slot + 7].xyz + cross(PhysState[slot + 8].xyz, offset)) * sample.y;
    return length(bodyDelta) < 0.25 ? localDelta + lerp(bodyDelta, smoothBody, 0.25) : measured;
}


float3 ApplyDisp_Bust(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    float4 p0 = BONE_PARAM0(b);
    float v_scale = (p0.x > 0.0001 || p0.y > 0.0001) ? p0.x : 1.0;
    float l_scale = (p0.x > 0.0001 || p0.y > 0.0001) ? p0.y : 1.0;
    disp_1 = float3(disp_1.x * l_scale, disp_1.y, disp_1.z * v_scale);
    return disp_1 * (w * BONE_SCALE(b));
}

float3 ApplyDisp_HairAhoge(uint b, float w, float3 v_pos) {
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

float3 ApplyDisp_HairBun(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
    return disp_1 * (w * BONE_SCALE(b));
}

float3 ApplyDisp_HairSheet(uint b, float w, float3 v_pos) {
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

float3 ApplyDisp_HairStrand(uint b, float w, float3 v_pos) {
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

float3 ApplyDisp_Hip(uint b, float w, float3 v_pos) {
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


float3 ApplyDisp_Skirt(uint b, float w, float3 v_pos)
{
    return PhysState[b * 8].xyz * (BONE_SCALE(b) * w);
}


float3 ApplyDisp_Tail(uint b, float w, float3 v_pos)
{
    return PhysState[b * 8].xyz * (BONE_SCALE(b) * w);
}


float3 ApplyBoneDisplacement(uint b, float w, float3 v_pos) {
    uint bt = BONE_TYPE(b);
    if (bt == 1) return ApplyDisp_Hip(b, w, v_pos);
    if (bt == 2) return ApplyDisp_HairStrand(b, w, v_pos);
    if (bt == 3) return ApplyDisp_HairSheet(b, w, v_pos);
    if (bt == 4) return ApplyDisp_HairBun(b, w, v_pos);
    if (bt == 5) return ApplyDisp_HairAhoge(b, w, v_pos);
    if (bt == 6) return ApplyDisp_Skirt(b, w, v_pos);
    if (bt == 7) return ApplyDisp_Tail(b, w, v_pos);
    return ApplyDisp_Bust(b, w, v_pos);
}

void UpdateMotion() {
        float time = IniParams.Load(int2(87, 0)).x;

        for (uint b = 0; b < NUM_BONES; b++) {
            uint base_idx = b * 8;
            float4 s0 = PhysState[base_idx + 0];
            float4 s1 = PhysState[base_idx + 1];
            float4 s2 = PhysState[base_idx + 2];
            float4 s3 = PhysState[base_idx + 3];
            float4 s4 = PhysState[base_idx + 4];
            float4 s5 = PhysState[base_idx + 5];
            float4 s6 = PhysState[base_idx + 6];

            float3 prev_disp  = s0.xyz;
            float  wave_phase = s0.w;
            float3 spring_vel = s1.xyz;
            float  prev_time  = s1.w;
            float3 prev_root  = s2.xyz;
            float  init_flag  = s2.w;
            float3 tip_disp   = s3.xyz;
            float3 tip_vel    = s4.xyz;
            float3 d3         = s5.xyz;
            float3 v3         = s6.xyz;

            BoneConfig cfg = BONES(b);
            float3 curr_root = 0.55 * LiveMesh[cfg.root_idx].position + 0.45 * LiveMesh[cfg.aux_idx].position;
            float root_len = length(curr_root);
            if (!(root_len > 1e-4 && root_len < 1000.0)) {
                curr_root = prev_root;
            }

            if (init_flag < 0.5) {
                prev_disp  = float3(0.0, 0.0, 0.0);
                spring_vel = float3(0.0, 0.0, 0.0);
                tip_disp   = float3(0.0, 0.0, 0.0);
                tip_vel    = float3(0.0, 0.0, 0.0);
                d3         = float3(0.0, 0.0, 0.0);
                v3         = float3(0.0, 0.0, 0.0);
                wave_phase = (cfg.side_sign >= 0.0) ? 0.0 : 1.7;
                prev_root  = curr_root;
                prev_time  = time;
                init_flag  = 1.0;
            } else {
                float raw_dt = time - prev_time;
                if (abs(raw_dt) > 0.0005) {
                    float dt = clamp(raw_dt, 0.002, 0.04);
                    float3 delta = StabilizeActorDelta(curr_root - prev_root, curr_root, time, raw_dt, NUM_BONES);

                    bool chain_reset = length(delta) > 0.25 || raw_dt < 0.0 || raw_dt > 0.15;
                    if (chain_reset) {
                        delta = float3(0.0, 0.0, 0.0);
                        spring_vel = float3(0.0, 0.0, 0.0);
                        tip_vel = float3(0.0, 0.0, 0.0);
                        v3 = float3(0.0, 0.0, 0.0);
                    }

                    float3 raw_vel = delta / dt;
                    float3 chain_input = raw_vel;
                    uint state_rows, state_stride;
                    PhysState.GetDimensions(state_rows, state_stride);
                    uint travel_slot = NUM_BONES * 8 + 12;
                    if (state_rows >= NUM_BONES * 25 + 27) {
                        float4 travel = PhysState[travel_slot + 1];
                        if (travel.w > 0 && time >= travel.w && time - travel.w < 0.075)
                            chain_input += travel.xyz;
                    }
                    float3 chain_velocity = chain_reset ? 0 : LiveToRestVector(chain_input, time, NUM_BONES);
                    float3 chain_head_turn = chain_reset ? 0 : HeadTurnInRestFrame(time, NUM_BONES);
                    float sub_dt = dt * 0.25;

                    if (cfg.bone_type == 0) {
                        SimulateBust(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);
                    }                     else if (cfg.bone_type == 1) {
                        SimulateHip(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);
                    }                     else if (cfg.bone_type == 2) {
                        if (HasChainNodeState(b) && ChainSegmentCount(b, NUM_BONES) > 0) { SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset); } else { float root_speed = length(raw_vel);
SimulateHairStrand(cfg, raw_vel, time, sub_dt, b, -raw_vel / max(root_speed, 1e-3), saturate(root_speed * 0.40), 0.0, 0.0, prev_disp, spring_vel, tip_disp, tip_vel, d3, v3, wave_phase); }
                    }                     else if (cfg.bone_type == 3) {
                        if (HasChainNodeState(b) && ChainSegmentCount(b, NUM_BONES) > 0) { SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset); } else { SimulateHairSheet(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel, tip_disp, tip_vel, d3, v3, wave_phase); }
                    }                     else if (cfg.bone_type == 4) {
                        SimulateHairBun(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);
                    }                     else if (cfg.bone_type == 5) {
                        SimulateHairAhoge(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel, tip_disp, tip_vel, d3, v3, wave_phase);
                    }                     else if (cfg.bone_type == 6) {
                        if (HasChainNodeState(b) && ChainSegmentCount(b, NUM_BONES) > 0) { SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset); } else { SimulateSkirt(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel); }
                    }                     else if (cfg.bone_type == 7) {
                        if (HasChainNodeState(b) && ChainSegmentCount(b, NUM_BONES) > 0) { SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset); } else { SimulateTail(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel); }
                    }

                    prev_root = curr_root;
                    prev_time = time;
                }
            }

            if (!all(isfinite(prev_disp)) || !all(isfinite(spring_vel)) || length(prev_disp) > 2.0) {
                prev_disp = float3(0.0, 0.0, 0.0);
                spring_vel = float3(0.0, 0.0, 0.0);
            }
            if (!all(isfinite(tip_disp)) || !all(isfinite(tip_vel))) {
                tip_disp = float3(0.0, 0.0, 0.0);
                tip_vel = float3(0.0, 0.0, 0.0);
            }
            if (!all(isfinite(d3)) || !all(isfinite(v3))) {
                d3 = float3(0.0, 0.0, 0.0);
                v3 = float3(0.0, 0.0, 0.0);
            }
            if (!isfinite(wave_phase)) {
                wave_phase = 0.0;
            }
            if (!all(isfinite(prev_root))) {
                prev_root = float3(0.0, 0.0, 0.0);
                init_flag = 0.0;
            }

            PhysState[base_idx + 0] = float4(prev_disp, wave_phase);
            PhysState[base_idx + 1] = float4(spring_vel, prev_time);
            PhysState[base_idx + 2] = float4(prev_root, init_flag);
            PhysState[base_idx + 3] = float4(tip_disp, 0.0);
            PhysState[base_idx + 4] = float4(tip_vel, 0.0);
            PhysState[base_idx + 5] = float4(d3, 0.0);
            PhysState[base_idx + 6] = float4(v3, 0.0);
        }
}


StructuredBuffer<float4> MorphFrames : register(t57);

bool HasMorphFrames(uint count)
{
    uint rows, stride;
    MorphFrames.GetDimensions(rows, stride);
    return rows == count * 2 + 1 && MorphFrames[0].x == 31415.0;
}

void BlendMorphSwing(uint bone, float weight, float3 drive, inout float4 real, inout float4 dual)
{
    float4 frame = MorphFrames[1 + bone * 2];
    float4 axis = MorphFrames[2 + bone * 2];
    float3 offset = (drive - axis.xyz * dot(axis.xyz, drive)) / frame.w;
    float slope = length(offset);
    if (slope < 1e-10)
        return;
    float3 target = normalize(axis.xyz + offset * min(1.0, axis.w / slope));
    float4 rotation = normalize(float4(cross(axis.xyz, target), 1.0 + dot(axis.xyz, target)));
    real += weight * (rotation - float4(0, 0, 0, 1));
    dual.xyz += weight * cross(frame.xyz, rotation.xyz);
}

float3 MorphSquashOffset(uint bone, float weight, float3 drive, float3 pos)
{
    float4 frame = MorphFrames[1 + bone * 2];
    float sz = 1.0 + clamp(-drive.z * 1.4, -0.045, 0.045);
    float sxy = rsqrt(max(sz, 0.5));
    float3 rel = pos - frame.xyz;
    return rel * (float3(sxy, sxy, sz) - 1.0) * weight;
}

float3 RotateMorphVector(float3 direction, float4 q)
{
    return direction + 2.0 * cross(q.xyz, cross(q.xyz, direction) + q.w * direction);
}

void ApplyMorphSwing(inout Vertex v, float4 real, float4 dual)
{
    float scale = rcp(length(real));
    float4 q = real * scale;
    float4 d = dual * scale;
    d -= q * dot(q, d);
    float3 translation = 2.0 * (q.w * d.xyz - d.w * q.xyz + cross(q.xyz, d.xyz));
    v.position = RotateMorphVector(v.position, q) + translation;
    v.normal = RotateMorphVector(v.normal, q);
    v.tangent.xyz = RotateMorphVector(v.tangent.xyz, q);
#ifdef XXMI_VERTEX_STRIDE_56
    v.tangent1.xyz = RotateMorphVector(v.tangent1.xyz, q);
#endif
}



bool ChainNodesReady(uint b)
{
    return HasChainNodeState(b) && PhysState[ChainNodeStateBase(b)].w == 2.0;
}

float4 AccumulateChainRotation(float4 parent, float3 angle)
{
    float magnitude = length(angle);
    float halfAngle = magnitude * 0.5;
    float4 local = float4(angle * (sin(halfAngle) / max(magnitude, 1e-8)), cos(halfAngle));
    float3 v = parent.w * local.xyz + local.w * parent.xyz + cross(parent.xyz, local.xyz);
    return normalize(float4(v, parent.w * local.w - dot(parent.xyz, local.xyz)));
}

float3 RigidChainDisplacement(uint b, uint count, float weight)
{
    uint base = 1 + b * 9;
    float node = saturate(weight / PEAK_WEIGHT(b)) * count;
    float4 rotation = float4(0, 0, 0, 1);
    float3 shift = 0;
    for (uint i = 0; i < count; ++i) {
        float fraction = saturate(node - i);
        if (fraction <= 0) break;
        float3 edge = ChainFrames[base + i + 1].xyz - ChainFrames[base + i].xyz;
        rotation = AccumulateChainRotation(rotation, ChainNodeOffset(b, i) * ChainFrames[base + 1].w);
        shift += (RotateMorphVector(edge, rotation) - edge) * fraction;
    }
    return shift;
}

float3 SkinAuthoredChain(uint b, uint count, float weight, float3 position)
{
    uint base = 1 + b * 9;
    float totalLength = 0;
    for (uint index = 0; index < count; ++index)
        totalLength += distance(ChainFrames[base + index].xyz, ChainFrames[base + index + 1].xyz);

    float3 posed[9];
    float4 rotations[8];
    posed[0] = ChainFrames[base].xyz;
    float3 previousDrive = 0;
    float lengthSoFar = 0;
    float nearest = 3.402823e+38;
    uint selected = 0;
    float fraction = 0;
    float selectedArc = 0;
    float3 radial = 0;
    float peak = PEAK_WEIGHT(b);
#ifdef XXMI_WORLD_CHAIN_FOLLOW
    uint followBase = 25 * NUM_BONES + 27 + 25 * b;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    bool useFollow = false;
    if (rows >= followBase + 25)
        useFollow = PhysState[followBase].w == 1;
#endif
    bool useNodes = ChainNodesReady(b);
    float4 parentRotation = float4(0, 0, 0, 1);
    for (uint s = 0; s < count; ++s) {
        float3 start = ChainFrames[base + s].xyz;
        float3 edge = ChainFrames[base + s + 1].xyz - start;
        float segmentLength = length(edge);
        if (segmentLength < 1e-5)
            return 0;
        float3 axis = edge / segmentLength;
        float u = saturate(dot(position - start, axis) / segmentLength);
        float3 offset = position - (start + u * edge);
        float metric = dot(offset, offset);
        if (metric < nearest) {
            nearest = metric;
            selected = s;
            fraction = u;
            selectedArc = lengthSoFar + u * segmentLength;
            radial = offset;
        }
        lengthSoFar += segmentLength;
        if (useNodes) {
            parentRotation = AccumulateChainRotation(parentRotation, ChainNodeOffset(b, s) * ChainFrames[base + 1].w);
#ifdef XXMI_WORLD_CHAIN_FOLLOW
            if (useFollow) parentRotation = PhysState[followBase + 17 + s];
#endif
            rotations[s] = parentRotation;
            posed[s + 1] = posed[s] + RotateMorphVector(edge, parentRotation);
        } else {
            float3 drive = ChainFrames[base + 1].w *
                ApplyBoneDisplacement(b, peak * saturate(lengthSoFar / totalLength), position);
            float3 slope = (drive - previousDrive) / segmentLength;
            slope -= axis * dot(axis, slope);
            slope *= min(1.0, 0.7 / max(1e-12, length(slope)));
            float3 direction = normalize(axis + slope);
            rotations[s] = normalize(float4(cross(axis, direction), 1.0 + dot(axis, direction)));
            posed[s + 1] = posed[s] + direction * segmentLength;
            previousDrive = drive;
        }
    }
    // q and -q describe the same pose. Align adjacent segments before blending.
    for (uint joint = 1; joint < count; ++joint) {
        if (dot(rotations[joint - 1], rotations[joint]) < 0)
            rotations[joint] = -rotations[joint];
    }
    float4 startRotation = rotations[selected];
    float4 endRotation = startRotation;
    if (selected > 0) startRotation = normalize(startRotation + rotations[selected - 1]);
    if (selected + 1 < count) endRotation = normalize(endRotation + rotations[selected + 1]);
    float4 rotation = normalize(lerp(startRotation, endRotation, fraction));
    float3 center = lerp(posed[selected], posed[selected + 1], fraction);
    float transition = ChainFrames[base + 2].w;
    float rootBlend = transition > 0 ? smoothstep(0.0, transition, selectedArc) : 1.0;
    return (center + RotateMorphVector(radial, rotation) - position) * saturate(weight / peak) * rootBlend;
}


void DeformVertex(uint i) {
    Vertex v = BaseMesh[i];
    uint weight_offset = i * (NUM_BONES + 1);
    bool rigid = Weights[weight_offset + NUM_BONES] >= 0.5;

    float3 total_disp = float3(0.0, 0.0, 0.0);
    float3 chain_disp = 0;
    float chain_weight = 0;
    float sum_w = 0.0;
    bool has_frames = HasMorphFrames(NUM_BONES);
    float4 morph_real = float4(0, 0, 0, 1);
    float4 morph_dual = 0;

    for (uint b = 0; b < NUM_BONES; b++) {
        float w = Weights[weight_offset + b];
        if (w > 0.0001) {
            uint chain_count = ChainSegmentCount(b, NUM_BONES);
            if (chain_count > 0 && !rigid) {
                chain_disp += SkinAuthoredChain(b, chain_count, w, v.position);
                chain_weight += saturate(w / PEAK_WEIGHT(b));
            } else if (chain_count > 0 && ChainNodesReady(b)) {
                total_disp += RigidChainDisplacement(b, chain_count, w);
            } else if (has_frames && MorphFrames[1 + b * 2].w > 1e-5) {
                float3 morph_drive = ApplyBoneDisplacement(b, 1.0, v.position);
                BlendMorphSwing(b, w, morph_drive, morph_real, morph_dual);
                if (!rigid) {
                    total_disp += MorphSquashOffset(b, w, morph_drive, v.position);
                }
            } else {
                total_disp += ApplyBoneDisplacement(b, w, v.position);
            }
            sum_w += w;
        }
    }

    if (sum_w > 0.0001) {
        if (has_frames) ApplyMorphSwing(v, morph_real, morph_dual);
        float d_len = length(total_disp);
        if (d_len > MAX_DISP && d_len > 1e-5) {
            total_disp = (total_disp / d_len) * MAX_DISP;
        }

        total_disp += chain_disp / max(1.0, chain_weight);
        v.position += total_disp;

        if (!rigid) {
            v.normal = normalize(v.normal + total_disp * 2.5);
        }
        if (!all(isfinite(v.position)) || !all(isfinite(v.normal))) {
            v = BaseMesh[i];
        }
    }

    Output[i] = v;
}
[numthreads(64, 1, 1)]
void main(uint3 threadID : SV_DispatchThreadID) {
    for (uint i = threadID.x; i < VERTEX_COUNT; i += 16384) {
        DeformVertex(i);
    }
}
