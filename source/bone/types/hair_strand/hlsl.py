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


SIMULATE_STRAND_NODES_HLSL = """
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
"""
