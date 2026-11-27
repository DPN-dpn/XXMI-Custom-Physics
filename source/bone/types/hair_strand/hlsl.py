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

#ifdef XXMI_WORLD_CHAIN_FOLLOW
float4 Prod(float4 a,float4 b) {
    return float4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));
}
float4 Inv(float4 q){return float4(-q.xyz,q.w);}
float4 ExpAngle(float3 a){float r=length(a);return float4(a*(r<1e-6?.5:sin(r*.5)/r),cos(r*.5));}
float3 LogAngle(float4 q){if(q.w<0)q=-q;float r=length(q.xyz);return q.xyz*(r<1e-6?2:2*atan2(r,q.w)/r);}
float4 FrameQuaternion(float3x3 m){
    float4 d=float4(1+m[0][0]-m[1][1]-m[2][2],1-m[0][0]+m[1][1]-m[2][2],1-m[0][0]-m[1][1]+m[2][2],1+m[0][0]+m[1][1]+m[2][2]);
    float3 s=float3(m[0][1]+m[1][0],m[0][2]+m[2][0],m[1][2]+m[2][1]);
    float3 a=float3(m[2][1]-m[1][2],m[0][2]-m[2][0],m[1][0]-m[0][1]);
    float k=max(max(d.x,d.y),max(d.z,d.w));
    return normalize(k==d.w?float4(a,d.w):k==d.x?float4(d.x,s.x,s.y,a.x):k==d.y?float4(s.x,d.y,s.z,a.y):float4(s.y,s.z,d.z,a.z));
}

void UpdateStrandFollow(uint bone, uint base, uint count, float dt, bool fresh, float3 angles[8]) {
    uint headSlot=25*NUM_BONES+24, objectSlot=8*NUM_BONES+13, restSlot=8*NUM_BONES+21;
    uint extra=headSlot+3+25*bone;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < extra + 25) return;
#ifdef XXMI_SRMI_DRAW_FRAME
    // Travel stores velocity before the three mesh-to-world rotation rows.
    objectSlot++;
    float age = PhysState[headSlot].w - PhysState[objectSlot].w;
    if (PhysState[objectSlot].w <= 0 || age < 0 || age > 0.075) {
        PhysState[extra].w = 0;
        return;
    }
#endif
    PhysState[extra].w = (PhysState[headSlot+1].w > .5 && PhysState[restSlot].w == 2) ? PhysState[extra].w : 0;
    float3 x=PhysState[headSlot].xyz,y=PhysState[headSlot+1].xyz;
    float3x3 rest=float3x3(PhysState[restSlot].xyz,PhysState[restSlot+1].xyz,PhysState[restSlot+2].xyz);
    float3x3 world=float3x3(PhysState[objectSlot].xyz,PhysState[objectSlot+1].xyz,PhysState[objectSlot+2].xyz);
    if(PhysState[headSlot+1].w>.5 && PhysState[restSlot].w==2){
      float4 head=FrameQuaternion(transpose(mul(mul(transpose(rest),float3x3(x,y,cross(x,y))),world)));
      float4 q[8]; float3 v[8]; float4 drive[8];
      for(uint j=0;j<count;j++){
        q[j]=fresh || PhysState[extra].w==0?head:PhysState[extra+1+j];
        v[j]=fresh || PhysState[extra].w==0?0:PhysState[extra+9+j].xyz;
        drive[j]=ExpAngle(angles[j]*ChainFrames[base+1].w);
      }
      // Transport the excess attachment rotation during abrupt changes of reference frame.
      // Ordinary turns still propagate from the root through the simulated joints.
      if (!fresh && PhysState[extra].w > 0) {
          float4 previousHead = Prod(q[0], Inv(PhysState[extra+17]));
          float3 stepAngle = LogAngle(Prod(head, Inv(previousHead)));
          float magnitude = length(stepAngle);
          // Scale the angular allowance with elapsed time, including at high frame rates.
          float allowance = 10.0 * dt;
          if (magnitude > allowance) {
              float4 transport = ExpAngle(stepAngle * (1.0 - allowance / magnitude));
              for (uint segment = 1; segment < count; ++segment) {
                  q[segment] = Prod(transport, q[segment]);
                  v[segment] = Prod(Prod(transport, float4(v[segment], 0)), Inv(transport)).xyz;
              }
          }
      }
      float h=dt/8;
      for(uint step=0;step<8;step++){
        q[0]=Prod(head,drive[0]);
        for(int j=int(count)-1;j>=1;--j){
          float3 error=LogAngle(Prod(Prod(q[j-1],drive[j]),Inv(q[j])));
          float rate=29.0*rsqrt(1.0+0.45*float(j)/max(float(count-1),1.0)); v[j]+=(rate*rate*error-1.92*rate*v[j])*h;
          q[j]=normalize(Prod(ExpAngle(v[j]*h),q[j]));
        }
      }
      for(uint j=0;j<count;j++){
        PhysState[extra+1+j]=q[j]; PhysState[extra+9+j]=float4(v[j],0);
        PhysState[extra+17+j]=Prod(Inv(head),q[j]);
      }
      PhysState[extra]=float4(0,0,0,1);
    }
}
#endif
void SimulateStrandNodes(BoneConfig cfg, uint bone, float3 inputVelocity, float3 headTurn, float time,
                         float dt, bool reset)
{
    uint count = ChainSegmentCount(bone, NUM_BONES);
    if (count == 0 || !HasChainNodeState(bone))
        return;

    uint base = 1 + bone * 9;
    uint state = ChainNodeStateBase(bone);
    float4 last = PhysState[state];
    float3 angles[8];
    float3 angularVelocities[8];
    float arcLengths[8];
    float3 axes[8];
    float totalLength = 0;
    bool fresh = reset || last.w != 2.0;
    for (uint i = 0; i < count; ++i) {
        float3 edge = ChainFrames[base + i + 1].xyz - ChainFrames[base + i].xyz;
        float segmentLength = max(length(edge), 1e-5);
        axes[i] = edge / segmentLength;
        totalLength += segmentLength;
        arcLengths[i] = totalLength;
        angles[i] = fresh ? 0 : ChainNodeOffset(bone, i);
        angularVelocities[i] = fresh ? 0 : PhysState[state + 2 + i * 2].xyz;
    }

    float3 input = LimitStrandVector(inputVelocity, 8.0);
    if (!fresh) {
        float3 turn = LimitStrandVector(headTurn, 0.35) * saturate(cfg.inertia_scale);
        for (uint joint = 0; joint < count; ++joint) {
            float depth = arcLengths[joint] / max(totalLength, 1e-5);
            float start = joint > 0 ? arcLengths[max(joint, 1u) - 1] : 0;
            float share = (arcLengths[joint] - start) / max(totalLength, 1e-5);
            float3 bendTurn = turn - axes[joint] * dot(axes[joint], turn);
            angles[joint] -= bendTurn * (share * depth * 1.65);
        }
    }
    float3 previous = fresh ? input : last.xyz;
    float3 filtered = lerp(previous, input, 1.0 - exp(-14.0 * dt));
    float3 acceleration = LimitStrandVector((filtered - previous) / dt, 18.0);
    float speed = length(filtered);
    float movement = smoothstep(0.15, 3.5, speed);
#ifdef XXMI_ZZMI_Z_UP
    float3 up = float3(0, 0, 1);
#else
    float3 up = float3(0, 1, 0);
#endif
    float3 airflow = -filtered / (1.0 + speed / 3.5);
    bool isWide = cfg.bone_type == 3;
    float3 wind = (airflow * 0.72 + up * (1.6 * movement)) * cfg.inertia_scale;
    if (!isWide) {
        float airTime = time - floor(time / 12.5) * 12.5;
        float lateral = ChainFrames[base].x;
        float pressure = 0;
        [unroll] for (uint k = 1; k <= 3; ++k) {
            float harmonic = float(k);
            pressure += sin(airTime * (6.28318530718 / 12.5) *
                            (harmonic * harmonic + 4.0) + harmonic * (1.7 + 4.0 * lateral)) / (harmonic + 1.0);
        }
        wind += (up * 3.3 + airflow * 0.43) * (pressure * movement * cfg.idle_scale);
    }
    float authoredOmega = max(1.0, sqrt(cfg.stiff_k));
    float omegaBase = clamp(authoredOmega * 1.65, 7.0, 22.0);
    float dampingRatio = clamp(cfg.damp_c / (2.0 * authoredOmega), 0.52, 1.15);
    float subDt = dt * 0.25;
    [unroll]
    for (uint step = 0; step < 4; ++step) {
        for (int index = (int)count - 1; index >= 0; --index) {
            uint i = (uint)index;
            float u = arcLengths[i] / max(totalLength, 1e-5);
            float prevArc = i > 0 ? arcLengths[max(i, 1u) - 1] : 0;
            float share = (arcLengths[i] - prevArc) / max(totalLength, 1e-5);
            float omega = clamp(omegaBase * (1.22 - 0.72 * u), 3.0, 22.0);
            float3 parent = 0;
            if (i > 0)
                parent = angles[i - 1];
            float3 axis = axes[i];
            float3 idle = float3(sin(time * 3.2 - u * 2.5), 0, cos(time * 2.1 - u * 2.5));
            float3 bend = cross(axis, wind + idle * (0.04 * cfg.idle_scale));
            float midpoint = u - 0.5 * share;
            float phase = time * 12.0 - midpoint * 4.8 + ChainFrames[base].x * 2.0;
            float3 pitchAxis = cross(axis, up);
            pitchAxis /= max(length(pitchAxis), 0.45);
            float wave = sin(phase) + 0.28 * sin(phase * 2.0 + 0.6);
            float waveAngle = isWide ? min(0.40, 4.8 * share * movement * cfg.idle_scale * (0.8 + 2.2 * midpoint)) : 0;
            float3 target = bend * (0.40 * share) + pitchAxis * (wave * waveAngle)
                          + (parent - axis * dot(parent, axis)) * 0.24;
            float3 torque = cross(axis, -acceleration) * cfg.inertia_scale * share * 0.85;
            float3 force = (target - angles[i]) * omega * omega
                         - angularVelocities[i] * (2 * omega * dampingRatio) + torque;
            angularVelocities[i] = LimitStrandVector(angularVelocities[i] + force * subDt, 4.0);
            float3 predicted = angles[i] + angularVelocities[i] * subDt;
            float limit = min(0.44, share * 1.8);
            angles[i] = LimitStrandVector(predicted, limit);
            if (length(predicted) > limit) {
                float3 outward = normalize(predicted);
                angularVelocities[i] -= outward * max(0, dot(outward, angularVelocities[i]));
            }
        }
    }
#ifdef XXMI_WORLD_CHAIN_FOLLOW
    UpdateStrandFollow(bone, base, count, dt, fresh, angles);
#endif
    for (uint node = 0; node < count; ++node) {
        PhysState[state + 1 + node * 2] = float4(angles[node], 0);
        PhysState[state + 2 + node * 2] = float4(angularVelocities[node], 0);
    }
    PhysState[state] = float4(filtered, 2);
}
"""
