// ============================================================================
// XXMI Custom Physics - Bone Displacement & Skinning Pass (ZZMI / N-Bones)
// ============================================================================
struct Vertex {
    float3 position;
    float3 normal;
    float4 tangent;
};

StructuredBuffer<Vertex> BaseMesh : register(t52);
StructuredBuffer<float> Weights : register(t53);
StructuredBuffer<float4> PhysState : register(t54);
RWStructuredBuffer<Vertex> Output : register(u5);

StructuredBuffer<uint> PhysicsConfig : register(t55);
#define NUM_BONES (PhysicsConfig[0 + 0])
#define VERTEX_COUNT (PhysicsConfig[1 + 0])
#define GLOBAL_MAX_DISP (asfloat(PhysicsConfig[2 + 0]))
float BONE_SCALE(uint b) { return asfloat(PhysicsConfig[3 + NUM_BONES * 0 + b * 1 + 0]); }
float PEAK_WEIGHT(uint b) { return asfloat(PhysicsConfig[3 + NUM_BONES * 1 + b * 1 + 0]); }
float4 BONE_PARAM0(uint b) { return float4(asfloat(PhysicsConfig[3 + NUM_BONES * 2 + b * 4 + 0]), asfloat(PhysicsConfig[3 + NUM_BONES * 2 + b * 4 + 1]), asfloat(PhysicsConfig[3 + NUM_BONES * 2 + b * 4 + 2]), asfloat(PhysicsConfig[3 + NUM_BONES * 2 + b * 4 + 3])); }
uint BONE_TYPE(uint b) { return PhysicsConfig[3 + NUM_BONES * 6 + b * 1 + 0]; }
float3 BONE_REST_ROOT(uint b) { return float3(asfloat(PhysicsConfig[3 + NUM_BONES * 7 + b * 3 + 0]), asfloat(PhysicsConfig[3 + NUM_BONES * 7 + b * 3 + 1]), asfloat(PhysicsConfig[3 + NUM_BONES * 7 + b * 3 + 2])); }

float3 ApplyDisp_Bust(uint b, float w, float3 v_pos) {
    uint base_slot = b * 8;
    float3 disp_1 = PhysState[base_slot + 0].xyz;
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
    return hip_arc * (w * BONE_SCALE(b));
}


float3 ApplyBoneDisplacement(uint b, float w, float3 v_pos) {
    uint bt = BONE_TYPE(b);
    if (bt == 1) return ApplyDisp_Hip(b, w, v_pos);
    if (bt == 2) return ApplyDisp_HairStrand(b, w, v_pos);
    if (bt == 3) return ApplyDisp_HairSheet(b, w, v_pos);
    if (bt == 4) return ApplyDisp_HairBun(b, w, v_pos);
    if (bt == 5) return ApplyDisp_HairAhoge(b, w, v_pos);
    return ApplyDisp_Bust(b, w, v_pos);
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
}


void DeformVertex(uint i) {
    Vertex v = BaseMesh[i];
    uint weight_offset = i * (NUM_BONES + 1);

    float3 total_disp = float3(0, 0, 0);
    float sum_w = 0.0;
    bool has_frames = HasMorphFrames(NUM_BONES);
    float4 morph_real = float4(0, 0, 0, 1);
    float4 morph_dual = 0;

    for (uint b = 0; b < NUM_BONES; b++) {
        float w = Weights[weight_offset + b];
        if (w > 0.0001) {
            if (has_frames && MorphFrames[1 + b * 2].w > 1e-5) {
                BlendMorphSwing(b, w, ApplyBoneDisplacement(b, 1.0, v.position), morph_real, morph_dual);
            } else {
                total_disp += ApplyBoneDisplacement(b, w, v.position);
            }
            sum_w += w;
        }
    }

    if (sum_w > 0.0001) {
        if (has_frames) ApplyMorphSwing(v, morph_real, morph_dual);
        float d_len = length(total_disp);
        if (d_len > GLOBAL_MAX_DISP && d_len > 1e-5) {
            total_disp = (total_disp / d_len) * GLOBAL_MAX_DISP;
        }

        float3 p_orig = v.position;
        float3 p_new = p_orig + total_disp;
        float3 final_disp = p_new - p_orig;
        v.position = p_new;

        if (Weights[weight_offset + NUM_BONES] < 0.5) {
            v.normal = normalize(v.normal + final_disp * 2.5);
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
