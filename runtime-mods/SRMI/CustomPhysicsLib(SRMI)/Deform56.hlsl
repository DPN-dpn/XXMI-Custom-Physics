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
