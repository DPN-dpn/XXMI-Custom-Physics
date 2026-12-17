#define XXMI_TRACK_OBJECT_FRAME 1
// Fit an actor frame from three unweighted vertices in the live skinned mesh.
struct Vertex {
    float3 position;
    float3 normal;
    float4 tangent;
#ifdef XXMI_VERTEX_STRIDE_56
    float4 tangent1;
#endif
};

StructuredBuffer<Vertex> LiveMesh : register(t50);
StructuredBuffer<Vertex> RestMesh : register(t52);
StructuredBuffer<uint> Config : register(t55);
StructuredBuffer<uint> Anchors : register(t56);
Texture1D<float4> IniParams : register(t120);
RWStructuredBuffer<float4> PhysState : register(u6);

cbuffer ObjectFrame : register(b13) {
    float4 ObjectSlots[128];
};

#ifdef XXMI_TRACK_OBJECT_FRAME
bool ComputeLiveUp(uint anchorCount, uint vertexCount, out float3 liveUp)
{
    liveUp = float3(0.0, 0.0, 1.0);
    uint restCount, restStride;
    RestMesh.GetDimensions(restCount, restStride);
    if (anchorCount < 6)
        return false;
    uint3 ids = uint3(Anchors[3], Anchors[4], Anchors[5]);
    if (any(ids >= min(vertexCount, restCount)))
        return false;
    float3 edge = LiveMesh[ids.y].position - LiveMesh[ids.x].position;
    float3 side = LiveMesh[ids.z].position - LiveMesh[ids.x].position;
    float3 restEdge = RestMesh[ids.y].position - RestMesh[ids.x].position;
    float3 restSide = RestMesh[ids.z].position - RestMesh[ids.x].position;
    float3 normal = cross(edge, side);
    float3 restNormal = cross(restEdge, restSide);
    if (!all(isfinite(edge + side)) || dot(restNormal, restNormal) < 1e-10 || dot(normal, normal) < 1e-10)
        return false;
    float3 lx = normalize(edge);
    float3 lz = normalize(normal);
    float3 ly = cross(lz, lx);
    float3 rx = normalize(restEdge);
    float3 rz = normalize(restNormal);
    float3 ry = cross(rz, rx);
    float3x3 restBasis = float3x3(rx, ry, rz);
    float3x3 liveBasis = float3x3(lx, ly, lz);
    liveUp = normalize(mul(mul(float3(0.0, 0.0, 1.0), transpose(restBasis)), liveBasis));
    return all(isfinite(liveUp));
}

bool ValidateObjectSlot(uint baseRow, out float4x4 world, out float4x4 inverse, out bool identityTail)
{
    world = float4x4(ObjectSlots[baseRow + 0], ObjectSlots[baseRow + 1],
                     ObjectSlots[baseRow + 2], ObjectSlots[baseRow + 3]);
    inverse = float4x4(ObjectSlots[baseRow + 4], ObjectSlots[baseRow + 5],
                       ObjectSlots[baseRow + 6], ObjectSlots[baseRow + 7]);
    // Some passes carry the character transform followed by identity rather than its inverse.
    identityTail = true;
    [unroll]
    for (uint row = 0; row < 4; ++row)
        identityTail = identityTail && all(abs(inverse[row] - float4(row==0,row==1,row==2,row==3)) < 0.0001);
    if (identityTail) {
        float3x3 basis = (float3x3)world;
        float3x3 invBasis = transpose(basis);
        inverse = float4x4(float4(invBasis[0],0), float4(invBasis[1],0), float4(invBasis[2],0),
                           float4(-mul(world[3].xyz, invBasis),1));
    }
    float4x4 product = mul(world, inverse);
    bool valid = all(isfinite(world[3])) && abs(world[3].w - 1) < 0.001;
    [unroll]
    for (uint row2 = 0; row2 < 4; ++row2) {
        float4 identityRow = float4(row2 == 0, row2 == 1, row2 == 2, row2 == 3);
        valid = valid && all(isfinite(world[row2])) && all(isfinite(product[row2])) &&
            all(abs(product[row2] - identityRow) < 0.005);
        if (row2 < 3)
            valid = valid && abs(world[row2].w) < 0.001 && abs(length(world[row2].xyz) - 1) < 0.02;
    }
    return valid;
}

void TrackObjectFrame(uint slot, float time, uint anchorCount, uint vertexCount)
{
    uint size, stride;
    PhysState.GetDimensions(size, stride);
    if (size < slot + 9)
        return;

    float4 last = PhysState[slot];
    float dt = time - last.x;

    float3 liveUp;
    bool hasLiveUp = ComputeLiveUp(anchorCount, vertexCount, liveUp);

    float4x4 previous = float4x4(PhysState[slot + 1], PhysState[slot + 2],
                                PhysState[slot + 3], PhysState[slot + 4]);
    bool hasPrev = last.w > 0.5 && dt >= 0.0 && dt < 0.5 && all(isfinite(previous[3].xyz));
    float maxStep = max(0.35, 25.0 * max(dt, 0.016));

    bool found = false;
    float bestScore = -1e9;
    float4x4 world = 0;
    float4x4 inverse = 0;
    bool identityTail = false;

    // Unity packs multiple 512-byte ObjectToWorld slots into one 2048B CB and binds
    // via VSSetConstantBuffers1(offset), which cs-cb13 = ref vs-cb1 reads from offset 0.
    // Evaluate ALL 4 slots without early break: prefer upright slots (upY > 0.55)
    // that stay spatially continuous with the previous tracked character position.
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        float4x4 wCand, invCand;
        bool idCand;
        if (!ValidateObjectSlot(s * 32u, wCand, invCand, idCand))
            continue;
        float upY = hasLiveUp ? mul(liveUp, (float3x3)wCand).y : ((s == 0) ? 1.0 : 0.0);
        if (hasLiveUp && upY < 0.55)
            continue;

        float score = upY * 2.0 + (idCand ? 0.25 : 0.0);
        if (hasPrev) {
            float dist = distance(wCand[3].xyz, previous[3].xyz);
            // Strongly prefer the slot continuous with our character's previous position.
            score += (dist <= maxStep) ? (10.0 - dist) : (-dist * 0.5);
        } else {
            // Without history (first frame / F10), slightly prefer non-origin actor positions over (0,0,0) props.
            score += (length(wCand[3].xyz) > 0.01) ? 0.15 : 0.0;
        }
        if (!found || score > bestScore) {
            found = true;
            bestScore = score;
            world = wCand;
            inverse = invCand;
            identityTail = idCand;
        }
    }
    // Shadow, outline, or non-upright passes must not overwrite the last valid character frame.
    if (!found) return;

    bool locked = last.w > 1.5 && dt >= 0 && dt < 0.15;
    if (locked && !identityTail && distance(world[3].xyz, previous[3].xyz) > maxStep)
        return;
    if (last.w > 0.5 && abs(dt) <= 0.0005 && (!identityTail || locked))
        return;
    bool continuous = last.w > 0.5 && dt >= 0.002 && dt <= 0.15 &&
        length(world[3].xyz - previous[3].xyz) < max(0.35, 25.0 * dt);
    [unroll]
    for (uint i = 0; i < 4; ++i) {
        PhysState[slot + 1 + i] = world[i];
        float4 previousLocal = mul(previous[i], inverse);
        float4 identityRow = float4(i == 0, i == 1, i == 2, i == 3);
        PhysState[slot + 5 + i] = continuous ? identityRow - previousLocal : 0;
    }
    PhysState[slot] = float4(time, dt, continuous ? 1 : 0, (identityTail || locked) ? 2 : 1);
}
#endif

void StoreRestBasis(uint indexBase, uint3 indices, float3 liveEdge, float3 liveSide)
{
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < indexBase + 3)
        return;

    PhysState[indexBase] = 0;
    uint vertexCount, vertexStride;
    RestMesh.GetDimensions(vertexCount, vertexStride);
    if (any(indices >= vertexCount))
        return;

    float3 a = RestMesh[indices.x].position;
    float3 edge = RestMesh[indices.y].position - a;
    float3 side = RestMesh[indices.z].position - a;
    float3 normal = cross(edge, side);
    if (dot(normal, normal) < 1e-10 ||
        abs(length(liveEdge) / max(length(edge), 1e-5) - 1.0) > 0.15 ||
        abs(length(liveSide) / max(length(side), 1e-5) - 1.0) > 0.15)
        return;

    float3 x = normalize(edge);
    float3 z = normalize(normal);
    PhysState[indexBase] = float4(x, 1);
    PhysState[indexBase + 1] = float4(cross(z, x), 0);
    PhysState[indexBase + 2] = float4(z, 0);
}

void TrackHead(uint slot, uint restSlot, float time, uint anchorCount, uint vertexCount)
{
    uint rows, stride, restCount;
    PhysState.GetDimensions(rows, stride);
    if (anchorCount < 6 || rows < slot + 3)
        return;

    float4 previousX = PhysState[slot];
    float4 previousY = PhysState[slot + 1];
    float dt = time - previousX.w;
    if (previousY.w > 0.5 && abs(dt) <= 0.0005)
        return;
    // A rejected draw cannot provide a new attachment pose. Keep the last valid
    // basis so skinning stays continuous, and do not repeat its turn impulse.
    PhysState[slot + 2] = float4(0, 0, 0, time);

    RestMesh.GetDimensions(restCount, stride);
    uint3 ids = uint3(Anchors[3], Anchors[4], Anchors[5]);
    if (any(ids >= min(vertexCount, restCount)))
        return;
    float3 edge = LiveMesh[ids.y].position - LiveMesh[ids.x].position;
    float3 side = LiveMesh[ids.z].position - LiveMesh[ids.x].position;
    float3 restEdge = RestMesh[ids.y].position - RestMesh[ids.x].position;
    float3 restSide = RestMesh[ids.z].position - RestMesh[ids.x].position;
    float3 normal = cross(edge, side);
    float3 restNormal = cross(restEdge, restSide);
    float edgeRatio = length(edge) / max(length(restEdge), 1e-5);
    float sideRatio = length(side) / max(length(restSide), 1e-5);
    if (!all(isfinite(edge + side)) || dot(restNormal, restNormal) < 1e-10 ||
        dot(normal, normal) < 1e-10 ||
        edgeRatio < 0.25 || edgeRatio > 4.0 ||
        sideRatio < 0.25 || sideRatio > 4.0)
        return;

    float3 x = normalize(edge);
    float3 z = normalize(normal);
    float3 y = cross(z, x);
    PhysState[slot] = float4(x, time);
    PhysState[slot + 1] = float4(y, 1);
    float3 restX = normalize(restEdge);
    float3 restZ = normalize(restNormal);
    float3 restY = cross(restZ, restX);
    PhysState[restSlot] = float4(restX, 2);
    PhysState[restSlot + 1] = float4(restY, 0);
    PhysState[restSlot + 2] = float4(restZ, 0);
    uint liveColBase = Config[0] * 50 + 27;
    if (rows >= liveColBase + 2) {
        PhysState[liveColBase + 0] = float4(LiveMesh[ids.x].position, time);
        PhysState[liveColBase + 1] = float4(RestMesh[ids.x].position, 1.0);
    }
    if (previousY.w < 0.5 || dt < 0.002 || dt > 0.15 ||
        dot(previousX.xyz, x) < 0.8 || dot(previousY.xyz, y) < 0.8)
        return;
    float3 turn = (cross(previousX.xyz, x) + cross(previousY.xyz, y) +
                   cross(cross(previousX.xyz, previousY.xyz), z)) * 0.5;
    float3 restTurn = restX * dot(turn, x) + restY * dot(turn, y) + restZ * dot(turn, z);
    PhysState[slot + 2] = float4(restTurn, time);
}

bool IsValidObjectSlotAt(uint baseRow, out float3x3 objRot, out float3 objPos)
{
    objRot = float3x3(ObjectSlots[baseRow + 0].xyz, ObjectSlots[baseRow + 1].xyz, ObjectSlots[baseRow + 2].xyz);
    objPos = ObjectSlots[baseRow + 3].xyz;
    if (!all(isfinite(ObjectSlots[baseRow + 0] + ObjectSlots[baseRow + 1] + ObjectSlots[baseRow + 2] + ObjectSlots[baseRow + 3])))
        return false;
    if (abs(ObjectSlots[baseRow + 3].w - 1.0) > 0.001)
        return false;
    if (abs(ObjectSlots[baseRow + 0].w) > 0.001 || abs(ObjectSlots[baseRow + 1].w) > 0.001 || abs(ObjectSlots[baseRow + 2].w) > 0.001)
        return false;
    float3 rx = objRot[0], ry = objRot[1], rz = objRot[2];
    float lx = length(rx), ly = length(ry), lz = length(rz);
    if (lx < 0.5 || lx > 2.0 || ly < 0.5 || ly > 2.0 || lz < 0.5 || lz > 2.0)
        return false;
    float3 x = rx / lx, y = ry / ly, z = rz / lz;
    return dot(x, cross(y, z)) > 0.90 && abs(dot(x, y)) < 0.08;
}

void TrackLiveColliders(uint colBase, uint startIdx, uint count, uint anchorCount, uint vertexCount, bool toWorld)
{
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < colBase + 12 || vertexCount == 0)
        return;

    float3x3 objRot = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    float3 objPos = float3(0, 0, 0);
    if (toWorld) {
        // Match against the master character's tracked world position when available,
        // scanning all 4 512-byte CB slots instead of hardcoding slot 0.
        uint objSlot = Config[0] * 8 + 12;
        bool hasRef = (rows > objSlot + 4) && (PhysState[objSlot].w > 0.5) && all(isfinite(PhysState[objSlot + 4].xyz));
        float3 refPos = hasRef ? PhysState[objSlot + 4].xyz : float3(0, 0, 0);
        bool foundObj = false;
        float bestDist = 1e9;
        [unroll]
        for (uint s = 0; s < 4; ++s) {
            float3x3 rCand;
            float3 pCand;
            if (!IsValidObjectSlotAt(s * 32u, rCand, pCand))
                continue;
            float d = hasRef ? distance(pCand, refPos) : float(s);
            if (hasRef && d > 3.0)
                continue;
            if (!foundObj || d < bestDist) {
                foundObj = true;
                bestDist = d;
                objRot = rCand;
                objPos = pCand;
            }
        }
        if (!foundObj)
            return;
    }
    uint n = min(12u, count);
    for (uint k = 0; k < n; ++k) {
        uint off = startIdx + k * 4;
        if (off + 3 >= anchorCount)
            break;
        uint slot = Anchors[off + 0];
        uint vA = Anchors[off + 1];
        uint vB = Anchors[off + 2];
        float radius = asfloat(Anchors[off + 3]);
        if (slot >= 12u || vA >= vertexCount || vB >= vertexCount || radius <= 0.0)
            continue;
        float3 pA = LiveMesh[vA].position;
        float3 pB = LiveMesh[vB].position;
        if (!all(isfinite(pA + pB)) || length(pA - pB) > 1.5)
            continue;
        float3 pMid = 0.5 * (pA + pB);
        if (toWorld) {
            float3 pWorld = mul(pMid, objRot) + objPos;
            // Negative w signals a World-Space collider (from a separate Body/Head mesh with its own pivot).
            PhysState[colBase + slot] = float4(pWorld, -radius);
        } else {
            // Positive w signals a Hair-local skinned-space collider (same vb0 as master Hair mesh).
            PhysState[colBase + slot] = float4(pMid, radius);
        }
    }
}

[numthreads(1, 1, 1)]
void main()
{
    uint anchorCount, anchorStride, vertexCount, vertexStride;
    Anchors.GetDimensions(anchorCount, anchorStride);
    LiveMesh.GetDimensions(vertexCount, vertexStride);
    // Standalone collider-only mode for separate Body/Head draw sections in split-buffer mods.
    if (anchorCount >= 2 && Anchors[0] == 0x434F4C32u) {
        TrackLiveColliders(Config[0] * 50 + 27 + 2, 2, Anchors[1], anchorCount, vertexCount, true);
        return;
    }

    uint slot = Config[0] * 8 + 2;
    float time = IniParams.Load(int2(87, 0)).x;
#ifdef XXMI_TRACK_OBJECT_FRAME
    TrackObjectFrame(Config[0] * 8 + 12, time, anchorCount, vertexCount);
#endif
    float4 last = PhysState[slot];
    float dt = time - last.x;
#ifdef XXMI_TRACK_OBJECT_FRAME
    if (anchorCount >= 6) {
        float4 objectSample = PhysState[Config[0] * 8 + 12];
        if (objectSample.w < 0.5 || abs(time - objectSample.x) > 0.0001)
            return;
    }
#endif
    TrackHead(Config[0] * (8 + 17) + 24, Config[0] * 8 + 21, time, anchorCount, vertexCount);
    if (anchorCount >= 8 && Anchors[6] == 0x434F4C31u) {
        TrackLiveColliders(Config[0] * 50 + 27 + 2, 8, Anchors[7], anchorCount, vertexCount, false);
    }
    if (last.w > 0.5 && abs(dt) <= 0.0005)
        return;
    if (anchorCount < 3 || vertexCount == 0) {
        PhysState[slot] = 0;
        return;
    }

    uint3 index = uint3(Anchors[0], Anchors[1], Anchors[2]);
    if (any(index >= vertexCount)) {
        PhysState[slot] = 0;
        return;
    }

    float3 a = LiveMesh[index.x].position;
    float3 b = LiveMesh[index.y].position;
    float3 c = LiveMesh[index.z].position;
    float3 edge = b - a;
    float3 normal = cross(edge, c - a);
    if (!all(isfinite(a + b + c)) || dot(edge, edge) < 1e-8 || dot(normal, normal) < 1e-10) {
        PhysState[slot] = 0;
        return;
    }

    float3 x = normalize(edge);
    float3 y = cross(normalize(normal), x);
    if (anchorCount < 6)
        StoreRestBasis(Config[0] * 8 + 21, index, edge, c - a);
    float3 center = (a + b + c) / 3.0;
    float3 oldCenter = PhysState[slot + 1].xyz;
    float3 oldX = PhysState[slot + 2].xyz;
    float3 oldY = PhysState[slot + 3].xyz;
    float3 translation = center - oldCenter;

    bool valid = last.w > 0.5 && dt >= 0.002 && dt <= 0.15 &&
        length(translation) < 0.25 && dot(oldX, x) > 0.8 && dot(oldY, y) > 0.8;
    float3 velocity = 0;
    float3 angularVelocity = 0;
    if (valid) {
        velocity = translation / dt;
        angularVelocity = (cross(oldX, x) + cross(oldY, y) +
            cross(cross(oldX, oldY), cross(x, y))) / (2.0 * dt);
        if (last.z > 0.5) {
            float alpha = saturate(dt * 18.0);
            velocity = lerp(PhysState[slot + 7].xyz, velocity, alpha);
            angularVelocity = lerp(PhysState[slot + 8].xyz, angularVelocity, alpha);
        }
        if (!all(isfinite(velocity)) || !all(isfinite(angularVelocity))) {
            velocity = 0;
            angularVelocity = 0;
            valid = false;
        }
    }

    PhysState[slot] = float4(time, dt, valid ? 1 : 0, 1);
    PhysState[slot + 1] = float4(center, 0);
    PhysState[slot + 2] = float4(x, 0);
    PhysState[slot + 3] = float4(y, 0);
    PhysState[slot + 4] = float4(oldCenter, 0);
    PhysState[slot + 5] = float4(oldX, 0);
    PhysState[slot + 6] = float4(oldY, 0);
    PhysState[slot + 7] = float4(velocity, 0);
    PhysState[slot + 8] = float4(angularVelocity, 0);
}
