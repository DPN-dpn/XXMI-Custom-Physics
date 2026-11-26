#define XXMI_TRACK_OBJECT_FRAME 1
// Fit an actor frame from three unweighted vertices in the live skinned mesh.
struct Vertex {
    float3 position;
    float3 normal;
    float4 tangent;
};

StructuredBuffer<Vertex> LiveMesh : register(t50);
StructuredBuffer<Vertex> RestMesh : register(t52);
StructuredBuffer<uint> Config : register(t55);
StructuredBuffer<uint> Anchors : register(t56);
Texture1D<float4> IniParams : register(t120);
RWStructuredBuffer<float4> PhysState : register(u6);

#ifdef XXMI_TRACK_OBJECT_FRAME
cbuffer ObjectFrame : register(b13) {
    float4 ObjectToWorld[4];
    float4 WorldToObject[4];
};

void TrackObjectFrame(uint slot, float time)
{
    uint size, stride;
    PhysState.GetDimensions(size, stride);
    if (size < slot + 9)
        return;

    float4 last = PhysState[slot];
    float dt = time - last.x;

    float4x4 world = float4x4(ObjectToWorld[0], ObjectToWorld[1], ObjectToWorld[2], ObjectToWorld[3]);
    float4x4 inverse = float4x4(WorldToObject[0], WorldToObject[1], WorldToObject[2], WorldToObject[3]);
    // Some passes carry the character transform followed by identity rather than its inverse.
    bool identityTail = true;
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
    for (uint row = 0; row < 4; ++row) {
        float4 identityRow = float4(row == 0, row == 1, row == 2, row == 3);
        valid = valid && all(isfinite(world[row])) && all(isfinite(product[row])) &&
            all(abs(product[row] - identityRow) < 0.005);
        if (row < 3)
            valid = valid && abs(world[row].w) < 0.001 && abs(length(world[row].xyz) - 1) < 0.02;
    }
    // Shadow and other passes can use a different layout at the same slot.
    // Keep the last valid object sample until a compatible draw replaces it.
    if (!valid) return;

    float4x4 previous = float4x4(PhysState[slot + 1], PhysState[slot + 2],
                                PhysState[slot + 3], PhysState[slot + 4]);
    bool locked = last.w > 1.5 && dt >= 0 && dt < 0.15;
    if (locked && !identityTail && (distance(world[3].xyz,previous[3].xyz) > 0.35 ||
        dot(world[0].xyz,previous[0].xyz) < 0.8 || dot(world[1].xyz,previous[1].xyz) < 0.8))
        return;
    if (last.w > 0.5 && abs(dt) <= 0.0005 && (!identityTail || locked))
        return;
    bool continuous = last.w > 0.5 && dt >= 0.002 && dt <= 0.15 &&
        length(world[3].xyz - previous[3].xyz) < 0.25;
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
#ifndef XXMI_TRACK_OBJECT_FRAME
    PhysState[slot + 1] = 0;
    PhysState[restSlot] = 0;
#endif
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
    if (!all(isfinite(edge + side)) || dot(restNormal, restNormal) < 1e-10 ||
        dot(normal, normal) < 1e-10 ||
        abs(length(edge) / max(length(restEdge), 1e-5) - 1) > 0.15 ||
        abs(length(side) / max(length(restSide), 1e-5) - 1) > 0.15)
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
    if (previousY.w < 0.5 || dt < 0.002 || dt > 0.15 ||
        dot(previousX.xyz, x) < 0.8 || dot(previousY.xyz, y) < 0.8)
        return;
    float3 turn = (cross(previousX.xyz, x) + cross(previousY.xyz, y) +
                   cross(cross(previousX.xyz, previousY.xyz), z)) * 0.5;
    float3 restTurn = restX * dot(turn, x) + restY * dot(turn, y) + restZ * dot(turn, z);
    PhysState[slot + 2] = float4(restTurn, time);
}

[numthreads(1, 1, 1)]
void main()
{
    uint slot = Config[0] * 8 + 2;
    float time = IniParams.Load(int2(87, 0)).x;
#ifdef XXMI_TRACK_OBJECT_FRAME
    TrackObjectFrame(Config[0] * 8 + 12, time);
#endif
    float4 last = PhysState[slot];
    float dt = time - last.x;
    uint anchorCount, anchorStride, vertexCount, vertexStride;
    Anchors.GetDimensions(anchorCount, anchorStride);
    LiveMesh.GetDimensions(vertexCount, vertexStride);
#ifdef XXMI_TRACK_OBJECT_FRAME
    if (anchorCount >= 6) {
        float4 objectSample = PhysState[Config[0] * 8 + 12];
        if (objectSample.w < 0.5 || abs(time - objectSample.x) > 0.0001)
            return;
    }
#endif
    TrackHead(Config[0] * (8 + 17) + 24, Config[0] * 8 + 21, time, anchorCount, vertexCount);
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
