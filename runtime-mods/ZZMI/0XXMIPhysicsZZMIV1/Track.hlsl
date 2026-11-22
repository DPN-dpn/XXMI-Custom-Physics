#define XXMI_TRACK_OBJECT_FRAME 1
// Fit an actor frame from three unweighted vertices in the live skinned mesh.
struct Vertex {
    float3 position;
    float3 normal;
    float4 tangent;
};

StructuredBuffer<Vertex> LiveMesh : register(t50);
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
    if (last.w > 0.5 && abs(dt) <= 0.0005)
        return;

    float4x4 world = float4x4(ObjectToWorld[0], ObjectToWorld[1], ObjectToWorld[2], ObjectToWorld[3]);
    float4x4 inverse = float4x4(WorldToObject[0], WorldToObject[1], WorldToObject[2], WorldToObject[3]);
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
    if (!valid) {
        PhysState[slot] = 0;
        return;
    }

    float4x4 previous = float4x4(PhysState[slot + 1], PhysState[slot + 2],
                                PhysState[slot + 3], PhysState[slot + 4]);
    bool continuous = last.w > 0.5 && dt >= 0.002 && dt <= 0.15 &&
        length(world[3].xyz - previous[3].xyz) < 0.25;
    [unroll]
    for (uint i = 0; i < 4; ++i) {
        PhysState[slot + 1 + i] = world[i];
        float4 previousLocal = mul(previous[i], inverse);
        float4 identityRow = float4(i == 0, i == 1, i == 2, i == 3);
        PhysState[slot + 5 + i] = continuous ? identityRow - previousLocal : 0;
    }
    PhysState[slot] = float4(time, dt, continuous ? 1 : 0, 1);
}
#endif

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
    if (last.w > 0.5 && abs(dt) <= 0.0005)
        return;

    uint anchorCount, anchorStride, vertexCount, vertexStride;
    Anchors.GetDimensions(anchorCount, anchorStride);
    LiveMesh.GetDimensions(vertexCount, vertexStride);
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
