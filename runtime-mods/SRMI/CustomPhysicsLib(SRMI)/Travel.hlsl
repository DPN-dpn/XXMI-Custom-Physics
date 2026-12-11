// SRMI hair draw. The character origin is independent of the view and the
// animated mesh pivot. Resolve its translation in the drawn mesh's axes.
cbuffer Actor : register(b12) { float4 origin; };
cbuffer Mesh : register(b13) { float4 frame[4]; float4 inverseFrame[4]; };
Texture1D<float4> params : register(t120);
RWStructuredBuffer<float4> state : register(u6);

[numthreads(1,1,1)]
void main()
{
    float4 settings = params.Load(int2(87,0));
    uint bones = (uint)settings.y, rows, stride;
    state.GetDimensions(rows,stride);
    if (!bones || rows < 25*bones+27) return;
    uint slot = 8*bones+12;
    float4 previous = state[slot];
    float dt = settings.x-previous.w;
    if (dt == 0 || !all(isfinite(frame[3])) || abs(frame[3].w-1)>.001) return;
    float4x4 basis = float4x4(frame[0],frame[1],frame[2],frame[3]);
    float4x4 inv = float4x4(inverseFrame[0],inverseFrame[1],inverseFrame[2],inverseFrame[3]);
    float4x4 product = mul(basis,inv);
    bool storedInverseValid = true;
    [unroll] for (uint i = 0; i < 4; ++i) {
        float4 identity = float4(i == 0, i == 1, i == 2, i == 3);
        storedInverseValid = storedInverseValid && all(abs(product[i] - identity) < .005);
    }
    float3x3 inverseRotation = (float3x3)inv;
    if (!storedInverseValid) {
        // Some body passes provide the mesh frame without the matching inverse.
        float3x3 rotation = (float3x3)basis;
        inverseRotation = transpose(rotation);
        float3x3 orthogonality = mul(rotation, inverseRotation);
        [unroll] for (uint row = 0; row < 3; ++row) {
            float3 identity = float3(row == 0, row == 1, row == 2);
            if (!all(abs(orthogonality[row] - identity) < .005) || abs(frame[row].w) > .001)
                return;
        }
        if (abs(determinant(rotation) - 1) > .005)
            return;
    }
    bool hasActorOrigin = all(isfinite(origin)) && abs(origin.w-1)<.001
                       && length(origin.xyz)>0.001 && distance(frame[3].xyz,origin.xyz)<=5;
    float3 worldPos = hasActorOrigin ? origin.xyz : frame[3].xyz;
    float3 step = worldPos-previous.xyz;
    float3 velocity = 0;
    if(previous.w>0 && dt>=.002 && dt<=.15 && length(step)<max(.35, 25.0*dt))
        velocity = mul(step,inverseRotation)/dt;
    state[slot] = float4(worldPos,settings.x);
    state[slot+1] = float4(velocity,settings.x);
    float3 rx = frame[0].xyz, ry = frame[1].xyz, rz = frame[2].xyz;
    float lx = length(rx), ly = length(ry), lz = length(rz);
    if (lx > 0.5 && lx < 2.0 && ly > 0.5 && ly < 2.0 && lz > 0.5 && lz < 2.0) {
        float3 x = rx / lx;
        float3 y = ry / ly;
        float3 z = rz / lz;
        if (dot(x, cross(y, z)) > 0.90 && abs(dot(x, y)) < 0.08) {
            z = normalize(cross(x, y));
            y = cross(z, x);
            state[slot+2] = float4(x, settings.x);
            state[slot+3] = float4(y, 0);
            state[slot+4] = float4(z, 0);
            state[slot+5] = float4(frame[3].xyz, 1.0);
        }
    }
}
