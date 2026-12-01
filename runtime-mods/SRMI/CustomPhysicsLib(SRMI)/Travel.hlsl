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
    if (dt == 0 || !all(isfinite(origin.xyz))) return;
    float4x4 basis = float4x4(frame[0],frame[1],frame[2],frame[3]);
    float4x4 inv = float4x4(inverseFrame[0],inverseFrame[1],inverseFrame[2],inverseFrame[3]);
    if (!all(isfinite(frame[3])) || distance(frame[3].xyz,origin.xyz)>5 || abs(frame[3].w-1)>.001) return;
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
    float3 step = origin.xyz-previous.xyz;
    float3 velocity = 0;
    if(previous.w>0 && dt>=.002 && dt<=.15 && length(step)<max(.35, 25.0*dt))
        velocity = mul(step,inverseRotation)/dt;
    state[slot] = float4(origin.xyz,settings.x);
    state[slot+1] = float4(velocity,settings.x);
    float3 x = frame[0].xyz, y = frame[1].xyz, z = frame[2].xyz;
    if (abs(dot(x,cross(y,z))-1)<0.005 &&
        all(abs(float3(dot(x,x),dot(y,y),dot(z,z))-1)<0.005)) {
        state[slot+2] = float4(x,settings.x);
        state[slot+3] = float4(y,0);
        state[slot+4] = float4(z,0);
    }
}
