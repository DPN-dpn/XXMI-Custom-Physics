ByteAddressBuffer VertexA : register(t0);
ByteAddressBuffer VertexB : register(t1);
ByteAddressBuffer VertexC : register(t2);
StructuredBuffer<float4> BindFrame : register(t3); // tangent, bitangent, normal
cbuffer ObjectFrame : register(b13) { float4 rows[10]; }
Texture1D<float4> IniParams : register(t120);
RWStructuredBuffer<float4> Actor : register(u0); // ten float4 rows
float3 world(float3 p) {return p.x*rows[0].xyz+p.y*rows[1].xyz+p.z*rows[2].xyz+rows[3].xyz;}
[numthreads(1,1,1)]
void main() {
    float3 a=world(asfloat(VertexA.Load3(0))),b=world(asfloat(VertexB.Load3(0))),c=world(asfloat(VertexC.Load3(0)));
    Actor[9]=float4(IniParams.Load(int2(237,0)).x,0,1,0);
    if(!all(isfinite(a+b+c)) || abs(rows[3].w-1)>.01)return;
    float3 e=b-a,f=c-a,n=cross(e,f);float area=length(n);
    if(area<1e-7 || area>.03 || length(e)<1e-5)return;
    float3 t=normalize(e);n/=area;float3 bit=cross(n,t);
    float3 rt=BindFrame[0].xyz,rb=BindFrame[1].xyz,rn=BindFrame[2].xyz;
    Actor[0]=float4(t*rt.x+bit*rb.x+n*rn.x,0);
    Actor[1]=float4(t*rt.y+bit*rb.y+n*rn.y,0);
    Actor[2]=float4(t*rt.z+bit*rb.z+n*rn.z,0);
    Actor[3]=float4((a+b+c)/3,1);
    Actor[9].w=1;
}
