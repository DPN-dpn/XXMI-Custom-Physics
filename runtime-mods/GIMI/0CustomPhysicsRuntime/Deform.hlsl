struct Vertex {float3 position;float3 normal;float4 tangent;};
StructuredBuffer<Vertex> Base : register(t0);
ByteAddressBuffer Map : register(t1); // N raw author weights, then rigid flag
StructuredBuffer<float4> State : register(t2);
StructuredBuffer<float4> Config : register(t3);
ByteAddressBuffer Gradient : register(t4); // optional raw-weight XYZ gradients
StructuredBuffer<float> LateralDirections : register(t5); // optional per-bone +1/-1, flag 8
Texture1D<float4> IniParams : register(t120);
RWByteAddressBuffer Output : register(u0);
StructuredBuffer<float4> RootFrames : register(t6);
// Optional flag 64. Per-bone root-pivot swing, blended as dual quaternions.
// RootFrames[2*b] = root.xyz, length; [2*b+1] = forward.xyz, tan(max angle).
float4 rootMul(float4 a,float4 b){return float4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));}
float4 rootConjugate(float4 q){return float4(-q.xyz,q.w);}
float3 rootRotate(float4 q,float3 p){return p+2*cross(q.xyz,cross(q.xyz,p)+q.w*p);}
void rootStore(uint i,Vertex v){
    Output.Store3(i*40,asuint(v.position));Output.Store3(i*40+12,asuint(v.normal));Output.Store4(i*40+24,asuint(v.tangent));
}
float3 rootColumn(float4 q,float4 e,float4 dual,float4 realGrad,float4 dualGrad,float invLength,float3 p,float3 basis){
    float dLength=dot(q,realGrad);
    float4 dq=(realGrad-q*dLength)*invLength;
    float4 de=(dualGrad-e*dLength)*invLength;
    float4 dd=de-dq*dot(q,e)-q*(dot(dq,e)+dot(q,de));
    float3 dRotation=2*cross(dq.xyz,cross(q.xyz,p)+q.w*p)+2*cross(q.xyz,cross(dq.xyz,p)+dq.w*p);
    float3 dTranslation=2*(rootMul(dd,rootConjugate(q))+rootMul(dual,rootConjugate(dq))).xyz;
    return rootRotate(q,basis)+dRotation+dTranslation;
}
// Flag 128: per-bone vertical/lateral pairs, two bones per IniParams row.
// Slots 200..231 support all 64 bones; the adapter saves/restores used components.
float2 boneAxisStrength(uint bone,uint flags,bool reverse){
    if((flags&128)!=0){
        float4 packed=IniParams.Load(int2(200+bone/2,0));
        float2 gains=(bone&1)!=0?packed.zw:packed.xy;
        return all(isfinite(gains))?max(float2(0,0),gains):float2(0,0);
    }
    float vertical=max(0,reverse?IniParams.Load(int2(239,0)).w:IniParams.Load(int2(239,0)).z);
    float lateral=max(0,reverse?IniParams.Load(int2(240,0)).w:IniParams.Load(int2(240,0)).z);
    return float2(vertical,lateral);
}
void deformRoot(uint i,float4 spec){
    Vertex v=Base[i];uint count=(uint)spec.y,flags=(uint)spec.w;
    uint stateRows,ss,configRows,cs,mapBytes,gradBytes,rootRows,rs,dirRows=0,ds=0;
    State.GetDimensions(stateRows,ss);Config.GetDimensions(configRows,cs);Map.GetDimensions(mapBytes);
    Gradient.GetDimensions(gradBytes);RootFrames.GetDimensions(rootRows,rs);
    if((flags&8)!=0)LateralDirections.GetDimensions(dirRows,ds);
    bool valid=count>0 && count<=64 && (flags&32)!=0 && stateRows>=8+3*count && configRows>=3*count;
    valid=valid && mapBytes>=(i+1)*(count+1)*4 && rootRows>=2*count && ((flags&8)==0 || dirRows>=count);
    if(!valid){rootStore(i,v);return;}
    if(State[0].y<.5){rootStore(i,v);return;}
    bool gradients=(flags&2)!=0 && gradBytes>=(i+1)*count*12;
    float rigid=asfloat(Map.Load((i*(count+1)+count)*4));
    float4 real=float4(0,0,0,1),dual=0;
    float4 rdx=0,rdy=0,rdz=0,edx=0,edy=0,edz=0;
    for(uint b=0;b<count;b++){
        float4 frame=RootFrames[2*b],direction=RootFrames[2*b+1];
        float fLength=length(direction.xyz);
        if(frame.w<=1e-5 || fLength<1e-6 || !all(isfinite(frame)) || !all(isfinite(direction))){rootStore(i,v);return;}
        float3 forward=direction.xyz/fLength;
        float4 cfg=Config[3*b],limits=Config[3*b+1];
        bool reverse=(flags&8)!=0 && LateralDirections[b]<0;
        float2 axisGains=boneAxisStrength(b,flags,reverse);
        float verticalGain=axisGains.x;float lateralGain=axisGains.y;
        float scale=max(0,IniParams.Load(int2(240,0)).x)*max(0,cfg.x)/max(.05,limits.y);
        float3 drive=State[8+3*b+2].xyz*scale;
        drive=float3((flags&4)!=0?drive.x*lateralGain*(reverse?-1:1):0,drive.y*verticalGain,0);
        float3 offset=(drive-forward*dot(forward,drive))/frame.w;
        float slope=length(offset);
        float4 qb=float4(0,0,0,1);
        if(slope>1e-10){
            offset*=min(1.0,max(0,direction.w)/slope);
            float3 target=normalize(forward+offset);
            qb=normalize(float4(cross(forward,target),1+dot(forward,target)));
        }
        float4 eb=float4(cross(frame.xyz,qb.xyz),0);
        float4 delta=qb-float4(0,0,0,1);
        float w=asfloat(Map.Load((i*(count+1)+b)*4));
        real+=w*delta;dual+=w*eb;
        if(gradients && rigid<.5){
            float3 g=asfloat(Gradient.Load3((i*count+b)*12));
            rdx+=g.x*delta;rdy+=g.y*delta;rdz+=g.z*delta;
            edx+=g.x*eb;edy+=g.y*eb;edz+=g.z*eb;
        }
    }
    float len=length(real);
    if(len<1e-8 || !all(isfinite(real)) || !all(isfinite(dual))){rootStore(i,v);return;}
    float invLength=1/len;
    float4 q=real*invLength,e=dual*invLength;
    float4 d=e-q*dot(q,e);
    float3 original=v.position;
    v.position=rootRotate(q,original)+2*rootMul(d,rootConjugate(q)).xyz;
    if(gradients){
        float3 jx=rootColumn(q,e,d,rdx,edx,invLength,original,float3(1,0,0));
        float3 jy=rootColumn(q,e,d,rdy,edy,invLength,original,float3(0,1,0));
        float3 jz=rootColumn(q,e,d,rdz,edz,invLength,original,float3(0,0,1));
        float3 cx=cross(jy,jz),cy=cross(jz,jx),cz=cross(jx,jy);float det=dot(jx,cx);
        bool changed=any(jx!=float3(1,0,0)) || any(jy!=float3(0,1,0)) || any(jz!=float3(0,0,1));
        if(changed && det>.15){
            float nl=length(v.normal),tl=length(v.tangent.xyz);
            float3 normal=cx*v.normal.x+cy*v.normal.y+cz*v.normal.z;
            float alignment=abs(dot(v.normal,v.tangent.xyz))/max(nl*tl,1e-12);
            float3 tangent=alignment>.5?cx*v.tangent.x+cy*v.tangent.y+cz*v.tangent.z:jx*v.tangent.x+jy*v.tangent.y+jz*v.tangent.z;
            float nn=length(normal),tn=length(tangent);
            if(nn>1e-8 && all(isfinite(normal)))v.normal=normal*(nl/nn);
            if(tn>1e-8 && all(isfinite(tangent)))v.tangent.xyz=tangent*(tl/tn);
        }
    }
    rootStore(i,v);
}

[numthreads(64,1,1)]
void main(uint3 thread:SV_DispatchThreadID){
    uint i=thread.x;float4 spec=IniParams.Load(int2(236,0));uint count=(uint)spec.y,flags=(uint)spec.w;
    uint vertices,vs;Base.GetDimensions(vertices,vs);if(i>=min(vertices,(uint)spec.x))return;
    if((flags&64)!=0){deformRoot(i,spec);return;}
    Vertex v=Base[i];uint states,ss,configs,cs,mapBytes,gradBytes;
    State.GetDimensions(states,ss);Config.GetDimensions(configs,cs);Map.GetDimensions(mapBytes);Gradient.GetDimensions(gradBytes);
    bool valid=count>0 && count<=64 && states>=8+3*count && configs>=3*count && mapBytes>=(i+1)*(count+1)*4;
    uint directionCount=0,directionStride=0;
    if((flags&8)!=0){LateralDirections.GetDimensions(directionCount,directionStride);valid=valid && directionCount>=count;}
    float3 jx=float3(1,0,0),jy=float3(0,1,0),jz=float3(0,0,1);float sum=0,energy=0;
    float rigid=0;bool adjustBasis=false;
    if(valid && State[0].y>.5){
        bool gradients=(flags&2)!=0 && gradBytes>=(i+1)*count*12;
        rigid=asfloat(Map.Load((i*(count+1)+count)*4));
        adjustBasis=gradients && rigid<.5;
        for(uint b=0;b<count;b++){
            float4 p=Config[b*3],q=Config[b*3+1];
            float w=asfloat(Map.Load((i*(count+1)+b)*4));
            bool reverse=(flags&8)!=0 && LateralDirections[b]<0;
            float modeStrength=(flags&32)!=0?1:((flags&16)!=0?max(0,reverse?IniParams.Load(int2(239,0)).w:IniParams.Load(int2(239,0)).z):IniParams.Load(int2(238,0)).y);
            float scale=max(0,IniParams.Load(int2(240,0)).x)*modeStrength*max(0,p.x)/max(.05,q.y);
            float3 d=State[8+3*b+2].xyz*scale;if((flags&1)!=0)d=float3((flags&4)!=0?d.x:0,d.y,0);
            if(reverse)d.x=-d.x;
            if((flags&32)!=0){
                float2 axisGains=boneAxisStrength(b,flags,reverse);
        float verticalGain=axisGains.x;float lateralGain=axisGains.y;
                d.x*=lateralGain;d.y*=verticalGain;
            }
            v.position+=w*d;sum+=abs(w);energy+=dot(d,d);
            [branch] if(gradients && rigid<.5){float3 g=asfloat(Gradient.Load3((i*count+b)*12));jx+=d*g.x;jy+=d*g.y;jz+=d*g.z;}
        }
    }
    float3 cx=cross(jy,jz),cy=cross(jz,jx),cz=cross(jx,jy);float det=dot(jx,cx);
    bool basisChanged=any(jx!=float3(1,0,0)) || any(jy!=float3(0,1,0)) || any(jz!=float3(0,0,1));
    if(adjustBasis && basisChanged && det>.15 && sum>0 && energy>1e-16){
        // Preserve authored vector lengths and semantics. Some GIMI assets
        // carry a normal-like direction in tangent.xyz, nearly parallel to N.
        // Gram-Schmidt destroys that direction even for an identity Jacobian.
        float normalLength=length(v.normal),tangentLength=length(v.tangent.xyz);
        float3 normal=cx*v.normal.x+cy*v.normal.y+cz*v.normal.z;
        float alignment=abs(dot(v.normal,v.tangent.xyz))/max(normalLength*tangentLength,1e-12);
        float3 tangent;
        if(alignment>.5){
            // A normal-like direction follows the inverse-transpose too.
            tangent=cx*v.tangent.x+cy*v.tangent.y+cz*v.tangent.z;
        }else{
            // A conventional surface tangent follows the forward Jacobian.
            tangent=jx*v.tangent.x+jy*v.tangent.y+jz*v.tangent.z;
        }
        float newNormalLength=length(normal),newTangentLength=length(tangent);
        if(newNormalLength>1e-8 && all(isfinite(normal)))
            v.normal=normal*(normalLength/newNormalLength);
        if(newTangentLength>1e-8 && all(isfinite(tangent)))
            v.tangent.xyz=tangent*(tangentLength/newTangentLength);
    }
    Output.Store3(i*40,asuint(v.position));Output.Store3(i*40+12,asuint(v.normal));Output.Store4(i*40+24,asuint(v.tangent));
}
