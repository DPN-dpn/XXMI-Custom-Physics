// API v1: arbitrary N bones; per-client state and per-bone parameter buffers.
Texture1D<float4> IniParams : register(t120);
StructuredBuffer<float4> Config : register(t3); // three float4 rows per bone
cbuffer ActorFrame : register(b13) { float4 actor[10]; }
RWStructuredBuffer<float4> State : register(u0); // 8 header + 3*N float4 rows
float3 limitLength(float3 v,float m) {return v*min(1.0,m/max(length(v),1e-8));}
void stepSide(inout float d,inout float v,float drive,float omega,float damping,float maximum,float soft,float maxVelocity,float dt){
    [unroll]for(uint step=0;step<4;step++){
        float h=dt*.25,force=-omega*omega*d-damping*v+drive;
        if(abs(d)>soft){float n=sign(d);force-=n*((abs(d)-soft)*omega*omega*4+max(0,v*n)*20);}
        v=clamp(v+force*h,-maxVelocity,maxVelocity);d+=v*h;
        if(abs(d)>maximum){float n=sign(d);d=n*maximum;v-=n*max(0,v*n);}
    }
}
[numthreads(1,1,1)]
void main() {
    uint rows,stride,total,ss;Config.GetDimensions(rows,stride);State.GetDimensions(total,ss);
    uint count=(uint)IniParams.Load(int2(236,0)).y;
    if(count<1 || count>64 || rows<count*3 || total<8+count*3)return;
    uint flags=(uint)IniParams.Load(int2(236,0)).w;bool vertical=(flags&1)!=0;
    bool lateral=vertical && (flags&4)!=0;
    float sideScale=lateral?max(0,IniParams.Load(int2(239,0)).y):0;
    float4 ctl=IniParams.Load(int2(238,0));float now=ctl.x,kick=ctl.z,reset=ctl.w,sampleTime=actor[9].x;
    bool valid=IniParams.Load(int2(239,0)).x>.5 && actor[9].w>.5 && now-sampleTime>=0 && now-sampleTime<.15;
    float3 bx=actor[0].xyz,by=actor[1].xyz,bz=actor[2].xyz,root=actor[3].xyz;
    valid=valid && all(isfinite(root)) && abs(actor[3].w-1)<.01;
    valid=valid && abs(length(bx)-1)<.05 && abs(length(by)-1)<.05 && abs(length(bz)-1)<.05;
    valid=valid && abs(dot(bx,by))<.03 && abs(dot(bx,bz))<.03 && abs(dot(by,bz))<.03 && dot(cross(bx,by),bz)>.9;
    if(!valid){bx=float3(1,0,0);by=float3(0,1,0);bz=float3(0,0,1);root=0;sampleTime=0;}
    float rawDt=now-State[0].x,dt=clamp(rawDt,.001,.0333333);
    bool restart=State[0].y<.5 || rawDt<=0 || rawDt>.15 || abs(reset-State[4].y)>.5;
    restart=restart || (valid!=(State[0].z>.5)) || (valid && length(root-State[1].xyz)>.5);
    float3 rootVel=State[2].xyz,acc=State[3].xyz;float lastSample=State[2].w;
    float sideRootVel=State[5].x,sideAcc=State[5].y;
    float3 right=float3(bx.x,0,bx.z);right/=max(length(right),1e-8);
    float peakDisp=State[4].z,peakAcc=State[3].w;
    if(restart){rootVel=0;acc=0;sideRootVel=0;sideAcc=0;lastSample=sampleTime;peakDisp=0;peakAcc=0;}
    else if(valid){
        float sampleDt=sampleTime-lastSample;
        if(sampleDt>.0001){
            float h=clamp(sampleDt,.001,.1);float3 delta=root-State[1].xyz;
            if(lateral){
                float rawSide=clamp(dot(delta,right)/h,-12,12);
                float smoothSide=lerp(sideRootVel,rawSide,1-exp(-14*h));
                float measuredSide=clamp((smoothSide-sideRootVel)/h,-22,22);
                sideAcc=lerp(sideAcc,measuredSide,1-exp(-10*h));sideRootVel=smoothSide;
            }
            if(vertical)delta=float3(0,delta.y,0);
            float3 rawVel=limitLength(delta/h,12);
            float3 smoothVel=lerp(rootVel,rawVel,1-exp(-14*h));
            float3 measured=limitLength((smoothVel-rootVel)/h,22);
            acc=lerp(acc,measured,1-exp(-10*h));rootVel=smoothVel;lastSample=sampleTime;
        }
    }else{rootVel=0;acc*=exp(-10*dt);sideRootVel=0;sideAcc*=exp(-10*dt);}
    for(uint b=0;b<count;b++){
        float4 p=Config[b*3],q=Config[b*3+1],r=Config[b*3+2];uint at=8+b*3;
        float3 d=restart?float3(0,0,0):State[at].xyz,v=restart?float3(0,0,0):State[at+1].xyz;
        // In lateral mode x stores a separate actor-right spring. Do not feed
        // it into the vertical spring's velocity/radius limits.
        float sideD=lateral?d.x:0,sideV=lateral?v.x:0;
        if(lateral){d.x=0;v.x=0;d.z=0;v.z=0;}
        float omega=12*max(.2,p.y),damping=2*omega*(max(.1,p.z)*.55);
        float breath=now*(2.8*max(.2,p.y))+r.x;
        float3 drive=-acc*(max(0,r.z)*max(0,p.w));
        if(vertical){drive.x=0;drive.z=0;drive.y+=sin(breath)*1.5*max(0,q.x);}
        else drive+=(by*(sin(breath)*1.5)+bz*cos(breath))*max(0,q.x);
        if(abs(kick-State[4].x)>.5)v+=(vertical?float3(0,1,0):normalize(by*.35+bz))*r.w;
        float maximum=max(.001,q.z),soft=clamp(q.w,0,maximum);
        [unroll]for(uint step=0;step<4;step++){
            float h=dt*.25;float3 force=-omega*omega*d-damping*v+drive;float radius=length(d);
            if(radius>soft){float3 n=d/max(radius,1e-8);force-=n*((radius-soft)*omega*omega*4+max(0,dot(v,n))*20);}
            v=limitLength(v+force*h,max(.01,r.y));d+=v*h;float len=length(d);
            if(len>maximum){float3 n=d/len;d=n*maximum;v-=n*max(0,dot(v,n));}
        }
        if(lateral)stepSide(sideD,sideV,-sideAcc*(max(0,r.z)*max(0,p.w)),omega,damping,maximum,soft,max(.01,r.y),dt);
        float3 local=float3(dot(d,bx),dot(d,by),dot(d,bz));if(vertical)local=float3(lateral?sideD*sideScale:0,local.y,0);
        State[at]=float4(lateral?sideD:d.x,d.y,d.z,0);State[at+1]=float4(lateral?sideV:v.x,v.y,v.z,0);State[at+2]=float4(local,0);
        peakDisp=max(peakDisp,length(d));
    }
    State[0]=float4(now,1,valid?1:0,1);State[1]=float4(root,0);
    State[2]=float4(rootVel,lastSample);State[3]=float4(acc,max(peakAcc,length(acc)));
    State[4]=float4(kick,reset,peakDisp,restart?1:0);
    State[5]=lateral?float4(sideRootVel,sideAcc,0,0):float4(0,0,0,0);
}
