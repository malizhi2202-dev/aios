// One group per 128-wide head. The pre-state is read-only, so siblings
// never observe each other's speculative writes.
static const uint CW=NORMAL+8192, DT=CW+32768, PRIOR=DT+192;
static const uint REC=524288, LIN=PROJECTION_BASE+8*PROJECTION_STRIDE;
groupshared float headValue[128];
groupshared float decayValue,betaValue;
#ifdef LIVE
uint linearBase(){
    uint layer=asuint(X[HEADER]);
    return 2000000+(layer-layer/4)*(REC+5*8192);
}
#endif

float headScale(float value,uint lane,float factor){
    headValue[lane]=value;
    GroupMemoryBarrierWithGroupSync();
    if(lane<16){
        precise float acc=0;
        [unroll]for(uint j=0;j<8;j++){
            float x=headValue[lane+16*j];
            acc=mad(x,x,acc);
        }
        partial[lane]=acc;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint k=8;k>0;k>>=1){
        if(lane<k){precise float sum=partial[lane]+partial[lane+k];partial[lane]=sum;}
        GroupMemoryBarrierWithGroupSync();
    }
    precise float ms=partial[0]*factor+1e-6f;
    precise float root=sqrt(ms);
    precise double v=double(root)+0.5L*(double(ms)-double(root)*double(root))*double(recip32(root));
    return recip32(float(v));
}
[numthreads(128,1,1)]
void convQkv(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex,uint3 group:SV_GroupID){
    uint p=PROJECTION_BASE+id.y*PROJECTION_STRIDE;
    uint prev=PRIOR+id.y*(24576+REC);
    uint w=CW+4*id.x;
    precise float x=asfloat(A[p+id.x])*X[w+3];
#ifdef LIVE
    uint pos=asuint(Z[0]), ring=linearBase()+REC;
    [unroll]for(uint j=0;j<3;j++)if(pos>j)x+=asfloat(A[ring+((pos+4-j)%5)*8192+id.x])*X[w+2-j];
    A[ring+(pos%5)*8192+id.x]=A[p+id.x];
#else
    [unroll]for(uint j=0;j<3;j++)x+=X[prev+j*8192+id.x]*X[w+2-j];
#endif
    x*=gateSigmoid(x);
    if(group.x<32)x*=headScale(x,lane,1.0f);
    A[id.y*STRIDE+4096+id.x]=asuint(x);
}
// log(1+x) = 2 atanh(x/(2+x)), 0 <= x <= 1.
float logOnePlus(float x){
    precise double d=2.0L+double(x), u=double(1.0f/float(d));
    u*=2.0L-d*u;
    u*=2.0L-d*u;
    precise double t=double(x)*u, p=0.0L;
    [unroll]for(int k=25;k>=1;k-=2)p=p*t*t+1.0L/double(k);
    precise float y=float(2.0L*t*p);
    if(x<asfloat(0x33800000u))return y;
    uint offset=asuint(x)-0x33800000u;
    uint2 pair=Rounding[65536+(offset>>5)];
    uint code=((offset&16?pair.y:pair.x)>>((offset&15)*2))&3;
    return asfloat(asuint(y)+(code==3?0xffffffffu:code));
}
[numthreads(128,1,1)]
void deltaStep(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint h=group.x, j=group.y, c=h*128+lane;
    uint p=PROJECTION_BASE+j*PROJECTION_STRIDE;
    uint src=PRIOR+j*(24576+REC)+24576+h*16384+lane;
    uint dst=LIN+j*(REC+4096);
#ifdef LIVE
    uint pos=asuint(Z[0]);
    src=linearBase()+h*16384+lane;
    uint nextState=linearBase();
#endif
    uint qkv=j*STRIDE+4096;
    uint q0=qkv+(h/2)*128;
    if(lane==0){
        precise float dt=asfloat(A[p+12288+h])+X[DT+h];
        precise float soft=max(dt,0.0f)+logOnePlus(exp32(-abs(dt)));
        decayValue=exp32(-exp32(X[DT+32+h])*soft);
        betaValue=sigmoid(asfloat(A[p+12320+h]));
    }
    GroupMemoryBarrierWithGroupSync();
    precise float pred=0;
    [loop]for(uint r=0;r<128;r++){
#ifdef LIVE
        precise float s=pos?asfloat(A[src+128*r])*decayValue:0;
#else
        precise float s=X[src+128*r]*decayValue;
#endif
        pred=mad(asfloat(A[q0+2048+r]),s,pred);
    }
    precise float delta=(asfloat(A[qkv+4096+c])-pred)*betaValue;
    precise float y=0;
    [loop]for(uint i=0;i<128;i++){
#ifdef LIVE
        precise float old=pos?asfloat(A[src+128*i])*decayValue:0;
#else
        precise float old=X[src+128*i]*decayValue;
#endif
        precise float next=mad(asfloat(A[q0+2048+i]),delta,old);
#ifdef LIVE
        A[nextState+h*16384+lane+128*i]=asuint(next);
#else
        A[dst+h*16384+lane+128*i]=asuint(next);
#endif
        precise float qi=asfloat(A[q0+i])*0.0883883461356163f;
        y=mad(qi,next,y);
    }
    precise float scale=headScale(y,lane,1.0f/128.0f);
    precise float result=(y*(scale*X[DT+64+lane]))*gateSigmoid(asfloat(A[p+8192+c]));
    A[dst+REC+c]=asuint(result);
}
[numthreads(128,1,1)]
void packLinear(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    quant(asfloat(A[LIN+id.y*(REC+4096)+REC+id.x]),id.x,lane,id.y*STRIDE+1088,4096);
}
