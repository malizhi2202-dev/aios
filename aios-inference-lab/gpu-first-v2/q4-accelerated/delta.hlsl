// Only the extra block touches the two scalar projections. All 64 blocks
// of the original convolution consume rows [0,8192). The following UAV
// barrier already orders the recurrence after this dispatch.
[numthreads(128,1,1)]
void convPlus(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex,uint3 group:SV_GroupID){
    if(group.x==64){
        if(lane<32){
            uint p=PROJECTION_BASE+id.y*PROJECTION_STRIDE;
            precise float dt=asfloat(A[p+12288+lane])+X[DT+lane];
            precise float soft=max(dt,0.0f)+logOnePlus(exp32(-abs(dt)));
            precise float decay=exp32(-exp32(X[DT+32+lane])*soft);
            precise float beta=sigmoid(asfloat(A[p+12320+lane]));
            A[p+12288+lane]=asuint(decay);
            A[p+12320+lane]=asuint(beta);
        }
        return;
    }
    convQkv(id,lane,group);
}

[numthreads(128,1,1)]
void deltaReady(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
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
    precise float localDecay=asfloat(A[p+12288+h]);
    precise float localBeta=asfloat(A[p+12320+h]);
    precise float pred=0;
    [loop]for(uint r=0;r<128;r++){
#ifdef LIVE
        precise float s=pos?asfloat(A[src+128*r])*localDecay:0;
#else
        precise float s=X[src+128*r]*localDecay;
#endif
        pred=mad(asfloat(A[q0+2048+r]),s,pred);
    }
    precise float delta=(asfloat(A[qkv+4096+c])-pred)*localBeta;
    precise float y=0;
    [loop]for(uint i=0;i<128;i++){
#ifdef LIVE
        precise float old=pos?asfloat(A[src+128*i])*localDecay:0;
#else
        precise float old=X[src+128*i]*localDecay;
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
void deltaEight(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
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
    [loop]for(uint start=0;start<128;start+=8){
        [unroll]for(uint off=0;off<8;off++){
            uint r=start+off;
#ifdef LIVE
        precise float s=pos?asfloat(A[src+128*r])*decayValue:0;
#else
        precise float s=X[src+128*r]*decayValue;
#endif
        pred=mad(asfloat(A[q0+2048+r]),s,pred);
        }
    }
    precise float delta=(asfloat(A[qkv+4096+c])-pred)*betaValue;
    precise float y=0;
    [loop]for(uint start=0;start<128;start+=8){
        [unroll]for(uint off=0;off<8;off++){
            uint i=start+off;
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
    }
    precise float scale=headScale(y,lane,1.0f/128.0f);
    precise float result=(y*(scale*X[DT+64+lane]))*gateSigmoid(asfloat(A[p+8192+c]));
    A[dst+REC+c]=asuint(result);
}
[numthreads(128,1,1)]
void deltaPlus(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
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
    precise float localDecay=asfloat(A[p+12288+h]);
    precise float localBeta=asfloat(A[p+12320+h]);
    precise float pred=0;
    [loop]for(uint start=0;start<128;start+=8){
        [unroll]for(uint off=0;off<8;off++){
            uint r=start+off;
#ifdef LIVE
        precise float s=pos?asfloat(A[src+128*r])*localDecay:0;
#else
        precise float s=X[src+128*r]*localDecay;
#endif
        pred=mad(asfloat(A[q0+2048+r]),s,pred);
        }
    }
    precise float delta=(asfloat(A[qkv+4096+c])-pred)*localBeta;
    precise float y=0;
    [loop]for(uint start=0;start<128;start+=8){
        [unroll]for(uint off=0;off<8;off++){
            uint i=start+off;
#ifdef LIVE
        precise float old=pos?asfloat(A[src+128*i])*localDecay:0;
#else
        precise float old=X[src+128*i]*localDecay;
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
    }
    precise float scale=headScale(y,lane,1.0f/128.0f);
    precise float result=(y*(scale*X[DT+64+lane]))*gateSigmoid(asfloat(A[p+8192+c]));
    A[dst+REC+c]=asuint(result);
}
