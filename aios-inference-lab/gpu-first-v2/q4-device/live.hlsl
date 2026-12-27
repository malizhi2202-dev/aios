// Single-sequence graph. Z[0] is the committed prefix length. The next
// position is provisional until the host advances that cursor.
static const uint TEMP=600000, PLE=150000, RING=20000000, ROT=4000;
static const uint KV=1100000, CONTEXT=128;
float reduce16(float v,uint lane){
    if(lane<16)partial[lane]=v;
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint n=8;n;n>>=1){
        if(lane<n){precise float s=partial[lane]+partial[lane+n];partial[lane]=s;}
        GroupMemoryBarrierWithGroupSync();
    }
    return partial[0];
}
void rms(uint lane,uint src,uint weight,uint dst,uint size){
    precise float acc=0;
    if(lane<16){
        [loop]for(uint i=lane;i<size;i+=16){
            float x=asfloat(A[src+i]);acc=mad(x,x,acc);
        }
    }
    precise float ms=reduce16(acc,lane)*(1.0f/float(size))+1e-6f;
    precise float root=sqrt(ms);
    precise double refined=double(root)+0.5L*(double(ms)-double(root)*double(root))*double(recip32(root));
    precise float scale=recip32(float(refined));
    for(uint j=lane;j<size;j+=128){
        precise float y=(asfloat(A[src+j])*scale)*(1.0f+X[weight+j]);
        A[dst+j]=asuint(y);
    }
}
[numthreads(128,1,1)]
void embedLive(uint3 id:SV_DispatchThreadID){
    uint i=id.x%2048,offset=i/32*18;
    uint v=asuint(Z[3000+offset/4])>>((offset%4)*8);
    uint addr=offset+2+i%16;
    int q8=int((asuint(Z[3000+addr/4])>>((addr%4)*8+((i/16)%2)*4))&15)-8;
    A[STATE_BASE+id.x]=asuint(f16tof32(v&65535)*float(q8));
}
[numthreads(128,1,1)]
void plePack(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    quant(asfloat(asuint(Z[1+id.x/2])<<((1-id.x%2)*16)&0xffff0000),id.x,lane,0,2048);
}
[numthreads(128,1,1)]
void pleProject(uint3 id:SV_DispatchThreadID){
    A[TEMP+id.x]=asuint(proj(id.x,0,64,false));
}
[numthreads(128,1,1)]
void pleNormalize(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint i=g.x*2048;
    rms(lane,g.x<4?TEMP+i:STATE_BASE+i-8192,PLE+i,TEMP+10240+i,2048);
}
[numthreads(128,1,1)]
void pleGate(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint at=TEMP+10240+g.x*2048;
    precise float acc=0;
    if(lane<16)for(uint i=lane;i<2048;i+=16)
        acc=mad(asfloat(A[at+i]),asfloat(A[at+8192+i]),acc);
    precise float dotValue=reduce16(acc,lane);
    precise double inv=double(recip32(45.25483399594f));
    inv*=2.0L-double(45.25483399594f)*inv;
    precise float d=float(double(dotValue)*inv);
    precise float ms=max(abs(d),1e-6f);
    precise float root=sqrt(ms);
    precise double refined=double(root)+0.5L*(double(ms)-double(root)*double(root))*double(recip32(root));
    precise float gate=sigmoid(sign(d)*float(refined));
    for(uint j=lane;j<2048;j+=128)A[TEMP+26624+g.x*2048+j]=asuint(gate*asfloat(A[TEMP+8192+j]));
}
[numthreads(128,1,1)]
void pleValueNorm(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint offset=g.x*2048;
    rms(lane,TEMP+26624+offset,PLE+16384+offset,RING+(asuint(Z[0])%11)*8192+offset,2048);
}
[numthreads(128,1,1)]
void pleInject(uint3 id:SV_DispatchThreadID){
    uint pos=asuint(Z[0]),i=id.x;
    precise float x=0;
    [unroll]for(uint j=0;j<4;j++)if(pos>=3*j)
        x+=asfloat(A[RING+((pos-3*j)%11)*8192+i])*X[PLE+24576+4*i+3-j];
    precise float y=asfloat(A[STATE_BASE+i])+(asfloat(A[TEMP+26624+i])+x*gateSigmoid(x));
    A[STATE_BASE+i]=asuint(y);
}
[numthreads(128,1,1)]
void mlpNorm(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint i=g.x*2048;
    rms(lane,STATE_BASE+i,140000+i,i,2048);
}
[numthreads(128,1,1)]
void injectLive(uint3 id:SV_DispatchThreadID){
    uint i=id.x;
    precise float y=asfloat(A[STATE_BASE+i])+asfloat(A[MIX_BASE+2048+i/2048])*asfloat(A[PROJECTION_BASE+12352+i%2048]);
    A[STATE_BASE+i]=asuint(y);
}
uint kvBase(){return KV+(asuint(X[HEADER])/4)*CONTEXT*512;}
// Explicit nearest-even conversion for cache stores, including the
// reference packer's treatment of subnormal values and finite overflow.
uint kvHalf(float x){
    uint bits=asuint(x),signBit=(bits>>16)&32768,m=bits&0x7fffff;
    int e=int((bits>>23)&255)-112;
    if(e>=31)return signBit|0x7bff;
    if(e< -10)return signBit;
    if(e<=0)m=(m|0x800000)>>(1-e);
    uint mant=(m>>13)+(((m>>12)&1)&(uint((m&4095)!=0)|((m>>13)&1)));
    return signBit|min(0x7bffu,(uint(max(0,e))<<10)+mant);
}
uint halfPair(float x,float y){return kvHalf(x)|(kvHalf(y)<<16);}
float halfAt(uint start,uint i){return f16tof32((A[start+i/2]>>(16*(i%2)))&65535);}
[numthreads(128,1,1)]
void fullQK(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint h=g.x,b=TEMP+h*256;
    bool key=h>=16;
    uint src=PROJECTION_BASE+(key?8192+(h-16)*256:h*512);
    rms(lane,src,CW+(key?256:0),b,256);
    AllMemoryBarrierWithGroupSync();
    if(lane<32){
        precise float s=Z[ROT+2*lane],c=Z[ROT+2*lane+1];
        precise float x=asfloat(A[b+lane]),y=asfloat(A[b+lane+32]);
        precise float u=x*c-y*s,v=y*c+x*s;
        A[b+lane]=asuint(u);A[b+lane+32]=asuint(v);
    }
    AllMemoryBarrierWithGroupSync();
    if(key){
        uint dst=kvBase()+asuint(Z[0])*512+(h-16)*128+lane;
        uint val=src+512+2*lane;
        A[dst]=halfPair(asfloat(A[b+2*lane]),asfloat(A[b+2*lane+1]));
        A[dst+256]=halfPair(asfloat(A[val]),asfloat(A[val+1]));
    }
}
groupshared float scores[2048];
[numthreads(256,1,1)]
void fullAttend(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint h=g.x,base=kvBase()+(h/8)*128,n=asuint(Z[0])+1;
    for(uint i=lane;i<n;i+=256){
        precise float acc[16];
        [unroll]for(uint j=0;j<16;j++)acc[j]=0;
        [loop]for(uint k=0;k<256;k+=16){
            [unroll]for(uint c=0;c<16;c++)
                acc[c]=mad(asfloat(A[TEMP+256*h+k+c]),halfAt(base+i*512,k+c),acc[c]);
        }
        [unroll]for(uint t=0;t<8;t++)acc[t]+=acc[t+8];
        [unroll]for(uint u=0;u<4;u++)acc[u]+=acc[u+4];
        acc[0]+=acc[2];acc[1]+=acc[3];acc[0]+=acc[1];
        scores[i]=acc[0]*0.0625f;
    }
    GroupMemoryBarrierWithGroupSync();
    if(!lane){
        float high=scores[0];
        for(uint a=1;a<n;a++)high=max(high,scores[a]);
        precise float sum=0;
        for(uint b=0;b<n;b++){float v=exp32(scores[b]-high);scores[b]=v;sum+=v;}
        precise double inv=double(recip32(sum));
        inv*=2.0L-double(sum)*inv;
        for(uint z=0;z<n;z++)scores[z]=float(double(scores[z])*inv);
    }
    GroupMemoryBarrierWithGroupSync();
    precise float y=0;
    for(uint r=0;r<n;r++)y=mad(scores[r],halfAt(base+256+r*512,lane),y);
    A[LIN+REC+h*256+lane]=asuint(y*sigmoid(asfloat(A[PROJECTION_BASE+h*512+256+lane])));
}
// Sixteen full-attention groups. One thread retains the original accumulation
// order; the independent exponential evaluations use the entire group.
groupshared float rowMax;
groupshared uint2 rowInverse;
void normalizeAttention(uint lane,uint n){
    if(lane==0){
        float high=scores[0];
        [loop]for(uint a=1;a<n;a++)high=max(high,scores[a]);
        rowMax=high;
    }
    GroupMemoryBarrierWithGroupSync();
    [loop]for(uint b=lane;b<n;b+=256)
        scores[b]=exp32(scores[b]-rowMax);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        precise float sum=0;
        [loop]for(uint j=0;j<n;j++)sum+=scores[j];
        precise double inv=double(recip32(sum));
        inv*=2.0L-double(sum)*inv;
        uint lo,hi;
        asuint(inv,lo,hi);
        rowInverse=uint2(lo,hi);
    }
    GroupMemoryBarrierWithGroupSync();
    precise double scale=asdouble(rowInverse.x,rowInverse.y);
    [loop]for(uint z=lane;z<n;z+=256)scores[z]=float(double(scores[z])*scale);
}

[numthreads(256,1,1)]
void fullAttendFast(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint h=g.x,base=kvBase()+(h/8)*128,n=asuint(Z[0])+1;
    for(uint i=lane;i<n;i+=256){
        precise float acc[16];
        [unroll]for(uint j=0;j<16;j++)acc[j]=0;
        [loop]for(uint k=0;k<256;k+=16){
            [unroll]for(uint c=0;c<16;c++)
                acc[c]=mad(asfloat(A[TEMP+256*h+k+c]),halfAt(base+i*512,k+c),acc[c]);
        }
        [unroll]for(uint t=0;t<8;t++)acc[t]+=acc[t+8];
        [unroll]for(uint u=0;u<4;u++)acc[u]+=acc[u+4];
        acc[0]+=acc[2];acc[1]+=acc[3];acc[0]+=acc[1];
        scores[i]=acc[0]*0.0625f;
    }
    GroupMemoryBarrierWithGroupSync();
    normalizeAttention(lane,n);
    GroupMemoryBarrierWithGroupSync();
    precise float y=0;
    for(uint r=0;r<n;r++)y=mad(scores[r],halfAt(base+256+r*512,lane),y);
    A[LIN+REC+h*256+lane]=asuint(y*sigmoid(asfloat(A[PROJECTION_BASE+h*512+256+lane])));
}
[numthreads(128,1,1)]
void headLive(uint3 id:SV_DispatchThreadID){
    A[TEMP+id.x]=asuint(proj(id.x,0,64,false));
}

// One group reduces all vocabulary logits. Resolve ties by smaller token id.
groupshared uint bestId[256];
groupshared float bestScore[256];
[numthreads(256,1,1)]
void greedyLive(uint lane:SV_GroupIndex){
    uint id=lane;
    float score=asfloat(A[TEMP+id]);
    for(uint i=lane+256;i<248320;i+=256){
        if(!isfinite(score))break;
        float x=asfloat(A[TEMP+i]);
        if(!isfinite(x)||x>score){id=i;score=x;}
    }
    bestId[lane]=id;bestScore[lane]=score;
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint k=128;k>0;k>>=1){
        if(lane<k){
            float a=bestScore[lane],b=bestScore[lane+k];
            if(isfinite(a)&&(!isfinite(b)||b>a||(b==a&&bestId[lane+k]<bestId[lane]))){
                bestId[lane]=bestId[lane+k];bestScore[lane]=b;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0)A[0]=isfinite(bestScore[0])?bestId[0]:0xffffffff;
}
