// One record per position. All offsets are in uint32 words. Only the
// original hidden vector is host-provided. Routing indices stay on device.
ByteAddressBuffer W : register(t0);
StructuredBuffer<float> Z : register(t1);
StructuredBuffer<float> X : register(t4);
#ifdef BATCH_OUTPUT
static uint sequenceId=0;
RWStructuredBuffer<uint> requestOutput[16] : register(u2);
#define A requestOutput[sequenceId]
#else
RWStructuredBuffer<uint> A : register(u0);
#endif
static const uint STRIDE=34816, LOGIT=1100, IDS=1360, UP=1408, MID=10624, DOWN=13120, OUT=32000;
groupshared float peak[128];
groupshared uint q[128];

float recip32(float x) {
    precise float r=1.0f/x;
    precise double v=double(r)*(2.0L-double(x)*double(r));
    return float(v);
}
#ifdef STREAM
StructuredBuffer<uint2> Rounding : register(t3);
#endif
float exp32(float x) {
#ifdef STREAM
    uint code=asuint(x);
    uint bucket=(code*2654435761u)>>16;
    [loop] for(uint probe=0;probe<64;probe++){
        uint2 pair=Rounding[(bucket+probe)&65535u];
        if(!pair.x)break;
        if(pair.x==code)return asfloat(pair.y);
    }
#endif
    if (x < -103.97f) return 0;
    if (x > 88.72283f) return asfloat(0x7f800000);
    int m=int(round(x*1.44269504f));
    precise double t=double(x)-double(m)*0.69314718055994530942L;
    precise double v=1.0L;
    [unroll] for(int k=15;k>0;--k) v=1.0L+v*t*(1.0L/double(k));
    return float(v*asdouble(0u,uint(1023+m)<<20));
}
float sigmoid(float x){
    precise float f=1.0f+exp32(-x);
    return x < -88.72283f ? 0 : recip32(f);
}
void quant(float x,uint i,uint lane,uint base,uint n){
    peak[lane]=abs(x);
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint k=16;k>0;k>>=1){
        if((lane&31)<k)peak[lane]=max(peak[lane],peak[lane+k]);
        GroupMemoryBarrierWithGroupSync();
    }
    precise float scale=peak[lane&~31u]*(1.0f/32767.0f);
    precise float inv=scale>0?recip32(scale):0;
    q[lane]=uint(int(round(clamp(x*inv,-32767.0f,32767.0f)))) & 65535;
    GroupMemoryBarrierWithGroupSync();
    if(!(i&31)) A[base+n/2+i/32]=asuint(scale);
    if(!(i&1)) A[base+i/2]=q[lane]|(q[lane+1]<<16);
}
[numthreads(128,1,1)]
void pack(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
#ifdef LIVE
    quant(asfloat(A[8*(STRIDE+8192)+id.x]),id.x,lane,0,2048);
#else
    quant(X[id.y*2048+id.x],id.x,lane,id.y*STRIDE,2048);
#endif
}
// Compact Q8, two scales and sixteen data planes for each pair of blocks.
#ifdef STREAM
ByteAddressBuffer Missing : register(t2);
uint residentSlot(uint b,uint i){return asuint(X[8*2048+A[b+IDS+i]]);}
// Missing experts arrive in Q8 file order. Select a half-word aligned
// source without a CPU transpose or an out-of-bounds final block load.
uint loadPair(uint addr){
    uint v=Missing.Load(addr&~3u);
    return (v>>((addr&2)*8))&65535;
}
#else
uint residentSlot(uint b,uint i){return A[b+IDS+i];}
#endif
float proj(uint row,uint base,uint blocks,bool cold){
    uint w=(row/32)*(blocks/2)*2176+(row%32)*4;
    precise float sums[16];
    [unroll] for(uint j=0;j<16;j++)sums[j]=0;
    for(uint b=0;b<blocks;b++){
        uint p=w+(b>>1)*2176,t=p+(b&1)*1024;
        uint scaleBits;
uint raw=((row/16)*blocks+b)*288;
        uint a=raw+2*(row%16);
        scaleBits=cold?loadPair(cold?a:0):((W.Load(cold?0:(a&~3u))>>((a&2)*8))&65535);
        precise float s=f16tof32(scaleBits)*asfloat(A[base+blocks*16+b]);
        [unroll] for(uint k=0;k<8;k++){
            uint word;
uint addr=raw+32+k*32+(row%8)*4;
            uint packed=cold?Missing.Load(cold?addr:0):W.Load(cold?0:addr);
            uint nib=(packed>>(((row>>3)&1)*4))&0x0f0f0f0f;
            word=((nib|0x80808080u)-0x08080808u)^0x80808080u;
            [unroll] for(uint z=0;z<2;z++){
                uint j=k*2+z, pair=A[base+b*16+j], g=word>>(z*16);
                int a=(int(g<<24)>>24)*(int(pair<<16)>>16);
                int c=(int(g<<16)>>24)*(int(pair)>>16);
                sums[j]=mad(float(a+c),s,sums[j]);
            }
        }
    }
    [unroll] for(uint h=0;h<8;h++)sums[h]+=sums[h+8];
    [unroll] for(uint u=0;u<4;u++)sums[u]+=sums[u+4];
    [unroll] for(uint v=0;v<2;v++)sums[v]+=sums[v+2];
    sums[0]+=sums[1];
    return sums[0];
}
[numthreads(128,1,1)]
void router(uint3 id:SV_DispatchThreadID){
    if(id.x<=256) A[id.y*STRIDE+LOGIT+id.x]=asuint(proj(id.x,id.y*STRIDE,64,false));
}
// The reference selects index 8, leaving the first eight experts in
// partition order. A descending sort changes both FP32 summation orders.
// Compatibility for finite logits and the Rust 1.100.1 reference build.
groupshared uint key[256];
groupshared uint idx[256];
bool earlier(uint a,uint b){
    return key[a]>key[b] || (key[a]==key[b] && a<b);
}
uint medianIndex(uint a,uint b,uint c){
    bool ab=earlier(idx[a],idx[b]),bc=earlier(idx[b],idx[c]);
    if(ab==bc)return b;
    return earlier(idx[a],idx[c])==ab ? c : a;
}
uint sampleIndex(uint i,uint step){
    return medianIndex(i,i+4*step,i+7*step);
}
[numthreads(256,1,1)]
void select8(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    uint base=id.y*STRIDE;
    uint raw=A[base+LOGIT+lane];
    key[lane]=raw^((raw>>31)!=0?0xffffffffu:0x80000000u);
    idx[lane]=lane;
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        uint lo=0,hi=256,depth=0;
        [loop]while(hi-lo>16 && depth<16){
            ++depth;
            uint step=(hi-lo)/8;
            uint pvt;
            if(step>=8){
                uint d=step/8;
                pvt=medianIndex(sampleIndex(lo,d),sampleIndex(lo+4*step,d),sampleIndex(lo+7*step,d));
            }else pvt=sampleIndex(lo,step);
            uint pivot=idx[pvt];idx[pvt]=idx[lo];idx[lo]=pivot;
            // Visit the first remaining item last. Rotate displaced IDs
            // through the preceding slot, keeping the pivot out of the scan.
            uint first=idx[lo+1],left=lo+1;
            [loop]for(uint r=lo+2;r<=hi;r++){
                uint v=(r==hi)?first:idx[min(r,255u)];
                uint displaced=idx[left];
                idx[r-1]=displaced;
                idx[left]=v;
                left+=uint(earlier(v,pivot));
            }
            uint cut=left-1;
            idx[lo]=idx[cut];idx[cut]=pivot;
            if(cut==8){hi=lo;break;}
            if(cut<8)lo=cut+1;else hi=cut;
        }
        // Depth fallback keeps the correct set. Reject any fallback during
        // validation because its order is not guaranteed by the reference.
        A[base+IDS+18]=uint(hi-lo>16);
        [loop]for(uint i=lo+1;i<hi;i++){
            uint a=idx[i],j=i;
            [loop]while(j>lo){
                uint prev=idx[j-1];
                if(!earlier(a,prev))break;
                idx[j]=prev;j--;
            }
            idx[j]=a;
        }
        float maximum=asfloat(A[base+LOGIT+idx[0]]);
        [unroll]for(uint z0=0;z0<8;z0++){
            A[base+IDS+z0]=idx[z0];
            maximum=max(maximum,asfloat(A[base+LOGIT+idx[z0]]));
        }
        precise float p[8],sum=0;
        [unroll]for(uint j=0;j<8;j++){
            p[j]=exp32(asfloat(A[base+LOGIT+idx[j]])-maximum);
            sum+=p[j];
        }
        precise float rcp0=1.0f/sum;
        precise double inv=double(rcp0)*(2.0L-double(sum)*double(rcp0));
        [unroll]for(uint z=0;z<8;z++){
            precise float coeff=float(double(p[z])*inv);
            A[base+IDS+9+z]=asuint(coeff);
        }
        A[base+IDS+8]=256;
        A[base+IDS+17]=asuint(sigmoid(asfloat(A[base+LOGIT+256])));
    }
}
[numthreads(128,1,1)]
void gateup(uint3 id:SV_DispatchThreadID){
#ifdef LIVE
    if((asuint(Z[12000+id.y])&(1u<<id.z))==0)return;
#endif
    uint b=id.y*STRIDE;
    uint slot=residentSlot(b,id.z);
    A[b+UP+id.z*1024+id.x]=asuint(proj((slot&65535)*1024+id.x,b,64,slot>65535));
}
uint offset16(uint y,uint base,uint pitch){return (y>=8?19000000u:0u)+base+(y&7u)*pitch;}
uint scratchBase16(uint y){return offset16(y,0,STRIDE);}
[numthreads(128,1,1)]
void middle(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
#ifdef LIVE
    if((asuint(Z[12000+id.y])&(1u<<id.z))==0)return;
#endif
    uint b=scratchBase16(id.y),u=b+UP+id.z*1024+id.x;
    precise float x=asfloat(A[u]);
    precise float v=(x*sigmoid(x))*asfloat(A[u+512]);
    quant(v,id.x,lane,b+MID+id.z*272,512);
}
[numthreads(128,1,1)]
void down(uint3 id:SV_DispatchThreadID){
#ifdef LIVE
    if((asuint(Z[12000+id.y])&(1u<<id.z))==0)return;
#endif
    uint b=scratchBase16(id.y);
    uint slot=residentSlot(b,id.z);
    A[b+DOWN+id.z*2048+id.x]=asuint(proj((slot&65535)*2048+id.x,b+MID+id.z*272,16,slot>65535));
}
#ifdef ATTN_PROJ
static const uint PROJECTION_BASE=8*(STRIDE+8192+2052), PROJECTION_STRIDE=12352+2048;
#endif
[numthreads(128,1,1)]
void merge(uint3 id:SV_DispatchThreadID){
    uint b=scratchBase16(id.y),r=b+DOWN+id.x;
    precise float y=asfloat(A[r+8*2048])*asfloat(A[b+IDS+17]);
    [unroll]for(uint i=0;i<8;i++) y+=asfloat(A[r+i*2048])*asfloat(A[b+IDS+9+i]);
    A[b+OUT+id.x]=asuint(y);
#ifdef STATE_CHAIN
    // Keep the four residual streams beyond the scratch area across dispatches.
    uint header=8*2048+257, layer=asuint(X[header]);
    uint row=header+1+id.y*10248;
    [unroll] for(uint lane=0;lane<4;lane++){
        uint k=lane*2048+id.x, at=offset16(id.y,8*STRIDE,8192)+k;
#ifdef LIVE
        precise float state=asfloat(A[at])+asfloat(A[offset16(id.y,8*STRIDE+8*8192,2052)+2048+lane])*y;
#else
#ifdef ATTN_MIX
        precise float state=asfloat(A[at]);
#ifdef ATTN_PROJ
        precise float attention=asfloat(A[PROJECTION_BASE+id.y*PROJECTION_STRIDE+12352+id.x]);
#else
        precise float attention=X[row+id.x];
#endif
        state+=asfloat(A[offset16(id.y,8*STRIDE+8*8192,2052)+2048+lane])*attention;
#else
        precise float state;
        if(layer==0)state=X[row+2056+k];
        else {
            state=asfloat(A[at]);
            if(layer==1)state+=X[row+2056+k];
        }
        state+=X[row+2048+lane]*X[row+id.x];
#endif
        state+=X[row+2052+lane]*y;
#endif
        A[at]=asuint(state);
    }
#endif
}
#ifdef ATTN_MIX
#include "mix.hlsl"
#endif
#ifdef ATTN_PROJ
#include "projection.hlsl"
#endif
#ifdef LIVE
#include "live.hlsl"
#endif

// Four lanes per row, same 16 partial sums and reduction order as proj().
groupshared float partialQ4[64];
[numthreads(64,1,1)]
void routerQ4(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint r=lane&15u, col=lane>>4, row=16*group.x+r, base=scratchBase16(group.y);
    precise float sums[4];
    [unroll] for(uint i=0;i<4;i++) sums[i]=0;
    if(row<=256) [loop] for(uint b=0;b<64;b++){
        uint stripe=(group.x*64+b)*288;
        uint raw=W.Load(stripe+(r>>1)*4);
        precise float scale=f16tof32((raw>>((r&1)*16))&65535)*asfloat(A[base+1024+b]);
        [unroll] for(uint u=0;u<4;u++){
            uint j=col+4*u;
            uint packed=W.Load(stripe+32+(j>>1)*32+(r&7)*4);
            uint v=(packed>>((r>>3)*4))&0x0f0f0f0f;
            uint word=((v|0x80808080u)-0x08080808u)^0x80808080u;
            uint g=word>>((j&1)*16), pair=A[base+b*16+j];
            int x=(int(g<<24)>>24)*(int(pair<<16)>>16);
            int y=(int(g<<16)>>24)*(int(pair)>>16);
            sums[u]=mad(float(x+y),scale,sums[u]);
        }
    }
    precise float half0=sums[0]+sums[2],half1=sums[1]+sums[3];
    partialQ4[lane]=half0+half1;
    GroupMemoryBarrierWithGroupSync();
    if(col==0&&row<=256){
        precise float even=partialQ4[r]+partialQ4[r+32];
        precise float odd=partialQ4[r+16]+partialQ4[r+48];
        precise float result=even+odd;
        A[base+LOGIT+row]=asuint(result);
    }
}

// Four lanes per row, same 16 partial sums and reduction order as proj().
groupshared float outPartial[64];
[numthreads(64,1,1)]
void attentionOutQ4(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint r=lane&15u, col=lane>>4, row=16*group.x+r, base=scratchBase16(group.y)+1088;
    precise float sums[4];
    [unroll] for(uint i=0;i<4;i++) sums[i]=0;
    [loop] for(uint b=0;b<128;b++){
        uint stripe=(group.x*128+b)*288;
        uint raw=W.Load(stripe+(r>>1)*4);
        precise float scale=f16tof32((raw>>((r&1)*16))&65535)*asfloat(A[base+2048+b]);
        [unroll] for(uint u=0;u<4;u++){
            uint j=col+4*u;
            uint packed=W.Load(stripe+32+(j>>1)*32+(r&7)*4);
            uint v=(packed>>((r>>3)*4))&0x0f0f0f0f;
            uint word=((v|0x80808080u)-0x08080808u)^0x80808080u;
            uint g=word>>((j&1)*16), pair=A[base+b*16+j];
            int x=(int(g<<24)>>24)*(int(pair<<16)>>16);
            int y=(int(g<<16)>>24)*(int(pair)>>16);
            sums[u]=mad(float(x+y),scale,sums[u]);
        }
    }
    precise float half0=sums[0]+sums[2],half1=sums[1]+sums[3];
    outPartial[lane]=half0+half1;
    GroupMemoryBarrierWithGroupSync();
    if(col==0){
        precise float even=outPartial[r]+outPartial[r+32];
        precise float odd=outPartial[r+16]+outPartial[r+48];
        precise float result=even+odd;
        A[PROJECTION_BASE+group.y*PROJECTION_STRIDE+12352+row]=asuint(result);
    }
}

[numthreads(512,1,1)]
void mixFour(uint lane:SV_GroupIndex,uint3 group:SV_GroupID){
    uint r=lane&31,j=lane>>5,row=group.x*32+r;
    uint base=scratchBase16(group.y)+8192;
    precise float acc=0;
    if(row<260){
        // Each stripe contains 16 f16 scales followed by eight packed planes.
        // A low and high nibble share a byte across rows r and r+8.
        uint stripe=(row>>4)*256*288;
        [loop] for(uint block=0;block<256;block+=4)
        [unroll] for(uint u=0;u<4;u++){
            uint b=block+u;
            uint p=stripe+b*288;
            uint bits=(W.Load(p+((row&15)>>1)*4)>>((row&1)*16))&65535;
            precise float scale=f16tof32(bits)*asfloat(A[base+4096+b]);
            uint packed=W.Load(p+32+(j>>1)*32+(row&7)*4);
            uint nib=(packed>>(((row>>3)&1)*4))&0x0f0f0f0f;
            uint g=(((nib|0x80808080u)-0x08080808u)^0x80808080u)>>((j&1)*16);
            uint pair=A[base+b*16+j];
            int x=(int(g<<24)>>24)*(int(pair<<16)>>16);
            int y=(int(g<<16)>>24)*(int(pair)>>16);
            acc=mad(float(x+y),scale,acc);
        }
    }
    partsWide[lane]=acc;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint offset=256;offset>0;offset>>=1){
        if(lane<offset){
            precise float sum=partsWide[lane]+partsWide[lane+offset];
            partsWide[lane]=sum;
        }
        GroupMemoryBarrierWithGroupSync();
        if(offset==32)break;
    }
    if(group.x==8){
        if(lane<4)A[MIX_BASE+group.y*2052+2048+lane]=asuint(2.0f*sigmoid(partsWide[lane]*0.25f));
        return;
    }
    // Keep barriers uniform even for the lanes that do not emit a row.
    precise float v=0;
    if(lane<32){
        precise float h=partsWide[lane]*0.25f;
        v=h*sigmoid(h);
        peak[lane]=abs(v);
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint k=16;k>0;k>>=1){
        if(lane<k)peak[lane]=max(peak[lane],peak[lane+k]);
        GroupMemoryBarrierWithGroupSync();
    }
    uint dst=scratchBase16(group.y)+13000;
    if(lane<32){
        precise float scale=peak[0]*(1.0f/32767.0f);
        precise float inv=scale>0?recip32(scale):0;
        q[lane]=uint(int(round(clamp(v*inv,-32767.0f,32767.0f))))&65535;
        if(!lane)A[dst+128+group.x]=asuint(scale);
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane<16)A[dst+group.x*16+lane]=q[2*lane]|(q[2*lane+1]<<16);
}

// Four lanes per row, same 16 partial sums and reduction order as proj().
groupshared float inPartial[64];
[numthreads(64,1,1)]
void inFour(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint r=lane&15u, col=lane>>4, row=16*group.x+r, base=scratchBase16(group.y);
    precise float sums[4];
    [unroll] for(uint i=0;i<4;i++) sums[i]=0;
    [loop] for(uint b=0;b<64;b++){
        uint stripe=(group.x*64+b)*288;
        uint raw=W.Load(stripe+(r>>1)*4);
        precise float scale=f16tof32((raw>>((r&1)*16))&65535)*asfloat(A[base+1024+b]);
        [unroll] for(uint u=0;u<4;u++){
            uint j=col+4*u;
            uint packed=W.Load(stripe+32+(j>>1)*32+(r&7)*4);
            uint v=(packed>>((r>>3)*4))&0x0f0f0f0f;
            uint word=((v|0x80808080u)-0x08080808u)^0x80808080u;
            uint g=word>>((j&1)*16), pair=A[base+b*16+j];
            int x=(int(g<<24)>>24)*(int(pair<<16)>>16);
            int y=(int(g<<16)>>24)*(int(pair)>>16);
            sums[u]=mad(float(x+y),scale,sums[u]);
        }
    }
    precise float half0=sums[0]+sums[2],half1=sums[1]+sums[3];
    inPartial[lane]=half0+half1;
    GroupMemoryBarrierWithGroupSync();
    if(col==0){
        precise float even=inPartial[r]+inPartial[r+32];
        precise float odd=inPartial[r+16]+inPartial[r+48];
        precise float result=even+odd;
        A[PROJECTION_BASE+group.y*PROJECTION_STRIDE+row]=asuint(result);
    }
}

// One group covers 16 rows of a single selected expert. The mask is
// uniform within a group, including the early and second passes.
groupshared float expertParts[64];
uint weightWord(uint offset,bool cold){
    return cold?Missing.Load(cold?offset:0):W.Load(cold?0:offset);
}
void expertRows(uint3 group,uint lane,bool outputStage){
    if((asuint(Z[12000+group.y])&(1u<<group.z))==0)return;
    uint request=scratchBase16(group.y);
    uint slot=residentSlot(request,group.z);
    bool cold=slot>65535;
    uint blocks=outputStage?16:64;
    uint rows=outputStage?2048:1024;
    uint inputBase=request+(outputStage?MID+group.z*272:0);
    uint outBase=request+(outputStage?DOWN:UP)+group.z*rows;
    uint stripeBase=((slot&65535)*(rows/16)+group.x)*blocks;
    uint r=lane&15u,col=lane>>4;
    precise float sums[4];
    [unroll] for(uint i=0;i<4;i++)sums[i]=0;
    [loop] for(uint b=0;b<blocks;b++){
        uint p=(stripeBase+b)*288;
        uint raw=weightWord(p+(r>>1)*4,cold);
        precise float scale=f16tof32((raw>>((r&1)*16))&65535)*asfloat(A[inputBase+blocks*16+b]);
        [unroll] for(uint u=0;u<4;u++){
            uint j=col+4*u;
            uint packed=weightWord(p+32+(j>>1)*32+(r&7)*4,cold);
            uint v=(packed>>((r>>3)*4))&0x0f0f0f0f;
            uint word=((v|0x80808080u)-0x08080808u)^0x80808080u;
            uint g=word>>((j&1)*16),pair=A[inputBase+b*16+j];
            int x=(int(g<<24)>>24)*(int(pair<<16)>>16);
            int y=(int(g<<16)>>24)*(int(pair)>>16);
            sums[u]=mad(float(x+y),scale,sums[u]);
        }
    }
    // Match proj: combine 8 apart, then 4 apart, then 2 apart, then 1.
    precise float a=sums[0]+sums[2],b1=sums[1]+sums[3];
    expertParts[lane]=a+b1;
    GroupMemoryBarrierWithGroupSync();
    if(col==0){
        precise float even=expertParts[r]+expertParts[r+32];
        precise float odd=expertParts[r+16]+expertParts[r+48];
        precise float result=even+odd;
        A[outBase+group.x*16+r]=asuint(result);
    }
}
[numthreads(64,1,1)]
void gateFour(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){expertRows(group,lane,false);}
[numthreads(64,1,1)]
void downFour(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){expertRows(group,lane,true);}

// Per-layer cache for the GPU-First V2 Q4 layout. The current group is
// pinned before selecting victims. Metadata and data occupy disjoint spans.
RWByteAddressBuffer ExpertPool : register(u1);
static const uint EXPERT_BYTES=1769472, GATE_BYTES=1179648, DOWN_BYTES=589824;
static const uint SLOT_BASE=16384, RESOLVED=31552, POOL_DATA=4096;
static const uint INVALID_KEY=0xffffffffu;
groupshared uint priorId[128],heat[128],pinned[128],victim[128];
groupshared uint wanted[128],needs[128],sourceCode[128],firstRequest[128];
groupshared uint replaceable;
[numthreads(128,1,1)]
void cachePlan(uint lane:SV_GroupIndex){
    const uint width=asuint(Z[12016]),count=8*width,maxPages=asuint(Z[12017]);
    const bool reset=asuint(Z[12018])!=0;
    uint entry=0;
    if(lane<maxPages&&!reset)entry=ExpertPool.Load(4*lane);
    priorId[lane]=(entry&511u)-1u;
    heat[lane]=((entry>>9)*235u)>>8;
    if(lane==0)replaceable=0;
    const uint b=scratchBase16(lane>>3);
    uint keyId=INVALID_KEY;
    if(lane<count)keyId=A[b+IDS+(lane&7)];
    wanted[lane]=keyId;
    GroupMemoryBarrierWithGroupSync();
    uint hitPage=INVALID_KEY,first=lane;
    bool pin=false;
    [loop]for(uint j=0;j<count;j++){
        if(wanted[j]==priorId[lane])pin=true;
        if(j<first&&wanted[j]==keyId)first=j;
    }
    [loop]for(uint p=0;p<maxPages;p++)if(priorId[p]==keyId)hitPage=p;
    uint src=0;
    if(lane<count)src=asuint(X[8*2048+keyId]);
    bool absent=lane<count&&src>=65536&&hitPage==INVALID_KEY;
    firstRequest[lane]=first;
    needs[lane]=(absent&&first==lane)?1u:0u;
    sourceCode[lane]=src;
    pinned[lane]=pin?1u:0u;
    GroupMemoryBarrierWithGroupSync();
    if(lane<maxPages){
        if(pin)ExpertPool.Store(4*lane,((heat[lane]+4096u)<<9)|(priorId[lane]+1u));
        else{
            uint ordinal=0;
            [loop]for(uint q=0;q<maxPages;q++){
                if(!pinned[q]&&(heat[q]<heat[lane]||(heat[q]==heat[lane]&&q<lane)))++ordinal;
            }
            victim[ordinal]=lane;
            InterlockedAdd(replaceable,1u);
            ExpertPool.Store(4*lane,(heat[lane]<<9)|(priorId[lane]+1u));
        }
    }
    AllMemoryBarrierWithGroupSync();
    uint fillCount=0,place=0,hits=0;
    [loop]for(uint t=0;t<count;t++){
        if(t<first)place+=needs[t];
        fillCount+=needs[t];
        if(firstRequest[t]==t&&sourceCode[t]>=65536&&!needs[t])++hits;
    }
    if(lane==0){
        const uint copied=min(fillCount,replaceable);
        ExpertPool.Store(512,copied);
        A[RESOLVED+16]=copied;A[RESOLVED+17]=hits;
        A[RESOLVED+18]=fillCount-copied;
        A[RESOLVED+19]=replaceable;
    }
    if(lane<count){
        uint location=src;
        if(hitPage!=INVALID_KEY)location=SLOT_BASE+hitPage;
        else if(absent&&place<replaceable){
            uint page=victim[place];
            location=SLOT_BASE+page;
            if(first==lane){
                ExpertPool.Store(4*page,(4096u<<9)|(keyId+1u));
                ExpertPool.Store2(1024+8*place,uint2(src-65536,page));
            }
        }
        A[b+RESOLVED+(lane&7)]=location;
    }
}
// One y group of tiles per unique miss. Host storage is planar for direct
// bypasses. Cache pages keep each expert's gate and down spans together.
[numthreads(128,1,1)]
void cacheFill(uint3 tid:SV_DispatchThreadID){
    uint i=tid.y;
    if(i>=ExpertPool.Load(512))return;
    uint2 page=ExpertPool.Load2(1024+8*i);
    const uint boundary=asuint(Z[12019])*GATE_BYTES;
    const uint dst=POOL_DATA+page.y*EXPERT_BYTES;
    [loop]for(uint off=16*tid.x;off<EXPERT_BYTES;off+=24*128*16){
        uint src=off<GATE_BYTES?page.x*GATE_BYTES+off:boundary+page.x*DOWN_BYTES+off-GATE_BYTES;
        ExpertPool.Store4(dst+off,Missing.Load4(src));
    }
}
uint pooledWord(uint off,bool cold,uint base){
    [branch]if(base!=0)return ExpertPool.Load(base+off);
    return weightWord(off,cold);
}

groupshared float pooledParts[64];
void pooledRows(uint3 group,uint lane,bool outputStage){
    if((asuint(Z[12000+group.y])&(1u<<group.z))==0)return;
    uint request=scratchBase16(group.y);
    uint slot=group.z==8?asuint(X[8*2048+256]):A[request+RESOLVED+group.z];
    bool cached=slot>=SLOT_BASE&&slot<65536;
    uint location=cached?POOL_DATA+(slot-SLOT_BASE)*EXPERT_BYTES+(outputStage?GATE_BYTES:0):0;
    if(cached)slot=0;
    bool cold=slot>65535;
    uint blocks=outputStage?16:64;
    uint rows=outputStage?2048:1024;
    uint inputBase=request+(outputStage?MID+group.z*272:0);
    uint outBase=request+(outputStage?DOWN:UP)+group.z*rows;
    uint stripeBase=((slot&65535)*(rows/16)+group.x)*blocks;
    uint r=lane&15u,col=lane>>4;
    precise float sums[4];
    [unroll] for(uint i=0;i<4;i++)sums[i]=0;
    [loop] for(uint b=0;b<blocks;b++){
        uint p=(stripeBase+b)*288;
        uint raw=pooledWord(p+(r>>1)*4,cold,location);
        precise float scale=f16tof32((raw>>((r&1)*16))&65535)*asfloat(A[inputBase+blocks*16+b]);
        [unroll] for(uint u=0;u<4;u++){
            uint j=col+4*u;
            uint packed=pooledWord(p+32+(j>>1)*32+(r&7)*4,cold,location);
            uint v=(packed>>((r>>3)*4))&0x0f0f0f0f;
            uint word=((v|0x80808080u)-0x08080808u)^0x80808080u;
            uint g=word>>((j&1)*16),pair=A[inputBase+b*16+j];
            int x=(int(g<<24)>>24)*(int(pair<<16)>>16);
            int y=(int(g<<16)>>24)*(int(pair)>>16);
            sums[u]=mad(float(x+y),scale,sums[u]);
        }
    }
    // Match proj: combine 8 apart, then 4 apart, then 2 apart, then 1.
    precise float a=sums[0]+sums[2],b1=sums[1]+sums[3];
    pooledParts[lane]=a+b1;
    GroupMemoryBarrierWithGroupSync();
    if(col==0){
        precise float even=pooledParts[r]+pooledParts[r+32];
        precise float odd=pooledParts[r+16]+pooledParts[r+48];
        precise float result=even+odd;
        A[outBase+group.x*16+r]=asuint(result);
    }
}
[numthreads(64,1,1)]
void cachedGate(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){pooledRows(group,lane,false);}
[numthreads(64,1,1)]
void cachedDown(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){pooledRows(group,lane,true);}

// V2 Q4 x INT16. Preserve the exact 16-column reduction and the four
// serial additions in mixUp. Only independent columns and streams move.
groupshared float streamValues[64], tileValues[512];

[numthreads(64,1,1)]
void mixStreams(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint row=(lane>>4)*2048+group.x*16+(lane&15u);
    uint base=scratchBase16(group.y);
    precise float z=proj(row,base+13000,8,false);
    precise float term=(gateSigmoid(z)*asfloat(A[base+row]))*0.25f;
    streamValues[lane]=term;
    GroupMemoryBarrierWithGroupSync();
    if(lane<16){
        precise float total=0;
        [unroll]for(uint i=0;i<4;i++) total+=streamValues[16*i+lane];
        A[MIX_BASE+group.y*2052+group.x*16+lane]=asuint(total);
    }
}
void streamColumns(uint3 group,uint lane,uint columns){
    uint tile=lane&63u,r=tile&15u,col=lane>>6;
    uint row=(tile>>4)*2048+group.x*16+r;
    uint base=scratchBase16(group.y)+13000;
    precise float z[4];
    [unroll]for(uint u=0;u<4;u++)z[u]=0;
    [unroll]for(uint b=0;b<8;b++){
        uint p=((row>>4)*8+b)*288;
        uint raw=W.Load(p+(r>>1)*4);
        precise float scale=f16tof32((raw>>((r&1)*16))&65535)*asfloat(A[base+128+b]);
        [unroll]for(uint u=0;u<4;u++){
            uint j=col+u*columns;
            if(j<16){
                uint word=W.Load(p+32+(j>>1)*32+(r&7)*4);
                uint nib=(word>>((r>>3)*4))&0x0f0f0f0f;
                uint g=(((nib|0x80808080u)-0x08080808u)^0x80808080u)>>((j&1)*16);
                uint pair=A[base+b*16+j];
                int x=(int(g<<24)>>24)*(int(pair<<16)>>16);
                int y=(int(g<<16)>>24)*(int(pair)>>16);
                z[u]=mad(float(x+y),scale,z[u]);
            }
        }
    }
    precise float val;
    if(columns==4){
        precise float lo=z[0]+z[2],hi=z[1]+z[3];
        val=lo+hi;
    }else val=z[0]+z[1];
    tileValues[lane]=val;
    GroupMemoryBarrierWithGroupSync();
    if(columns==8){
        if(col<4){
            precise float both=tileValues[lane]+tileValues[lane+256];
            tileValues[lane]=both;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(col==0){
        precise float even=tileValues[lane]+tileValues[lane+128];
        precise float odd=tileValues[lane+64]+tileValues[lane+192];
        precise float dot=even+odd;
        precise float term=(gateSigmoid(dot)*asfloat(A[scratchBase16(group.y)+row]))*0.25f;
        streamValues[lane]=term;
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane<16){
        precise float total=0;
        [unroll]for(uint i=0;i<4;i++) total+=streamValues[16*i+lane];
        A[MIX_BASE+group.y*2052+group.x*16+lane]=asuint(total);
    }
}
[numthreads(256,1,1)]
void mixStreams4(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){streamColumns(group,lane,4);}
[numthreads(512,1,1)]
void mixStreams8(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){streamColumns(group,lane,8);}

int pairDot(uint bytes,uint x,uint parity){
    uint n=bytes&0x0f0f0f0f;
    uint g=(((n|0x80808080u)-0x08080808u)^0x80808080u)>>(parity*16);
    int lo=(int(g<<24)>>24)*(int(x<<16)>>16);
    int hi=(int(g<<16)>>24)*(int(x)>>16);
    return lo+hi;
}
float reduceFour(float a,float b,float c,float d,uint lane){
    precise float lo=a+c,hi=b+d,v=lo+hi;
    precise float pair=v+WaveReadLaneAt(v,lane^16u);
    precise float total=pair+WaveReadLaneAt(pair,lane^8u);
    return total;
}
void waveRows(uint3 group,bool outputStage,bool both){
    if((asuint(Z[12000+group.y])&(1u<<group.z))==0)return;
    uint lane=WaveGetLaneIndex(),r=lane&7,col=lane>>3;
    uint request=scratchBase16(group.y),slot=group.z==8?asuint(X[8*2048+256]):A[request+RESOLVED+group.z];
    bool cached=slot>=SLOT_BASE&&slot<65536;
    uint location=cached?POOL_DATA+(slot-SLOT_BASE)*EXPERT_BYTES+(outputStage?GATE_BYTES:0):0;
    if(cached)slot=0;
    bool cold=slot>65535;
    uint blocks=outputStage?16:64,rows=outputStage?2048:1024;
    uint inputBase=request+(outputStage?MID+group.z*272:0);
    uint row=(both?16:8)*group.x+r;
    uint outBase=request+(outputStage?DOWN:UP)+group.z*rows+row;
    uint base=((slot&65535)*(rows/16)+(row>>4))*blocks;
    precise float sums[4],second[4];
    [unroll]for(uint i=0;i<4;i++){sums[i]=0;second[i]=0;}
    [loop]for(uint b=0;b<blocks;b++){
        uint p=(base+b)*288;
        uint raw=pooledWord(p+((row&15)>>1)*4,cold,location);
        precise float act=asfloat(A[inputBase+blocks*16+b]);
        precise float sx=f16tof32((raw>>((r&1)*16))&65535)*act;
        precise float sy=0;
        if(both){
            uint other=pooledWord(p+16+(r>>1)*4,cold,location);
            sy=f16tof32((other>>((r&1)*16))&65535)*act;
        }
        [unroll]for(uint u=0;u<4;u++){
            uint j=col+4*u;
            uint packed=pooledWord(p+32+(j>>1)*32+r*4,cold,location);
            uint pair=A[inputBase+b*16+j];
            int one=pairDot(packed>>((row&8)>>1),pair,j&1);
            sums[u]=mad(float(one),sx,sums[u]);
            if(both){
                int two=pairDot(packed>>4,pair,j&1);
                second[u]=mad(float(two),sy,second[u]);
            }
        }
    }
    precise float left=reduceFour(sums[0],sums[1],sums[2],sums[3],lane);
    precise float right=0;
    if(both)right=reduceFour(second[0],second[1],second[2],second[3],lane);
    if(col==0){
        A[outBase]=asuint(left);
        if(both)A[outBase+8]=asuint(right);
    }
}
[numthreads(32,1,1)]
void waveGate(uint3 g:SV_GroupID){waveRows(g,false,false);}
[numthreads(32,1,1)]
void waveDown(uint3 g:SV_GroupID){waveRows(g,true,false);}
[numthreads(32,1,1)]
void dualGate(uint3 g:SV_GroupID){waveRows(g,false,true);}
[numthreads(32,1,1)]
void dualDown(uint3 g:SV_GroupID){waveRows(g,true,true);}

// The reference rotates all non-pivots by one. Compact the left partition in
// precisely that order. Reconstruct the discarded side only for a small cut.
groupshared uint earlierIds[256];
[numthreads(32,1,1)]
void selectWave(uint3 id:SV_DispatchThreadID){
    uint lane=WaveGetLaneIndex(),base=scratchBase16(id.y);
    [unroll]for(uint j=0;j<256;j+=32){
        uint i=j+lane,raw=A[base+LOGIT+i];
        key[i]=raw^((raw>>31)!=0?0xffffffffu:0x80000000u);
        idx[i]=i;
    }
    GroupMemoryBarrierWithGroupSync();
    uint lo=0,hi=256,depth=0;
    [loop]while(hi-lo>16&&depth<16){
        ++depth;
        uint step=(hi-lo)/8;
        uint pvt;
        if(step>=8){
            uint d=step/8;
            pvt=medianIndex(sampleIndex(lo,d),sampleIndex(lo+4*step,d),sampleIndex(lo+7*step,d));
        }else pvt=sampleIndex(lo,step);
        pvt=WaveReadLaneFirst(pvt);
        uint pivot=WaveReadLaneFirst(idx[pvt]),front=WaveReadLaneFirst(idx[lo]);
        uint cut=lo;
        [loop]for(uint block=lo+1;block<hi;block+=32){
            uint t=block+lane;
            uint at=(t+1<hi)?t+1:lo+1;
            uint v=at==pvt?front:idx[at];
            bool included=t<hi&&earlier(v,pivot);
            uint pos=WavePrefixCountBits(included);
            if(included)earlierIds[cut+pos]=v;
            cut+=WaveActiveCountBits(included);
        }
        GroupMemoryBarrierWithGroupSync();
        if(cut>=8){
            // After pivot exchange the final winning ID occupies idx[lo].
            // The pivot itself is discarded together with all non-winners.
            [loop]for(uint k=lo+lane;k<cut;k+=32)idx[k]=earlierIds[k==lo?cut-1:k-1];
            hi=cut==8?lo:cut;
        }else{
            // These rounds consume the RIGHT partition. Exact displacement
            // order matters to the following pivot, so use the native loop.
            if(lane==0){
                idx[pvt]=front;idx[lo]=pivot;
                uint first=idx[lo+1],left=lo+1;
                [loop]for(uint r=lo+2;r<=hi;r++){
                    uint v=(r==hi)?first:idx[min(r,255u)];
                    uint displaced=idx[left];
                    idx[r-1]=displaced;idx[left]=v;
                    left+=uint(earlier(v,pivot));
                }
                idx[lo]=idx[cut];idx[cut]=pivot;
            }
            lo=cut+1;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0){
        // Depth fallback keeps the correct set. Reject any fallback during
        // validation because its order is not guaranteed by the reference.
        A[base+IDS+18]=uint(hi-lo>16);
        [loop]for(uint i=lo+1;i<hi;i++){
            uint a=idx[i],j=i;
            [loop]while(j>lo){
                uint prev=idx[j-1];
                if(!earlier(a,prev))break;
                idx[j]=prev;j--;
            }
            idx[j]=a;
        }
        float maximum=asfloat(A[base+LOGIT+idx[0]]);
        [unroll]for(uint z0=0;z0<8;z0++){
            A[base+IDS+z0]=idx[z0];
            maximum=max(maximum,asfloat(A[base+LOGIT+idx[z0]]));
        }
        precise float p[8],sum=0;
        [unroll]for(uint j=0;j<8;j++){
            p[j]=exp32(asfloat(A[base+LOGIT+idx[j]])-maximum);
            sum+=p[j];
        }
        precise float rcp0=1.0f/sum;
        precise double inv=double(rcp0)*(2.0L-double(sum)*double(rcp0));
        [unroll]for(uint z=0;z<8;z++){
            precise float coeff=float(double(p[z])*inv);
            A[base+IDS+9+z]=asuint(coeff);
        }
        A[base+IDS+8]=256;
        A[base+IDS+17]=asuint(sigmoid(asfloat(A[base+LOGIT+256])));
    }
}

// 132 independent waves instead of 9 working groups. No synchronization
// crosses a group until the second dispatch quantizes the 256 active rows.
static const uint TILE_TEMP=13312;
[numthreads(32,1,1)]
void tileProjection(uint3 group:SV_GroupID){
    uint lane=WaveGetLaneIndex(),c=lane>>1,r=(group.x&7)+8*(lane&1);
    uint stripe=(group.x>>3)*256*288;
    uint row=(group.x>>3)*16+r;
    uint base=scratchBase16(group.y)+8192;
    precise float acc=0;
    [loop]for(uint block=0;block<256;block+=4){
        [unroll]for(uint u=0;u<4;u++){
            uint j=block+u;
            uint addr=stripe+j*288;
            uint bits=W.Load(addr+(r>>1)*4);
            precise float scale=f16tof32((bits>>((r&1)*16))&65535)*asfloat(A[base+4096+j]);
            uint packed=W.Load(addr+32+(c>>1)*32+(r&7)*4);
            int d=pairDot(packed>>((r>>3)*4),A[base+j*16+c],c&1);
            acc=mad(float(d),scale,acc);
        }
    }
    [unroll]for(uint step=16;step>1;step>>=1){
        precise float neighbor=WaveReadLaneAt(acc,lane^step);
        acc=acc+neighbor;
    }
    if(c==0&&row<260){
        precise float v=acc*0.25f;
        if(row<256)A[scratchBase16(group.y)+TILE_TEMP+row]=asuint(v*sigmoid(v));
        else A[MIX_BASE+group.y*2052+2048+row-256]=asuint(2.0f*sigmoid(v));
    }
}
[numthreads(128,1,1)]
void tilePack(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    uint b=tid.y*STRIDE;
    quant(asfloat(A[b+TILE_TEMP+tid.x]),tid.x,lane,b+13000,256);
}
groupshared float inputs2048[2048],broadcastScale;
// First load each element exactly once, then reuse it. The 16 chains and
// summation tree are identical to the native RMS and stream normalizations.
void tiledRms(uint3 group,uint lane,uint weight){
    uint start=group.x*2048;
    uint src=STATE_BASE+group.y*8192+start;
    [unroll]for(uint i=0;i<2048;i+=128)inputs2048[lane+i]=asfloat(A[src+lane+i]);
    GroupMemoryBarrierWithGroupSync();
    precise float acc=0;
    if(lane<16){
        [loop]for(uint k=0;k<2048;k+=128){
            [unroll]for(uint j=0;j<8;j++){
                precise float x=inputs2048[k+j*16+lane];
                acc=mad(x,x,acc);
            }
        }
    }
    precise float sum=reduce16(acc,lane);
    if(lane==0){
        precise float ms=sum*(1.0f/2048.0f)+1e-6f;
        precise float root=sqrt(ms);
        precise double refined=double(root)+0.5L*(double(ms)-double(root)*double(root))*double(recip32(root));
        broadcastScale=recip32(float(refined));
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint outIndex=0;outIndex<2048;outIndex+=128){
        uint j=lane+outIndex;
        precise float h=(inputs2048[j]*broadcastScale)*(1.0f+X[weight+start+j]);
        A[scratchBase16(group.y)+start+j]=asuint(h);
    }
}
[numthreads(128,1,1)]
void tileStreams(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){tiledRms(group,lane,NORMAL);}
[numthreads(128,1,1)]
void tileMlp(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){tiledRms(group,lane,140000);}

// Each lane consumes j=2c,2c+1,2c+8,2c+9. The four original dot
// products remain independent. Cross-lane additions reconstruct exactly
// ((0+8)+(4+12)) + ((2+10)+(6+14)), followed by the odd columns.
float reducePairs(float a,float b,float c,float d,uint lane){
    precise float even=a+c,odd=b+d;
    precise float e4=even+WaveReadLaneAt(even,lane^16u);
    precise float o4=odd+WaveReadLaneAt(odd,lane^16u);
    precise float e2=e4+WaveReadLaneAt(e4,lane^8u);
    precise float o2=o4+WaveReadLaneAt(o4,lane^8u);
    precise float sum=e2+o2;
    return sum;
}
void pairRows(uint3 group,bool outputStage){
    if((asuint(Z[12000+group.y])&(1u<<group.z))==0)return;
    uint lane=WaveGetLaneIndex(),r=lane&7,col=lane>>3;
    uint request=scratchBase16(group.y);
    uint slot=group.z==8?asuint(X[8*2048+256]):A[request+RESOLVED+group.z];
    bool cached=slot>=SLOT_BASE&&slot<65536;
    uint location=cached?POOL_DATA+(slot-SLOT_BASE)*EXPERT_BYTES+(outputStage?GATE_BYTES:0):0;
    if(cached)slot=0;
    bool cold=slot>65535;
    uint blocks=outputStage?16:64,rows=outputStage?2048:1024;
    uint inputBase=request+(outputStage?MID+group.z*272:0);
    uint outBase=request+(outputStage?DOWN:UP)+group.z*rows+16*group.x+r;
    uint base=((slot&65535)*(rows/16)+group.x)*blocks;
    precise float sums[4],second[4];
    [unroll]for(uint i=0;i<4;i++){sums[i]=0;second[i]=0;}
    [loop]for(uint b=0;b<blocks;b++){
        uint p=(base+b)*288;
        uint raw=pooledWord(p+(r>>1)*4,cold,location);
        uint other=pooledWord(p+16+(r>>1)*4,cold,location);
        precise float act=asfloat(A[inputBase+blocks*16+b]);
        precise float sx=f16tof32((raw>>((r&1)*16))&65535)*act;
        precise float sy=f16tof32((other>>((r&1)*16))&65535)*act;
        [unroll]for(uint u=0;u<2;u++){
            uint j=2*col+8*u;
            uint packed=pooledWord(p+32+(j>>1)*32+r*4,cold,location);
            [unroll]for(uint parity=0;parity<2;parity++){
                uint pair=A[inputBase+b*16+j+parity];
                int one=pairDot(packed,pair,parity);
                int two=pairDot(packed>>4,pair,parity);
                uint index=2*u+parity;
                sums[index]=mad(float(one),sx,sums[index]);
                second[index]=mad(float(two),sy,second[index]);
            }
        }
    }
    precise float x0=reducePairs(sums[0],sums[1],sums[2],sums[3],lane);
    precise float x1=reducePairs(second[0],second[1],second[2],second[3],lane);
    if(col==0){
        A[outBase]=asuint(x0);A[outBase+8]=asuint(x1);
    }
}
[numthreads(32,1,1)]
void packedGate(uint3 g:SV_GroupID){pairRows(g,false);}
[numthreads(32,1,1)]
void packedDown(uint3 g:SV_GroupID){pairRows(g,true);}

// Source Q4 uses two planar views. The device pool interleaves one gate
// and one down region per page. All resources stay in their original state.
void populatePlane(uint3 tid,uint span,uint start,uint size){
    const uint ordinal=tid.y;
    if(ordinal>=ExpertPool.Load(512))return;
    uint2 page=ExpertPool.Load2(1024+8*ordinal);
    uint dst=POOL_DATA+page.y*EXPERT_BYTES+start;
    uint src=page.x*size+(start==0?0:asuint(Z[12019])*GATE_BYTES);
    [loop]for(uint i=16*tid.x;i<size;i+=16*128*span)
        ExpertPool.Store4(dst+i,Missing.Load4(src+i));
}
[numthreads(128,1,1)]
void fillWide(uint3 tid:SV_DispatchThreadID){
    if(tid.y>=ExpertPool.Load(512))return;
    uint2 page=ExpertPool.Load2(1024+8*tid.y);
    const uint boundary=asuint(Z[12019])*GATE_BYTES;
    const uint dst=POOL_DATA+page.y*EXPERT_BYTES;
    [loop]for(uint i=16*tid.x;i<EXPERT_BYTES;i+=96*128*16){
        uint src=i<GATE_BYTES?page.x*GATE_BYTES+i:boundary+page.x*DOWN_BYTES+i-GATE_BYTES;
        ExpertPool.Store4(dst+i,Missing.Load4(src));
    }
}
[numthreads(128,1,1)]
void fillGate24(uint3 tid:SV_DispatchThreadID){populatePlane(tid,24,0,GATE_BYTES);}
[numthreads(128,1,1)]
void fillGate96(uint3 tid:SV_DispatchThreadID){populatePlane(tid,96,0,GATE_BYTES);}
[numthreads(128,1,1)]
void fillDown24(uint3 tid:SV_DispatchThreadID){populatePlane(tid,24,GATE_BYTES,DOWN_BYTES);}
[numthreads(128,1,1)]
void fillDown96(uint3 tid:SV_DispatchThreadID){populatePlane(tid,96,GATE_BYTES,DOWN_BYTES);}

// history[] is independent of physical residency. One recent score per
// expert lives in the unused header [2048,3072) of each 4096-byte page table.
groupshared uint recent[256],multiplicity[128];
[numthreads(128,1,1)]
void cacheRank(uint lane:SV_GroupIndex){
    const uint count=8*asuint(Z[12016]),maxPages=asuint(Z[12017]);
    const bool reset=asuint(Z[12018])!=0;
    [unroll]for(uint i=0;i<2;i++){
        uint pos=i*128+lane;
        uint value=0;
        if(!reset)value=ExpertPool.Load(2048+4*pos);
        recent[pos]=(value*235u)>>8;
    }
    uint entry=0;
    if(lane<maxPages&&!reset)entry=ExpertPool.Load(4*lane);
    priorId[lane]=(entry&511u)-1u;
    if(lane==0)replaceable=0;
    const uint b=scratchBase16(lane>>3);
    uint keyId=INVALID_KEY;
    if(lane<count)keyId=A[b+IDS+(lane&7)];
    wanted[lane]=keyId;
    GroupMemoryBarrierWithGroupSync();
    uint hitPage=INVALID_KEY,first=lane,copies=0;
    bool pin=false;
    [loop]for(uint j=0;j<count;j++){
        if(wanted[j]==priorId[lane])pin=true;
        if(wanted[j]==keyId){++copies;first=min(first,j);}
    }
    [loop]for(uint p=0;p<maxPages;p++)if(priorId[p]==keyId)hitPage=p;
    uint src=0;
    if(lane<count)src=asuint(X[8*2048+keyId]);
    bool absent=lane<count&&src>=65536&&hitPage==INVALID_KEY;
    firstRequest[lane]=first;
    needs[lane]=(absent&&first==lane)?1u:0u;
    sourceCode[lane]=src;
    pinned[lane]=pin?1u:0u;
    multiplicity[lane]=copies;
    // Every request for the same expert has one canonical lane.
    if(lane<count&&first==lane&&src>=65536)recent[keyId]+=4096;
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint chunk=0;chunk<2;chunk++){
        uint pos=128*chunk+lane;
        ExpertPool.Store(2048+4*pos,recent[pos]);
    }
    heat[lane]=priorId[lane]==INVALID_KEY?0:recent[priorId[lane]&255];
    GroupMemoryBarrierWithGroupSync();
    if(lane<maxPages){
        ExpertPool.Store(4*lane,(heat[lane]<<9)|(priorId[lane]+1u));
        if(!pin){
            uint ordinal=0;
            [loop]for(uint q=0;q<maxPages;q++){
                if(!pinned[q]&&(heat[q]<heat[lane]||(heat[q]==heat[lane]&&q<lane)))++ordinal;
            }
            victim[ordinal]=lane;InterlockedAdd(replaceable,1u);
        }
    }
    AllMemoryBarrierWithGroupSync();
    uint fills=0,place=0,hits=0;
    [loop]for(uint t=0;t<count;t++){
        if(needs[t]!=0){
            ++fills;
            uint other=wanted[t];
            bool higher=multiplicity[t]>copies;
            if(multiplicity[t]==copies){
                uint a=recent[other&255],z=recent[keyId&255];
                higher=a>z||(a==z&&other<keyId);
            }
            place+=uint(higher);
        }
        if(firstRequest[t]==t&&sourceCode[t]>=65536&&!needs[t])++hits;
    }
    if(lane==0){
        const uint copied=min(fills,replaceable);
        ExpertPool.Store(512,copied);
        A[RESOLVED+16]=copied;A[RESOLVED+17]=hits;
        A[RESOLVED+18]=fills-copied;A[RESOLVED+19]=replaceable;
    }
    if(lane<count){
        uint location=src;
        if(hitPage!=INVALID_KEY)location=SLOT_BASE+hitPage;
        else if(absent&&place<replaceable){
            uint page=victim[place];
            location=SLOT_BASE+page;
            if(first==lane){
                ExpertPool.Store(4*page,(recent[keyId]<<9)|(keyId+1u));
                ExpertPool.Store2(1024+8*place,uint2(src-65536,page));
            }
        }
        A[b+RESOLVED+8+(lane&7)]=uint(absent);
        A[b+RESOLVED+(lane&7)]=location;
    }
}

#include "paired.hlsl"
#ifdef BATCH_OUTPUT
#include "head.hlsl"
#endif

#include "overlap.hlsl"

#include "vocab.hlsl"

#include "wave.hlsl"

#include "switch.hlsl"

#include "delta.hlsl"

#include "front.hlsl"

#include "assist.hlsl"

#include "admit.hlsl"

#include "joint.hlsl"
