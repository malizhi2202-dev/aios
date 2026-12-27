// Exactly one INT16 scale per hardware wave, 16 pairs per scale.
// checkWave32 and all seven whole-group dispatches are prerequisites.
void waveQuant(float x,uint i,uint lane,uint base,uint n){
    precise float scale=WaveActiveMax(abs(x))*(1.0f/32767.0f);
    precise float inv=scale>0?recip32(scale):0;
    uint lo=uint(int(round(clamp(x*inv,-32767.0f,32767.0f)))) & 65535;
    uint hi=WaveReadLaneAt(lo,WaveGetLaneIndex()^1u);
    if(!(i&31))A[base+n/2+i/32]=asuint(scale);
    if(!(i&1))A[base+i/2]=lo|(hi<<16);
}

[numthreads(128,1,1)]
void lanepack(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
#ifdef LIVE
    waveQuant(asfloat(A[8*(STRIDE+8192)+id.x]),id.x,lane,0,2048);
#else
    waveQuant(X[id.y*2048+id.x],id.x,lane,id.y*STRIDE,2048);
#endif
}
[numthreads(128,1,1)]
void lanemiddle(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
#ifdef LIVE
    if((asuint(Z[12000+id.y])&(1u<<id.z))==0)return;
#endif
    uint b=scratchBase16(id.y),u=b+UP+id.z*1024+id.x;
    precise float x=asfloat(A[u]);
    precise float v=(x*sigmoid(x))*asfloat(A[u+512]);
    waveQuant(v,id.x,lane,b+MID+id.z*272,512);
}
[numthreads(128,1,1)]
void lanepackStreams(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    uint b=id.y*STRIDE;
    waveQuant(asfloat(A[b+id.x]),id.x,lane,b+8192,8192);
}
[numthreads(128,1,1)]
void lanepackAttention(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex,uint3 group:SV_GroupID){
    uint b=id.y*STRIDE;
    if(group.x<16){
        float x=asfloat(A[MIX_BASE+id.y*2052+id.x]);
        waveQuant(x,id.x,lane,b,2048);
    }else{
#ifdef ATTN_LINEAR
        if(asuint(X[HEADER])%4!=3)return;
#endif
        uint i=id.x-2048;
        waveQuant(X[NORMAL+8192+id.y*4096+i],i,lane,b+1088,4096);
    }
}
[numthreads(128,1,1)]
void lanepackLinear(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    waveQuant(asfloat(A[LIN+id.y*(REC+4096)+REC+id.x]),id.x,lane,id.y*STRIDE+1088,4096);
}
[numthreads(128,1,1)]
void laneplePack(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    waveQuant(asfloat(asuint(Z[1+id.x/2])<<((1-id.x%2)*16)&0xffff0000),id.x,lane,0,2048);
}
[numthreads(128,1,1)]
void lanetilePack(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    uint b=tid.y*STRIDE;
    waveQuant(asfloat(A[b+TILE_TEMP+tid.x]),tid.x,lane,b+13000,256);
}
