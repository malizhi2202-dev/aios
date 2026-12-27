// Input, experts, output and lane masks refer to the same device page plan.
// A host job is eligible only for a routed miss which did not enter the pool.
bool helped(uint y,uint job){
    if(job>=8)return false;
    uint loc=A[scratchBase16(y)+RESOLVED+job];
    const uint mode=asuint(Z[12020]);
    return loc>=65536u&&(mode==3u||(mode==2u&&((loc&1u)==0)));
}
[numthreads(32,1,1)]
void localUp(uint3 g:SV_GroupID){
    if(!helped(g.y,g.z))pairRows(g,false);
}
[numthreads(32,1,1)]
void localDown(uint3 g:SV_GroupID){
    if(!helped(g.y,g.z))pairRows(g,true);
}
[numthreads(128,1,1)]
void localMiddle(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    if(helped(id.y,id.z))return;
    uint b=scratchBase16(id.y),u=b+UP+id.z*1024+id.x;
    precise float x=asfloat(A[u]);
    precise float v=(x*sigmoid(x))*asfloat(A[u+512]);
    quant(v,id.x,lane,b+MID+id.z*272,512);
}
float readDown(uint y,uint job,uint row,uint gpu){
    if(helped(y,job))return asfloat(Missing.Load(((y*8+job)*2048+row)*4));
    return asfloat(A[gpu]);
}

[numthreads(128,1,1)]
void localMerge(uint3 id:SV_DispatchThreadID){
    uint b=scratchBase16(id.y),r=b+DOWN+id.x;
    precise float y=asfloat(A[r+8*2048])*asfloat(A[b+IDS+17]);
    [unroll]for(uint i=0;i<8;i++) y+=readDown(id.y,i,id.x,r+i*2048)*asfloat(A[b+IDS+9+i]);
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
