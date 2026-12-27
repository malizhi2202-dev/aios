// Before the MoE pack stage the scratch area holds two packed activations.
// Input is the live 2048-value mix. The 4096-value core boundary is traced
// until recurrent attention and KV attention run on the device.
[numthreads(128,1,1)]
void packAttention(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex,uint3 group:SV_GroupID){
    uint b=id.y*STRIDE;
    if(group.x<16){
        float x=asfloat(A[MIX_BASE+id.y*2052+id.x]);
        quant(x,id.x,lane,b,2048);
    }else{
#ifdef ATTN_LINEAR
        if(asuint(X[HEADER])%4!=3)return;
#endif
        uint i=id.x-2048;
        quant(X[NORMAL+8192+id.y*4096+i],i,lane,b+1088,4096);
    }
}
[numthreads(128,1,1)]
void attentionIn(uint3 id:SV_DispatchThreadID){
    // Linear QKV/Z/A/B or full Q/K/V, in the model's original row order.
    uint rows=(asuint(X[HEADER])%4==3)?9216:12352;
    if(id.x<rows)
        A[PROJECTION_BASE+id.y*PROJECTION_STRIDE+id.x]=asuint(proj(id.x,id.y*STRIDE,64,false));
}
[numthreads(128,1,1)]
void attentionOut(uint3 id:SV_DispatchThreadID){
    A[PROJECTION_BASE+id.y*PROJECTION_STRIDE+12352+id.x]=asuint(proj(id.x,id.y*STRIDE+1088,128,false));
}
#ifdef ATTN_LINEAR
#include "linear.hlsl"
#endif
