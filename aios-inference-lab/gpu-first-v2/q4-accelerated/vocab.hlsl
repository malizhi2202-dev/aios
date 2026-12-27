// Exact top-1. Non-finite logits invalidate the entire output. A tie is
// always resolved by the smaller vocabulary id, including +0 versus -0.
static const uint BAD_TOKEN=0xffffffffu;
void partialWinner(uint block,uint id,float score){
    bool invalid=WaveActiveAnyTrue(!isfinite(score));
    float high=WaveActiveMax(score);
    uint choice=WaveActiveMin(score==high?id:BAD_TOKEN);
    if(WaveIsFirstLane()){
        A[TEMP+block*2]=invalid?BAD_TOKEN:choice;
        A[TEMP+block*2+1]=asuint(high);
    }
}
void normalTop(uint block,uint lane){
    uint id=block*128+lane;
    precise float score=proj(id,0,64,false);
    partialWinner(id/32,id,score);
}
void wordHead(uint block,bool selectTop){
    uint lane=WaveGetLaneIndex(),r=lane&7,col=lane>>3;
    precise float lo[4],hi[4];
    [unroll]for(uint i=0;i<4;i++){lo[i]=0;hi[i]=0;}
    [loop]for(uint b=0;b<64;b++){
        uint p=(block*64+b)*288;
        uint raw=W.Load(p+(r>>1)*4),other=W.Load(p+16+(r>>1)*4);
        precise float act=asfloat(A[1024+b]);
        precise float sx=f16tof32((raw>>((r&1)*16))&65535)*act;
        precise float sy=f16tof32((other>>((r&1)*16))&65535)*act;
        [unroll]for(uint u=0;u<2;u++){
            uint j=2*col+8*u;
            uint word=W.Load(p+32+(j>>1)*32+r*4);
            [unroll]for(uint parity=0;parity<2;parity++){
                uint pair=A[b*16+j+parity],ix=2*u+parity;
                lo[ix]=mad(float(pairDot(word,pair,parity)),sx,lo[ix]);
                hi[ix]=mad(float(pairDot(word>>4,pair,parity)),sy,hi[ix]);
            }
        }
    }
    precise float x=reducePairs(lo[0],lo[1],lo[2],lo[3],lane);
    precise float y=reducePairs(hi[0],hi[1],hi[2],hi[3],lane);
    uint id=block*16+r;
    if(!selectTop){
        if(col==0){A[TEMP+id]=asuint(x);A[TEMP+id+8]=asuint(y);}
    }else{
        // Only col=0 owns a row. Broadcast the authoritative bits for
        // the second half so that each selected logit is reduced as-is.
        float second=WaveReadLaneAt(y,r);
        float value=col==0?x:second;
        partialWinner(block,id+(col==0?0:8),value);
    }
}
void finishTop(uint lane,uint count){
    uint id=BAD_TOKEN;
    float score=asfloat(0xff800000u);
    bool invalid=false;
    for(uint j=lane;j<count;j+=256){
        uint other=A[TEMP+2*j];
        float next=asfloat(A[TEMP+2*j+1]);
        invalid=invalid||other==BAD_TOKEN||!isfinite(next);
        if(next>score||(next==score&&other<id)){score=next;id=other;}
    }
    bestId[lane]=invalid?BAD_TOKEN:id;
    bestScore[lane]=score;
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint k=128;k>0;k>>=1){
        if(lane<k){
            float a=bestScore[lane],b=bestScore[lane+k];
            uint u=bestId[lane],v=bestId[lane+k];
            if(u==BAD_TOKEN||v==BAD_TOKEN)bestId[lane]=BAD_TOKEN;
            else if(b>a||(a==b&&v<u)){bestId[lane]=v;bestScore[lane]=b;}
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0)A[0]=bestId[0];
}

#ifdef BATCH_OUTPUT
[numthreads(32,1,1)]
void batchWordHead(uint3 g:SV_GroupID){sequenceId=g.x;wordHead(g.y,false);}
[numthreads(128,1,1)]
void batchNormalTop(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){sequenceId=g.x;normalTop(g.y,lane);}
[numthreads(32,1,1)]
void batchWordTop(uint3 g:SV_GroupID){sequenceId=g.x;wordHead(g.y,true);}
[numthreads(256,1,1)]
void batchFinal32(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){sequenceId=g.x;finishTop(lane,248320/32);}
[numthreads(256,1,1)]
void batchFinal16(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){sequenceId=g.x;finishTop(lane,248320/16);}
#else
[numthreads(32,1,1)]
void wordHeadOnly(uint3 g:SV_GroupID){wordHead(g.x,false);}
[numthreads(128,1,1)]
void normalTopOnly(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){normalTop(g.x,lane);}
[numthreads(32,1,1)]
void wordTopOnly(uint3 g:SV_GroupID){wordHead(g.x,true);}
[numthreads(256,1,1)]
void final32(uint lane:SV_GroupIndex){finishTop(lane,248320/32);}
[numthreads(256,1,1)]
void final16(uint lane:SV_GroupIndex){finishTop(lane,248320/16);}
#endif
