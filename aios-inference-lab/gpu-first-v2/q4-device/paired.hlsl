// One 32-lane wave computes both halves of each byte for 16 independent
// rows. The four-way lane decomposition and final tree match the reference.
void dualProjection(uint3 group,bool outputStage){
    uint lane=WaveGetLaneIndex(),r=lane&7,col=lane>>3;
    uint blocks=outputStage?128:64;
    uint base=group.y*STRIDE+(outputStage?1088:0);
    uint dest=PROJECTION_BASE+group.y*PROJECTION_STRIDE+(outputStage?12352:0)+group.x*16+r;
    precise float lo[4],hi[4];
    [unroll]for(uint k=0;k<4;k++){lo[k]=0;hi[k]=0;}
    [loop]for(uint b=0;b<blocks;b++){
        uint stripe=(group.x*blocks+b)*288;
        uint raw=W.Load(stripe+(r>>1)*4),other=W.Load(stripe+16+(r>>1)*4);
        precise float activation=asfloat(A[base+blocks*16+b]);
        precise float left=f16tof32((raw>>((r&1)*16))&65535)*activation;
        precise float right=f16tof32((other>>((r&1)*16))&65535)*activation;
        [unroll]for(uint u=0;u<2;u++){
            uint j=2*col+8*u;
            uint word=W.Load(stripe+32+(j>>1)*32+r*4);
            [unroll]for(uint parity=0;parity<2;parity++){
                uint pair=A[base+b*16+j+parity];
                uint ix=2*u+parity;
                lo[ix]=mad(float(pairDot(word,pair,parity)),left,lo[ix]);
                hi[ix]=mad(float(pairDot(word>>4,pair,parity)),right,hi[ix]);
            }
        }
    }
    precise float a=reducePairs(lo[0],lo[1],lo[2],lo[3],lane);
    precise float highResult=reducePairs(hi[0],hi[1],hi[2],hi[3],lane);
    if(col==0){
        A[dest]=asuint(a);A[dest+8]=asuint(highResult);
    }
}
[numthreads(32,1,1)]
void projInDual(uint3 g:SV_GroupID){dualProjection(g,false);}
[numthreads(32,1,1)]
void projOutDual(uint3 g:SV_GroupID){dualProjection(g,true);}
// A 257-row routing matrix does not provide enough independent 16-row
// groups. For this kernel give each pair of rows a separate wave.
[numthreads(32,1,1)]
void routerPair(uint3 group:SV_GroupID){
    uint lane=WaveGetLaneIndex(),c=lane>>1;
    uint r=(group.x&7)+8*(lane&1),row=(group.x>>3)*16+r;
    uint base=group.y*STRIDE;
    precise float total=0;
    [loop]for(uint i=0;i<64;i+=4){
        [unroll]for(uint k=0;k<4;k++){
            uint b=i+k;
            uint stripe=((group.x>>3)*64+b)*288;
            uint bits=W.Load(stripe+(r>>1)*4);
            precise float factor=f16tof32((bits>>((r&1)*16))&65535)*asfloat(A[base+1024+b]);
            uint word=W.Load(stripe+32+(c>>1)*32+(r&7)*4);
            uint pair=A[base+b*16+c];
            int dotValue=pairDot(word>>((r>>3)*4),pair,c&1);
            total=mad(float(dotValue),factor,total);
        }
    }
    [unroll]for(uint step=16;step>1;step>>=1){
        precise float other=WaveReadLaneAt(total,lane^step);
        total=total+other;
    }
    if(c==0&&row<=256)A[base+LOGIT+row]=asuint(total);
}
