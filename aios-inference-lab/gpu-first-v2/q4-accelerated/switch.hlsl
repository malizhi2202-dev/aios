// A packed column contains two independent rows. Flip nibble bit 3 to
// convert offset binary into a signed four-bit value, then sign-extend.
int shortDot(uint bytes,uint x,uint parity){
    uint signed4=bytes^0x08080808u;
    int a=int(signed4<<(28u-16u*parity))>>28;
    int b=int(signed4<<(20u-16u*parity))>>28;
    return a*(int(x<<16)>>16)+b*(int(x)>>16);
}

uint sourceWord(uint off,uint storage,uint location){
    if(storage==1)return W.Load(off);
    if(storage==2)return ExpertPool.Load(location+off);
    return Missing.Load(off);
}

int selectedDot(bool useShort,uint bytes,uint x,uint parity){return useShort?shortDot(bytes,x,parity):pairDot(bytes,x,parity);}
void oneStorage(uint3 group,bool outputStage,uint lane,uint r,uint col,uint request,uint slot,uint location,uint storage,bool compactDot){
    uint blocks=outputStage?16:64,rows=outputStage?2048:1024;
    uint inputBase=request+(outputStage?MID+group.z*272:0);
    uint outBase=request+(outputStage?DOWN:UP)+group.z*rows+16*group.x+r;
    uint base=((slot&65535)*(rows/16)+group.x)*blocks;
    precise float sums[4],second[4];
    [unroll]for(uint i=0;i<4;i++){sums[i]=0;second[i]=0;}
    [loop]for(uint b=0;b<blocks;b++){
        uint p=(base+b)*288;
        uint raw=sourceWord(p+(r>>1)*4,storage,location);
        uint other=sourceWord(p+16+(r>>1)*4,storage,location);
        precise float act=asfloat(A[inputBase+blocks*16+b]);
        precise float sx=f16tof32((raw>>((r&1)*16))&65535)*act;
        precise float sy=f16tof32((other>>((r&1)*16))&65535)*act;
        [unroll]for(uint u=0;u<2;u++){
            uint j=2*col+8*u;
            uint packed=sourceWord(p+32+(j>>1)*32+r*4,storage,location);
            [unroll]for(uint parity=0;parity<2;parity++){
                uint pair=A[inputBase+b*16+j+parity];
                int one=selectedDot(compactDot,packed,pair,parity);
                int two=selectedDot(compactDot,packed>>4,pair,parity);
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
void preselected(uint3 group,bool outputStage,bool compactDot){
    if((asuint(Z[12000+group.y])&(1u<<group.z))==0)return;
    uint lane=WaveGetLaneIndex(),r=lane&7,col=lane>>3;
    uint request=scratchBase16(group.y);
    uint slot=group.z==8?asuint(X[8*2048+256]):A[request+RESOLVED+group.z];
    bool cached=slot>=SLOT_BASE&&slot<65536;
    uint location=cached?POOL_DATA+(slot-SLOT_BASE)*EXPERT_BYTES+(outputStage?GATE_BYTES:0):0;
    if(cached)slot=0;
    bool cold=slot>65535;

    [branch]if(cached)oneStorage(group,outputStage,lane,r,col,request,slot,location,2,compactDot);
    else [branch]if(cold)oneStorage(group,outputStage,lane,r,col,request,slot,location,3,compactDot);
    else oneStorage(group,outputStage,lane,r,col,request,slot,location,1,compactDot);
}
void compactSigned(uint3 group,bool outputStage){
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
                int one=shortDot(packed,pair,parity);
                int two=shortDot(packed>>4,pair,parity);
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
void dedicatedGate(uint3 g:SV_GroupID){preselected(g,false,false);}
[numthreads(32,1,1)]
void dedicatedDown(uint3 g:SV_GroupID){preselected(g,true,false);}
[numthreads(32,1,1)]
void compactGate(uint3 g:SV_GroupID){compactSigned(g,false);}
[numthreads(32,1,1)]
void compactDown(uint3 g:SV_GroupID){compactSigned(g,true);}
[numthreads(32,1,1)]
void joinedGate(uint3 g:SV_GroupID){preselected(g,false,true);}
[numthreads(32,1,1)]
void joinedDown(uint3 g:SV_GroupID){preselected(g,true,true);}
