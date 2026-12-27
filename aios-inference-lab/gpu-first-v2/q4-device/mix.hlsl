// Temporary values in the MoE scratch area are consumed before pack().
static const uint HEADER=8*2048+257, NORMAL=HEADER+1+8*10248;
static const uint STATE_BASE=8*STRIDE, MIX_BASE=STATE_BASE+8*8192;
groupshared float partial[16];

[numthreads(128,1,1)]
void normalizeStreams(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint layer=asuint(X[HEADER]), start=group.y*8192+group.x*2048;
    uint at=STATE_BASE+start, src=HEADER+1+group.y*10248+2056+group.x*2048;
    if(lane<16){
        precise float acc=0;
        [loop]for(uint j=lane;j<2048;j+=16){
            precise float x;
#ifdef LIVE
            x=asfloat(A[at+j]);
#else
            if(layer==0)x=X[src+j];
            else{
                x=asfloat(A[at+j]);
                if(layer==1)x+=X[src+j];
            }
#endif
            A[at+j]=asuint(x);
            acc=mad(x,x,acc);
        }
        partial[lane]=acc;
    }
    AllMemoryBarrierWithGroupSync();
    [unroll]for(uint k=8;k>0;k>>=1){
        if(lane<k){precise float sum=partial[lane]+partial[lane+k];partial[lane]=sum;}
        GroupMemoryBarrierWithGroupSync();
    }
    precise float ms=partial[0]*(1.0f/2048.0f)+1e-6f;
    precise float root=sqrt(ms);
    precise double refined=double(root)+0.5L*(double(ms)-double(root)*double(root))*double(recip32(root));
    precise float scale=recip32(float(refined));
    for(uint i=lane;i<2048;i+=128){
        precise float h=(asfloat(A[at+i])*scale)*(1.0f+X[NORMAL+group.x*2048+i]);
        A[group.y*STRIDE+group.x*2048+i]=asuint(h);
    }
}
[numthreads(128,1,1)]
void packStreams(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    uint b=id.y*STRIDE;
    quant(asfloat(A[b+id.x]),id.x,lane,b+8192,8192);
}
[numthreads(128,1,1)]
void mixDown(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex,uint3 group:SV_GroupID){
    uint b=id.y*STRIDE;
    if(group.x<2){
        precise float x=proj(id.x,b+8192,256,false)*0.25f;
        quant(x*sigmoid(x),id.x,lane,b+13000,256);
    }else if(id.x<260){
        precise float g=2.0f*sigmoid(proj(id.x,b+8192,256,false)*0.25f);
        A[MIX_BASE+id.y*2052+2048+id.x-256]=asuint(g);
    }
}
// Match the native vector sigmoid used by the projection epilogue.
float gateSigmoid(float inputValue){
    precise float x=clamp(-inputValue,-88.3762627f,88.3762627f);
    precise float n=round(x*1.4426950408889634f);
    // Saturate before constructing a non-finite exponent. Newton refinement
    // cannot accept infinity, and the negative tail rounds to sigmoid 1.
    if(n>=128.0f)return 0.0f;
    if(n<=-128.0f)return 1.0f;
    precise float r=mad(-n,0.693359375f,x);
    r=mad(-n,-2.12194440e-4f,r);
    precise float p=1.9875691500e-4f;
    p=mad(p,r,1.3981999507e-3f);
    p=mad(p,r,8.3334519073e-3f);
    p=mad(p,r,4.1665795894e-2f);
    p=mad(p,r,1.6666665459e-1f);
    p=mad(p,r,5.0000001201e-1f);
    p=mad(p,r*r,r)+1.0f;
    precise float e=p*asfloat(uint(int(n)+127)<<23);
    // Refine the device reciprocal twice before the only FP32 rounding.
    precise float d=1.0f+e;
    precise double v=double(1.0f/d);
    v=v*(2.0L-double(d)*v);
    v=v*(2.0L-double(d)*v);
    return float(v);
}
[numthreads(128,1,1)]
void mixUp(uint3 id:SV_DispatchThreadID){
    uint b=id.y*STRIDE;
    precise float y=0;
    [loop]for(uint i=0;i<4;i++){
        uint row=i*2048+id.x;
        precise float z=proj(row,b+13000,8,false);
        y+=(gateSigmoid(z)*asfloat(A[b+row]))*0.25f;
    }
    A[MIX_BASE+id.y*2052+id.x]=asuint(y);
}

groupshared float partsWide[512];
[numthreads(512,1,1)]
void mixWide(uint lane:SV_GroupIndex,uint3 group:SV_GroupID){
    uint r=lane&31,j=lane>>5,row=group.x*32+r;
    uint base=group.y*STRIDE+8192;
    precise float acc=0;
    if(row<260){
        // Each stripe contains 16 f16 scales followed by eight packed planes.
        // A low and high nibble share a byte across rows r and r+8.
        uint stripe=(row>>4)*256*288;
        [loop] for(uint b=0;b<256;b++){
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
    uint dst=group.y*STRIDE+13000;
    if(lane<32){
        precise float scale=peak[0]*(1.0f/32767.0f);
        precise float inv=scale>0?recip32(scale):0;
        q[lane]=uint(int(round(clamp(v*inv,-32767.0f,32767.0f))))&65535;
        if(!lane)A[dst+128+group.x]=asuint(scale);
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane<16)A[dst+group.x*16+lane]=q[2*lane]|(q[2*lane+1]<<16);
}
