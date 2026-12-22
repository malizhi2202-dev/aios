// 512-entry codebook followed by 32-row stripes. Separate accumulator
// lanes mirror the reference CPU dot product, including its final fold.
// Chain input per position: 8 IDs, 8 routing weights, activation and shared FFN.
// Disjoint UAV regions (float offsets) for up to 16 positions x 8 experts.
static const uint gsqDown=32768, gsqGate=294912, gsqUp=360448, gsqMid=425984;
void gsq_sum(uint r, uint pos) {
    uint base=4112*pos;
    precise float y=asfloat(X.Load(4*(base+2064+r)));
    [unroll] for(uint rank=0; rank<8; ++rank) {
        precise float v=asfloat(Y.Load(4*(gsqDown+(pos*8+rank)*2048+r)));
        y=y+v*asfloat(X.Load(4*(base+8+rank)));
    }
    Y.Store(4*(pos*2048+r),asuint(y));
}
void gsq_projection(uint r, uint pos) {
    uint stage=(reduce>>8)&7;
    bool small = (reduce & 255) == 18;
    uint stride = small ? 25 : 28;
    uint inputBase = pos * (blocks * 256 + 1) * 4;
    uint base=4112*(pos/8);
    uint expert = X.Load(stage==0?inputBase:4*(base+pos%8));
    uint first = 2048 + ((expert * rows + r) / 32) * blocks * stride * 128 + (r % 32) * 4;
    precise float acc[8];
    [unroll] for (uint i=0;i<8;++i) acc[i]=0;
    for (uint block=0;block<blocks;++block) {
        uint p=first + block*stride*128;
        precise float d=f16tof32(W.Load(p+(stride-1)*128)&65535);
        uint scales=small?0:W.Load(p+26*128);
        [loop] for (uint group=0;group<8;++group) {
            uint tag=small?W.Load(p+(16+group)*128):W.Load(p+(18+group)*128);
            uint upper=small?0:W.Load(p+(16+group/4)*128)>>(8*(group%4));
            uint factor=small?tag>>28:((scales>>(group*4))&15);
            precise float scale=(small?d*0.25f:d)*float(2*factor+1);
            [unroll] for (uint j=0;j<4;++j) {
                uint idx=W.Load(p+(group*2+j/2)*128)>>(16*(j%2));
                uint hi=upper>>(2*j);
                uint a=W.Load(((idx&255)+((hi&1)<<8))*4);
                uint c=W.Load((((idx>>8)&255)+((hi&2)<<7))*4);
                uint signs=small?((tag>>(j*7))&127):tag>>(j*8);
                if(small) signs|=(countbits(signs)&1)<<7;
                uint start=inputBase+4+(block*256+group*32+j*8)*4;
                if(stage!=0) start=4*((stage==3?gsqMid+pos*512:base+16)+block*256+group*32+j*8);
                [unroll] for(uint i=0;i<8;++i) {
                    int mag=int(((i<4?a:c)>>(8*(i%4)))&255);
                    precise float w=float(((signs>>i)&1)?-mag:mag)*scale;
                    uint bits;
                    [branch] if(stage==3) bits=Y.Load(start+i*4);
                    else bits=X.Load(start+i*4);
                    acc[i]=acc[i]+w*asfloat(bits);
                }
            }
        }
    }
    precise float sum=0;
    [unroll] for(uint k=0;k<8;++k) sum=sum+acc[k];
    uint at=pos*rows+r;
    if(stage==2){
        precise float gate=asfloat(Y.Load(4*(gsqGate+at)));
        precise float activated=gate*(1.0f/(1.0f+exp(-gate)));
        Y.Store(4*(gsqMid+at),asuint(activated*sum));
        if((reduce&2048)!=0) Y.Store(4*(gsqUp+at),asuint(sum));
    } else {
        Y.Store(4*((stage==1?gsqGate:stage==3?gsqDown:0)+at),asuint(sum));
    }
}
