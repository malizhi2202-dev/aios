// Stripe16 Q4_0 weights. Each lane computes a row, with one group per 128 rows.
ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);
cbuffer Params : register(b0) { uint rows, blocks, reduce; }
groupshared uint best[128];
groupshared uint indexOf[128];

[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint r = id.x, pos = id.y;
    if (r >= rows) return; // reduction is only used on full groups
#if defined(Q8_DRAFT)
    // PackedHead uses one activation step and an integer sum per Q8 block.
    // Read the same transposed weights as the verifier, without copying them.
    uint source = r < 16384 ? r : r - 16384 + 95000;
    uint w = (source / 32) * blocks * 1152 + (source % 32) * 4;
    precise float total = 0.0f;
    for (uint b=0; b<blocks; ++b) {
        uint t = w + b*1152;
        int acc = 0;
        [unroll] for (uint k=0; k<8; ++k) {
            uint word = W.Load(t + (k+1)*128);
            [unroll] for (uint z=0; z<2; ++z) {
                uint pair = X.Load(4 + b*64 + (2*k+z)*4);
                uint wg = word >> (z*16);
                acc += (int(wg << 24) >> 24) * (int(pair << 16) >> 16);
                acc += (int(wg << 16) >> 24) * (int(pair) >> 16);
            }
        }
        total = mad(float(acc), f16tof32(W.Load(t) & 65535), total);
    }
    total *= asfloat(X.Load(4 + blocks*64));
#elif defined(Q8_HEAD)
    uint base = pos * (blocks * 17 + 1) * 4 + 4;
    uint slot8 = X.Load(base - 4);
    uint w = ((slot8 * rows + r) / 32) * blocks * 1152 + (r % 32) * 4;
    precise float sums[16];
    [unroll] for (uint j=0; j<16; ++j) sums[j]=0.0f;
    for (uint b=0; b<blocks; ++b) {
        uint t=w + b*1152;
        precise float scale=f16tof32(W.Load(t) & 65535) *
                            asfloat(X.Load(base + blocks*64 + b*4));
        [unroll] for (uint k=0; k<8; ++k) {
            uint word=W.Load(t + (k+1)*128);
            [unroll] for (uint z=0; z<2; ++z) {
                uint j=k*2+z;
                uint pair=X.Load(base + b*64 + j*4);
                uint wg=word >> (z*16);
                int a=(int(wg << 24) >> 24) * (int(pair << 16) >> 16);
                int c=(int(wg << 16) >> 24) * (int(pair) >> 16);
                sums[j]=mad(float(a+c),scale,sums[j]);
            }
        }
    }
    // Follow _mm512_reduce_add_ps's high/low fold.
    [unroll] for (uint fold8=0;fold8<8;++fold8) sums[fold8]=sums[fold8]+sums[fold8+8];
    [unroll] for (uint fold4=0;fold4<4;++fold4) sums[fold4]=sums[fold4]+sums[fold4+4];
    [unroll] for (uint fold2=0;fold2<2;++fold2) sums[fold2]=sums[fold2]+sums[fold2+2];
    [unroll] for (uint fold1=0;fold1<1;++fold1) sums[fold1]=sums[fold1]+sums[fold1+1];
    precise float total=sums[0];
#else
    uint base = pos * (blocks * 10 + 1) * 4;
    uint slot = X.Load(base);
    uint w = (slot * (rows/16) + r/16) * blocks * 288;
    uint x = base + 4;
    uint scales = x + blocks * 32;
    precise float total = 0;
    for (uint b=0; b<blocks; ++b) {
        uint t = w + b*288;
        uint sw = W.Load(t + ((r & 15) >> 1)*4);
        float factor = f16tof32(sw >> ((r & 1)*16));
        int acc=0;
        [unroll]
        for (uint k=0; k<8; ++k) {
            uint packed = W.Load(t + 32 + k*32 + (r & 7)*4);
            uint q = (packed >> ((r & 8) >> 1)) & 0x0f0f0f0f;
            acc = dot4add_i8packed(q, X.Load(x+b*32+k*4), acc);
        }
        precise float prod = float(acc)*asfloat(X.Load(scales + b*4));
        precise float corr = prod - asfloat(X.Load(scales + (blocks+b)*4))*0.0625;
        total = mad(corr, factor, total);
    }
#endif
    if (!reduce) {
        Y.Store((pos*rows+r)*4,asuint(total));
        return;
    }
    // Same total order and last-index tie break as Rust f32::total_cmp/max_by.
    uint bits=asuint(total);
    best[lane]=bits ^ ((bits & 0x80000000) ? 0xffffffff : 0x80000000);
    indexOf[lane]=r;
    [unroll]
    for (uint step=64;step!=0;step/=2) {
        GroupMemoryBarrierWithGroupSync();
        if (lane<step) {
            uint j=lane+step;
            if (best[j]>best[lane] || (best[j]==best[lane] && indexOf[j]>indexOf[lane])) {
                best[lane]=best[j];
                indexOf[lane]=indexOf[j];
            }
        }
    }
    if (!lane) Y.Store2((pos*rows/128 + r/128)*8, uint2(best[0],indexOf[0]));
}
