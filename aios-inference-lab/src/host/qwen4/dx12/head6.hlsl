// Qwen3 Q6_K output. One lane per row. The signed integer dot products
// and FP32 block accumulation follow the AIOS AVX512 transposed CPU kernel.
ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);
cbuffer Params : register(b0) { uint rows, blocks, reduce; }
groupshared float scores[128];
groupshared uint ids[128];

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint row = tid.x, pos = tid.y;
    uint base = pos * (1 + blocks * 128) * 4;
    precise float total = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        uint t = (((row / 32) * blocks + b) * 69 * 32 + row % 32) * 4;
        uint x = base + 4 + b * 512;
        int64_t sum = 0;
        [unroll] for (uint s = 0; s < 4; ++s) {
            uint scales = W.Load(t + (64+s)*128);
            [unroll] for (uint j = 0; j < 4; ++j) {
                int lo = 0, hi = 0;
                [unroll] for (uint k = 0; k < 4; ++k) {
                    uint i = 16*s + 4*j + k;
                    uint w = W.Load(t + i*128);
                    uint2 a = X.Load2(x + i*8);
                    lo = dot4add_i8packed(w, a.x, lo);
                    hi = dot4add_i8packed(w, a.y, hi);
                }
                int scale = int(scales << (24 - j*8)) >> 24;
                sum += int64_t((lo + hi*256) * scale);
            }
        }
        precise float prod = float(sum) * f16tof32(W.Load(t + 68*128) & 65535);
        total = total + prod;
    }
    precise float score = total * asfloat(X.Load(base));
    if (!reduce) {
        Y.Store((pos * rows + row)*4, asuint(score));
        return;
    }
    // Same excluded chat token and lowest-ID tie rule as CPU update_best16.
    scores[lane] = row == 151644 ? asfloat(0xff800000) : score;
    ids[lane] = row;
    [unroll] for (uint step=64; step>0; step/=2) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < step) {
            uint other = lane + step;
            if (scores[other] > scores[lane] ||
               (scores[other] == scores[lane] && ids[other] < ids[lane])) {
                scores[lane] = scores[other];
                ids[lane] = ids[other];
            }
        }
    }
    if (lane == 0) Y.Store2((pos * (rows/128) + row/128)*8, uint2(asuint(scores[0]),ids[0]));
}
