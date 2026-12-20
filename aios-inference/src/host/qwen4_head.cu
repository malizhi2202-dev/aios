// Stripe16 Q4_0, same block order and rounding as q4_16row_dot_bytes.
// Each thread evaluates a vocabulary row. The CPU supplies quantized
// activations and corrections so the two paths share the rounding step.
extern "C" __global__ void stripe_head(const unsigned *weights, const unsigned *input,
                                      float *scores) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = idx % 248320;
    const unsigned lane = row & 15;
    const unsigned *x = input + (idx / 248320) * 640;
    const float *scale = reinterpret_cast<const float *>(x + 512);
    const unsigned *group = weights + (row / 16) * 64 * 72;
    float total = 0;
    #pragma unroll 4
    for (unsigned b = 0; b < 64; ++b) {
        const unsigned *tile = group + b * 72;
        float sw;
        unsigned short halfscale = reinterpret_cast<const unsigned short *>(tile)[lane];
        asm("cvt.f32.f16 %0,%1;" : "=f"(sw) : "h"(halfscale));
        int acc = 0;
        #pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            unsigned packed = tile[8 + k * 8 + (lane & 7)];
            int values = (packed >> ((lane >> 3) * 4)) & 0x0f0f0f0f;
            int act = (int)x[8 * b + k];
            asm("dp4a.s32.s32 %0,%1,%2,%0;" : "+r"(acc) : "r"(values), "r"(act));
        }
        float prod = __fmul_rn((float)acc, scale[b]);
        float corrected = __fsub_rn(prod, __fmul_rn(scale[64 + b], 0.0625f));
        total = __fmaf_rn(corrected, sw, total);
    }
    scores[idx] = total;
}
