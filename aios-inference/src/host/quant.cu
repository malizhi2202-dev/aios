// One block per output row. Unpack each weight once for up to eight prompt positions.
extern "C" __global__ void project(const unsigned char *w, const float *x, float *out,
                                  int cols,int rows,int type,int batch) {
    int j=threadIdx.x, row=blockIdx.x;
    int blockBytes = type==12?144:210;
    float sums[8]={};
    for(int k=0;k<cols;k+=256) {
        const unsigned char *b=w+((long long)row*(cols/256)+k/256)*blockBytes;
        float a;
        if(type==12) {
            int g=j>>5;
            const unsigned char *s=b+4;
            int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
            int bias=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            int q=(b[16+(j>>6)*32+(j&31)]>>((g&1)*4))&15;
            float d,m;
            asm("cvt.f32.f16 %0, %1;":"=f"(d):"h"(*(const unsigned short*)b));
            asm("cvt.f32.f16 %0, %1;":"=f"(m):"h"(*(const unsigned short*)(b+2)));
            a=d*(scale*q)-m*bias;
        } else {
            int low=(b[(j>>7)*64+(j&63)]>>(((j>>6)&1)*4))&15;
            int high=(b[128+(j>>7)*32+(j&31)]>>(((j>>5)&3)*2))&3;
            float d;
            asm("cvt.f32.f16 %0, %1;":"=f"(d):"h"(*(const unsigned short*)(b+208)));
            a=d*(int)(signed char)b[192+j/16]*(low+high*16-32);
        }
        #pragma unroll
        for(int t=0;t<8;t++) if(t<batch) sums[t]+=a*x[t*cols+k+j];
    }
    __shared__ float partial[8][8];
    #pragma unroll
    for(int t=0;t<8;t++) if(t<batch) {
        float v=sums[t];
        for(int delta=16;delta;delta>>=1) v+=__shfl_down_sync(0xffffffff,v,delta);
        if((j&31)==0) partial[t][j>>5]=v;
    }
    __syncthreads();
    if(j<batch) {
        float v=0;
        for(int i=0;i<8;i++) v+=partial[j][i];
        out[j*rows+row]=v;
    }
}
