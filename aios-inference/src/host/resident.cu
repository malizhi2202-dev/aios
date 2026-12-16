#ifndef AIOS_FP8_ONLY
// Qwen3-4B. KV addresses are supplied by the same page table as the CPU path.
__device__ float warp_sum(float x){
    #pragma unroll
    for(int i=16;i;i>>=1) x+=__shfl_down_sync(0xffffffff,x,i);
    return x;
}
__device__ float block_sum(float x){
    __shared__ float s[8];
    int j=threadIdx.x;
    float y=warp_sum(x);
    if(!(j&31))s[j>>5]=y;
    __syncthreads();
    if(j<32){y=warp_sum(j<blockDim.x/32?s[j]:0.f);if(j==0)s[0]=y;}
    __syncthreads();
    return s[0];
}
extern "C" __global__ void rms(float*x,float*tmp,const float*scale,const float*res){
    int b=blockIdx.x*2560,t=threadIdx.x;
    float v=0;
    for(int j=t;j<2560;j+=256){
        float a=x[b+j]+(res?res[b+j]:0.f);x[b+j]=a;v+=a*a;
    }
    float r=rsqrtf(block_sum(v)/2560.f+1.e-6f);
    for(int j=t;j<2560;j+=256)tmp[b+j]=x[b+j]*r*scale[j];
}
extern "C" __global__ void residual(float*x,const float*y){
    int j=blockIdx.x*256+threadIdx.x;x[j]+=y[j];
}
extern "C" __global__ void gate(float*g,const float*u){
    int j=blockIdx.x*256+threadIdx.x;
    float a=g[j];g[j]=a/(1.f+expf(-a))*u[j];
}
// meta[t * 129] is the logical position; subsequent entries are physical slots.
__device__ __forceinline__ void write_kv(float*dst,float x){*dst=x;}
__device__ __forceinline__ void write_kv(unsigned short*dst,float x){
    unsigned short h;asm("cvt.rn.f16.f32 %0, %1;":"=h"(h):"f"(x));*dst=h;
}
// Each physical slot has contiguous bytes, followed by 32 K and 32 V scales.
// The original logical FP32 index is used only to address the slot and group.
struct KvInt8 { signed char q[2048]; float step[64]; };
static_assert(sizeof(KvInt8)==2304, "host and device KV strides must agree");
template<typename T>
__device__ __forceinline__ void store_kv(T* cache,int slot,int col,float x){
    write_kv(cache+slot*2048+col,x);
}
__device__ __forceinline__ void store_kv(KvInt8* cache,int slot,int col,float x){
    float peak=fabsf(x);
    for(int k=16;k;k>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,k));
    float step=peak/127.f;
    int value=step>0.f?__float2int_rn(x/step):0;
    cache[slot].q[col]=(signed char)max(-127,min(127,value));
    if(!(col&31))cache[slot].step[col/32]=step;
}
// Numeric groups use 32 contiguous elements. Four-bit values put even
// lanes in the low nibble. Compressed groups end with a separate FP32 step.
// Format codes are shared with src/precision.rs. Portable to the sm_80 PTX target.
enum Format {F32,F16,BF16,I8,F8,I4,F4};
using Byte=unsigned char;
__device__ __forceinline__ int group_bytes(int f){
    return f==F32?128:f<=BF16?64:f<=F8?36:20;
}
// Round finite E4M3FN and E2M1 magnitudes to nearest, ties to even.
__device__ __forceinline__ unsigned encode_mini(float x,int f){
    float a=fabsf(x);
    int bits=f==F8?3:1, bias=f==F8?7:1, sign=f==F8?128:8;
    unsigned q;
    if(a<(f==F8?0.015625f:1.f))q=__float2uint_rn(a*(f==F8?512.f:2.f));
    else {
        unsigned raw=__float_as_uint(a)-((127-bias)<<23);
        int shift=23-bits;
        q=(raw+((1u<<(shift-1))-1)+((raw>>shift)&1u))>>shift;
    }
    return (x<0?sign:0)|min(q,f==F8?126u:7u);
}
__device__ __forceinline__ float decode_mini(unsigned q,int f){
    int bits=f==F8?3:1, bias=f==F8?7:1, sign=f==F8?128:8;
    int a=q&(sign-1);
    float v=a<(1<<bits)?a*(f==F8?0.001953125f:0.5f)
                        :__uint_as_float(((127-bias)<<23)+(a<<(23-bits)));
    return (q&sign)?-v:v;
}
__device__ __forceinline__ void store_group(Byte* p,int f,int lane,float x){
    if(f==F32){((float*)p)[lane]=x;return;}
    if(f<=BF16){
        unsigned short h;
        if(f==F16)asm("cvt.rn.f16.f32 %0, %1;":"=h"(h):"f"(x));
        else asm("cvt.rn.bf16.f32 %0, %1;":"=h"(h):"f"(x));
        ((unsigned short*)p)[lane]=h;
        return;
    }
    float peak=fabsf(x);
    for(int i=16;i;i>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,i));
    float step=peak/(f==I8?127.f:f==F8?448.f:f==I4?7.f:6.f);
    if(!lane)*(float*)(p+group_bytes(f)-4)=step;
    float a=step>0.f?x/step:0.f;
    int code=(f==I8||f==I4)?__float2int_rn(a):int(encode_mini(a,f));
    if(f<=F8)p[lane]=Byte(code);
    else {
        int other=__shfl_xor_sync(0xffffffff,code,1);
        if(!(lane&1))p[lane/2]=Byte((code&15)|((other&15)<<4));
    }
}
__device__ __forceinline__ float load_group(const Byte* p,int f,int lane){
    if(f==F32)return ((const float*)p)[lane];
    if(f<=BF16){
        unsigned short h=((const unsigned short*)p)[lane];
        if(f==BF16)return __uint_as_float(unsigned(h)<<16);
        float a;asm("cvt.f32.f16 %0, %1;":"=f"(a):"h"(h));return a;
    }
    unsigned code=f<=F8?p[lane]:(p[lane/2]>>((lane&1)*4))&15;
    float a=f==I8?float((signed char)code):f==I4?float(int(code^8)-8):decode_mini(code,f);
    return a*(*(const float*)(p+group_bytes(f)-4));
}
struct MixedKV {
    Byte* data;
    int codes;
    __device__ __forceinline__ Byte* group(int slot,int col,int &f) const {
        int k=codes&255,v=codes>>8;
        f=col<1024?k:v;
        int base=32*slot*(group_bytes(k)+group_bytes(v));
        return data+base+(col<1024?0:32*group_bytes(k))+((col%1024)/32)*group_bytes(f);
    }
};
__device__ __forceinline__ void store_kv(MixedKV cache,int slot,int col,float x){
    int f;Byte* p=cache.group(slot,col,f);
    store_group(p,f,col%32,x);
}
__device__ __forceinline__ float load_kv(MixedKV cache,int idx){
    int f;const Byte* p=cache.group(idx/2048,idx%2048,f);
    return load_group(p,f,idx%32);
}
template<typename T>
__device__ void rotate_kv(float*q,const float*k,const float*v,const float*qs,const float*ks,
                                 T cache,const int*meta,const float*rot){
    int h=blockIdx.x%40,t=blockIdx.x/40,j=threadIdx.x;
    int pos=meta[t*129],slot=meta[t*129+1+pos],i=(h%32)*128+j;
    float a=h<32?q[t*4096+i]:k[t*1024+i];
    float r=rsqrtf(block_sum(a*a)/128.f+1.e-6f);
    __shared__ float tmp[128];
    tmp[j]=a*r*(h<32?qs[j]:ks[j]);
    __syncthreads();
    float s=rot[t*128+(j%64)*2],c=rot[t*128+(j%64)*2+1];
    float b=tmp[j]*c+tmp[j^64]*(j<64?-s:s);
    if(h<32)q[t*4096+i]=b;
    else {store_kv(cache,slot,i,b);store_kv(cache,slot,1024+i,v[t*1024+i]);}
}
extern "C" __global__ void rotate(float*q,const float*k,const float*v,const float*qs,const float*ks,
                                 float*cache,const int*meta,const float*rot){
    rotate_kv(q,k,v,qs,ks,cache,meta,rot);
}
extern "C" __global__ void rotate_half(float*q,const float*k,const float*v,const float*qs,const float*ks,
                                 unsigned short*cache,const int*meta,const float*rot){
    rotate_kv(q,k,v,qs,ks,cache,meta,rot);
}
extern "C" __global__ void rotate_int8(float*q,const float*k,const float*v,const float*qs,const float*ks,
                                 KvInt8*cache,const int*meta,const float*rot){
    rotate_kv(q,k,v,qs,ks,cache,meta,rot);
}
extern "C" __global__ void rotate_mixed(float*q,const float*k,const float*v,const float*qs,const float*ks,
                                 Byte*cache,const int*meta,const float*rot,int formats){
    rotate_kv(q,k,v,qs,ks,MixedKV{cache,formats},meta,rot);
}
struct __align__(16) InputTile {int2 q[32];float2 scale[8];};
__device__ __forceinline__ void pack_group(InputTile& tile,int r,int lane,float v){
    float a=fmaxf(fabsf(v),1.e-20f);
    for(int j=16;j;j>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
    // Form the group step once and round nearest with ties away from zero.
    float step=a/127.f;
    int q=__float2int_rz(roundf(v/step));
    ((signed char*)tile.q)[r*32+(lane%16)/4*8+(lane/16)*4+lane%4]=(signed char)q;
    for(int j=16;j;j>>=1)q+=__shfl_down_sync(0xffffffff,q,j);
    if(!lane)tile.scale[r]=make_float2(step,float(q));
}
// The output projection expects eight token columns in each packed tile.
// Every warp owns one contiguous 32-element scale group, even in padded rows.
__device__ __forceinline__ void pack_attention(InputTile*out,int t,int col,float v){
    pack_group(out[(t/8)*128+col/32],t%8,col%32,v);
}
// One block per KV head. Four query heads share each K and V load.
// Each dot and each output keeps the FP32 accumulation order of attend.
__device__ __forceinline__ float read_kv(float x){return x;}
__device__ __forceinline__ float read_kv(unsigned short x){
    float v;asm("cvt.f32.f16 %0, %1;":"=f"(v):"h"(x));return v;
}
template<typename T>
__device__ __forceinline__ float load_kv(const T*cache,int idx){
    return read_kv(cache[idx]);
}
__device__ __forceinline__ float load_kv(const KvInt8*cache,int idx){
    const KvInt8 &slot=cache[idx/2048];
    return float(slot.q[idx%2048])*slot.step[(idx%2048)/32];
}
template<bool CONVERT=false, bool NARROW=false, typename T>
__device__ __forceinline__ void grouped(const float*q,T cache,const int*meta,float*out,InputTile*packed,int batch,int fmt=-1){
    const int t=blockIdx.x/8,g=blockIdx.x%8,j=threadIdx.x;
    const int lane=j%32,warp=j/32,offset=t*4096+g*512;
    if(packed && t>=batch){
        for(int h=0;h<4;h++)pack_attention(packed,t,g*512+h*128+j,0.f);
        return;
    }
    const int* map=meta+t*129;
    int len=map[0]+1;
    __shared__ float score[4][128];
    // Retain the V offsets while K is already being read. The two phases
    // are separated by the existing block barriers.
    __shared__ int vbase[NARROW?128:1];
    for(int i=warp;i<len;i+=4){
        const int idx=map[i+1]*2048+g*128;
        if(NARROW && !lane)vbase[i]=idx+1024;
        float dots[4]={};
        #pragma unroll
        for(int k=0;k<4;k++){
            float key=load_kv(cache,idx+lane+32*k);
            #pragma unroll
            for(int h=0;h<4;h++)dots[h]+=q[offset+h*128+lane+32*k]*key;
        }
        #pragma unroll
        for(int h=0;h<4;h++){
            float dot=warp_sum(dots[h]);
            if(!lane)score[h][i]=dot*.08838834765f;
        }
    }
    __syncthreads();
    float *s=score[warp];
    float peak=-3.402823e38f;
    for(int i=lane;i<len;i+=32)peak=fmaxf(peak,s[i]);
    for(int k=16;k;k>>=1)peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,k));
    peak=__shfl_sync(0xffffffff,peak,0);
    for(int i=lane;i<len;i+=32)s[i]=expf(s[i]-peak);
    __syncwarp();
    float total=0;
    if(!lane)for(int i=0;i<len;i++)total+=s[i];
    total=__shfl_sync(0xffffffff,total,0);
    for(int i=lane;i<len;i+=32)s[i]/=total;
    __syncthreads();
    float sums[4]={};
    // Issue independent loads in larger groups for the small decode grid.
    // The additions still occur in ascending causal order.
    constexpr int BURST=NARROW?8:4;
    #pragma unroll BURST
    for(int i=0;i<len;i++){
        const int base=NARROW?vbase[i]:map[i+1]*2048+1024+g*128;
        const float v=load_kv(cache,base+j);
        #pragma unroll
        for(int h=0;h<4;h++)sums[h]+=score[h][i]*v;
    }
    #pragma unroll
    for(int h=0;h<4;h++){
        if(CONVERT){
            int group=t*128+g*16+h*4+j/32;
            store_group((Byte*)packed+group*group_bytes(fmt),fmt,j%32,sums[h]);
        }else if(packed)pack_attention(packed,t,g*512+h*128+j,sums[h]);
        else out[offset+h*128+j]=sums[h];
    }
}
extern "C" __global__ void attend_grouped(const float*q,const float*cache,const int*meta,float*out){
    grouped(q,cache,meta,out,nullptr,0);
}
extern "C" __global__ void attend_half(const float*q,const unsigned short*cache,const int*meta,float*out){
    grouped(q,cache,meta,out,nullptr,0);
}
extern "C" __global__ void grouped_input(const float*q,const float*cache,const int*meta,InputTile*out,int batch){
    grouped(q,cache,meta,nullptr,out,batch);
}
extern "C" __global__ void narrow_input(const float*q,const float*cache,const int*meta,InputTile*out,int batch){
    grouped<false,true>(q,cache,meta,nullptr,out,batch);
}
extern "C" __global__ void half_input(const float*q,const unsigned short*cache,const int*meta,InputTile*out,int batch){
    grouped(q,cache,meta,nullptr,out,batch);
}
extern "C" __global__ void attend_int8(const float*q,const KvInt8*cache,const int*meta,float*out){
    grouped(q,cache,meta,out,nullptr,0);
}
extern "C" __global__ void int8_input(const float*q,const KvInt8*cache,const int*meta,InputTile*out,int batch){
    grouped(q,cache,meta,nullptr,out,batch);
}
extern "C" __global__ void attend_mixed(const float*q,Byte*cache,const int*meta,float*out,int formats){
    grouped(q,MixedKV{cache,formats},meta,out,nullptr,0);
}
extern "C" __global__ void mixed_input(const float*q,Byte*cache,const int*meta,InputTile*out,int batch,int formats){
    grouped(q,MixedKV{cache,formats},meta,nullptr,out,batch);
}
// Uniform INT8 separates scales from codes. Other layouts use MixedKV.
extern "C" __global__ void converted_attention(const float*q,Byte*cache,const int*meta,InputTile*out,int batch,int formats,int fmt){
    if(formats==(I8|(I8<<8)))grouped<true>(q,(const KvInt8*)cache,meta,nullptr,out,batch,fmt);
    else grouped<true>(q,MixedKV{cache,formats},meta,nullptr,out,batch,fmt);
}
template<typename T>
__device__ __forceinline__ void direct(const float*q,const T*cache,const int*meta,float*out,InputTile*packed,int batch){
    int t=blockIdx.x/32,h=blockIdx.x%32,j=threadIdx.x;
    if(packed && t>=batch){pack_attention(packed,t,h*128+j,0.f);return;}
    int len=meta[t*129]+1;
    __shared__ float score[128];
    int off=t*4096+h*128;
    for(int i=j/32;i<len;i+=4){
        int idx=meta[t*129+i+1]*2048+(h/4)*128;
        float v=0;
        #pragma unroll
        for(int k=j%32;k<128;k+=32)v+=q[off+k]*load_kv(cache,idx+k);
        v=warp_sum(v);
        if(!(j&31))score[i]=v*.08838834765f;
    }
    __syncthreads();
    // Parallel max and exponentials. Keep the old left-to-right sum so
    // the attention weights use the same FP32 rounding at every position.
    __shared__ float maximum,total;
    if(j<32){
        float peak=-3.402823e38f;
        for(int i=j;i<len;i+=32)peak=fmaxf(peak,score[i]);
        for(int k=16;k;k>>=1)peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,k));
        if(!j)maximum=peak;
    }
    __syncthreads();
    if(j<len)score[j]=expf(score[j]-maximum);
    __syncthreads();
    if(!j){
        float sum=0;
        for(int i=0;i<len;i++)sum+=score[i];
        total=sum;
    }
    __syncthreads();
    if(j<len)score[j]/=total;
    __syncthreads();
    float a=0;
    for(int i=0;i<len;i++){
        int idx=meta[t*129+i+1]*2048+(h/4)*128;
        a+=score[i]*load_kv(cache,idx+1024+j);
    }
    if(packed)pack_attention(packed,t,h*128+j,a);
    else out[off+j]=a;
}
extern "C" __global__ void attend(const float*q,const float*cache,const int*meta,float*out){
    direct(q,cache,meta,out,nullptr,0);
}
extern "C" __global__ void direct_input(const float*q,const float*cache,const int*meta,InputTile*out,int batch){
    direct(q,cache,meta,nullptr,out,batch);
}
extern "C" __global__ void direct_half(const float*q,const unsigned short*cache,const int*meta,InputTile*out,int batch){
    direct(q,cache,meta,nullptr,out,batch);
}
extern "C" __global__ void direct_int8(const float*q,const KvInt8*cache,const int*meta,InputTile*out,int batch){
    direct(q,cache,meta,nullptr,out,batch);
}
struct Winner {float value;int id;};
__device__ __forceinline__ Winner choose(Winner a,Winner b){
    return b.value>a.value || (b.value==a.value && b.id<a.id) ? b:a;
}
__device__ __forceinline__ Winner warp_best(Winner a){
    for(int k=16;k;k>>=1){
        float v=__shfl_down_sync(0xffffffff,a.value,k);
        int id=__shfl_down_sync(0xffffffff,a.id,k);
        a=choose(a,{v,id});
    }
    return a;
}
__device__ __forceinline__ Winner block_best(Winner a){
    __shared__ Winner scratch[8];
    int j=threadIdx.x;
    a=warp_best(a);
    if(!(j&31))scratch[j>>5]=a;
    __syncthreads();
    if(j<32)a=warp_best(j<blockDim.x/32?scratch[j]:Winner{-3.402823e38f,151645});
    return a;
}
extern "C" __global__ void top_partial(const float*in,Winner*out,int stride){
    int row=blockIdx.x/128;
    Winner a={-3.402823e38f,151645};
    for(int i=(blockIdx.x%128)*256+threadIdx.x;i<151646;i+=128*256){
        if(i!=151644)a=choose(a,{in[row*stride+i],i});
    }
    a=block_best(a);
    if(!threadIdx.x)out[blockIdx.x]=a;
}
extern "C" __global__ void top(const Winner*in,int*best){
    Winner a=block_best(in[blockIdx.x*blockDim.x+threadIdx.x]);
    if(!threadIdx.x)best[blockIdx.x]=a.id;
}

// Dynamic per-32 activation scales, shared by every output row.
extern "C" __global__ void pack8(const float*x, signed char*q, float*scale) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=x[i], a=fmaxf(fabsf(v),1.e-20f);
    for(int k=16;k;k>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,k));
    float step=a/127.f;
    if(!(i&31))scale[i>>5]=step;
    int iq=__float2int_rz(roundf(v/step));
    q[i]=(signed char)iq;
    for(int k=8;k;k>>=1) iq+=__shfl_xor_sync(0xffffffff,iq,k);
    if(!(i&15)) scale[4096+i/16]=iq;
}
__device__ __forceinline__ float half_at(const unsigned char *b){
    float v;
    asm("cvt.f32.f16 %0, %1;":"=f"(v):"h"(*(const unsigned short*)b));
    return v;
}
__device__ __forceinline__ int read4(const unsigned char *p) {
    // Q6_K has a 210-byte stride and can start at either half of a word.
    const unsigned short* a=(const unsigned short*)p;
    return (int)((unsigned)a[0]|((unsigned)a[1]<<16));
}
__device__ __forceinline__ int dot4(int a,int b){
    int v;
    asm("dp4a.s32.s32 %0, %1, %2, 0;":"=r"(v):"r"(a),"r"(b));
    return v;
}
template<int N, bool six>
__device__ void packed(const unsigned char *w, const int *x,const float*sc, float *out,
                       int cols,int rows,int batch){
    int lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32;
    if(row>=rows)return;
    float sums[N]={};
    const int stride=six?210:144;
    const unsigned char*b=w+row*(cols/256)*stride;
    int start=lane/8;
    // Eight lanes cover one K block. Reduce a full 16-element scale group per lane.
    for(int k=start*256;k<cols;k+=1024){
        const unsigned char* bb=b+(k/256)*stride;
        if(!six){
            int g=(lane%8)/2*2;
            uint4 z=((const uint4*)(bb+16))[lane%8];
            float d=half_at(bb),m=half_at(bb+2);
            #pragma unroll
            for(int j=0;j<2;j++){
                int t=g+j;
                int scale=t<4?bb[4+t]&63:(bb[8+t]&15)|((bb[t]>>6)<<4);
                int bias=t<4?bb[t+8]&63:(bb[8+t]>>4)|((bb[4+t]>>6)<<4);
                const int mask=0x0f0f0f0f;
                int a=(z.x>>(4*j))&mask, a1=(z.y>>(4*j))&mask;
                int a2=(z.z>>(4*j))&mask,a3=(z.w>>(4*j))&mask;
                #pragma unroll
                for(int n=0;n<N;n++)if(n<batch){
                    int i=(n*cols+k)/32+t;
                    int ix=i*2+(lane%2);
                    int4 p=((const int4*)x)[ix];
                    int sum=dot4(a,p.x)+dot4(a1,p.y)+dot4(a2,p.z)+dot4(a3,p.w);
                    sums[n]+=sc[i]*((d*scale)*sum-(m*bias)*sc[4096+ix]);
                }
            }
        }else{
            const unsigned char *b=bb;
            int h=(lane%8)/4,sub=lane%4;
            unsigned low[4],high[4];
            #pragma unroll
            for(int a=0;a<4;a++){
                low[a]=read4(b+h*64+sub*16+a*4);
                high[a]=read4(b+128+h*32+(sub%2)*16+a*4);
            }
            float d=half_at(b+208);
            #pragma unroll
            for(int j=0;j<2;j++){
                int g=h*4+sub/2+j*2;
                int q[4];
                #pragma unroll
                for(int a=0;a<4;a++){
                    unsigned raw=((low[a]>>(4*j))&0x0f0f0f0f)|(((high[a]>>((g%4)*2))&0x03030303)<<4);
                    q[a]=((raw|0x80808080u)-0x20202020u)^0x80808080u;
                }
                float ds=d*(int)(signed char)b[192+g*2+sub%2];
                #pragma unroll
                for(int n=0;n<N;n++)if(n<batch){
                    int i=(n*cols+k)/32+g;
                    int4 p=((const int4*)x)[i*2+sub%2];
                    int sum=dot4(q[0],p.x)+dot4(q[1],p.y)+dot4(q[2],p.z)+dot4(q[3],p.w);
                    sums[n]+=ds*sc[i]*sum;
                }
            }
        }
    }
    #pragma unroll
    for(int n=0;n<N;n++)if(n<batch){
        float y=warp_sum(sums[n]);
        if(lane==0)out[n*rows+row]=y;
    }
}
#define PACKED(name,N,SIX) extern "C" __global__ void name(const unsigned char*w,const int*x,const float*s,float*y,int c,int r,int b){packed<N,SIX>(w,x,s,y,c,r,b);}
PACKED(q4single,1,false)
PACKED(q6single,1,true)
PACKED(q4four,4,false)
PACKED(q6four,4,true)
PACKED(q4many,8,false)
PACKED(q6many,8,true)

// Each tile spans 16 output rows and 32 coefficients. Preserve both GGUF
// scales (two signed groups for Q6, scale and minimum for Q4).
// One superblock stores 8 tensor tiles. Keep the original GGUF multipliers
// and integer scales instead of rounding them to another precision.
// Each lane computes rows r and r+8. Their four 6-bit coefficients
// occupy 24 bits, split into naturally aligned 16- and 8-bit planes.
// This keeps a 16-row tile the exact size of its original GGUF blocks.
struct FourTile {
    uint2 q[8][32];
    ushort4 factor[8];
    unsigned short low[8][8];
    unsigned char high[8][8];
};
__device__ __forceinline__ unsigned scale_pair(const unsigned char*b,int g) {
    unsigned d=g<4?b[4+g]&63:(b[8+g]&15)|((b[g]>>6)<<4);
    unsigned m=g<4?b[8+g]&63:(b[8+g]>>4)|((b[4+g]>>6)<<4);
    return d|(m<<6);
}
struct SixTile {uint2 q[8][32];ushort2 hi[8][32];unsigned short factor[16];char2 scale[8][16];};
static_assert(sizeof(FourTile)==16*144 && sizeof(SixTile)==3360,"weight layout");
extern "C" __global__ void tile_weights(const unsigned char*w,void*dst,int cols,int rows,int six) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=i/64, rg=i%64/4, sub=i%4;
    int row=(tile/(cols/32))*16+rg;
    if(row>=rows)return;
    int g=tile%8;
    const unsigned char*b=w+(row*(cols/256)+(tile%(cols/32))/8)*(six?210:144);
    if(!six){
        FourTile& t=((FourTile*)dst)[tile/8];
        const unsigned char *p=b+16+(g/2)*32+sub*4;
        unsigned lo=(*(const unsigned*)p>>((g%2)*4))&0x0f0f0f0fu;
        unsigned hi=(*(const unsigned*)(p+16)>>((g%2)*4))&0x0f0f0f0fu;
        ((unsigned*)t.q[g])[(i%32)*2+(i%64)/32]=lo|(hi<<4);
        if(!sub && rg<8){
            const unsigned char* other=b+8*(cols/256)*144;
            unsigned pair=scale_pair(b,g)|(scale_pair(other,g)<<12);
            t.low[g][rg]=(unsigned short)pair;
            t.high[g][rg]=(unsigned char)(pair>>16);
            if(!g){
                ushort2 x=*(const ushort2*)b,y=*(const ushort2*)other;
                t.factor[rg]=make_ushort4(x.x,x.y,y.x,y.y);
            }
        }
    }else{
        SixTile& t=((SixTile*)dst)[tile/8];
        unsigned nib=0,bits=0;
        for(int j=0;j<2;j++){
            int k=sub*4+j*16;
            unsigned low=read4(b+(g/4)*64+(g%2)*32+k);
            unsigned high=read4(b+128+(g/4)*32+k);
            nib|=((low>>(4*((g/2)%2)))&0x0f0f0f0fu)<<(4*j);
            unsigned z=(high>>((g%4)*2))&0x03030303;
            bits|=((z*0x01041040u)>>24)<<(8*j);
        }
        ((unsigned*)t.q[g])[(i%32)*2+(i%64)/32]=nib;((unsigned short*)t.hi[g])[(i%32)*2+(i%64)/32]=bits;
        if(!sub){
            if(!g)t.factor[rg]=*(const unsigned short*)(b+208);
            t.scale[g][rg]=make_char2((signed char)b[192+2*g],(signed char)b[193+2*g]);
        }
    }
}
__device__ __forceinline__ float f16(unsigned short d){
    float y;asm("cvt.f32.f16 %0, %1;":"=f"(y):"h"(d));return y;
}
__device__ __forceinline__ int signed6(unsigned q,unsigned h){
    h&=255;
    unsigned pair=(h|(h<<12))&0x000f000fu;
    unsigned hi=(pair|(pair<<6))&0x03030303u;
    unsigned raw=(q&0x0f0f0f0fu)|(hi<<4);
    return ((raw|0x80808080u)-0x20202020u)^0x80808080u;
}
// The tied output matrix already contains every Q6 token row. Use the same
// four-element unpacking as the projection kernel to preserve signed values.
extern "C" __global__ void embed_six(const SixTile*weights,const unsigned*ids,float*out){
    int j=threadIdx.x, token=blockIdx.x/10;
    unsigned id=ids[token];
    const SixTile& t=weights[(id/16)*10+blockIdx.x%10];
    int rg=id%16,g=j/32,lane=(rg%8)*4+(j%16)/4;
    uint2 q=t.q[g][lane];ushort2 hi=t.hi[g][lane];
    unsigned low=rg<8?q.x:q.y, high=rg<8?hi.x:hi.y;
    int packed=signed6(low>>((j&16)?4:0),high>>((j&16)?8:0));
    char2 scale=t.scale[g][rg];
    float d=f16(t.factor[rg])*float((j&16)?scale.y:scale.x);
    out[blockIdx.x*256+j]=d*float((signed char)(packed>>(8*(j%4))));
}
extern "C" __global__ void tile_input(const float*x,InputTile*out,int cols,int batch,const float* up){
    int lane=threadIdx.x%32, r=threadIdx.x/32;
    int pos=(blockIdx.x/(cols/32))*8+r;
    int k=blockIdx.x%(cols/32);
    int i=pos*cols+k*32+lane;
    float v=pos<batch?x[i]:0.f;
    if(up && pos<batch)v=v/(1.f+expf(-v))*up[i];
    pack_group(out[blockIdx.x],r,lane,v);
}
// One block owns the residual for one token. Its eight warps write the
// same group-major tiles as tile_input, including the padded columns.
template<bool CONVERT>
__device__ __forceinline__ void pack_rms(float*x,InputTile*out,const float*scale,const float*res,int batch,int fmt){
    int token=blockIdx.x,t=threadIdx.x,b=token*2560;
    float r=0.f;
    if(token<batch){
        float sum=0.f;
        for(int j=t;j<2560;j+=256){
            float a=x[b+j]+(res?res[b+j]:0.f);x[b+j]=a;sum+=a*a;
        }
        r=rsqrtf(block_sum(sum)/2560.f+1.e-6f);
    }
    for(int j=t;j<2560;j+=256){
        float v=token<batch?x[b+j]*r*scale[j]:0.f;
        if(CONVERT)store_group((Byte*)out+((b+j)/32)*group_bytes(fmt),fmt,t%32,v);
        else pack_group(out[(token/8)*80+j/32],token%8,t%32,v);
    }
}
extern "C" __global__ void rms_input(float*x,InputTile*out,const float*scale,const float*res,int batch){
    pack_rms<false>(x,out,scale,res,batch,-1);
}
extern "C" __global__ void converted_norm(float*x,InputTile*out,const float*scale,const float*res,int batch,int fmt){
    pack_rms<true>(x,out,scale,res,batch,fmt);
}
__device__ __forceinline__ int4 dot16(int a,int b,int c){
    int4 z;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
        :"=r"(z.x),"=r"(z.y),"=r"(z.z),"=r"(z.w):"r"(a),"r"(b),"r"(c));
    return z;
}
// Pin the operation order for both output columns. Otherwise the compiler
// can contract alternating columns of the same input differently.
__device__ __forceinline__ float affine(int dot, float2 scale, float sum) {
    return __fmaf_rn(float(dot),scale.x,__fmul_rn(sum,scale.y));
}
// Q4 shares a scale across 32 values. One integer MMA gives the exact
// combined dot before converting to float. Q6 has separate 16-value scales.
__device__ __forceinline__ int4 dot32(int a,int b,int c,int d,int x,int y){
    int4 z;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        :"=r"(z.x),"=r"(z.y),"=r"(z.z),"=r"(z.w):"r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
    return z;
}
// Each lane owns two logits eight rows apart. The four lane residues
// are different token pairs, so reduce only across offsets 16, 8 and 4.
__device__ __forceinline__ Winner column_winner(float x,float y,int id){
    Winner a={-3.402823e38f,151645};
    if(id!=151644 && id<151646)a=choose(a,{x,id});
    int other=id+8;
    if(other!=151644 && other<151646)a=choose(a,{y,other});
    #pragma unroll
    for(int k=16;k>=4;k>>=1){
        float v=__shfl_down_sync(0xffffffff,a.value,k);
        int i=__shfl_down_sync(0xffffffff,a.id,k);
        a=choose(a,{v,i});
    }
    return a;
}
extern "C" __global__ void compact_partial(const Winner*in,Winner*out,int tiles){
    int token=blockIdx.x/32, i=(blockIdx.x%32)*blockDim.x+threadIdx.x;
    Winner a={-3.402823e38f,151645};
    for(;i<tiles;i+=32*blockDim.x)a=choose(a,in[token*tiles+i]);
    a=block_best(a);
    if(!threadIdx.x)out[blockIdx.x]=a;
}
template<bool SIX,int N,int WARPS,bool COMPACT=false,bool PAIRED=false,int UNROLL=(N==1 && SIX ? 2 : 1)>
__device__ void tiled(const void* weights,const InputTile* input,float*out,int cols,int rows,int batch,int first=0){
    int lane=threadIdx.x%32, warp=threadIdx.x/32, r=lane/4, p=(lane%4)*2;
    // One input tile needs only a row index. A joined QKV launch
    // can start each matrix at a different block without moving weights.
    int row=N==1 ? int(blockIdx.x)-first : blockIdx.x%(rows/16);
    int group=N==1 ? 0 : blockIdx.x/(rows/16)*N;
    // A 129..192-position prefill uses two groups per output row tile.
    // Keep the two consumers of the same weights adjacent in the grid.
    // The fixed-width diagnostic kernels may have more than two groups.
    if(PAIRED){
        row=blockIdx.x/2;
        group=(blockIdx.x%2)*N;
    }
    float4 sums[N]={};
    // Each matrix has a multiple of 256 input channels. With eight
    // warps, warp w visits group w of each consecutive superblock.
    static_assert(WARPS==8,"one warp per 32-value group");
    #pragma unroll UNROLL
    for(int i=warp;i<cols/32;i+=WARPS){
        int k=row*(cols/32)+i;
        int tile=N==1 ? row*(cols>>8)+(i>>3) : k/8;
        int g=N==1 ? warp : k%8;
        int a,b,c,d;
        float2 u,v;
        if(SIX){
            const SixTile&t=((const SixTile*)weights)[tile];
            uint2 data=N==1 ? __ldcs(t.q[g]+lane) : t.q[g][lane];
            unsigned x=data.x,y=data.y;
            ushort2 upper=N==1 ? __ldcs(t.hi[g]+lane) : t.hi[g][lane];
            unsigned hx=upper.x,hy=upper.y;
            a=signed6(x,hx);b=signed6(y,hy);c=signed6(x>>4,hx>>8);d=signed6(y>>4,hy>>8);
            float sx=f16(t.factor[r]),sy=f16(t.factor[r+8]);
            char2 dx=t.scale[g][r],dy=t.scale[g][r+8];
            u=make_float2(sx*dx.x,sx*dx.y);v=make_float2(sy*dy.x,sy*dy.y);
        }else{
            const FourTile&t=((const FourTile*)weights)[tile];
            uint2 data=N==1 ? __ldcs(t.q[g]+lane) : t.q[g][lane];
            unsigned x=data.x,y=data.y,mask=0x0f0f0f0f;
            a=x&mask;b=y&mask;c=(x>>4)&mask;d=(y>>4)&mask;
            ushort4 f=t.factor[r];
            unsigned pair=t.low[g][r]|((unsigned)t.high[g][r]<<16);
            u=make_float2(f16(f.x)*(pair&63),-f16(f.y)*((pair>>6)&63));
            v=make_float2(f16(f.z)*((pair>>12)&63),-f16(f.w)*(pair>>18));
        }
        #pragma unroll
        for(int j=0;j<N;j++){
            const InputTile& x=input[(group+j)*(cols/32)+i];
            const float4 pair=reinterpret_cast<const float4*>(x.scale)[p/2];
            float2 m=make_float2(pair.x,pair.y),n=make_float2(pair.z,pair.w);
            float4& s=sums[j];
            if(SIX){
                int4 lo=dot16(a,b,x.q[lane].x),hi=dot16(c,d,x.q[lane].y);
                s.x+=m.x*(lo.x*u.x+hi.x*u.y);
                s.y+=n.x*(lo.y*u.x+hi.y*u.y);
                s.z+=m.x*(lo.z*v.x+hi.z*v.y);
                s.w+=n.x*(lo.w*v.x+hi.w*v.y);
            }else{
                int4 z=dot32(a,b,c,d,x.q[lane].x,x.q[lane].y);
                s.x+=m.x*affine(z.x,u,m.y);
                s.y+=n.x*affine(z.y,u,n.y);
                s.z+=m.x*affine(z.z,v,m.y);
                s.w+=n.x*affine(z.w,v,n.y);
            }
        }
    }
    // Keep each packed weight in registers across all column groups.
    // Reduce wide tiles in two waves so shared memory stays at most 32 KiB.
    constexpr int STEP=N>WARPS ? N/2 : N;
    static_assert(STEP<=WARPS && N%STEP==0,"partial rows");
    __shared__ float4 partial[STEP][WARPS][32];
    #pragma unroll
    for(int base=0;base<N;base+=STEP){
        if(base)__syncthreads();
        #pragma unroll
        for(int j=0;j<STEP;j++)partial[j][warp][lane]=sums[base+j];
        __syncthreads();
        if(warp<STEP){
            float4 s=partial[warp][0][lane];
            #pragma unroll
            for(int i=1;i<WARPS;i++){
                float4 b=partial[warp][i][lane];
                s.x+=b.x;s.y+=b.y;s.z+=b.z;s.w+=b.w;
            }
            int token=(group+base+warp)*8+p;
            if(COMPACT){
                Winner a=column_winner(s.x,s.z,row*16+r);
                Winner b=column_winner(s.y,s.w,row*16+r);
                Winner* winners=(Winner*)out;
                if(!r && token<batch)winners[token*(rows/16)+row]=a;
                if(!r && token+1<batch)winners[(token+1)*(rows/16)+row]=b;
            }else{
                int o=token*rows+row*16+r;
                if(token<batch){out[o]=s.x;out[o+8]=s.z;}
                if(token+1<batch){out[o+rows]=s.y;out[o+rows+8]=s.w;}
            }
        }
    }
}
// Each block computes 16 rows. Schedule V first (it can be Q6_K), then
// the 4096 Q rows and the 1024 K rows. All three read the same activation
// tile. Only the packed integer weights get streaming cache hints.
extern "C" __global__ void qkv8(const void*q,const void*k,const void*v,const InputTile*x,
                                float*oq,float*ok,float*ov,int kind,int batch){
    int id=blockIdx.x;
    if(id<64 && kind==14){
        tiled<true,1,8,false,false,1>(v,x,ov,2560,1024,batch);
    }else{
        bool value=id<64, key=id>=320;
        tiled<false,1,8>(value?v:key?k:q,x,value?ov:key?ok:oq,2560,
                         value||key?1024:4096,batch,value?0:key?320:64);
    }
}
#define TILES(NAME,SIX,N,W) extern "C" __global__ void NAME(const void* w,const InputTile* x,float* o,int c,int r,int b){tiled<SIX,N,W>(w,x,o,c,r,b);}
TILES(four8,false,1,8)
TILES(six8,true,1,8)
TILES(four16,false,2,8)
TILES(six16,true,2,8)
TILES(four32,false,4,8)
TILES(six32,true,4,8)
TILES(four48,false,6,8)
TILES(six48,true,6,8)
TILES(four64,false,8,8)
TILES(six64,true,8,8)
TILES(four40,false,5,8)
TILES(six40,true,5,8)
TILES(four80,false,10,8)
// Bound register use for the unrolled wide variants without spilling
// their live accumulators into local memory.
#define WIDE(NAME,SIX,N) extern "C" __global__ void __launch_bounds__(256,2) NAME(const void* w,const InputTile* x,float* o,int c,int r,int b){tiled<SIX,N,8>(w,x,o,c,r,b);}
WIDE(six80,true,10)
WIDE(four96,false,12)
WIDE(six96,true,12)
WIDE(four128,false,16)
WIDE(six128,true,16)
// Specialize the paired traversal so single-tile decode pays no extra
// indexing cost or register pressure.
#define PAIR_TILE(NAME,SIX,N) extern "C" __global__ void __launch_bounds__(256,2) NAME(const void* w,const InputTile* x,float* o,int c,int r,int b){tiled<SIX,N,8,false,true>(w,x,o,c,r,b);}
PAIR_TILE(four_pair80,false,10)
PAIR_TILE(six_pair80,true,10)
PAIR_TILE(four_pair96,false,12)
PAIR_TILE(six_pair96,true,12)

#define HEAD(NAME,N) extern "C" __global__ void __launch_bounds__(256,2) NAME(const void*w,const InputTile*x,float*o,int batch){tiled<true,N,8,true>(w,x,o,2560,151648,batch);}
HEAD(head8,1)
HEAD(head16,2)
HEAD(head32,4)
HEAD(head40,5)
HEAD(head48,6)
HEAD(head64,8)
HEAD(head80,10)
HEAD(head96,12)
HEAD(head128,16)

// Match shared::head_activation, including its ordered sum and rounding.
// Only selected rows are normalized, then converted to the shared 13-bit
// activation representation before the per-32 tensor input pack.
template<bool PACK, bool AVX2=false>
__device__ __forceinline__ void normalize_head(const float* hidden,const unsigned* indices,
                                   const float* scales,float* out,InputTile* packed,int count){
    int token=blockIdx.x;
    if(PACK && token>=count){
        for(int i=threadIdx.x;i<2560;i+=256)
            pack_group(packed[(token/8)*80+i/32],token%8,i%32,0.f);
        return;
    }
    __shared__ float row[2560],r,peak[8];
    int j=threadIdx.x;
    const float* x=hidden+indices[blockIdx.x]*2560;
    for(int i=j;i<2560;i+=256)row[i]=x[i];
    __syncthreads();
    // Packed previously used shared::norm on the host. Its AVX2 version
    // has 16 independent sums and reduces in the order 8,4,2,1.
    __shared__ float partial[16];
    if(AVX2){
        if(j<16){
            float v=0;
            for(int i=j;i<2560;i+=16)v=__fadd_rn(v,__fmul_rn(row[i],row[i]));
            partial[j]=v;
        }
        __syncthreads();
    }
    if(!j){
        float sum=0;
        if(AVX2){
            for(int stride=8;stride;stride>>=1)
                for(int i=0;i<stride;i++)partial[i]=__fadd_rn(partial[i],partial[i+stride]);
            sum=partial[0];
        }else{
            for(int i=0;i<2560;i++)sum=__fadd_rn(sum,__fmul_rn(row[i],row[i]));
        }
        float a=__fadd_rn(__fdiv_rn(sum,2560.f),1.e-6f);
        float inv=__uint_as_float(0x5f3759dfu-(__float_as_uint(a)>>1));
        for(int k=0;k<3;k++){
            float term=__fmul_rn(__fmul_rn(0.5f*a,inv),inv);
            inv=__fmul_rn(inv,__fsub_rn(1.5f,term));
        }
        r=inv;
    }
    __syncthreads();
    float m=1.e-16f;
    for(int i=j;i<2560;i+=256){
        float v=__fmul_rn(row[i],__fmul_rn(r,scales[i]));
        row[i]=v;
        m=fmaxf(m,fabsf(v));
    }
    for(int k=16;k;k>>=1)m=fmaxf(m,__shfl_down_sync(0xffffffff,m,k));
    if(!(j&31))peak[j/32]=m;
    __syncthreads();
    if(j<32){
        m=j<8?peak[j]:1.e-16f;
        for(int k=16;k;k>>=1)m=fmaxf(m,__shfl_down_sync(0xffffffff,m,k));
        if(!j)peak[0]=m;
    }
    __syncthreads();
    float step=__fdiv_rn(peak[0],8191.f), scale=__fdiv_rn(8191.f,peak[0]);
    for(int i=j;i<2560;i+=256){
        float a=__fmul_rn(row[i],scale);
        int q=__float2int_rz(__fadd_rn(a,a>=0.f?0.5f:-0.5f));
        float rounded=__fmul_rn(float(q),step);
        if(PACK)pack_group(packed[(token/8)*80+i/32],token%8,i%32,rounded);
        else out[token*2560+i]=rounded;
    }
}
extern "C" __global__ void prepare_heads_avx2(const float* hidden,const unsigned* indices,
                                             const float* scales,float* out){
    normalize_head<false,true>(hidden,indices,scales,out,nullptr,0);
}
extern "C" __global__ void prepare_heads(const float* hidden,const unsigned* indices,
                                        const float* scales,float* out){
    normalize_head<false>(hidden,indices,scales,out,nullptr,0);
}
extern "C" __global__ void head_input(const float* hidden,const unsigned* indices,
                                     const float* scales,InputTile* dst,int count){
    normalize_head<true>(hidden,indices,scales,nullptr,dst,count);
}

// Convert selected transformer blocks directly from GGUF to the requested
// physical format. Each warp writes exactly one group, without a second copy.
extern "C" __global__ void convert_matrix(const Byte*src,Byte*dst,int cols,int rows,int six,int fmt){
    int n=blockIdx.x*256+threadIdx.x, i=n%256, g=i/32, lane=i%32;
    if(n>=cols*rows)return;
    const Byte* b=src+(n/256)*(six?210:144);
    float x;
    if(six){
        int lo=(b[(g/4)*64+(g%2)*32+lane]>>(4*((g/2)%2)))&15;
        int hi=(b[128+(g/4)*32+lane]>>((g%4)*2))&3;
        int scale=(signed char)b[192+i/16];
        x=f16(*(const unsigned short*)(b+208))*float(scale*((lo+16*hi)-32));
    }else{
        int d=g<4?b[4+g]&63:(b[8+g]&15)|((b[g]>>6)<<4);
        int m=g<4?b[8+g]&63:(b[8+g]>>4)|((b[4+g]>>6)<<4);
        int q=(b[16+(g/2)*32+lane]>>((g%2)*4))&15;
        x=__fsub_rn(f16(*(const unsigned short*)b)*(d*q),f16(*(const unsigned short*)(b+2))*m);
    }
    store_group(dst+(n/32)*group_bytes(fmt),fmt,lane,x);
}
extern "C" __global__ void convert_input(const float*x,Byte*out,const float*up,int fmt){
    int n=blockIdx.x*256+threadIdx.x;
    float v=x[n];
    if(up)v=v/(1.f+expf(-v))*up[n];
    store_group(out+(n/32)*group_bytes(fmt),fmt,n%32,v);
}
// One warp per output row reuses each weight across eight independent tokens.
// Mixed operands and mini-floats decode to FP32 before multiplication.
extern "C" __global__ void mixed_project(const Byte*w,const Byte*x,float*out,int cols,int rows,int batch,int wf,int af){
    int lane=threadIdx.x%32,row=blockIdx.x%(rows/8)*8+threadIdx.x/32;
    int first=blockIdx.x/(rows/8)*8, groups=cols/32;
    float acc[8]={};
    for(int k=0;k<groups;k++){
        float a=load_group(w+(row*groups+k)*group_bytes(wf),wf,lane);
        #pragma unroll
        for(int j=0;j<8;j++)if(first+j<batch){
            float b=load_group(x+((first+j)*groups+k)*group_bytes(af),af,lane);
            acc[j]=__fmaf_rn(a,b,acc[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++)if(first+j<batch){
        float s=warp_sum(acc[j]);
        if(!lane)out[(first+j)*rows+row]=s;
    }
}
#endif
__device__ __forceinline__ void emit_tile(float4 s,float*out,int rows,int batch,int row,int first){
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,j=lane%4;
        __shared__ float4 partial[8][32];
    partial[warp][lane]=s;
    __syncthreads();
    if(warp)return;
    for(int i=1;i<8;i++){
        float4 v=partial[i][lane];
        s.x+=v.x;s.y+=v.y;s.z+=v.z;s.w+=v.w;
    }
    int token=first+2*j,pos=token*rows+row+r;
    if(token<batch){out[pos]=s.x;out[pos+8]=s.z;}
    if(token+1<batch){out[pos+rows]=s.y;out[pos+rows+8]=s.w;}
}
#ifdef AIOS_FP8_ONLY
// This entry point lives in a separate compute_89 module. Each group uses
// the same scale for 32 E4M3FN values, so scale only after the FP32 dot.
extern "C" __global__ void fp8_project(const unsigned*w,const unsigned*x,float*out,int cols,int rows,int batch){
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,j=lane%4;
    int row=blockIdx.x%(rows/16)*16,first=blockIdx.x/(rows/16)*8;
    float4 s={};
    int groups=cols/32;
    for(int k=warp;k<groups;k+=8){
        const unsigned* a=w+((row+r)*groups+k)*9;
        const unsigned* b=a+8*groups*9;
        unsigned x0=0,x1=0;
        float scale=0.f;
        if(first+r<batch){
            const unsigned* p=x+((first+r)*groups+k)*9;
            x0=p[j];x1=p[j+4];scale=__uint_as_float(p[8]);
        }
        float4 z={};
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
              :"+f"(z.x),"+f"(z.y),"+f"(z.z),"+f"(z.w)
              :"r"(a[j]),"r"(b[j]),"r"(a[j+4]),"r"(b[j+4]),"r"(x0),"r"(x1));
        float u=__uint_as_float(a[8]),v=__uint_as_float(b[8]);
        float m=__shfl_sync(0xffffffff,scale,8*j),n=__shfl_sync(0xffffffff,scale,8*j+4);
        s.x=__fmaf_rn(z.x,u*m,s.x);s.y=__fmaf_rn(z.y,u*n,s.y);
        s.z=__fmaf_rn(z.z,v*m,s.z);s.w=__fmaf_rn(z.w,v*n,s.w);
    }
    emit_tile(s,out,rows,batch,row,first);
}
#else
// E2M1 has half-integer levels. Multiplying the codebook by two gives
// exact signed INT8 inputs. Move the inverse factor into the group step.
__device__ __forceinline__ int integer4(const Byte*p,int f,int word){
    if(f==I8)return ((const int*)p)[word];
    unsigned bits=((const unsigned short*)p)[word],out=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int q=(bits>>(4*j))&15;
        int mag=(0xc8643210u>>((q&7)*4))&15;
        int v=f==I4?(q^8)-8:(q&8?-mag:mag);
        out|=unsigned(v&255)<<(8*j);
    }
    return int(out);
}
__device__ __forceinline__ float adjusted_scale(const Byte*p,int f){
    return *(const float*)(p+group_bytes(f)-4)*(f==F4?0.5f:1.f);
}
extern "C" __global__ void integer_project(const Byte*w,const Byte*x,float*out,int cols,int rows,int batch,int wf,int af){
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,j=lane%4;
    int row=blockIdx.x%(rows/16)*16,first=blockIdx.x/(rows/16)*8;
    float4 s={};
    int groups=cols/32;
    for(int k=warp;k<groups;k+=8){
        const Byte* a=w+((row+r)*groups+k)*group_bytes(wf);
        const Byte* b=a+8*groups*group_bytes(wf);
        int x0=0,x1=0;
        float scale=0.f;
        if(first+r<batch){
            const Byte* p=x+((first+r)*groups+k)*group_bytes(af);
            x0=integer4(p,af,j); x1=integer4(p,af,j+4);
            scale=adjusted_scale(p,af);
        }
        int4 z=dot32(integer4(a,wf,j),integer4(b,wf,j),integer4(a,wf,j+4),integer4(b,wf,j+4),x0,x1);
        float u=adjusted_scale(a,wf),v=adjusted_scale(b,wf);
        float m=__shfl_sync(0xffffffff,scale,8*j),n=__shfl_sync(0xffffffff,scale,8*j+4);
        s.x=__fmaf_rn(float(z.x),u*m,s.x);s.y=__fmaf_rn(float(z.y),u*n,s.y);
        s.z=__fmaf_rn(float(z.z),v*m,s.z);s.w=__fmaf_rn(float(z.w),v*n,s.w);
    }
    emit_tile(s,out,rows,batch,row,first);
}
// Native half and bfloat16 products, with FP32 accumulation. A 16x8 tile
// splits K over eight warps, each consuming one 16-element fragment at a time.
extern "C" __global__ void half_project(const unsigned*w,const unsigned*x,float*out,int cols,int rows,int batch,int fmt){
    int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,j=lane%4;
    int row=blockIdx.x%(rows/16)*16,first=blockIdx.x/(rows/16)*8;
    float4 s={};
    int stride=cols/2;
    for(int k=warp*8+j;k<stride;k+=64){
        const unsigned* a=w+(row+r)*stride+k;
        unsigned a0=a[0],a1=a[8*stride],a2=a[4],a3=a[8*stride+4];
        unsigned b0=0,b1=0;
        if(first+r<batch){
            const unsigned* b=x+(first+r)*stride+k;
            b0=b[0];b1=b[4];
        }
        #define HALF_MMA(T) asm("mma.sync.aligned.m16n8k16.row.col.f32." T "." T ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(s.x),"+f"(s.y),"+f"(s.z),"+f"(s.w) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
        if(fmt==F16){HALF_MMA("f16");}else{HALF_MMA("bf16");}
        #undef HALF_MMA
    }
    emit_tile(s,out,rows,batch,row,first);
}

// Measure one sweep of the packed matrices. Each lane consumes its words,
// and a block checksum keeps the reads observable outside the kernel.
extern "C" __global__ void scan_weights(const uint4* src, unsigned* dst,int n){
    int i=blockIdx.x*2048+threadIdx.x;
    unsigned bits=0;
    #pragma unroll
    for(int j=0;j<8;j++,i+=256)if(i<n){
        uint4 v=src[i];bits^=v.x^v.y^v.z^v.w;
    }
    for(int j=16;j;j>>=1)bits^=__shfl_down_sync(0xffffffff,bits,j);
    if(!(threadIdx.x&31))dst[blockIdx.x*8+threadIdx.x/32]=bits;
}
#endif
