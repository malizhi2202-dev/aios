#pragma once
// Optional helper for GPU-selected bypass experts, never a model runner.
// AVX-512F + BW and F16C, no external math or inference library.
#include <intrin.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
namespace side {
static bool supported(){
    int r[4]={};
    __cpuid(r,0);if(r[0]<7)return false;
    __cpuidex(r,1,0);
    const unsigned c=(1u<<12)|(1u<<27)|(1u<<28)|(1u<<29);
    if((r[2]&c)!=c||(_xgetbv(0)&0xe6)!=0xe6)return false;
    __cpuidex(r,7,0);
    const unsigned b=(1u<<5)|(1u<<16)|(1u<<30);
    return (r[1]&b)==b;
}
struct alignas(64) Rounding {
    struct Entry{uint32_t key,value;};
    Entry values[65536]{};
    float exp32(float x)const{
        uint32_t code;memcpy(&code,&x,4);
        const auto index=(code*2654435761u)>>16;
        for(unsigned t=0;t<64;t++){
            auto e=values[(index+t)&65535u];
            if(!e.key)break;
            if(e.key==code){float y;memcpy(&y,&e.value,4);return y;}
        }
        if(x< -103.97f)return 0;
        if(x>88.72283f)return INFINITY;
        const int m=_mm_cvtss_si32(_mm_set_ss(x*1.44269504f));
        const double z=double(x)-double(m)*0.69314718055994530942;
        double v=1;
        for(int k=15;k>0;k--)v=1.0+v*z*(1.0/double(k));
        uint64_t bits=uint64_t(m+1023)<<52;
        double s;memcpy(&s,&bits,8);
        return float(v*s);
    }
};
static float reciprocal(float x){
    const float r=1.0f/x;
    return float(double(r)*(2.0-double(x)*double(r)));
}
static_assert(sizeof(float)==4&&sizeof(uint32_t)==4);
template<unsigned blocks> struct alignas(64) Input {
    int16_t value[blocks*32];
    float scale[blocks];
};
static_assert(sizeof(Input<64>)==4352&&sizeof(Input<16>)==1088);

// Keep 16 independent per-row accumulators, as in the HLSL kernel.
// Each register covers rows 0..7 or 8..15 and two neighboring dot pairs.
template<int column>
static __forceinline void accumulate(const uint8_t* w,const int16_t* x,__m512 s0,__m512 s1,__m512& lo,__m512& hi){
    const auto bytes=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(w+32*column)));
    const auto n=_mm512_set1_epi16(8);
    auto left=_mm512_sub_epi16(_mm512_and_si512(bytes,_mm512_set1_epi16(15)),n);
    auto right=_mm512_sub_epi16(_mm512_srli_epi16(bytes,4),n);
    int64_t input;memcpy(&input,x+4*column,8);
    auto q=_mm512_set1_epi64(input);
    lo=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(left,q)),s0,lo);
    hi=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(right,q)),s1,hi);
}
static __forceinline __m512 reduce(const __m512* a){
    const auto s0=_mm512_add_ps(a[0],a[4]),s1=_mm512_add_ps(a[1],a[5]);
    const auto s2=_mm512_add_ps(a[2],a[6]),s3=_mm512_add_ps(a[3],a[7]);
    return _mm512_add_ps(_mm512_add_ps(s0,s2),_mm512_add_ps(s1,s3));
}
template<unsigned blocks,unsigned rows>
__declspec(noinline) void project(const uint8_t* w,const Input<blocks>& data,float* y){
    static_assert(rows%16==0);
    const auto a=_mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
    const auto b=_mm512_add_epi32(a,_mm512_set1_epi32(8));
    const auto even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    const auto odd=_mm512_add_epi32(even,_mm512_set1_epi32(1));
    for(unsigned i=0;i<rows;i+=16){
        __m512 lo[8]{},hi[8]{};
        for(unsigned j=0;j<blocks;j++,w+=288){
            const auto s=_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w)),_mm512_set1_ps(data.scale[j]));
            const auto s0=_mm512_permutexvar_ps(a,s),s1=_mm512_permutexvar_ps(b,s);
            const auto x=data.value+j*32;
#define ADD_PAIR(k) accumulate<k>(w+32,x,s0,s1,lo[k],hi[k])
            ADD_PAIR(0);ADD_PAIR(1);ADD_PAIR(2);ADD_PAIR(3);
            ADD_PAIR(4);ADD_PAIR(5);ADD_PAIR(6);ADD_PAIR(7);
#undef ADD_PAIR
        }
        const auto l=reduce(lo),h=reduce(hi);
        const auto v=_mm512_add_ps(_mm512_permutex2var_ps(l,even,h),_mm512_permutex2var_ps(l,odd,h));
        _mm512_storeu_ps(y+i,v);
    }
}
static void middle(const Rounding& r,const float* gate,Input<16>& out){
    for(int b=0;b<16;++b){
        float peak=0,v[32];
        for(int k=0;k<32;++k){
            float x=gate[b*32+k];
            float f=x< -88.72283f?0:reciprocal(1.0f+r.exp32(-x));
            v[k]=(x*f)*gate[b*32+k+512];
            peak=std::max(peak,std::abs(v[k]));
        }
        float s=peak*(1.0f/32767.0f);
        float inv=s>0?reciprocal(s):0;
        out.scale[b]=s;
        for(int k=0;k<32;++k)
            out.value[b*32+k]=int16_t(_mm_cvtss_si32(_mm_set_ss(std::clamp(v[k]*inv,-32767.0f,32767.0f))));
    }
}
static void expert(const Rounding& r,const uint8_t* gate,const uint8_t* down,const Input<64>& x,float* y){
    alignas(64) float up[1024];
    Input<16> packed;
    project<64,1024>(gate,x,up);
    middle(r,up,packed);
    project<16,2048>(down,packed,y);
}
} // namespace side
