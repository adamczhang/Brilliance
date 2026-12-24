// Exact Q8_0 -> FP32. One wave per output column, sharing the weight across up to four rows.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "history.h"

namespace {
constexpr int K=6144, D=3072, pitch=K/32*34;
__global__ void unpack(const uint8_t* data,float* x,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*K) return;
    auto block=data+(i/32)*34;
    float scale=__half2float(*reinterpret_cast<const __half*>(block));
    x[i]=scale*float(reinterpret_cast<const int8_t*>(block+2)[i%32]);
}
// Match Memory::project's four AVX2 FMA accumulators and final eight-lane sum.
__device__ float finish(float v) {
    v+=__shfl_down(v,8,32);
    v+=__shfl_down(v,16,32);
    float sum=0;
    #pragma unroll
    for(int j=0;j<8;j++) sum+=__shfl(v,j,32);
    return sum;
}
template<int R>
__global__ void key(const __half* w,const float* x,float* out,int n) {
    int lane=threadIdx.x%32, j=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int first=blockIdx.y*R;
    float acc[R]={};
    #pragma unroll 4
    for(int k=lane;k<K;k+=32) {
        float weight=__half2float(w[j*K+k]);
        #pragma unroll
        for(int r=0;r<R;r++) if(R==1 || first+r<n)
            acc[r]=fmaf(weight,x[(first+r)*K+k],acc[r]);
    }
    #pragma unroll
    for(int r=0;r<R;r++) {
        float v=finish(acc[r]);
        if(!lane && first+r<n) out[(first+r)*D+j]=v;
    }
}
// Keep the CPU gate's sequential reduction order. Parallel threads prepare its terms.
__global__ void gate(const uint16_t* trunk,const float* k,const float* gain,
                     const uint8_t* valid,float* factors) {
    int i=blockIdx.x;
    if(!valid[i]) { if(!threadIdx.x) factors[i]=0; return; }
    __shared__ float norm[D],knorm[D],dot[D];
    for(int j=threadIdx.x;j<D;j+=blockDim.x) {
        float v=__uint_as_float(uint32_t(trunk[(3*i+2)*D+j])<<16),a=k[i*D+j];
        norm[j]=v*v; knorm[j]=a*a; dot[j]=v*a*gain[j];
    }
    __syncthreads();
    if(threadIdx.x) return;
    float a=0,b=0,c=0;
    #pragma unroll 16
    for(int j=0;j<D;j++) { a+=norm[j]; b+=knorm[j]; c+=dot[j]; }
    c/=sqrtf(D*(a/D+1.e-5f)*(b/D+1.e-5f));
    float root=copysignf(sqrtf(fmaxf(fabsf(c),1.e-6f)),c);
    factors[i]=isfinite(c) ? .80f*fmaxf(0.f,1.f/(1.f+expf(-root))-.05f) : -1.f;
}
__global__ void value(const __half* w,const float* x,uint16_t* trunk,float* factors) {
    int i=blockIdx.y;
    float f=factors[i];
    if(!(f>0)) return;
    int lane=threadIdx.x%32, j=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    float acc=0;
    #pragma unroll 4
    for(int k=lane;k<K;k+=32) acc=fmaf(__half2float(w[(j+D)*K+k]),x[i*K+k],acc);
    float v=finish(acc);
    if(!lane) {
        auto* dst=trunk+(3*i+2)*D+j;
        float u=__uint_as_float(uint32_t(*dst)<<16)+f*v;
        if(!isfinite(u)) { atomicExch(&factors[i],-1.f); return; }
        uint32_t bits=__float_as_uint(u);
        *dst=uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
    }
}
// One thread a sequence, on every rank, so a checkpoint of any rank holds its own window.
__global__ void window(const int32_t* tok,const int32_t* cu,int32_t* state,const int32_t* slots,
                       const int32_t* accepted,int32_t* past,int n,int pitch,int W,int rows) {
    int s=blockIdx.x*blockDim.x+threadIdx.x;
    if(s>=n) return;
    int slot=slots[s*pitch], a=accepted ? accepted[s] : 0;
    if(slot<0 || slot>=rows || (accepted && a<1)) {
        for(int i=0;i<sand_past;i++) past[s*sand_past+i]=-1;
        return;
    }
    sand_roll(tok,cu[s],cu[s+1],a,state+slot*W,W,past+s*sand_past);
}
}
extern "C" int sand_window_device(const int32_t* tok,const int32_t* cu,int32_t* state,
                                  const int32_t* slots,const int32_t* accepted,int32_t* past,
                                  int n,int pitch,int W,int rows,void* stream) {
    window<<<1,32,0,static_cast<hipStream_t>(stream)>>>(tok,cu,state,slots,accepted,past,n,pitch,W,rows);
    return hipGetLastError()==hipSuccess ? 0 : -1;
}
extern "C" int sand_device(const void* w,const float* gain,const uint8_t* raw,float* x,
                           float* keys,float* factors,uint16_t* streams,int n,void* stream) {
    auto q=static_cast<hipStream_t>(stream);
    auto matrix=static_cast<const __half*>(w);
    unpack<<<n*K/256,256,0,q>>>(raw,x,n);
    if(n==1) key<1><<<D/4,128,0,q>>>(matrix,x,keys,n);
    else key<4><<<dim3(D/4,(n+3)/4),128,0,q>>>(matrix,x,keys,n);
    gate<<<n,256,0,q>>>(streams,keys,gain,raw+n*pitch,factors);
    value<<<dim3(D/4,n),128,0,q>>>(matrix,x,streams,factors);
    return hipGetLastError()==hipSuccess ? 0 : -1;
}
