// l0_probe.cu - is the per-SM L0 fully-associative (8 entries), or does it also
// have an address-indexed set/bank structure like L1 ([11:7]/[13:12])?
//
// Test: fill N distinct descriptors in order, probe the OLDEST (desc[0]).
//   lat ~368 -> desc[0] still in L0 ; lat ~406 -> spilled to L1 ; ~639 -> memory.
// The L0 residency boundary = largest N with a ~368 probe. We sweep N=1..16 for
// several strides. Crucially some strides move ONLY tag bits so every descriptor
// lands in the SAME L1 set/bank:
//   s=2^7  spreads across all 32 sets (set index += 1 each step)
//   s=2^14 keeps set[11:7]=0 and bank[13:12]=0, varies only tag  -> same set&bank
//   s=2^17 idem (pure tag bit)
// If L0 is fully-associative the boundary is 8 for EVERY stride. If L0 is
// set-associative the same-set strides collapse the boundary to the ways/set.
// Emits CSV: stride,N,lat
// build: nvcc -arch=sm_90 -O2 -o ../bin/l0_probe l0_probe.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#define CUDA_CHECK(c) do{cudaError_t e=(c); if(e){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CU_CHECK(c) do{CUresult r=(c); if(r){const char*m; cuGetErrorString(r,&m); fprintf(stderr,"CU %s:%d %s\n",__FILE__,__LINE__,m?m:"?");exit(1);}}while(0)
static constexpr int TILE_ELEMS=32, TILE_BYTES=128, SMEM_SIZE=256;
__device__ __forceinline__ uint64_t clk64(){uint64_t t; asm volatile("mov.u64 %0,%%clock64;":"=l"(t)); return t;}
__device__ __forceinline__ void invd(const void* p){ asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0],128;"::"l"(p):"memory"); }
__device__ __forceinline__ void do_tma(const void* d,uint64_t* mb,void* buf){
  uint32_t ma=(uint32_t)__cvta_generic_to_shared(mb), da=(uint32_t)__cvta_generic_to_shared(buf);
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(ma),"r"(1));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(ma),"r"(TILE_BYTES));
  asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%3}],[%2];"
    ::"r"(da),"l"(d),"r"(ma),"r"(0));
  asm volatile("{.reg .pred P; LP: mbarrier.try_wait.parity.shared::cta.b64 P,[%0],%1; @P bra DN; bra LP; DN:}"::"r"(ma),"r"(0));
}
__device__ __forceinline__ const void* at(const void* b,long o){ return (const uint8_t*)b+o; }
__global__ void probe(const void* base,long stride,int N,int MAXINV,uint64_t* out){
  extern __shared__ uint8_t smem[]; if(threadIdx.x) return;
  uint64_t* mb=(uint64_t*)smem; void* buf=smem+128;
  for(int i=0;i<MAXINV;i++) invd(at(base,(long)i*stride));
  asm volatile("fence.sc.gpu;":::"memory");
  for(int i=0;i<N;i++) do_tma(at(base,(long)i*stride),mb,buf);
  uint64_t t0=clk64(); do_tma(at(base,0),mb,buf); *out=clk64()-t0;
}
static void encode_at(uint32_t* d_data,uint8_t* d_desc_off){
  CUtensorMap h; memset(&h,0,sizeof(h));
  uint64_t gd[1]={TILE_ELEMS},gs[1]={0}; uint32_t bd[1]={TILE_ELEMS},es[1]={1};
  CU_CHECK(cuTensorMapEncodeTiled(&h,CU_TENSOR_MAP_DATA_TYPE_UINT32,1,d_data,gd,gs,bd,es,
    CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  CUDA_CHECK(cudaMemcpy(d_desc_off,&h,sizeof(h),cudaMemcpyHostToDevice));
}
int main(int argc,char**argv){
  CUDA_CHECK(cudaSetDevice(0)); CU_CHECK(cuInit(0));
  const int SAMPLES=(argc>1)?atoi(argv[1]):21;
  const int NMAX=16, MAXINV=20;
  long strides[]={128,256,512,1024,4096,16384,65536,131072};   // last three: same-set (tag-only)
  const int NS=sizeof(strides)/sizeof(strides[0]);
  long maxstride=strides[NS-1];
  size_t ARENA=(size_t)maxstride*MAXINV+4096;
  uint32_t* d_data; uint8_t* d_desc; uint64_t* d_out;
  CUDA_CHECK(cudaMalloc(&d_data,4096)); CUDA_CHECK(cudaMemset(d_data,0xAB,4096));
  CUDA_CHECK(cudaMalloc(&d_desc,ARENA)); CUDA_CHECK(cudaMemset(d_desc,0,ARENA));
  CUDA_CHECK(cudaMalloc(&d_out,8));
  printf("stride,N,lat\n");
  for(int si=0; si<NS; si++){
    long s=strides[si];
    for(int i=0;i<MAXINV;i++) encode_at(d_data, d_desc+(size_t)i*s);
    for(int N=1;N<=NMAX;N++){
      std::vector<uint64_t> v;
      for(int r=0;r<SAMPLES;r++){
        probe<<<1,32,SMEM_SIZE>>>(d_desc,s,N,MAXINV,d_out);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t o; CUDA_CHECK(cudaMemcpy(&o,d_out,8,cudaMemcpyDeviceToHost)); v.push_back(o);
      }
      std::sort(v.begin(),v.end());
      printf("%ld,%d,%lu\n",s,N,(unsigned long)v[v.size()/2]);
    }
    fprintf(stderr,"stride %ld done\n",s);
  }
  return 0;
}
