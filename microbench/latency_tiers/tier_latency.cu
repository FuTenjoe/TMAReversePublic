// tier_latency.cu - sample the probe latency of the three descriptor-cache tiers.
// Same primitive as the capacity scan: invalidate -> fill N -> time a probe of
// desc[0]. Three regimes selected purely by N (stride fixed at 128 B):
//   N<=8    -> desc[0] still in the 8-entry per-SM L0  -> L0 hit
//   8<N<=1024 -> desc[0] pushed out of L0 but in per-GPC L1 -> L1 hit
//   N>1024  -> desc[0] evicted from both -> memory      -> miss
// Emits one CSV row per sample: tier,N,lat
// build: nvcc -arch=sm_90 -O2 -o ../bin/tier_latency tier_latency.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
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
  const int SAMPLES=(argc>1)?atoi(argv[1]):400;
  const long STRIDE=128; const int MAXINV=1200;
  uint32_t* d_data; uint8_t* d_desc; uint64_t* d_out;
  CUDA_CHECK(cudaMalloc(&d_data,4096)); CUDA_CHECK(cudaMemset(d_data,0xAB,4096));
  CUDA_CHECK(cudaMalloc(&d_desc,(size_t)MAXINV*STRIDE+4096)); CUDA_CHECK(cudaMemset(d_desc,0,(size_t)MAXINV*STRIDE+4096));
  CUDA_CHECK(cudaMalloc(&d_out,8));
  for(int i=0;i<MAXINV;i++) encode_at(d_data, d_desc+(size_t)i*STRIDE);
  struct { const char* tier; int N; } cfg[]={{"L0",4},{"L1",64},{"miss",1100}};
  printf("tier,N,lat\n");
  for(auto& c: cfg){
    for(int s=0;s<SAMPLES;s++){
      probe<<<1,32,SMEM_SIZE>>>(d_desc,STRIDE,c.N,MAXINV,d_out);
      CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
      uint64_t o; CUDA_CHECK(cudaMemcpy(&o,d_out,8,cudaMemcpyDeviceToHost));
      printf("%s,%d,%lu\n",c.tier,c.N,(unsigned long)o);
    }
    fprintf(stderr,"%s (N=%d) done\n",c.tier,c.N);
  }
  return 0;
}
