// tag_probe.cu
// Which address bits are in the tag (within a bank)?
// A and B = A XOR 2^b share set+bank for b>=14 (2^b doesn't touch bit[13:7]).
// Load A, then probe B:
//   B HIT  -> A,B alias (same tag) -> bit b NOT in tag
//   B MISS -> distinct lines       -> bit b IS  in tag
// Reliable within a 2MB page (bit14..20, VA low bits == PA low bits); bit21+ cross
// pages so VA->PA may be non-linear (flagged in output).
//
// build: nvcc -arch=sm_90 -O2 -o ../bin/tag_probe tag_probe.cu -lcuda

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>

#define CUDA_CHECK(c) do{ cudaError_t e=(c); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
#define CU_CHECK(c) do{ CUresult r=(c); if(r!=CUDA_SUCCESS){ const char* m=nullptr; \
  cuGetErrorString(r,&m); fprintf(stderr,"CU %s:%d %s\n",__FILE__,__LINE__,m?m:"?"); exit(1);} }while(0)

static constexpr int TILE_ELEMS=32, TILE_BYTES=128, SMEM_SIZE=256, HIT=500;

__device__ __forceinline__ uint64_t clk64(){ uint64_t t; asm volatile("mov.u64 %0,%%clock64;":"=l"(t)); return t; }
__device__ __forceinline__ void invd(const void* p){
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0],128;"::"l"(p):"memory"); }
__device__ __forceinline__ void do_tma(const void* d, uint64_t* mbar, void* buf){
  uint32_t ma=(uint32_t)__cvta_generic_to_shared(mbar), da=(uint32_t)__cvta_generic_to_shared(buf);
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(ma),"r"(1));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(ma),"r"(TILE_BYTES));
  asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes"
    " [%0],[%1,{%3}],[%2];"::"r"(da),"l"(d),"r"(ma),"r"(0));
  asm volatile("{.reg .pred P; LP: mbarrier.try_wait.parity.shared::cta.b64 P,[%0],%1;"
    "@P bra DN; bra LP; DN:}"::"r"(ma),"r"(0));
}

// load A (at base+offA), then time-probe B (at base+offB)
__global__ void tp(const void* base, long offA, long offB, uint64_t* out){
  extern __shared__ uint8_t smem[]; if(threadIdx.x) return;
  uint64_t* mbar=(uint64_t*)smem; void* buf=smem+128;
  invd((const uint8_t*)base+offA); invd((const uint8_t*)base+offB);
  asm volatile("fence.sc.gpu;":::"memory");
  do_tma((const uint8_t*)base+offA, mbar, buf);
  uint64_t t0=clk64(); do_tma((const uint8_t*)base+offB, mbar, buf); *out=clk64()-t0;
}

static uint8_t* g_desc; static uint32_t* g_data; static uint64_t* g_out;
static void encode_at(long off){
  CUtensorMap h; memset(&h,0,sizeof(h));
  uint64_t gd[1]={TILE_ELEMS},gs[1]={0}; uint32_t bd[1]={TILE_ELEMS},es[1]={1};
  CU_CHECK(cuTensorMapEncodeTiled(&h,CU_TENSOR_MAP_DATA_TYPE_UINT32,1, g_data + off/4,
    gd,gs,bd,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  CUDA_CHECK(cudaMemcpy(g_desc+off, &h, sizeof(h), cudaMemcpyHostToDevice));
}

int main(){
  CUDA_CHECK(cudaSetDevice(0)); CU_CHECK(cuInit(0));
  const size_t ARENA = 512ull*1024*1024;
  CUDA_CHECK(cudaMalloc(&g_data,ARENA)); CUDA_CHECK(cudaMemset(g_data,0xAB,ARENA));
  CUDA_CHECK(cudaMalloc(&g_desc,ARENA)); CUDA_CHECK(cudaMemset(g_desc,0,ARENA));
  CUDA_CHECK(cudaMalloc(&g_out,sizeof(uint64_t)));
  long offA = 4096;                       // A in some set/bank
  encode_at(offA);
  printf("tag-aliasing test: load A@off=%ld, probe B=A xor 2^b (same set+bank for b>=14)\n", offA);
  printf(" bit  B_off-A(bytes)  med_lat  verdict\n");
  for(int b=14;b<=28;b++){
    long offB = offA ^ (1L<<b);
    if((size_t)offB+4096 >= ARENA){ printf("  %2d  (out of arena)\n",b); continue; }
    encode_at(offB);
    // median of 7
    uint64_t v[7];
    for(int r=0;r<7;r++){ tp<<<1,32,SMEM_SIZE>>>(g_desc,offA,offB,g_out);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&v[r],g_out,sizeof(uint64_t),cudaMemcpyDeviceToHost)); }
    for(int i=0;i<7;i++)for(int j=i+1;j<7;j++) if(v[j]<v[i]){uint64_t t=v[i];v[i]=v[j];v[j]=t;}
    uint64_t med=v[3]; bool hit=med<HIT;
    const char* pg = (b<=20)?"":"(cross-page: VA!=PA caveat)";
    printf("  %2d  %12ld  %6lu  %s %s\n", b, (1L<<b), (unsigned long)med,
           hit ? "HIT -> bit NOT in tag (alias)" : "MISS-> bit IN tag", pg);
  }
  return 0;
}
