// paircheck.cu
// Decisive test: do two same-set descriptors coexist when the set is otherwise empty?
//   coexist  -> set-associative (collision in fill-32 is capacity/aliasing, replacement exists)
//   one miss -> hashed direct-mapped to one slot (NO replacement policy)
// fill a small chosen subset of stride-4096 same-set descs, then probe each (independent
// kernel, repeated). All indices i map to set S because stride=4096 keeps bit[11:7] fixed.
//
// build: nvcc -arch=sm_90 -O2 -o ../bin/paircheck paircheck.cu -lcuda
// run:   ./paircheck <probeIdx> <fillIdx...>     e.g.  ./paircheck 8 8 11

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(c) do{ cudaError_t e=(c); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
#define CU_CHECK(c) do{ CUresult r=(c); if(r!=CUDA_SUCCESS){ const char* m=nullptr; \
  cuGetErrorString(r,&m); fprintf(stderr,"CU %s:%d %s\n",__FILE__,__LINE__,m?m:"?"); exit(1);} }while(0)

static constexpr int TILE_ELEMS=32, TILE_BYTES=128, SMEM_SIZE=256, STRIDE=4096, MAXI=64;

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
__device__ __forceinline__ const void* at(const void* b,int i){ return (const uint8_t*)b+(long)i*STRIDE; }

__global__ void pk(const void* base, const int* fillidx, int nf, int probeidx, uint64_t* out){
  extern __shared__ uint8_t smem[]; if(threadIdx.x) return;
  uint64_t* mbar=(uint64_t*)smem; void* buf=smem+128;
  for(int i=0;i<MAXI;i++) invd(at(base,i));
  asm volatile("fence.sc.gpu;":::"memory");
  for(int k=0;k<nf;k++) do_tma(at(base,fillidx[k]),mbar,buf);
  uint64_t t0=clk64(); do_tma(at(base,probeidx),mbar,buf); *out=clk64()-t0;
}

int main(int argc,char**argv){
  CUDA_CHECK(cudaSetDevice(0)); CU_CHECK(cuInit(0));
  if(argc<3){ printf("usage: %s <probeIdx> <fillIdx...>\n",argv[0]); return 1; }
  int probeidx=atoi(argv[1]);
  std::vector<int> fill; for(int i=2;i<argc;i++) fill.push_back(atoi(argv[i]));
  const size_t ARENA=(size_t)MAXI*STRIDE;
  uint32_t* d_data; uint8_t* d_desc;
  CUDA_CHECK(cudaMalloc(&d_data,ARENA)); CUDA_CHECK(cudaMemset(d_data,0xAB,ARENA));
  CUDA_CHECK(cudaMalloc(&d_desc,ARENA)); CUDA_CHECK(cudaMemset(d_desc,0,ARENA));
  for(int i=0;i<MAXI;i++){
    CUtensorMap h; memset(&h,0,sizeof(h));
    uint64_t gd[1]={TILE_ELEMS},gs[1]={0}; uint32_t bd[1]={TILE_ELEMS},es[1]={1};
    CU_CHECK(cuTensorMapEncodeTiled(&h,CU_TENSOR_MAP_DATA_TYPE_UINT32,1,
      d_data+(size_t)i*STRIDE/4,gd,gs,bd,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CUDA_CHECK(cudaMemcpy(d_desc+(size_t)i*STRIDE,&h,sizeof(h),cudaMemcpyHostToDevice));
  }
  int* d_fill; CUDA_CHECK(cudaMalloc(&d_fill,fill.size()*sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_fill,fill.data(),fill.size()*sizeof(int),cudaMemcpyHostToDevice));
  uint64_t* d_out; CUDA_CHECK(cudaMalloc(&d_out,sizeof(uint64_t)));
  printf("fill={"); for(int x:fill) printf("%d ",x); printf("}  probe=desc[%d]\n",probeidx);
  int miss=0; const int R=7;
  for(int r=0;r<R;r++){
    pk<<<1,32,SMEM_SIZE>>>(d_desc,d_fill,(int)fill.size(),probeidx,d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t lat; CUDA_CHECK(cudaMemcpy(&lat,d_out,sizeof(lat),cudaMemcpyDeviceToHost));
    bool hit=lat<500; if(!hit) miss++;
    printf("  r%d lat=%lu %s\n",r,(unsigned long)lat,hit?"HIT":"MISS");
  }
  printf("  => %s (%d/%d MISS)\n", miss==0?"COEXIST (HIT)":miss==R?"CONFLICT (MISS)":"NONDET", miss,R);
  return 0;
}
