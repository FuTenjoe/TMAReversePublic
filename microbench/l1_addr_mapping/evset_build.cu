// evset_build.cu
// Greedily build a collision-free set of same-set descriptors.
// Candidates v=0..NCAND-1 -> address base + v*4096 (stride 4096 keeps bit[11:7] fixed
// => all in one set). Greedily admit v if, after filling the current selection plus v,
// every member still HITs (independent kernel per probe, majority of REP). Then verify
// the final selection fills with zero collisions.
// A given malloc base may leave one way of the set uncoverable, so the selection
// stops short of 32. We then reallocate to obtain a fresh base (the failed arena is
// kept live so the allocator returns a new address) and retry until the full 32-way
// set is covered. Only if no base within the retry budget yields 32 do we report that
// this base family's way-hash cannot be cleanly covered by this method.
//
// build: nvcc -arch=sm_90 -O2 -o ../bin/evset_build evset_build.cu -lcuda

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

static constexpr int TILE_ELEMS=32, TILE_BYTES=128, SMEM_SIZE=256, STRIDE=4096;
static constexpr int NCAND=128;      // candidate pool (covers bit12..18)
static constexpr int HIT=500;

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

// fill the given index list, then probe one index; return its latency.
__global__ void pk(const void* base, const int* fill, int nf, int probe, uint64_t* out){
  extern __shared__ uint8_t smem[]; if(threadIdx.x) return;
  uint64_t* mbar=(uint64_t*)smem; void* buf=smem+128;
  for(int i=0;i<NCAND;i++) invd(at(base,i));
  asm volatile("fence.sc.gpu;":::"memory");
  for(int k=0;k<nf;k++) do_tma(at(base,fill[k]),mbar,buf);
  uint64_t t0=clk64(); do_tma(at(base,probe),mbar,buf); *out=clk64()-t0;
}

int main(int argc,char**argv){
  CUDA_CHECK(cudaSetDevice(0)); CU_CHECK(cuInit(0));
  const int TARGET=(argc>1)?atoi(argv[1]):32, REP=3, MAX_TRIES=64;
  const size_t ARENA=(size_t)NCAND*STRIDE;
  int* d_fill; CUDA_CHECK(cudaMalloc(&d_fill,NCAND*sizeof(int)));
  uint64_t* d_out; CUDA_CHECK(cudaMalloc(&d_out,sizeof(uint64_t)));
  uint32_t* d_data=nullptr; uint8_t* d_desc=nullptr;   // reassigned per allocation attempt

  auto probe_after_fill=[&](std::vector<int>&S,int probe)->bool{ // true if HIT (majority)
    CUDA_CHECK(cudaMemcpy(d_fill,S.data(),S.size()*sizeof(int),cudaMemcpyHostToDevice));
    int miss=0;
    for(int r=0;r<REP;r++){
      pk<<<1,32,SMEM_SIZE>>>(d_desc,d_fill,(int)S.size(),probe,d_out);
      CUDA_CHECK(cudaDeviceSynchronize());
      uint64_t lat; CUDA_CHECK(cudaMemcpy(&lat,d_out,sizeof(lat),cudaMemcpyDeviceToHost));
      if(lat>=HIT) miss++;
    }
    return miss<=REP/2;
  };

  // Retry over fresh bases until the full 32-way set is covered. Arenas from failed
  // attempts stay live so the allocator hands out a new base on the next malloc.
  std::vector<void*> keep;
  std::vector<int> S;
  int attempt=0;
  for(; attempt<MAX_TRIES; attempt++){
    CUDA_CHECK(cudaMalloc(&d_data,ARENA)); CUDA_CHECK(cudaMemset(d_data,0xAB,ARENA));
    CUDA_CHECK(cudaMalloc(&d_desc,ARENA)); CUDA_CHECK(cudaMemset(d_desc,0,ARENA));
    for(int i=0;i<NCAND;i++){
      CUtensorMap h; memset(&h,0,sizeof(h));
      uint64_t gd[1]={TILE_ELEMS},gs[1]={0}; uint32_t bd[1]={TILE_ELEMS},es[1]={1};
      CU_CHECK(cuTensorMapEncodeTiled(&h,CU_TENSOR_MAP_DATA_TYPE_UINT32,1,
        d_data+(size_t)i*STRIDE/4,gd,gs,bd,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      CUDA_CHECK(cudaMemcpy(d_desc+(size_t)i*STRIDE,&h,sizeof(h),cudaMemcpyHostToDevice));
    }
    S.clear();
    for(int v=0; v<NCAND && (int)S.size()<TARGET; v++){
      std::vector<int> T=S; T.push_back(v);
      bool ok=true;
      for(int m: T){ if(!probe_after_fill(T,m)){ ok=false; break; } }
      if(ok) S.push_back(v);
    }
    if((int)S.size()>=TARGET) break;
    keep.push_back(d_data); keep.push_back(d_desc);   // hold the base so the next one differs
  }
  for(void* p: keep) cudaFree(p);

  if((int)S.size()<TARGET){
    printf("could not cover %d ways in %d allocations (best %d); "
           "this base family's way-hash is not cleanly coverable by this method\n",
           TARGET, MAX_TRIES, (int)S.size());
    return 1;
  }
  printf("built collision-free set of size %d (target %d) on allocation %d\n",
         (int)S.size(), TARGET, attempt+1);
  printf("indices: "); for(int x:S) printf("%d ",x); printf("\n");

  // final verify: fill S, probe each, count misses
  int miss=0; std::vector<int> bad;
  for(int m:S){ if(!probe_after_fill(S,m)){ miss++; bad.push_back(m); } }
  printf("verify: fill all %d, probe each -> %d MISS", (int)S.size(), miss);
  if(miss){ printf("  ["); for(int b:bad) printf("%d ",b); printf("]"); }
  printf("\n");

  // ---- replacement test on the clean set ----
  // fill a custom sequence, probe each S member (independent kernel, 5x), report victims.
  auto victims=[&](std::vector<int> seq)->std::vector<int>{
    std::vector<int> vic;
    for(int m:S){
      CUDA_CHECK(cudaMemcpy(d_fill,seq.data(),seq.size()*sizeof(int),cudaMemcpyHostToDevice));
      int mc=0;
      for(int r=0;r<5;r++){
        pk<<<1,32,SMEM_SIZE>>>(d_desc,d_fill,(int)seq.size(),m,d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t lat; CUDA_CHECK(cudaMemcpy(&lat,d_out,sizeof(lat),cudaMemcpyDeviceToHost));
        if(lat>=HIT) mc++;
      }
      if(mc>=3) vic.push_back(m);
    }
    return vic;
  };
  // ---- way-group mapping: for each candidate not in S, which S member does it evict? ----
  printf("\n==== way-group mapping: fill S + v, report which S member v evicts ====\n");
  for(int v=0; v<NCAND; v++){
    bool in=false; for(int s:S) if(s==v) in=true; if(in) continue;
    std::vector<int> seq=S; seq.push_back(v);
    auto vic=victims(seq);
    // drop v itself if it appears (self-miss = it lost its own race)
    printf("  v=%3d -> victim: ", v);
    if(vic.empty()) printf("(none)");
    for(int x:vic) printf("%d ",x);
    printf("\n");
  }
  return 0;
}
