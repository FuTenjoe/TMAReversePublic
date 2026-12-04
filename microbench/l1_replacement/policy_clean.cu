// policy_clean.cu
// Judge L1 replacement policy on a COLLISION-FREE base.
// First, sweep the base offset to find one where fill 32 -> 32/32 HIT (no way-hash
//   collision at this malloc base; collisions are absolute-address dependent).
// Then, on that clean base, run C3/C1/C4/C2 (fill 32 fills all 32 ways, then
//   overflow / re-touch) and read the eviction victim. With no collision, the
//   victim sequence is the genuine replacement policy.
//   C3 fill+overflow, no re-touch     -> true-LRU victim = oldest (desc[0])
//   C1 re-touch desc[0] then overflow -> LRU protects desc[0], victim = desc[1]
//   C4 reverse re-touch then overflow -> distinguishes true-LRU vs tree-PLRU
//
// build: nvcc -arch=sm_90 -O2 -o ../bin/policy_clean policy_clean.cu -lcuda

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <map>
#include <algorithm>

#define CUDA_CHECK(c) do{ cudaError_t e=(c); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
#define CU_CHECK(c) do{ CUresult r=(c); if(r!=CUDA_SUCCESS){ const char* m=nullptr; \
  cuGetErrorString(r,&m); fprintf(stderr,"CU %s:%d %s\n",__FILE__,__LINE__,m?m:"?"); exit(1);} }while(0)

static constexpr int TILE_ELEMS=32, TILE_BYTES=128, SMEM_SIZE=256, STRIDE=4096;
static constexpr int MAXI=96, HIT=500, K=32;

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

__global__ void pk(const void* base, const int* fill, int nf, int probe, uint64_t* out){
  extern __shared__ uint8_t smem[]; if(threadIdx.x) return;
  uint64_t* mbar=(uint64_t*)smem; void* buf=smem+128;
  for(int i=0;i<MAXI;i++) invd(at(base,i));
  asm volatile("fence.sc.gpu;":::"memory");
  for(int k=0;k<nf;k++) do_tma(at(base,fill[k]),mbar,buf);
  uint64_t t0=clk64(); do_tma(at(base,probe),mbar,buf); *out=clk64()-t0;
}

static uint8_t* g_desc; static uint32_t* g_data; static int* g_fill; static uint64_t* g_out;

static void encode_set(size_t off){
  for(int i=0;i<MAXI;i++){
    CUtensorMap h; memset(&h,0,sizeof(h));
    uint64_t gd[1]={TILE_ELEMS},gs[1]={0}; uint32_t bd[1]={TILE_ELEMS},es[1]={1};
    uint32_t* dp = g_data + (off + (size_t)i*STRIDE)/4;
    CU_CHECK(cuTensorMapEncodeTiled(&h,CU_TENSOR_MAP_DATA_TYPE_UINT32,1,dp,gd,gs,bd,es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CUDA_CHECK(cudaMemcpy(g_desc + off + (size_t)i*STRIDE, &h, sizeof(h), cudaMemcpyHostToDevice));
  }
}
static bool probe_miss(uint8_t* base, std::vector<int>&fill, int probe, int rep){
  CUDA_CHECK(cudaMemcpy(g_fill, fill.data(), fill.size()*sizeof(int), cudaMemcpyHostToDevice));
  int mc=0;
  for(int r=0;r<rep;r++){
    pk<<<1,32,SMEM_SIZE>>>(base, g_fill, (int)fill.size(), probe, g_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t lat; CUDA_CHECK(cudaMemcpy(&lat,g_out,sizeof(lat),cudaMemcpyDeviceToHost));
    if(lat>=HIT) mc++;
  }
  return mc > rep/2;
}

int main(){
  CUDA_CHECK(cudaSetDevice(0)); CU_CHECK(cuInit(0));
  const size_t ARENA = 8ull*1024*1024;
  CUDA_CHECK(cudaMalloc(&g_data,ARENA)); CUDA_CHECK(cudaMemset(g_data,0xAB,ARENA));
  CUDA_CHECK(cudaMalloc(&g_desc,ARENA)); CUDA_CHECK(cudaMemset(g_desc,0,ARENA));
  CUDA_CHECK(cudaMalloc(&g_fill,128*sizeof(int)));
  CUDA_CHECK(cudaMalloc(&g_out,sizeof(uint64_t)));

  // find a clean base offset (fill 0..31 -> 32/32 HIT)
  std::vector<int> fill32; for(int i=0;i<K;i++) fill32.push_back(i);
  long clean_off=-1;
  printf("base-offset sweep (fill 32, count collisions):\n");
  for(int off=0; off<=8192; off+=128){
    encode_set(off);
    uint8_t* base = g_desc + off;
    int miss=0; std::vector<int> bad;
    for(int i=0;i<K;i++) if(probe_miss(base,fill32,i,5)){ miss++; bad.push_back(i); }
    if(miss==0){ printf("  off=%4d: CLEAN (32/32)\n", off); clean_off=off; break; }
    else if(off<=1024) { printf("  off=%4d: %d collision idx=[", off, miss);
      for(int b:bad) printf("%d ",b); printf("]\n"); }
  }
  if(clean_off<0){ printf("no clean offset found\n"); return 1; }
  printf("\n=== using CLEAN base off=%ld ===\n", clean_off);
  uint8_t* base = g_desc + clean_off;

  auto victim_of=[&](std::vector<int> seq)->int{
    for(int m=0;m<K;m++) if(probe_miss(base,seq,m,5)) return m;  // first deterministic miss
    return -1;
  };
  // ===== partition scan: overflow desc[O] for O=32..95, group by victim =====
  // all O that evict the same victim share a partition (victim = that partition's LRU).
  printf("\npartition scan (fill 0..31, overflow desc[O], record victim):\n");
  std::map<int,std::vector<int>> grp;   // victim -> overflow indices
  for(int O=32;O<MAXI;O++){
    std::vector<int> s=fill32; s.push_back(O);
    int v=victim_of(s);
    grp[v].push_back(O);
    printf("  O=%2d -> victim desc[%d]\n", O, v);
  }
  printf("\n== partitions (grouped by victim = partition's oldest fill-member) ==\n");
  printf("distinct victims (= #partitions among the 64 overflow addrs): %d\n",(int)grp.size());
  for(auto&kv:grp){
    printf("  victim desc[%2d]  <- overflow {", kv.first);
    for(int o:kv.second) printf("%d ",o); printf("}\n");
  }
  // ===== full eviction order per bank =====
  // fill 0..31 (full). Then add same-bank overflow addresses one by one; each evicts one
  // bank member. The cumulative order of victims = the bank's eviction order.
  // true-LRU order = fill order {r, r+4, ..., r+28}. Any other order => tree-PLRU.
  printf("\n== full eviction order per bank (fill 32, then stream same-bank overflows) ==\n");
  for(int r=0;r<4;r++){
    std::vector<int> members; for(int i=r;i<32;i+=4) members.push_back(i);
    std::vector<int> order;
    std::vector<int> seq=fill32;
    printf("  bank r=%d  members(fill order)={", r);
    for(int m:members) printf("%d ",m); printf("}\n");
    for(int k=0;k<8;k++){
      seq.push_back(32 + r + 4*k);              // next same-bank overflow address
      std::vector<int> missed;
      for(int m:members) if(probe_miss(base,seq,m,5)) missed.push_back(m);
      for(int m:missed) if(std::find(order.begin(),order.end(),m)==order.end()) order.push_back(m);
    }
    printf("     eviction order = ");
    for(int m:order) printf("%d ",m);
    bool lru = (order==members);
    printf("  -> %s\n", lru ? "== fill order (true-LRU)" : "!= fill order (tree-PLRU-like)");
  }
  printf("\nreading: eviction order == fill order -> true-LRU; otherwise tree-PLRU (inspect the tree pattern)\n");
  return 0;
}
