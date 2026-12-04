// l0_replacement.cu - recover the per-SM L0 (8-entry, fully associative)
// replacement policy. Single block, single thread; no MPS, no co-resident peer.
//
// Method: fill the 8-entry L0 with D0..D7 (D0 oldest), apply a re-access
// sequence, then access a 9th descriptor D8 to force exactly one L0 eviction.
// Probing each Dk afterwards, the evicted line is served from L1 and so reads a
// distinctly higher latency than the seven that are still L0 hits. The evicted
// line's identity reveals the policy:
//
//   re-access []        -> victim D0   (oldest leaves first; all policies agree)
//   re-access [0]        -> victim D1   => true-LRU   (re-access protects D0, so
//                          the next-oldest D1 becomes least-recently-used)
//                        -> victim D0   => FIFO       (re-access does not protect)
//                        -> victim D4   => tree-PLRU  (re-access flips only the
//                          bits on D0's path; the global pointer moves into the
//                          other half of the tree)
//   re-access [7..0]     -> victim D7   (consistency check; LRU and PLRU agree,
//                          separates both from FIFO which stays at D0)
//
// The victim is identified as the probe with the largest latency (a per-run
// self-calibration), so the result does not depend on an absolute cycle
// threshold or on the SM clock.
//
// build: nvcc -arch=sm_90a -O2 -o l0_replacement l0_replacement.cu -lcuda

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(c) do{cudaError_t e=(c);if(e){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);}}while(0)
#define CU_CHECK(c) do{CUresult r=(c);if(r){const char*m;cuGetErrorString(r,&m);fprintf(stderr,"CU %s:%d %s\n",__FILE__,__LINE__,m);std::exit(1);}}while(0)

static constexpr int TILE_ELEMS=32, TILE_BYTES=128, SET_STRIDE=128, SMEM_BUF_OFF=128, SMEM_SIZE=256;
static constexpr int NDESC=12;                 // D0..D8 + warm; placed at sets 0..11
static constexpr int WARM=20*SET_STRIDE;

__device__ __forceinline__ uint64_t clk64(){uint64_t t;asm volatile("mov.u64 %0,%%clock64;":"=l"(t));return t;}
__device__ __forceinline__ void mbar_setup(uint64_t* mb){uint32_t a=(uint32_t)__cvta_generic_to_shared(mb);
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(a),"r"(1));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(TILE_BYTES));}
__device__ __forceinline__ void tma_ld(const void* d,uint64_t* mb,void* dst){uint32_t ma=(uint32_t)__cvta_generic_to_shared(mb);
  uint32_t da=(uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%3}],[%2];"::"r"(da),"l"(d),"r"(ma),"r"(0));}
__device__ __forceinline__ void tma_wait(uint64_t* mb){uint32_t a=(uint32_t)__cvta_generic_to_shared(mb);
  asm volatile("{\n.reg .pred P;\nLP:\nmbarrier.try_wait.parity.shared::cta.b64 P,[%0],%1;\n@P bra DN;\nbra LP;\nDN:\n}"::"r"(a),"r"(0));}
__device__ __forceinline__ void do_tma(const void* d,uint64_t* mb,void* buf){mbar_setup(mb);tma_ld(d,mb,buf);tma_wait(mb);}

__global__ void repl_kernel(const uint8_t* base,int n_fill,const int* reaccess,int n_re,int target_idx,uint64_t* out){
  if(threadIdx.x!=0||blockIdx.x!=0) return;
  extern __shared__ uint8_t smem[]; uint64_t* mb=(uint64_t*)smem; void* buf=smem+SMEM_BUF_OFF;
  do_tma(base+WARM,mb,buf); do_tma(base+WARM,mb,buf);                  // warm pipeline
  for(int k=0;k<n_fill;k++) do_tma(base+(size_t)k*SET_STRIDE,mb,buf);  // fill L0 with D0..D7
  for(int j=0;j<n_re;j++) do_tma(base+(size_t)reaccess[j]*SET_STRIDE,mb,buf); // re-access sequence
  do_tma(base+(size_t)n_fill*SET_STRIDE,mb,buf);                      // 9th (D8) -> one eviction
  uint64_t t0=clk64(); do_tma(base+(size_t)target_idx*SET_STRIDE,mb,buf); uint64_t t1=clk64();
  *out=t1-t0;
}

static void create_descs(uint8_t* d_desc,uint32_t* d_tile){
  CUtensorMap h;
  for(int k=0;k<NDESC;k++){
    uint64_t gd[1]={TILE_ELEMS},gs[1]={0}; uint32_t bd[1]={TILE_ELEMS},es[1]={1};
    CU_CHECK(cuTensorMapEncodeTiled(&h,CU_TENSOR_MAP_DATA_TYPE_UINT32,1,d_tile,gd,gs,bd,es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CUDA_CHECK(cudaMemcpy(d_desc+(size_t)k*SET_STRIDE,&h,sizeof(h),cudaMemcpyHostToDevice));
  }
  uint64_t gd[1]={TILE_ELEMS},gs[1]={0}; uint32_t bd[1]={TILE_ELEMS},es[1]={1};  // warm descriptor at set 20
  CU_CHECK(cuTensorMapEncodeTiled(&h,CU_TENSOR_MAP_DATA_TYPE_UINT32,1,d_tile,gd,gs,bd,es,
    CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  CUDA_CHECK(cudaMemcpy(d_desc+WARM,&h,sizeof(h),cudaMemcpyHostToDevice));
}

int main(int argc,char**argv){
  const int reps = argc>1?atoi(argv[1]):30;
  CUDA_CHECK(cudaSetDevice(0)); CU_CHECK(cuInit(0));
  size_t region=(size_t)30*SET_STRIDE+4096;
  void* raw; CUDA_CHECK(cudaMalloc(&raw,region+4096));
  uint8_t* d_desc=(uint8_t*)(((uintptr_t)raw+4095)&~4095ULL);
  uint32_t* d_tile; CUDA_CHECK(cudaMalloc(&d_tile,256)); CUDA_CHECK(cudaMemset(d_tile,0xAB,256));
  create_descs(d_desc,d_tile);
  int* d_re; CUDA_CHECK(cudaMalloc(&d_re,16*sizeof(int)));
  uint64_t* d_out; CUDA_CHECK(cudaMalloc(&d_out,sizeof(uint64_t)));

  struct Seq { const char* name; int re[8]; int n; };
  Seq seqs[] = {
    {"none",                 {},                       0},
    {"touch-oldest [0]",     {0},                      1},
    {"reverse [7,6,..,0]",   {7,6,5,4,3,2,1,0},        8},
  };

  int victim_of_touch_oldest = -1;
  printf("L0 replacement: fill D0..D7, re-access <seq>, access D8 (1 eviction), probe D0..D8.\n");
  printf("victim = probe with the largest latency (self-calibrated; clock-independent).\n\n");

  for(auto& sq : seqs){
    CUDA_CHECK(cudaMemcpy(d_re,sq.re,sq.n*sizeof(int),cudaMemcpyHostToDevice));
    double lat[9];
    for(int tgt=0;tgt<=8;tgt++){
      double s=0;
      for(int r=0;r<reps;r++){
        repl_kernel<<<1,32,SMEM_SIZE>>>(d_desc,8,d_re,sq.n,tgt,d_out);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t o; CUDA_CHECK(cudaMemcpy(&o,d_out,sizeof(o),cudaMemcpyDeviceToHost));
        s+=o;
      }
      lat[tgt]=s/reps;
    }
    int victim=0; for(int k=1;k<=8;k++) if(lat[k]>lat[victim]) victim=k;
    std::vector<double> sorted(lat,lat+9); std::sort(sorted.begin(),sorted.end());
    double baseline=sorted[4];                 // median of 9 = L0-hit level
    double gap=lat[victim]-sorted[7];          // victim vs next-highest

    printf("re-access = [%s]\n", sq.name);
    printf("  probe   mean_cyc\n");
    for(int k=0;k<=8;k++)
      printf("  D%-5d  %7.0f%s\n", k, lat[k], k==victim ? "   <-- victim (served from L1)" : "");
    printf("  => victim = D%d   (L0-hit baseline %.0f, victim-to-next gap %.0f)\n\n",
           victim, baseline, gap);

    if(sq.n==1 && sq.re[0]==0) victim_of_touch_oldest=victim;   // the discriminating sequence
  }

  const char* verdict =
    victim_of_touch_oldest==1 ? "true-LRU (victim D1)" :
    victim_of_touch_oldest==0 ? "FIFO (victim D0)" :
    victim_of_touch_oldest==4 ? "tree-PLRU (victim D4)" :
                                "inconclusive";
  printf("POLICY (from touch-oldest sequence): %s\n", verdict);
  return 0;
}
