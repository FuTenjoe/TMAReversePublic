// wss_curve.cu - working-set scan curves: for each stride, sweep N and record
// the probe latency of the OLDEST descriptor (desc[0]) after filling N.
// Output CSV: stride,N,latency  -> plot latency vs N per stride (hit->miss step).
// build: nvcc -arch=sm_90 -O2 -o ../bin/wss_curve wss_curve.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <set>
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
__global__ void wss(const void* base,long stride,int N,int MAXINV,uint64_t* out){
  extern __shared__ uint8_t smem[]; if(threadIdx.x) return;
  uint64_t* mb=(uint64_t*)smem; void* buf=smem+128;
  for(int i=0;i<MAXINV;i++) invd(at(base,(long)i*stride));      // cold
  asm volatile("fence.sc.gpu;":::"memory");
  for(int i=0;i<N;i++) do_tma(at(base,(long)i*stride),mb,buf);  // fill N
  uint64_t t0=clk64(); do_tma(at(base,0),mb,buf); *out=clk64()-t0; // probe oldest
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
  const int REPEAT=(argc>1)?atoi(argv[1]):11;
  const size_t ARENA=768ull*1024*1024;
  uint32_t* d_data; uint8_t* d_desc;
  CUDA_CHECK(cudaMalloc(&d_data,4096)); CUDA_CHECK(cudaMemset(d_data,0xAB,4096));
  CUDA_CHECK(cudaMalloc(&d_desc,ARENA)); CUDA_CHECK(cudaMemset(d_desc,0,ARENA));
  uint64_t* d_out; CUDA_CHECK(cudaMalloc(&d_out,sizeof(uint64_t)));
  long strides[]={128,256,512,1024,2048,4096};
  int  bound[]  ={1024,512,256,128,64,32};
  double fg[]={0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.93,0.95,0.97,0.98,0.99,1.0,1.01,1.02,1.03,1.05,1.08,1.12,1.2};
  fprintf(stderr,"stride,N,lat\n"); printf("stride,N,lat\n");
  for(int si=0; si<6; si++){
    long s=strides[si]; int b=bound[si];
    int Nmax=(int)(b*1.25)+8;
    if((size_t)Nmax*s+4096>=ARENA) Nmax=(int)((ARENA-4096)/s);
    for(int i=0;i<Nmax;i++) encode_at(d_data, d_desc+(size_t)i*s);   // all point to same tile
    std::set<int> Ns;
    for(double f:fg){ int N=(int)(f*b+0.5); if(N<1)N=1; if(N>Nmax)N=Nmax; Ns.insert(N);}
    for(int N:Ns){
      std::vector<uint64_t> v;
      for(int r=0;r<REPEAT;r++){ wss<<<1,32,SMEM_SIZE>>>(d_desc,s,N,Nmax,d_out);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t o; CUDA_CHECK(cudaMemcpy(&o,d_out,8,cudaMemcpyDeviceToHost)); v.push_back(o); }
      std::sort(v.begin(),v.end()); uint64_t med=v[v.size()/2];
      printf("%ld,%d,%lu\n",s,N,(unsigned long)med);
    }
    fprintf(stderr,"stride %ld done (Nmax=%d)\n",s,Nmax);
  }
  return 0;
}
