// fence_granularity.cu - what does `fence.proxy.tensormap::generic.acquire [T0], 128`
// actually invalidate: the named 128B entry, its whole set, or the whole structure?
//
// This matters because CUTLASS's SM90/SM100 array ("group") GEMM issues exactly this
// fence on every group transition
// (sm90_gemm_array_tma_warpspecialized_cooperative.hpp: `if (did_batch_change) { ...
// tensormaps_fence_acquire(input_tensormaps); }`). If the fence is entry-local, a group
// switch costs one refetch per input tensor. If it clears the shared per-GPC L1, a group
// switch also evicts every other kernel's descriptors on the same GPC.
//
// Setup:
//   - N descriptors T[0..N-1] laid out at DBASE + i*stride, all encoding the SAME tile,
//     so the data path of every probe is byte-identical and latency differences come
//     only from descriptor residency.
//   - stride selects which address bits vary (set=addr[11:7], bank=addr[13:12]):
//       128   -> N distinct sets, same bank   (cannot separate entry-local from set-local)
//       4096  -> one set, banks cycle 0..3    (separates entry-local from set-local)
//       16384 -> one set, one bank, tags vary (tightest: pure way-conflict within a bank)
//
// Each run probes exactly ONE index k, so the probe can never itself perturb the
// residency of the other descriptors (the "one target per launch" rule from the
// capacity-scan methodology).
//
// Per-iteration sequence:
//   1. prime all N descriptors                      -> every T[i] resident
//   2. timed probe T[k]                             -> cy_pre   (expect HOT)
//   3. mode 1/2: acquire fence on T[0] only
//   4. timed probe T[k]                             -> cy_post  (the measurement)
//   5. timed probe T[k]                             -> cy_refill (expect HOT again)
//
// Modes:
//   0  no fence                        -> calibrates HOT; every k must stay hot
//   1  acquire on T[0], same SM        -> granularity within one SM
//   2  acquire on SM_A, probe on SM_B  -> is the invalidation SM-local or broadcast?
//   3  no fence, T[k] never primed     -> calibrates COLD (memory-tier reference)
//
// Build:
//   /usr/local/cuda-12.8/bin/nvcc -O3 -arch=sm_90a -o bin/fence_granularity \
//       src/fence_granularity.cu -lcuda

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
  std::exit(1); } } while(0)
#define CU_CHECK(call) do { CUresult r = (call); if (r) { const char* m; \
  cuGetErrorString(r, &m); fprintf(stderr, "CU %s:%d %s\n", __FILE__, __LINE__, m); \
  std::exit(1); } } while(0)

static constexpr int TILE_ELEMS = 32;
static constexpr int TILE_BYTES = TILE_ELEMS * 4;
static constexpr int MAX_DESC   = 64;
static constexpr int N_PRIME    = 8;     // prime passes over all N descriptors
static constexpr int N_ITER     = 64;    // measured iterations
static constexpr int MAX_SMS    = 256;
static constexpr int SMEM_SIZE  = 128 + TILE_BYTES;
static constexpr uint64_t SPIN_LIMIT = 50000000ULL;  // bounded, so a lost peer cannot hang

__device__ __forceinline__ uint64_t clk64() {
  uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint32_t get_smid() {
  uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s;
}
__device__ __forceinline__ void tma_mbar_setup(uint64_t* mb) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(mb);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(1));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(a), "r"(TILE_BYTES));
}
__device__ __forceinline__ void tma_load_async(const void* desc, uint64_t* mb, void* dst, int c) {
  uint32_t ma = (uint32_t)__cvta_generic_to_shared(mb);
  uint32_t da = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3}], [%2];"
               :: "r"(da), "l"(desc), "r"(ma), "r"(c));
}
__device__ __forceinline__ void tma_wait(uint64_t* mb) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(mb);
  asm volatile("{\n.reg .pred P;\nLP:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n"
               "@P bra DN;\nbra LP;\nDN:\n}"
               :: "r"(a), "r"(0));
}
__device__ __forceinline__ void do_tma(const void* d, uint64_t* mb, void* buf) {
  tma_mbar_setup(mb); tma_load_async(d, mb, buf, 0); tma_wait(mb);
}
// Returns false on timeout, so a peer that never got scheduled is reported rather than
// silently turning into a "descriptor stayed hot" reading.
__device__ __forceinline__ bool spin_until(volatile int* addr, int want) {
  for (uint64_t s = 0; s < SPIN_LIMIT; s++) if (*addr == want) return true;
  return false;
}
__device__ __forceinline__ uint32_t timed_tma(const void* d, uint64_t* mb, void* buf) {
  uint64_t t0 = clk64();
  do_tma(d, mb, buf);
  uint64_t t1 = clk64();
  return (uint32_t)(t1 - t0);
}

// The same invalidation CUTLASS performs on a group transition, minus the address
// rewrite: we want the invalidation alone, not a changed descriptor payload.
__device__ __forceinline__ void tm_fence_acquire(const void* tm) {
  asm volatile(
    "{\n\t"
    ".reg .b64 tm_g;\n\t"
    "cvta.to.global.u64 tm_g, %0;\n\t"
    "fence.proxy.tensormap::generic.acquire.gpu [tm_g], 128;\n\t"
    "}"
    :: "l"(tm) : "memory");
}

struct Sample { uint32_t pre, post, refill; };

__global__ void granularity_kernel(
    uint8_t* dbase, int stride, int n_desc, int probe_idx, int mode,
    int sm_a, int sm_b, int* slot, volatile int* flags, int* diag, Sample* out)
{
  extern __shared__ uint8_t smem[];
  if (threadIdx.x != 0) return;
  uint32_t smid = get_smid();

  // The two-SM modes need one elected CTA on each of two SMs; others only need sm_a.
  const bool two_sm = (mode == 2 || mode == 4 || mode == 5);
  const bool is_a = ((int)smid == sm_a);
  const bool is_b = two_sm && ((int)smid == sm_b);
  if (!is_a && !is_b) return;
  if (atomicAdd(&slot[smid], 1) != 0) return;

  uint64_t* mbar = (uint64_t*)smem;
  uint8_t*  buf  = smem + 128;
  const void* target    = dbase + (size_t)probe_idx * stride;
  const void* fence_tgt = dbase;            // the fence always names T[0]

  // Modes 4/5 ask whether a peer SM, which has NO private L0 copy, can still reach the
  // descriptor through the shared per-GPC L1 after the owner fences it. B must therefore
  // never have touched the descriptor it probes, so each iteration burns a fresh T[it].
  //   mode 5 (no fence) doubles as the same-GPC detector and the L1-tier calibration:
  //     B hits L1 (~L1 tier) only if B shares a GPC with A; otherwise B goes to memory.
  //   mode 4 (fence) then shows whether that shared L1 entry survived.
  // Mode 6 times the acquire fence instruction itself, first with its named target
  // resident and then with the same target already invalidated. A dummy-target fence can
  // only serve as a cost-matched control for in-kernel invalidation experiments if these
  // two costs agree.
  if (mode == 6) {
    for (int it = 0; it < N_ITER; it++) {
      for (int p = 0; p < N_PRIME; p++) do_tma(target, mbar, buf);
      uint64_t a0 = clk64();
      tm_fence_acquire(target);                      // target is resident
      uint64_t a1 = clk64();
      tm_fence_acquire(target);                      // target already invalidated
      uint64_t a2 = clk64();
      out[it] = {(uint32_t)(a1 - a0), (uint32_t)(a2 - a1), 0u};
    }
    return;
  }

  if (mode == 4 || mode == 5) {
    const int n_run = (n_desc < N_ITER) ? n_desc : N_ITER;
    for (int it = 0; it < n_run; it++) {
      const void* d = dbase + (size_t)it * stride;
      if (is_a) {
        for (int p = 0; p < N_PRIME; p++) do_tma(d, mbar, buf);   // into A's L0 + GPC L1
        if (mode == 4) tm_fence_acquire(d);
        __threadfence();
        flags[0] = it + 1;
        atomicAdd(&diag[0], 1);
        if (!spin_until(&flags[1], -(it + 1))) atomicAdd(&diag[1], 1);
      } else {
        if (!spin_until(&flags[0], it + 1)) atomicAdd(&diag[2], 1);
        uint32_t post   = timed_tma(d, mbar, buf);                // B's first ever touch
        uint32_t refill = timed_tma(d, mbar, buf);
        out[it] = {0u, post, refill};
        __threadfence();
        flags[1] = -(it + 1);
      }
    }
    return;
  }

  for (int it = 0; it < N_ITER; it++) {
    // 1) prime. mode 3 deliberately skips the target so its probe is a compulsory miss.
    for (int p = 0; p < N_PRIME; p++) {
      for (int i = 0; i < n_desc; i++) {
        if (mode == 3 && i == probe_idx) continue;
        do_tma(dbase + (size_t)i * stride, mbar, buf);
      }
    }

    if (mode != 2) {
      uint32_t pre = (mode == 3) ? 0u : timed_tma(target, mbar, buf);
      if (mode == 1) tm_fence_acquire(fence_tgt);
      uint32_t post   = timed_tma(target, mbar, buf);
      uint32_t refill = timed_tma(target, mbar, buf);
      out[it] = {pre, post, refill};
      // mode 3's target is only genuinely uncached on the first pass; after that the
      // previous iteration's own probe has installed it.
      if (mode == 3) break;
      continue;
    }

    // mode 2: A fences, B probes. Both have just primed their own L0. A must not touch
    // the descriptor after fencing, or it would refill the shared L1 before B probes.
    if (is_b) {
      uint32_t pre = timed_tma(target, mbar, buf);
      __threadfence();
      flags[1] = it + 1;                                  // B is primed and timed
      if (!spin_until(&flags[0], it + 1)) atomicAdd(&diag[2], 1);
      uint32_t post   = timed_tma(target, mbar, buf);
      uint32_t refill = timed_tma(target, mbar, buf);
      out[it] = {pre, post, refill};
      __threadfence();
      flags[1] = -(it + 1);                               // release A into next iteration
    } else {
      if (!spin_until(&flags[1], it + 1)) atomicAdd(&diag[1], 1);
      tm_fence_acquire(fence_tgt);
      __threadfence();
      flags[0] = it + 1;
      atomicAdd(&diag[0], 1);                             // A reached and issued the fence
      if (!spin_until(&flags[1], -(it + 1))) atomicAdd(&diag[1], 1);
    }
  }
}

static void* aligned_alloc_pow2(size_t want, size_t align, void** raw_out) {
  void* raw; CUDA_CHECK(cudaMalloc(&raw, want + align));
  CUDA_CHECK(cudaMemset(raw, 0, want + align));
  uintptr_t a = ((uintptr_t)raw + (align - 1)) & ~(uintptr_t)(align - 1);
  *raw_out = raw;
  return (void*)a;
}

static void make_tensormap(uint8_t* tm_dev, uint32_t* tile_dev) {
  CUtensorMap h;
  uint64_t gd[1] = { TILE_ELEMS }, gs[1] = { 0 };
  uint32_t bd[1] = { TILE_ELEMS }, es[1] = { 1 };
  CU_CHECK(cuTensorMapEncodeTiled(&h,
      CU_TENSOR_MAP_DATA_TYPE_UINT32, 1, tile_dev, gd, gs, bd, es,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  CUDA_CHECK(cudaMemcpy(tm_dev, &h, sizeof(h), cudaMemcpyHostToDevice));
}

static uint32_t median(std::vector<uint32_t> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  int dev       = (argc > 1) ? std::atoi(argv[1]) : 0;
  int stride    = (argc > 2) ? std::atoi(argv[2]) : 128;
  int n_desc    = (argc > 3) ? std::atoi(argv[3]) : 8;
  int probe_idx = (argc > 4) ? std::atoi(argv[4]) : 0;
  int mode      = (argc > 5) ? std::atoi(argv[5]) : 1;
  int sm_a      = (argc > 6) ? std::atoi(argv[6]) : 0;
  int sm_b      = (argc > 7) ? std::atoi(argv[7]) : 1;

  if (n_desc > MAX_DESC) { fprintf(stderr, "n_desc > %d\n", MAX_DESC); return 1; }
  CUDA_CHECK(cudaSetDevice(dev));
  CU_CHECK(cuInit(0));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

  // Align the descriptor array so set/bank bits are determined purely by i*stride.
  void* draw;
  uint8_t* dbase = (uint8_t*)aligned_alloc_pow2((size_t)n_desc * stride, 1 << 16, &draw);
  void* traw;
  uint32_t* tile = (uint32_t*)aligned_alloc_pow2(TILE_BYTES, 4096, &traw);
  CUDA_CHECK(cudaMemset(tile, 0xA5, TILE_BYTES));
  for (int i = 0; i < n_desc; i++) make_tensormap(dbase + (size_t)i * stride, tile);

  Sample* d_out; CUDA_CHECK(cudaMalloc(&d_out, N_ITER * sizeof(Sample)));
  CUDA_CHECK(cudaMemset(d_out, 0, N_ITER * sizeof(Sample)));
  int* d_slot; CUDA_CHECK(cudaMalloc(&d_slot, MAX_SMS * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_slot, 0, MAX_SMS * sizeof(int)));
  int* d_flags; CUDA_CHECK(cudaMalloc(&d_flags, 2 * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_flags, 0, 2 * sizeof(int)));
  int* d_diag; CUDA_CHECK(cudaMalloc(&d_diag, 3 * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_diag, 0, 3 * sizeof(int)));

  granularity_kernel<<<prop.multiProcessorCount * 4, 32, SMEM_SIZE>>>(
      dbase, stride, n_desc, probe_idx, mode, sm_a, sm_b, d_slot, d_flags, d_diag, d_out);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<Sample> h(N_ITER);
  CUDA_CHECK(cudaMemcpy(h.data(), d_out, N_ITER * sizeof(Sample), cudaMemcpyDeviceToHost));

  const bool two_sm_mode = (mode == 2 || mode == 4 || mode == 5);
  int n_valid = N_ITER;
  if (mode == 3) n_valid = 1;                                  // mode 3 stops after one pass
  if (mode == 4 || mode == 5) n_valid = (n_desc < N_ITER) ? n_desc : N_ITER;
  std::vector<uint32_t> pre, post, refill;
  for (int i = 0; i < n_valid; i++) {
    pre.push_back(h[i].pre); post.push_back(h[i].post); refill.push_back(h[i].refill);
  }

  // One CSV row per invocation; the sweep script concatenates them.
  printf("%d,%d,%d,%d,%d,%d,%u,%u,%u\n", stride, n_desc, probe_idx, mode,
         two_sm_mode ? sm_a : -1, two_sm_mode ? sm_b : -1,
         median(pre), median(post), median(refill));
  fprintf(stderr, "[%s] stride=%-5d N=%d k=%-2d mode=%d  pre=%-5u post=%-5u refill=%u",
          prop.name, stride, n_desc, probe_idx, mode,
          median(pre), median(post), median(refill));
  if (two_sm_mode) {
    int diag[3];
    CUDA_CHECK(cudaMemcpy(diag, d_diag, 3 * sizeof(int), cudaMemcpyDeviceToHost));
    const bool ok = (diag[0] == n_valid) && (diag[1] == 0) && (diag[2] == 0);
    fprintf(stderr, "  | handshake %s (A_fences=%d/%d A_timeouts=%d B_timeouts=%d)",
            ok ? "OK" : "BROKEN -- READING INVALID", diag[0], n_valid, diag[1], diag[2]);
  }
  fprintf(stderr, "\n");

  cudaFree(draw); cudaFree(traw); cudaFree(d_out); cudaFree(d_slot);
  cudaFree(d_flags); cudaFree(d_diag);
  return 0;
}
