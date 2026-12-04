// repl_clean_stride.cu
// =====================================================================
// Experiment: descriptor cache capacity, replacement policy, associativity.
//
// Part A - Capacity scan
//   Single CTA: invalidate all -> load desc[0..N-1] -> probe desc[0].
//   Sweep N from 64 to 512; the N where desc[0] flips HIT->MISS is capacity K.
//
// Part B - Fine scan
//   Around the coarse K from Part A, step N by one to pin the exact capacity.
//
// Part C - Replacement policy
//   With K known, distinguish LRU / FIFO / Random via specific access sequences:
//     Test C1 (LRU vs FIFO): fill K -> re-touch desc[0] -> overflow 1
//       LRU: desc[1] evicted (LRU victim), desc[0] kept (MRU)
//       FIFO: desc[0] evicted (first-in), desc[1] kept
//     Test C2 (LRU depth): fill K -> re-touch desc[0..3] -> overflow 4
//       LRU: desc[0..3] all HIT, desc[4..7] MISS
//     Test C3 (FIFO confirm): fill K -> overflow 1 (no re-touch)
//       FIFO: desc[0] evicted
//     Test C4 (determinism): repeat C1 several times, check the result is stable
//
// Part D - Associativity probe
//   Use different DESC_SPACING (128, 256, 512, 1024, 4096).
//   Smaller spacing causing earlier eviction -> set-associative.
//   All spacings giving the same capacity -> fully-associative or hash-indexed.
//
// build: nvcc -arch=sm_90 -O2 -o repl_clean_stride repl_clean_stride.cu -lcuda
// =====================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>

#define CUDA_CHECK(call) do {                                 \
  cudaError_t e = (call);                                     \
  if (e != cudaSuccess) {                                     \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                 \
            __FILE__, __LINE__, cudaGetErrorString(e));       \
    exit(1);                                                  \
  }                                                           \
} while(0)

#define CU_CHECK(call) do {                                   \
  CUresult r = (call);                                        \
  if (r != CUDA_SUCCESS) {                                    \
    const char* msg = nullptr;                                \
    cuGetErrorString(r, &msg);                                \
    fprintf(stderr, "CU error %s:%d: %s\n",                   \
            __FILE__, __LINE__, msg ? msg : "unknown");       \
    exit(1);                                                  \
  }                                                           \
} while(0)

static constexpr int TILE_ELEMS = 32;
static constexpr int TILE_BYTES = TILE_ELEMS * 4;  // 128B
static constexpr int SMEM_SIZE  = 128 + TILE_BYTES;

// --- device helpers ---

__device__ __forceinline__ uint64_t clk64() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint32_t get_smid() {
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  return smid;
}

__device__ __forceinline__ void invalidate_descriptor(const void* p) {
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;"
               :: "l"(p) : "memory");
}

__device__ __forceinline__ void do_tma(const void* desc,
                                       uint64_t* mbar, void* buf) {
  uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(buf));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(ma), "r"(1));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(ma), "r"(TILE_BYTES));
  asm volatile(
    "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes"
    " [%0], [%1, {%3}], [%2];"
    : : "r"(da), "l"(desc), "r"(ma), "r"(0));
  asm volatile(
    "{.reg .pred P; LP: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;"
    "@P bra DN; bra LP; DN:}" :: "r"(ma), "r"(0));
}

__device__ __forceinline__ const void* desc_at(const void* base, int idx, int stride) {
  return (const uint8_t*)base + (int64_t)idx * stride;
}

__device__ void invalidate_range(const void* base, int stride, int count) {
  for (int i = 0; i < count; i++)
    invalidate_descriptor(desc_at(base, i, stride));
  asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ void fill_range(const void* base, int stride,
                           int start, int count,
                           uint64_t* mbar, void* buf) {
  for (int i = start; i < start + count; i++)
    do_tma(desc_at(base, i, stride), mbar, buf);
}

__device__ uint64_t probe_one(const void* base, int stride, int idx,
                              uint64_t* mbar, void* buf) {
  uint64_t t0 = clk64();
  do_tma(desc_at(base, idx, stride), mbar, buf);
  uint64_t t1 = clk64();
  return t1 - t0;
}

// ===========================================
// Part A + B: capacity-scan kernel
// ===========================================
// For each N: invalidate -> fill 0..N-1 -> probe desc[0].
// Only one probe, so the probe itself does not disturb the cache state.

struct CapResult {
  int N;
  uint64_t lat;  // probe desc[0] latency
};

__global__ void capacity_scan_kernel(
    const void* desc_base, int desc_stride, int max_descs,
    const int* test_sizes, int num_tests,
    CapResult* results
) {
  extern __shared__ uint8_t smem[];
  if (threadIdx.x != 0) return;
  uint64_t* mbar = (uint64_t*)smem;
  void* buf = smem + 128;

  for (int t = 0; t < num_tests; t++) {
    int N = test_sizes[t];
    if (N > max_descs) N = max_descs;

    invalidate_range(desc_base, desc_stride, max_descs);
    fill_range(desc_base, desc_stride, 0, N, mbar, buf);
    results[t].N = N;
    results[t].lat = probe_one(desc_base, desc_stride, 0, mbar, buf);
  }
}

// ===========================================
// Capacity-verify kernel: invalidate -> fill N -> probe a given index.
// Used by Part D cross-check (independent kernel, no probe-to-probe interference).
// ===========================================
struct VerifyResult {
  int fill_n;
  int probe_idx;
  uint64_t lat;
};

__global__ void capacity_verify_kernel(
    const void* desc_base, int desc_stride, int max_descs,
    int fill_n, int probe_idx,
    VerifyResult* result) {
  extern __shared__ uint8_t smem[];
  if (threadIdx.x != 0) return;
  uint64_t* mbar = (uint64_t*)smem;
  void* buf = smem + 128;

  if (fill_n > max_descs) fill_n = max_descs;

  invalidate_range(desc_base, desc_stride, max_descs);
  fill_range(desc_base, desc_stride, 0, fill_n, mbar, buf);

  result->fill_n = fill_n;
  result->probe_idx = probe_idx;
  result->lat = probe_one(desc_base, desc_stride, probe_idx, mbar, buf);
}

// ===========================================
// Part C: replacement-policy kernel
// ===========================================
// Each sub-test: invalidate -> fill K -> operation -> probe one target.
// Run each (test, probe_target) combination independently so the probe does not pollute state.

struct ReplResult {
  int test_id;
  int probe_idx;
  uint64_t lat;
};

// test_id:
//   0 = C1-LRU: fill K -> re-touch desc[0] -> overflow 1 -> probe (each target independent)
//   1 = C2-depth: fill K -> re-touch desc[0..3] -> overflow 4 -> probe
//   2 = C3-FIFO: fill K -> overflow 1 (no re-touch) -> probe
//   3 = C4-reverse: fill K -> re-touch desc[K-1..0] (reverse) -> overflow 1 -> probe
__global__ void replacement_test_kernel(
    const void* desc_base, int desc_stride, int max_descs,
    int K,             // cache capacity
    int test_id,
    int probe_idx,     // which desc to probe
    ReplResult* result
) {
  extern __shared__ uint8_t smem[];
  if (threadIdx.x != 0) return;
  uint64_t* mbar = (uint64_t*)smem;
  void* buf = smem + 128;

  invalidate_range(desc_base, desc_stride, max_descs);

  // fill desc[0..K-1]
  fill_range(desc_base, desc_stride, 0, K, mbar, buf);

  if (test_id == 0) {
    // C1: re-touch desc[0] (make MRU), then overflow 1
    do_tma(desc_at(desc_base, 0, desc_stride), mbar, buf);
    do_tma(desc_at(desc_base, K, desc_stride), mbar, buf);

  } else if (test_id == 1) {
    // C2: re-touch desc[0..3], then overflow 4
    for (int i = 0; i < 4; i++)
      do_tma(desc_at(desc_base, i, desc_stride), mbar, buf);
    for (int i = K; i < K + 4; i++)
      do_tma(desc_at(desc_base, i, desc_stride), mbar, buf);

  } else if (test_id == 2) {
    // C3: NO re-touch, just overflow 1
    do_tma(desc_at(desc_base, K, desc_stride), mbar, buf);

  } else if (test_id == 3) {
    // C4: re-touch in REVERSE order (desc[K-1], K-2, ..., 0)
    // After this, desc[0] = MRU, desc[K-1] = LRU
    for (int i = K - 1; i >= 0; i--)
      do_tma(desc_at(desc_base, i, desc_stride), mbar, buf);
    // overflow 1
    do_tma(desc_at(desc_base, K, desc_stride), mbar, buf);
  }

  // probe
  result->test_id = test_id;
  result->probe_idx = probe_idx;
  result->lat = probe_one(desc_base, desc_stride, probe_idx, mbar, buf);
}

// ===========================================
// Part C-v3: probe all entries within a single kernel
// ===========================================
// In one kernel launch: invalidate -> fill -> pattern -> probe ALL.
// Rules out the "cross-kernel PLRU drift" possibility.
// Note: a probe itself modifies the cache (a MISS reloads), which can cause cascade eviction.
// -> cross-check with a forward and a reverse probe pass.

static constexpr int MAX_PROBE = 64;

struct FullProbeResult {
  uint64_t lat[MAX_PROBE];
  int num_probe;
};

__global__ void replacement_fullprobe_kernel(
    const void* desc_base, int desc_stride, int max_descs,
    int K, int test_id, int num_probe, int reverse,
    FullProbeResult* result
) {
  extern __shared__ uint8_t smem[];
  if (threadIdx.x != 0) return;
  uint64_t* mbar = (uint64_t*)smem;
  void* buf = smem + 128;

  invalidate_range(desc_base, desc_stride, max_descs);
  fill_range(desc_base, desc_stride, 0, K, mbar, buf);

  if (test_id == 0) {
    do_tma(desc_at(desc_base, 0, desc_stride), mbar, buf);
    do_tma(desc_at(desc_base, K, desc_stride), mbar, buf);
  } else if (test_id == 1) {
    for (int i = 0; i < 4; i++)
      do_tma(desc_at(desc_base, i, desc_stride), mbar, buf);
    for (int i = K; i < K + 4; i++)
      do_tma(desc_at(desc_base, i, desc_stride), mbar, buf);
  } else if (test_id == 2) {
    do_tma(desc_at(desc_base, K, desc_stride), mbar, buf);
  } else if (test_id == 3) {
    for (int i = K - 1; i >= 0; i--)
      do_tma(desc_at(desc_base, i, desc_stride), mbar, buf);
    do_tma(desc_at(desc_base, K, desc_stride), mbar, buf);
  }

  result->num_probe = num_probe;
  if (reverse) {
    for (int p = num_probe - 1; p >= 0; p--)
      result->lat[p] = probe_one(desc_base, desc_stride, p, mbar, buf);
  } else {
    for (int p = 0; p < num_probe; p++)
      result->lat[p] = probe_one(desc_base, desc_stride, p, mbar, buf);
  }
}

// --- L2 warmup ---
__global__ void warmup_l2(const uint32_t* data, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { volatile uint32_t s = data[i]; (void)s; }
}

// ===========================================
// Host
// ===========================================
void create_descriptors(uint32_t* d_data, uint8_t* d_desc_mem,
                        int num_descs, int desc_spacing) {
  CUtensorMap* h = nullptr;
  CUDA_CHECK(cudaMallocHost(&h, num_descs * sizeof(CUtensorMap)));
  for (int i = 0; i < num_descs; i++) {
    uint32_t* base = d_data + (size_t)i * (desc_spacing / sizeof(uint32_t));
    uint64_t gd[1] = { TILE_ELEMS };
    uint64_t gs[1] = { 0 };
    uint32_t bd[1] = { TILE_ELEMS };
    uint32_t es[1] = { 1 };
    CU_CHECK(cuTensorMapEncodeTiled(
      &h[i], CU_TENSOR_MAP_DATA_TYPE_UINT32, 1, base,
      gd, gs, bd, es,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  for (int i = 0; i < num_descs; i++) {
    CUDA_CHECK(cudaMemcpy(d_desc_mem + (size_t)i * desc_spacing,
                           &h[i], sizeof(CUtensorMap), cudaMemcpyHostToDevice));
  }
  CUDA_CHECK(cudaFreeHost(h));
}

void do_l2_warmup(uint32_t* d_data, size_t bytes) {
  int n = (int)(bytes / sizeof(uint32_t));
  int t = 256, b = (n + t - 1) / t;
  warmup_l2<<<b, t>>>(d_data, n);
  CUDA_CHECK(cudaDeviceSynchronize());
}

int main(int argc, char** argv) {
  CUDA_CHECK(cudaSetDevice(0));
  CU_CHECK(cuInit(0));

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("================================================================\n");
  printf("  Descriptor cache: capacity & replacement-policy probe\n");
  printf("================================================================\n");
  printf("GPU: %s, SMs: %d\n\n", prop.name, prop.multiProcessorCount);

  // parameters (DESC_SPACE can be overridden on the command line: argv[1] = stride in bytes)
  const int MAX_DESCS   = 512;
  const int DESC_SPACE  = (argc > 1) ? atoi(argv[1]) : 4096;
  printf("[config] DESC_SPACE (stride) = %d bytes, MAX_DESCS = %d\n\n",
         DESC_SPACE, MAX_DESCS);

  // allocate
  size_t data_sz = (size_t)MAX_DESCS * DESC_SPACE;
  uint32_t* d_data;
  CUDA_CHECK(cudaMalloc(&d_data, data_sz));
  CUDA_CHECK(cudaMemset(d_data, 0xAB, data_sz));

  // base offset (argv[2]) shifts the absolute desc address to dodge way-hash
  // collisions while keeping stride fixed (so all descs stay in the same set).
  const size_t BASE_OFF = (argc > 2) ? (size_t)atoi(argv[2]) : 0;
  printf("[config] BASE_OFF = %zu bytes\n", BASE_OFF);
  uint8_t* d_desc_raw;
  CUDA_CHECK(cudaMalloc(&d_desc_raw, data_sz + BASE_OFF));
  CUDA_CHECK(cudaMemset(d_desc_raw, 0, data_sz + BASE_OFF));
  uint8_t* d_desc = d_desc_raw + BASE_OFF;
  create_descriptors(d_data, d_desc, MAX_DESCS, DESC_SPACE);

  do_l2_warmup(d_data, data_sz);
  do_l2_warmup((uint32_t*)d_desc, data_sz);

  // =============== Part A: coarse scan ===============
  printf("================================================================\n");
  printf("  Part A: coarse capacity scan (probe desc[0] after loading N descriptors)\n");
  printf("================================================================\n");

  std::vector<int> coarse_sizes = {
    64, 128, 192, 224, 256, 272, 288, 304, 320,
    336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512
  };
  int num_coarse = (int)coarse_sizes.size();

  int* d_sizes;
  CUDA_CHECK(cudaMalloc(&d_sizes, num_coarse * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_sizes, coarse_sizes.data(),
                         num_coarse * sizeof(int), cudaMemcpyHostToDevice));

  CapResult* d_cap;
  CUDA_CHECK(cudaMalloc(&d_cap, num_coarse * sizeof(CapResult)));

  capacity_scan_kernel<<<1, 32, SMEM_SIZE>>>(
    d_desc, DESC_SPACE, MAX_DESCS, d_sizes, num_coarse, d_cap);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<CapResult> cap(num_coarse);
  CUDA_CHECK(cudaMemcpy(cap.data(), d_cap,
                         num_coarse * sizeof(CapResult), cudaMemcpyDeviceToHost));

  int eviction_threshold = -1;
  int last_hit_N = 0;

  printf("  %5s  %8s  %s\n", "N", "desc[0]", "verdict");
  for (auto& c : cap) {
    bool hit = c.lat < 500;
    printf("  %5d  %8lu  %s\n", c.N, (unsigned long)c.lat,
           hit ? "HIT  (capacity >= N)" : "MISS (capacity < N, desc[0] evicted)");
    if (hit) last_hit_N = c.N;
    if (!hit && eviction_threshold < 0) eviction_threshold = c.N;
  }

  if (eviction_threshold < 0) {
    printf("\n  * desc[0] always HIT -> capacity >= %d\n", MAX_DESCS);
    printf("  need more descriptors to find the capacity ceiling\n");
    eviction_threshold = MAX_DESCS;
    last_hit_N = MAX_DESCS;
  } else {
    printf("\n  * coarse capacity: %d <= capacity < %d\n", last_hit_N, eviction_threshold);
  }

  // =============== Part B: fine scan ===============
  printf("\n================================================================\n");
  printf("  Part B: fine scan (step N to pin the exact capacity)\n");
  printf("================================================================\n");

  int lo = (last_hit_N > 0) ? last_hit_N : 1;   // N=0 fills nothing, always MISS; skip it
  int hi = (eviction_threshold < MAX_DESCS) ? eviction_threshold : MAX_DESCS;
  if (hi - lo > 1) {
    std::vector<int> fine_sizes;
    for (int n = lo; n <= hi && n <= MAX_DESCS; n++)
      fine_sizes.push_back(n);

    int num_fine = (int)fine_sizes.size();
    CUDA_CHECK(cudaFree(d_sizes));
    CUDA_CHECK(cudaMalloc(&d_sizes, num_fine * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_sizes, fine_sizes.data(),
                           num_fine * sizeof(int), cudaMemcpyHostToDevice));

    CapResult* d_fine;
    CUDA_CHECK(cudaMalloc(&d_fine, num_fine * sizeof(CapResult)));

    do_l2_warmup(d_data, data_sz);
    do_l2_warmup((uint32_t*)d_desc, data_sz);

    capacity_scan_kernel<<<1, 32, SMEM_SIZE>>>(
      d_desc, DESC_SPACE, MAX_DESCS, d_sizes, num_fine, d_fine);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<CapResult> fine(num_fine);
    CUDA_CHECK(cudaMemcpy(fine.data(), d_fine,
                           num_fine * sizeof(CapResult), cudaMemcpyDeviceToHost));

    int exact_K = -1;
    for (auto& c : fine) {
      bool hit = c.lat < 500;
      printf("  N=%3d  desc[0]=%6lu  %s\n", c.N, (unsigned long)c.lat,
             hit ? "HIT" : "MISS");
      if (hit) exact_K = c.N;
    }

    if (exact_K > 0) {
      printf("\n  ** Descriptor cache capacity = %d entries\n", exact_K);
      printf("     (load %d -> desc[0] HIT; load %d -> desc[0] MISS)\n",
             exact_K, exact_K + 1);
    }
    CUDA_CHECK(cudaFree(d_fine));
    last_hit_N = exact_K > 0 ? exact_K : last_hit_N;
  } else {
    printf("  (coarse scan already precise enough)\n");
  }

  int K = last_hit_N;  // known capacity
  printf("\n  using K=%d for the replacement-policy tests\n", K);

  // =============== Part C: replacement policy ===============
  printf("\n================================================================\n");
  printf("  Part C: replacement-policy probe (K=%d)\n", K);
  printf("================================================================\n");

  if (K + 8 > MAX_DESCS) {
    printf("  [warn] K + 8 > MAX_DESCS, cannot run the replacement-policy test\n");
    printf("  need more descriptors (current MAX_DESCS=%d)\n", MAX_DESCS);
  } else {
    // ------------------------------------------
    // Method 1: probe all entries in a single kernel
    //   rules out the "cross-kernel PLRU drift" hypothesis
    //   note: a probe modifies the cache, which can cause cascade eviction
    //   -> cross-check with a forward + a reverse probe pass
    // ------------------------------------------

    printf("\n  ==== Method 1: single-kernel full probe (forward+reverse) ====\n");

    FullProbeResult* d_fp;
    CUDA_CHECK(cudaMalloc(&d_fp, sizeof(FullProbeResult)));
    FullProbeResult h_fp;

    auto run_fullprobe = [&](int test_id, int num_probe, int reverse,
                             const char* label) {
      do_l2_warmup(d_data, data_sz);
      do_l2_warmup((uint32_t*)d_desc, data_sz);
      replacement_fullprobe_kernel<<<1, 32, SMEM_SIZE>>>(
        d_desc, DESC_SPACE, MAX_DESCS, K, test_id, num_probe, reverse, d_fp);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&h_fp, d_fp, sizeof(FullProbeResult),
                             cudaMemcpyDeviceToHost));

      printf("\n  [%s] (%s probe):\n", label, reverse ? "reverse" : "forward");
      std::vector<int> miss_list;
      for (int p = 0; p < num_probe; p++) {
        bool hit = h_fp.lat[p] < 500;
        if (!hit) miss_list.push_back(p);
      }
      for (int p = 0; p < num_probe; p++) {
        bool hit = h_fp.lat[p] < 500;
        printf("    desc[%3d]: %6lu  %s",
               p, (unsigned long)h_fp.lat[p], hit ? "HIT " : "MISS");
        if (!hit) printf("  <- EVICTED");
        printf("\n");
      }
      printf("    -- MISS summary (%d): ", (int)miss_list.size());
      for (int i = 0; i < (int)miss_list.size(); i++)
        printf("desc[%d]%s", miss_list[i],
               i+1<(int)miss_list.size() ? ", " : "\n");
      if (miss_list.empty()) printf("NONE\n");
      return miss_list;
    };

    struct TestDef { int id; int overflow; const char* name; const char* desc; };
    TestDef tests[] = {
      {4, 0, "C0", "pure fill, no overflow/retouch (way-hash collision baseline)"},
      {2, 1, "C3", "fill -> overflow 1 (no re-touch)"},
      {0, 1, "C1", "fill -> re-touch desc[0] -> overflow 1"},
      {3, 1, "C4", "fill -> reverse re-touch -> overflow 1"},
      {1, 4, "C2", "fill -> re-touch 0..3 -> overflow 4"},
    };

    for (auto& t : tests) {
      int np = K + t.overflow + 1;
      if (np > MAX_PROBE) np = MAX_PROBE;
      printf("\n  -- %s: %s --\n", t.name, t.desc);
      auto fwd = run_fullprobe(t.id, np, 0, (std::string(t.name)+"-forward").c_str());
      auto rev = run_fullprobe(t.id, np, 1, (std::string(t.name)+"-reverse").c_str());

      printf("    -- forward vs reverse comparison:\n");
      printf("       forward MISS: ");
      for (int m : fwd) printf("%d ", m);
      printf("(%d)\n", (int)fwd.size());
      printf("       reverse MISS: ");
      for (int m : rev) printf("%d ", m);
      printf("(%d)\n", (int)rev.size());

      std::vector<int> common;
      for (int m : fwd)
        for (int n : rev)
          if (m == n) { common.push_back(m); break; }
      printf("       intersection (truly evicted): ");
      for (int m : common) printf("desc[%d] ", m);
      printf("(%d)\n", (int)common.size());
      printf("       forward-only extra MISS: ");
      for (int m : fwd) {
        bool in_common = false;
        for (int c : common) if (m == c) in_common = true;
        if (!in_common) printf("desc[%d] ", m);
      }
      printf("(cascade from forward probe)\n");
      printf("       reverse-only extra MISS: ");
      for (int m : rev) {
        bool in_common = false;
        for (int c : common) if (m == c) in_common = true;
        if (!in_common) printf("desc[%d] ", m);
      }
      printf("(cascade from reverse probe)\n");
    }

    // ------------------------------------------
    // Method 2: independent kernel, repeat 5x, verify determinism
    //   run each (test_id, probe_idx) 5 times
    //   5/5 MISS -> deterministic victim
    //   partial MISS -> non-deterministic (PLRU drift)
    // ------------------------------------------

    printf("\n\n  ==== Method 2: independent kernel, 5 repeats (determinism check) ====\n");

    ReplResult* d_repl;
    CUDA_CHECK(cudaMalloc(&d_repl, sizeof(ReplResult)));
    ReplResult h_repl;

    auto run_repl = [&](int test_id, int probe_idx) -> uint64_t {
      do_l2_warmup(d_data, data_sz);
      do_l2_warmup((uint32_t*)d_desc, data_sz);
      replacement_test_kernel<<<1, 32, SMEM_SIZE>>>(
        d_desc, DESC_SPACE, MAX_DESCS, K, test_id, probe_idx, d_repl);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&h_repl, d_repl, sizeof(ReplResult),
                             cudaMemcpyDeviceToHost));
      return h_repl.lat;
    };

    const int REPEATS = 5;

    for (auto& t : tests) {
      int np = K + t.overflow;
      printf("\n  -- %s: %s (each entry repeated %d times) --\n",
             t.name, t.desc, REPEATS);

      for (int p = 0; p <= np; p++) {
        int miss_count = 0;
        uint64_t lats[REPEATS];
        for (int r = 0; r < REPEATS; r++) {
          lats[r] = run_repl(t.id, p);
          if (lats[r] >= 500) miss_count++;
        }
        if (miss_count > 0) {
          printf("    desc[%3d]: MISS %d/%d  lats=[", p, miss_count, REPEATS);
          for (int r = 0; r < REPEATS; r++)
            printf("%lu%s", (unsigned long)lats[r], r<REPEATS-1?",":"");
          printf("]  %s\n",
                 miss_count == REPEATS ? "<- deterministic MISS" :
                 miss_count > REPEATS/2 ? "<- likely MISS" : "<- non-deterministic");
        }
      }
    }

    // -- summary --
    printf("\n  ==== Part C summary ====\n");
    printf("  Method 1 (single kernel): intersection of forward and reverse MISS = truly evicted entries\n");
    printf("    (MISS outside the intersection is cascade eviction caused by the probe itself)\n");
    printf("  Method 2 (5x repeats): confirm whether eviction is deterministic\n");
    printf("    5/5 MISS = deterministic victim, <5/5 = non-deterministic (PLRU state drift)\n");

    CUDA_CHECK(cudaFree(d_repl));
    CUDA_CHECK(cudaFree(d_fp));
  }

  // =============== Part D: associativity probe (improved: dual-probe cross-check) ===============
  printf("\n================================================================\n");
  printf("  Part D: associativity probe (improved: dual-probe cross-check)\n");
  printf("================================================================\n");
  printf("  improvement 1: wider scan range (stride=128/256 can reach 1024+ entries)\n");
  printf("  improvement 2: at the capacity boundary, probe both desc[0] and desc[N-1]:\n");
  printf("    desc[0]   = oldest entry (PLRU should evict first)\n");
  printf("    desc[N-1] = newest entry (MRU, should always HIT)\n");
  printf("    - desc[0] MISS + desc[N-1] HIT -> normal PLRU overflow (result trustworthy)\n");
  printf("    - both MISS -> way-hash collision (result needs checking)\n\n");

  VerifyResult* d_vfy;
  CUDA_CHECK(cudaMalloc(&d_vfy, sizeof(VerifyResult)));
  VerifyResult h_vfy;

  int spacings_d[] = {128, 256, 512, 1024, 2048, 4096};

  for (int sp : spacings_d) {
    int max_d = std::min(2048, (int)(4ULL * 1024 * 1024 / sp));
    if (max_d < 64) max_d = 64;

    size_t alloc_sz = (size_t)max_d * sp;
    uint8_t* d_desc2;
    uint32_t* d_data2;
    CUDA_CHECK(cudaMalloc(&d_data2, alloc_sz));
    CUDA_CHECK(cudaMemset(d_data2, 0xCD, alloc_sz));
    CUDA_CHECK(cudaMalloc(&d_desc2, alloc_sz));
    CUDA_CHECK(cudaMemset(d_desc2, 0, alloc_sz));
    create_descriptors(d_data2, d_desc2, max_d, sp);
    do_l2_warmup(d_data2, alloc_sz);
    do_l2_warmup((uint32_t*)d_desc2, alloc_sz);

    // coarse scan (powers of 2)
    std::vector<int> coarse;
    for (int n = 16; n <= max_d; n *= 2) coarse.push_back(n);
    int nc = (int)coarse.size();
    int* d_cn;
    CUDA_CHECK(cudaMalloc(&d_cn, nc * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_cn, coarse.data(), nc * sizeof(int), cudaMemcpyHostToDevice));
    CapResult* d_cr;
    CUDA_CHECK(cudaMalloc(&d_cr, nc * sizeof(CapResult)));

    capacity_scan_kernel<<<1, 32, SMEM_SIZE>>>(d_desc2, sp, max_d, d_cn, nc, d_cr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<CapResult> cr(nc);
    CUDA_CHECK(cudaMemcpy(cr.data(), d_cr, nc * sizeof(CapResult), cudaMemcpyDeviceToHost));

    int coarse_hit = -1, coarse_miss = -1;
    for (auto& c : cr) {
      if (c.lat < 500) coarse_hit = c.N;
      else if (coarse_miss < 0) coarse_miss = c.N;
    }
    CUDA_CHECK(cudaFree(d_cn));
    CUDA_CHECK(cudaFree(d_cr));

    // fine scan (around the transition)
    int lo = (coarse_hit > 0) ? coarse_hit : 1;
    int hi = (coarse_miss > 0) ? coarse_miss : max_d;
    if (hi > max_d) hi = max_d;

    std::vector<int> fine;
    for (int n = lo; n <= hi && n <= max_d; n++) fine.push_back(n);
    int nf = (int)fine.size();
    CUDA_CHECK(cudaMalloc(&d_cn, nf * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_cn, fine.data(), nf * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_cr, nf * sizeof(CapResult)));

    do_l2_warmup(d_data2, alloc_sz);
    do_l2_warmup((uint32_t*)d_desc2, alloc_sz);
    capacity_scan_kernel<<<1, 32, SMEM_SIZE>>>(d_desc2, sp, max_d, d_cn, nf, d_cr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<CapResult> fr(nf);
    CUDA_CHECK(cudaMemcpy(fr.data(), d_cr, nf * sizeof(CapResult), cudaMemcpyDeviceToHost));

    printf("  spacing=%5d (max_descs=%d)\n", sp, max_d);
    int cap_at_sp = -1;
    for (auto& c : fr) {
      bool hit = c.lat < 500;
      printf("    N=%4d  desc[0]=%6lu  %s\n", c.N, (unsigned long)c.lat, hit ? "HIT" : "MISS");
      if (hit) cap_at_sp = c.N;
    }
    CUDA_CHECK(cudaFree(d_cn));
    CUDA_CHECK(cudaFree(d_cr));

    if (cap_at_sp <= 0) {
      printf("    -> anomaly: desc[0] always MISS\n\n");
    } else {
      printf("    -> capacity at spacing %d = %d entries\n", sp, cap_at_sp);

      // cross-check: probe desc[0] vs desc[N-1]
      printf("    -- cross-check (3x repeats) --\n");
      const int VR = 3;
      for (int n = cap_at_sp; n <= cap_at_sp + 2 && n <= max_d; n++) {
        uint64_t l0[3], lL[3];
        int m0 = 0, mL = 0;
        for (int r = 0; r < VR; r++) {
          do_l2_warmup(d_data2, alloc_sz);
          do_l2_warmup((uint32_t*)d_desc2, alloc_sz);
          capacity_verify_kernel<<<1, 32, SMEM_SIZE>>>(
            d_desc2, sp, max_d, n, 0, d_vfy);
          CUDA_CHECK(cudaGetLastError());
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaMemcpy(&h_vfy, d_vfy, sizeof(VerifyResult),
                                 cudaMemcpyDeviceToHost));
          l0[r] = h_vfy.lat;
          if (l0[r] >= 500) m0++;
        }
        for (int r = 0; r < VR; r++) {
          do_l2_warmup(d_data2, alloc_sz);
          do_l2_warmup((uint32_t*)d_desc2, alloc_sz);
          capacity_verify_kernel<<<1, 32, SMEM_SIZE>>>(
            d_desc2, sp, max_d, n, n - 1, d_vfy);
          CUDA_CHECK(cudaGetLastError());
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaMemcpy(&h_vfy, d_vfy, sizeof(VerifyResult),
                                 cudaMemcpyDeviceToHost));
          lL[r] = h_vfy.lat;
          if (lL[r] >= 500) mL++;
        }

        const char* verdict;
        if      (m0 == 0 && mL == 0) verdict = "both HIT (cap >= N)";
        else if (m0 > 0  && mL == 0) verdict = "PLRU overflow OK";
        else if (m0 == 0 && mL > 0)  verdict = "WAY-HASH on desc[N-1]!";
        else                          verdict = "BOTH MISS!";

        printf("    N=%4d: desc[0]=[%lu,%lu,%lu](%s) desc[%d]=[%lu,%lu,%lu](%s) -> %s\n",
               n,
               (unsigned long)l0[0], (unsigned long)l0[1], (unsigned long)l0[2],
               m0 ? "MISS" : "HIT ",
               n - 1,
               (unsigned long)lL[0], (unsigned long)lL[1], (unsigned long)lL[2],
               mL ? "MISS" : "HIT ",
               verdict);
      }
      printf("\n");
    }

    CUDA_CHECK(cudaFree(d_data2));
    CUDA_CHECK(cudaFree(d_desc2));
  }

  CUDA_CHECK(cudaFree(d_vfy));

  // =============== summary ===============
  printf("================================================================\n");
  printf("  analysis guide\n");
  printf("================================================================\n");
  printf("  Part A/B: capacity K = the N where desc[0] flips HIT->MISS\n");
  printf("  Part C: replacement policy (Tree-PLRU check)\n");
  printf("  Part D (improved):\n");
  printf("    smaller spacing -> larger capacity -> set-associative (spread over more sets)\n");
  printf("    larger spacing -> smaller capacity -> set-associative (concentrated in fewer sets)\n");
  printf("    capacity * spacing = constant -> set count = constant / spacing_per_set\n");
  printf("    cross-check:\n");
  printf("      desc[0] MISS + desc[N-1] HIT -> normal PLRU overflow, capacity trustworthy\n");
  printf("      desc[N-1] MISS -> way-hash collision, capacity may be underestimated\n");
  printf("      both MISS -> data anomaly, needs checking\n");
  printf("\nDone.\n");

  CUDA_CHECK(cudaFree(d_data));
  CUDA_CHECK(cudaFree(d_desc_raw));
  CUDA_CHECK(cudaFree(d_sizes));
  CUDA_CHECK(cudaFree(d_cap));
  return 0;
}
