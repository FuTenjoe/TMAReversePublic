// sm_pair_sharing.cu
// =====================================================================
// Cross-SM descriptor-cache sharing disproof experiment.
//
// Hypothesis: the TMA descriptor cache may not be SM-private but shared by a
//       set of SMs (e.g. per-GPC or per-TPC). The earlier sm_cache_sharing
//       averaged 77 cross-SM victims into one number and could not resolve
//       subset sharing.
//
// Method:
//   Attacker (SMID chosen by host, rotated each round):
//     1. IVALL all 64 descriptors (clears the whole GPU's desc cache)
//     2. TMA load desc[0..31] (attacker_desc) in order
//     3. desc[32..63] (control_desc) are not loaded, as the victim's MISS baseline
//
//   Victim (one non-attacker CTA per SM):
//     for i in 0..31: probe attacker_desc[i] -> 32 independent HIT/MISS decisions
//     for i in 0..31: probe control_desc[i]  -> 32 MISS baselines
//
// Isolating L2 effects (method 1 + method 4):
//   method 4: all 64 descriptors' globalAddress point to the same 128B tile
//           -> tensor data occupies 1 L2 line, permanent L2 hit after the first probe
//   method 1: L2-warm the shared tile + descriptor metadata before the kernel
//
// Decision (per victim SMID):
//   att_hits ~ 0, ctl_hits ~ 0 -> not shared with the attacker (cache private)
//   att_hits ~ 32, ctl_hits ~ 0 -> shares the same desc cache with the attacker
//   att_hits ~ 32, ctl_hits ~ 32 -> measurement polluted (check L2 warmup)
//
// Descriptor layout (DESC_SPACING=128):
//   desc[i] sits at offset i*128 in GPU memory
//   addr[11:7] = i & 0x1F (cache set)
//   addr[16:12] separates attacker(0..31) vs control(32..63) -> different way_hash
//   the two groups do not collide; the 32 entries the attacker fills coexist with the control probe
//
// Output:
//   stdout: full CSV data, so `> file.csv` captures everything and leaves the
//           terminal clean. Format:
//     round,attacker_smid,victim_smid,group,idx,latency
//     group: 0=attacker_desc, 1=control_desc
//   stderr: quiet by default; pass --verbose (-v) for the per-round per-SM
//           summary (att_hits / ctl_hits / avg latency).
//
// build: nvcc -arch=sm_90 -O2 -o sm_pair_sharing sm_pair_sharing.cu -lcuda
// run:   ./sm_pair_sharing > sm_pair_sharing.csv          (clean; add -v to see progress)
// =====================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <string>

#define CUDA_CHECK(call) do {                                       \
  cudaError_t e = (call);                                           \
  if (e != cudaSuccess) {                                           \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                       \
            __FILE__, __LINE__, cudaGetErrorString(e));             \
    std::exit(1);                                                   \
  }                                                                 \
} while(0)

#define CU_CHECK(call) do {                                         \
  CUresult r = (call);                                              \
  if (r != CUDA_SUCCESS) {                                          \
    const char* msg = nullptr;                                      \
    cuGetErrorString(r, &msg);                                      \
    fprintf(stderr, "CU error %s:%d: %s\n",                         \
            __FILE__, __LINE__, msg ? msg : "unknown");             \
    std::exit(1);                                                   \
  }                                                                 \
} while(0)

static constexpr int TILE_ELEMS     = 32;
static constexpr int TILE_BYTES     = TILE_ELEMS * 4;     // 128B
static constexpr int NUM_ATTACK     = 32;
static constexpr int NUM_CTRL       = 32;
static constexpr int NUM_DESCS      = NUM_ATTACK + NUM_CTRL;
static constexpr int DESC_SPACING   = 128;                // CUtensorMap = 128B, packed
static constexpr int MAX_SMS        = 256;
static constexpr uint64_t HIT_THR   = 500;                // < 500 cycles counts as HIT

static constexpr int SMEM_SIZE      = 128 + TILE_BYTES;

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

__device__ __forceinline__ void invalidate_descriptor(const void* desc_ptr) {
  asm volatile(
    "fence.proxy.tensormap::generic.acquire.gpu [%0], 128;"
    :: "l"(desc_ptr) : "memory");
}

__device__ __forceinline__ void tma_mbar_setup(uint64_t* smem_mbar) {
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
               :: "r"(mbar_addr), "r"(1));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(mbar_addr), "r"(TILE_BYTES));
}

__device__ __forceinline__ void tma_load_async(const void* desc_ptr,
                                                uint64_t* smem_mbar,
                                                void* smem_dst,
                                                int crd0) {
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
  uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile(
    "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes"
    " [%0], [%1, {%3}], [%2];\n"
    :
    : "r"(dst_addr), "l"(desc_ptr), "r"(mbar_addr), "r"(crd0));
}

__device__ __forceinline__ void tma_wait(uint64_t* smem_mbar) {
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_mbar));
  asm volatile(
    "{\n"
    ".reg .pred P1;\n"
    "WAIT_LP:\n"
    "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
    "@P1 bra WAIT_DN;\n"
    "bra WAIT_LP;\n"
    "WAIT_DN:\n"
    "}\n"
    :: "r"(mbar_addr), "r"(0));
}

__device__ __forceinline__ void do_tma(const void* desc_ptr,
                                       uint64_t* smem_mbar,
                                       void* smem_dst) {
  tma_mbar_setup(smem_mbar);
  tma_load_async(desc_ptr, smem_mbar, smem_dst, 0);
  tma_wait(smem_mbar);
}

__global__ void warmup_l2_data(const uint32_t* data, int total_elems) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total_elems) {
    volatile uint32_t sink = data[idx];
    (void)sink;
  }
}

struct ProbeResult {
  uint32_t smid;
  uint32_t role;                       // 0=attacker, 1=victim, 2=unused
  uint64_t self_hit;                   // attacker self-probe
  uint64_t att_lat[NUM_ATTACK];        // victim probe attacker_desc[i]
  uint64_t ctl_lat[NUM_CTRL];          // victim probe control_desc[i]
};

__global__ void probe_pair_sharing(
    const void* __restrict__ desc_base,
    int         desc_stride_bytes,
    int         attacker_target_smid,
    ProbeResult* __restrict__ results,
    uint32_t*   __restrict__ attacker_smid_out,
    int*        __restrict__ attacker_done,
    int*        __restrict__ attacker_slots,
    int*        __restrict__ victim_slots
) {
  extern __shared__ uint8_t smem[];
  if (threadIdx.x != 0) return;

  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem);
  void*     buf  = smem + 128;

  uint32_t smid = get_smid();

  ProbeResult res;
  res.smid = smid;
  res.role = 2;
  res.self_hit = 0;
  for (int i = 0; i < NUM_ATTACK; i++) res.att_lat[i] = 0;
  for (int i = 0; i < NUM_CTRL;   i++) res.ctl_lat[i] = 0;

  const uint8_t* base = (const uint8_t*)desc_base;
  #define DESC_PTR(idx) ((const void*)(base + (int64_t)(idx) * desc_stride_bytes))

  bool is_attacker = false;
  if ((int)smid == attacker_target_smid) {
    int slot = atomicAdd(&attacker_slots[smid], 1);
    if (slot == 0) is_attacker = true;
  }

  if (is_attacker) {
    res.role = 0;

    // IVALL all 64 descriptors -> clear the whole GPU's desc cache
    for (int i = 0; i < NUM_DESCS; i++) {
      invalidate_descriptor(DESC_PTR(i));
    }
    asm volatile("fence.sc.gpu;" ::: "memory");

    // load the 32 attacker_desc into cache (control_desc untouched)
    for (int i = 0; i < NUM_ATTACK; i++) {
      do_tma(DESC_PTR(i), mbar, buf);
    }

    // self-check: attacker_desc[0] must HIT
    uint64_t t0 = clk64();
    do_tma(DESC_PTR(0), mbar, buf);
    uint64_t t1 = clk64();
    res.self_hit = t1 - t0;

    *attacker_smid_out = smid;
    __threadfence();
    atomicExch(attacker_done, 1);

    results[blockIdx.x] = res;
    return;
  }

  // non-attacker CTA: wait for the attacker to finish
  while (atomicAdd(attacker_done, 0) == 0) { /* spin */ }
  __threadfence();

  // pick one victim per SM
  int vr = atomicAdd(&victim_slots[smid], 1);
  if (vr != 0) {
    results[blockIdx.x] = res;
    return;
  }

  res.role = 1;

  // probe attacker_desc[0..31] (before control, so the control probe does not pollute cache state)
  for (int i = 0; i < NUM_ATTACK; i++) {
    uint64_t t0 = clk64();
    do_tma(DESC_PTR(i), mbar, buf);
    uint64_t t1 = clk64();
    res.att_lat[i] = t1 - t0;
  }

  // probe control_desc[0..31] (always MISS, the attacker never loaded them)
  for (int i = 0; i < NUM_CTRL; i++) {
    uint64_t t0 = clk64();
    do_tma(DESC_PTR(NUM_ATTACK + i), mbar, buf);
    uint64_t t1 = clk64();
    res.ctl_lat[i] = t1 - t0;
  }

  results[blockIdx.x] = res;

  #undef DESC_PTR
}

static int parse_int_arg(int argc, char** argv, const char* key, int def) {
  for (int i = 1; i + 1 < argc; i++) {
    if (std::string(argv[i]) == key) return std::atoi(argv[i+1]);
  }
  return def;
}

int main(int argc, char** argv) {
  CUDA_CHECK(cudaSetDevice(0));
  CU_CHECK(cuInit(0));

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int num_sms = prop.multiProcessorCount;

  int num_rounds = parse_int_arg(argc, argv, "--rounds", num_sms);

  // default: attacker SMID starts at 0, step 1, covering the first num_rounds SMs
  // tunable via --start-smid / --step
  int start_smid = parse_int_arg(argc, argv, "--start-smid", 0);
  int step       = parse_int_arg(argc, argv, "--step", 1);

  // Quiet by default: stdout carries only the CSV, so `> file.csv` leaves the
  // terminal clean. Pass --verbose (-v) for the per-round, per-SM diagnostics.
  bool verbose = false;
  for (int i = 1; i < argc; i++) {
    std::string a(argv[i]);
    if (a == "--verbose" || a == "-v") verbose = true;
  }

  if (verbose) {
    fprintf(stderr, "===============================================================\n");
    fprintf(stderr, "  sm_pair_sharing: cross-SM descriptor-cache sharing disproof\n");
    fprintf(stderr, "===============================================================\n");
    fprintf(stderr, "GPU: %s, SMs: %d, Clock: %d MHz\n",
            prop.name, num_sms, prop.clockRate / 1000);
    fprintf(stderr, "NUM_ATTACK=%d  NUM_CTRL=%d  DESC_SPACING=%d  HIT_THR=%lu cycles\n",
            NUM_ATTACK, NUM_CTRL, DESC_SPACING, (unsigned long)HIT_THR);
    fprintf(stderr, "Rounds=%d  start_smid=%d  step=%d\n\n",
            num_rounds, start_smid, step);
  }

  // ---- shared 128B tensor tile (method 4: all descs point here) ----
  // over-allocate 256B for 128B alignment
  uint32_t* d_tile_raw;
  CUDA_CHECK(cudaMalloc(&d_tile_raw, 256));
  CUDA_CHECK(cudaMemset(d_tile_raw, 0xAB, 256));
  uintptr_t aligned = ((uintptr_t)d_tile_raw + 127ULL) & ~127ULL;
  uint32_t* d_tile = reinterpret_cast<uint32_t*>(aligned);

  // ---- create 64 descriptors (all pointing at d_tile) ----
  CUtensorMap* h_descs;
  CUDA_CHECK(cudaMallocHost(&h_descs, NUM_DESCS * sizeof(CUtensorMap)));
  for (int i = 0; i < NUM_DESCS; i++) {
    uint64_t globalDim[1]    = { TILE_ELEMS };
    uint64_t globalStride[1] = { 0 };
    uint32_t boxDim[1]       = { TILE_ELEMS };
    uint32_t elemStride[1]   = { 1 };
    CU_CHECK(cuTensorMapEncodeTiled(
      &h_descs[i],
      CU_TENSOR_MAP_DATA_TYPE_UINT32,
      1, d_tile,
      globalDim, globalStride, boxDim, elemStride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    ));
  }

  // ---- place descriptor metadata in GPU memory (stride=128, packed) ----
  uint8_t* d_desc_mem;
  size_t desc_mem_size = (size_t)NUM_DESCS * DESC_SPACING;
  CUDA_CHECK(cudaMalloc(&d_desc_mem, desc_mem_size));
  CUDA_CHECK(cudaMemset(d_desc_mem, 0, desc_mem_size));
  for (int i = 0; i < NUM_DESCS; i++) {
    CUDA_CHECK(cudaMemcpy(
      d_desc_mem + (size_t)i * DESC_SPACING,
      &h_descs[i], sizeof(CUtensorMap),
      cudaMemcpyHostToDevice));
  }

  int num_ctas = num_sms * 4;
  ProbeResult* d_results;
  CUDA_CHECK(cudaMalloc(&d_results, num_ctas * sizeof(ProbeResult)));

  uint32_t* d_attacker_smid;
  int* d_attacker_done;
  int* d_attacker_slots;
  int* d_victim_slots;
  CUDA_CHECK(cudaMalloc(&d_attacker_smid, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_attacker_done, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_attacker_slots, MAX_SMS * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_victim_slots,   MAX_SMS * sizeof(int)));

  // CSV header
  printf("round,attacker_smid,victim_smid,group,idx,latency\n");

  for (int round = 0; round < num_rounds; round++) {
    int target_smid = (start_smid + round * step) % num_sms;

    CUDA_CHECK(cudaMemset(d_results, 0, num_ctas * sizeof(ProbeResult)));
    CUDA_CHECK(cudaMemset(d_attacker_smid, 0xFF, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_attacker_done, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_attacker_slots, 0, MAX_SMS * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_victim_slots,   0, MAX_SMS * sizeof(int)));

    // L2 warmup: shared tile (128B -> 32 uint32) + descriptor metadata
    {
      warmup_l2_data<<<1, 32>>>(d_tile, TILE_ELEMS);
      int desc_elems = (int)(desc_mem_size / sizeof(uint32_t));
      int threads = 256;
      int blocks  = (desc_elems + threads - 1) / threads;
      warmup_l2_data<<<blocks, threads>>>(
          reinterpret_cast<uint32_t*>(d_desc_mem), desc_elems);
      CUDA_CHECK(cudaDeviceSynchronize());
    }

    probe_pair_sharing<<<num_ctas, 32, SMEM_SIZE>>>(
        d_desc_mem, DESC_SPACING,
        target_smid,
        d_results,
        d_attacker_smid, d_attacker_done,
        d_attacker_slots, d_victim_slots);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<ProbeResult> results(num_ctas);
    CUDA_CHECK(cudaMemcpy(results.data(), d_results,
        num_ctas * sizeof(ProbeResult), cudaMemcpyDeviceToHost));

    uint32_t att_smid;
    CUDA_CHECK(cudaMemcpy(&att_smid, d_attacker_smid,
        sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (att_smid == 0xFFFFFFFFu) {
      fprintf(stderr, "Round %d: no attacker (no CTA landed on target_smid=%d)\n",
              round, target_smid);
      continue;
    }

    if (verbose) {
      fprintf(stderr, "====== Round %d: attacker SM%u (target=%d) ======\n",
              round, att_smid, target_smid);

      for (auto& r : results) {
        if (r.role == 0) {
          fprintf(stderr, "  [Attacker SM%u]  self_hit=%lu cycles\n",
                  r.smid, (unsigned long)r.self_hit);
          break;
        }
      }

      // per-SM summary (same-SM printed first)
      auto print_victim = [&](const ProbeResult& r) {
        int att_hits = 0, ctl_hits = 0;
        uint64_t att_sum = 0, ctl_sum = 0;
        for (int i = 0; i < NUM_ATTACK; i++) {
          if (r.att_lat[i] < HIT_THR) att_hits++;
          att_sum += r.att_lat[i];
        }
        for (int i = 0; i < NUM_CTRL; i++) {
          if (r.ctl_lat[i] < HIT_THR) ctl_hits++;
          ctl_sum += r.ctl_lat[i];
        }
        const char* tag = (r.smid == att_smid) ? "[SAME]" : "      ";
        fprintf(stderr,
          "  %s SM%3u  att_hits=%2d/32 (avg %4lu)   ctl_hits=%2d/32 (avg %4lu)%s\n",
          tag, r.smid,
          att_hits, (unsigned long)(att_sum / NUM_ATTACK),
          ctl_hits, (unsigned long)(ctl_sum / NUM_CTRL),
          (att_hits >= 28 && ctl_hits <= 4 && r.smid != att_smid) ? "  <- SHARED?" : "");
      };

      for (auto& r : results) {
        if (r.role == 1 && r.smid == att_smid) print_victim(r);
      }
      for (auto& r : results) {
        if (r.role == 1 && r.smid != att_smid) print_victim(r);
      }
    }

    // full CSV -> stdout
    for (auto& r : results) {
      if (r.role != 1) continue;
      for (int i = 0; i < NUM_ATTACK; i++) {
        printf("%d,%u,%u,0,%d,%lu\n",
               round, att_smid, r.smid, i, (unsigned long)r.att_lat[i]);
      }
      for (int i = 0; i < NUM_CTRL; i++) {
        printf("%d,%u,%u,1,%d,%lu\n",
               round, att_smid, r.smid, i, (unsigned long)r.ctl_lat[i]);
      }
    }

    if (verbose) fprintf(stderr, "\n");
  }

  cudaFree(d_results);
  cudaFree(d_attacker_smid);
  cudaFree(d_attacker_done);
  cudaFree(d_attacker_slots);
  cudaFree(d_victim_slots);
  cudaFree(d_desc_mem);
  cudaFree(d_tile_raw);
  cudaFreeHost(h_descs);

  return 0;
}
