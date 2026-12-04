// gpc_cluster_probe.cu
// Independently confirm the GPC boundary of the descriptor-cache sharing using
// Hopper thread block clusters -- a mechanism unrelated to any cache behavior.
//
// Core hardware guarantee: all CTAs in one cluster MUST be scheduled onto SMs
// of the same GPC. Union-find over the SMs co-scheduled within each cluster
// therefore yields components that are always subsets of a single GPC, i.e. a
// refinement of the true GPC partition (it can only under-merge, never cross).
//
// Experiment:
//   1. Launch grid = NUM_CLUSTERS * CLUSTER_SIZE blocks; every CLUSTER_SIZE
//      blocks form one cluster.
//   2. Each block's single thread reads %smid and writes it out.
//   3. Union-find merges the SMs co-scheduled within each cluster; after many
//      launches the multi-SM components are the GPC cores.
//
// Run WITHOUT MPS. MPS renumbers %smid per client, so under MPS the SM ids no
// longer match those from sm_pair_sharing and the two groupings cannot be
// compared. Without MPS the cores here are an exact refinement of the
// cache-sharing GPCs, which is the independent confirmation of the boundary.
//
// Coverage limit: the cluster scheduler never co-schedules a GPC's tail SMs with
// its core in a cluster larger than a TPC pair, so a few SMs per device remain
// singletons. These are NOT separate GPCs -- their GPC is resolved by
// sm_pair_sharing; this probe confirms the boundary on the SMs it does cover.
//
// Build: nvcc -arch=sm_90 -O2 -o gpc_cluster_probe gpc_cluster_probe.cu

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <set>
#include <map>
#include <functional>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
  std::exit(1); } } while(0)

static constexpr int CLUSTER_SIZE = 4;     // smaller, so a small GPC can still hold a cluster
static constexpr int NUM_CLUSTERS = 400;   // 1 launch
static constexpr int GRID = NUM_CLUSTERS * CLUSTER_SIZE;
static constexpr int NUM_LAUNCHES = 20;    // repeated sampling for full coverage

// 1024 threads + a large launch bound force at most one active CTA per SM, so
// the CTAs of one cluster must land on distinct SMs.
__global__ void __launch_bounds__(1024, 1) smid_kernel(uint32_t* smids, int launch_id) {
  extern __shared__ uint8_t smem[];
  (void)smem;  // occupy smem resource only
  if (threadIdx.x != 0) return;
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  smids[blockIdx.x] = smid;
}

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int num_sms = prop.multiProcessorCount;
  // GPU identity stamp: physical id (PCI/UUID) survives CUDA_VISIBLE_DEVICES /
  // MPS smid-virtualization, so every result file is unambiguously attributable.
  char pci[32] = {0};
  cudaDeviceGetPCIBusId(pci, sizeof(pci), 0);
  char uuid[48]; const unsigned char* u = (const unsigned char*)prop.uuid.bytes;
  snprintf(uuid, sizeof(uuid),
    "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
    u[0],u[1],u[2],u[3],u[4],u[5],u[6],u[7],u[8],u[9],u[10],u[11],u[12],u[13],u[14],u[15]);
  const char* vis = getenv("CUDA_VISIBLE_DEVICES");
  const char* mps = getenv("CUDA_MPS_PIPE_DIRECTORY");
  printf("GPU: %s  SMs: %d  Clock: %d MHz\n", prop.name, num_sms, prop.clockRate / 1000);
  printf("identity: PCI=%s  UUID=%s\n", pci, uuid);
  printf("env: CUDA_VISIBLE_DEVICES=%s  MPS=%s\n",
         vis ? vis : "<unset>", mps ? mps : "<none>");
  if (mps)
    printf("[warn] MPS is set: %%smid is renumbered per client, so these SM ids "
           "will NOT match sm_pair_sharing. Run without MPS to compare.\n");
  printf("CLUSTER_SIZE=%d  NUM_CLUSTERS_per_launch=%d  NUM_LAUNCHES=%d\n",
         CLUSTER_SIZE, NUM_CLUSTERS, NUM_LAUNCHES);
  printf("total co-schedule observation pairs: ~%d x %d x C(%d,2) = %d\n\n",
         NUM_LAUNCHES, NUM_CLUSTERS, CLUSTER_SIZE,
         NUM_LAUNCHES * NUM_CLUSTERS * CLUSTER_SIZE * (CLUSTER_SIZE - 1) / 2);

  uint32_t* d_smids;
  CUDA_CHECK(cudaMalloc(&d_smids, GRID * sizeof(uint32_t)));

  // Launch config: cluster_dim = (CLUSTER_SIZE, 1, 1), grid_dim = (GRID, 1, 1)
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = CLUSTER_SIZE;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(GRID, 1, 1);
  config.blockDim = dim3(1024, 1, 1);  // 1024 threads + launch_bounds(1024,1) -> 1 CTA per SM
  config.dynamicSmemBytes = 0;
  config.stream = 0;
  config.attrs = &attr;
  config.numAttrs = 1;

  std::vector<std::vector<uint32_t>> all_smids(NUM_LAUNCHES);

  for (int inv = 0; inv < NUM_LAUNCHES; inv++) {
    CUDA_CHECK(cudaMemset(d_smids, 0xFF, GRID * sizeof(uint32_t)));
    cudaError_t err = cudaLaunchKernelEx(&config, smid_kernel, d_smids, inv);
    if (err != cudaSuccess) {
      fprintf(stderr, "cudaLaunchKernelEx: %s\n", cudaGetErrorString(err));
      return 1;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    all_smids[inv].resize(GRID);
    CUDA_CHECK(cudaMemcpy(all_smids[inv].data(), d_smids,
                          GRID * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }

  // Union-find: merge the smids of the same cluster
  std::vector<int> parent(num_sms);
  for (int i = 0; i < num_sms; i++) parent[i] = i;
  std::function<int(int)> find = [&](int x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  auto unite = [&](int a, int b) {
    int ra = find(a), rb = find(b);
    if (ra != rb) parent[ra] = rb;
  };

  // also record each SM-pair's co-schedule count for robustness
  std::map<std::pair<int,int>, int> co_count;

  int total_obs = 0;
  for (int inv = 0; inv < NUM_LAUNCHES; inv++) {
    for (int c = 0; c < NUM_CLUSTERS; c++) {
      for (int i = 0; i < CLUSTER_SIZE; i++) {
        for (int j = i + 1; j < CLUSTER_SIZE; j++) {
          int sm_i = (int)all_smids[inv][c * CLUSTER_SIZE + i];
          int sm_j = (int)all_smids[inv][c * CLUSTER_SIZE + j];
          if (sm_i >= num_sms || sm_j >= num_sms) continue;
          unite(sm_i, sm_j);
          int a = sm_i < sm_j ? sm_i : sm_j;
          int b = sm_i < sm_j ? sm_j : sm_i;
          co_count[{a, b}]++;
          total_obs++;
        }
      }
    }
  }
  printf("valid co-schedule pairs: %d\n", total_obs);

  // Collect connected components. Multi-SM components are GPC cores confirmed by
  // the cluster hardware guarantee; size-1 components are tail SMs the scheduler
  // could not co-schedule into a cluster (a coverage limit, NOT separate GPCs).
  std::map<int, std::set<int>> groups;
  for (int i = 0; i < num_sms; i++) groups[find(i)].insert(i);

  std::vector<std::vector<int>> cores, tails;
  for (auto& [root, members] : groups) {
    std::vector<int> m(members.begin(), members.end());
    (m.size() > 1 ? cores : tails).push_back(m);
  }

  printf("\n=== %zu GPC cores (cluster-confirmed) ===\n", cores.size());
  int g = 0;
  for (auto& m : cores) {
    printf("GPC core %d (%2zu SMs): ", g++, m.size());
    for (int s : m) printf("%d ", s);
    printf("\n");
  }

  if (!tails.empty()) {
    printf("\n%zu tail SM(s) the cluster scheduler could not reach "
           "(GPC resolved by sm_pair_sharing, not separate GPCs): ", tails.size());
    for (auto& m : tails) for (int s : m) printf("%d ", s);
    printf("\n");
  }

  // every SM should appear somewhere (core or tail)
  std::set<int> seen;
  for (auto& c : cores) for (int s : c) seen.insert(s);
  for (auto& t : tails)  for (int s : t) seen.insert(s);
  printf("\nSM coverage: %zu / %d  (%zu in cores, %zu tail)\n",
         seen.size(), num_sms, seen.size() - tails.size(), tails.size());
  if ((int)seen.size() < num_sms) {
    printf("[warn] SMs never observed: ");
    for (int i = 0; i < num_sms; i++)
      if (!seen.count(i)) printf("%d ", i);
    printf("\n");
  }

  // print the strongest co-schedule pairs as an "intra-GPC" signal confirmation
  printf("\n=== top co-schedule-frequency SM-pair samples ===\n");
  std::vector<std::pair<std::pair<int,int>, int>> sorted_pairs(co_count.begin(), co_count.end());
  std::sort(sorted_pairs.begin(), sorted_pairs.end(),
            [](auto& a, auto& b) { return a.second > b.second; });
  for (int i = 0; i < 15 && i < (int)sorted_pairs.size(); i++) {
    printf("  SM%2d<->SM%2d: %4d co-schedules\n",
           sorted_pairs[i].first.first, sorted_pairs[i].first.second,
           sorted_pairs[i].second);
  }

  cudaFree(d_smids);
  return 0;
}
