# TMAReverse

Reverse-engineering microbenchmarks for the hidden **descriptor cache** of the
NVIDIA Hopper Tensor Memory Accelerator (TMA).

The TMA descriptor cache exposes no performance counters and no software-visible
state. These timing-based CUDA microbenchmarks recover its full organization on
H20:

- a **per-SM, 8-entry, fully associative L0** with **true-LRU** replacement, and
- a **per-GPC, 1024-entry L1** organized as 32 sets × 4 banks × 8 ways, indexed
  by descriptor address, with per-bank 8-way Tree-PLRU replacement,
- plus the descriptor address field layout, the L0/L1 sharing scopes, and the
  TensorMap invalidation (acquire-fence) behavior.

## What each file proves

Each microbenchmark was run on an H20 (single process); lock the SM clock first
(see *Build and run*). **Establishes** is what each one recovers; **Paper
artifact** cites the figure, observation, and plotting script where there is one
([`figures/`](figures/)).

| Microbench | Establishes | Paper artifact |
|---|---|---|
| `latency_tiers/tier_latency.cu` | Three access tiers, medians ≈ 368 / 406 / 639 cyc | Fig. 4; `figures/tier_hist.py` |
| `l1_capacity/wss_curve.cu` | L1 = 1024 entries, 32 sets (set changes every 128 B) | Fig. 5; `figures/wss_curve.py` |
| `l1_addr_mapping/tag_probe.cu` | Tag starts at bit 14 (bits ≥ 14 never alias) | Fig. 6; Obs. 5 |
| `l1_addr_mapping/paircheck.cu` | L1 set is set-associative | Obs. 5–6 (basis) |
| `l1_addr_mapping/evset_build.cu` | Collision-free 32-way same-set eviction set | Obs. 6 (method) |
| `l1_replacement/policy_clean.cu` | Bank = bits [13:12]; 4 banks × 8 ways; per-bank 8-way Tree-PLRU | Fig. 7; Obs. 6; `figures/policy_evidence.py` |
| `l1_replacement/repl_clean_stride.cu` | Per-bank Tree-PLRU holds across address strides | Obs. 6 |
| `l0_cache/l0_probe.cu` | L0 = 8-entry fully associative (boundary 8 at every stride) | Fig. 8; Obs. 7; `figures/l0_assoc.py` |
| `l0_cache/l0_replacement.cu` | L0 replacement policy = true-LRU | Obs. 7 (text verdict) |
| `capacity_geometry/desc_cache_structure.cu` | 32 sets × 32 ways = 1024 entries = 128 KiB per GPC | Obs. 5 (capstone) |
| `gpc_sharing/sm_pair_sharing.cu` | L1 shared per-GPC | Obs. 7–8; `figures/gpc_sharing.py` |
| `gpc_sharing/gpc_cluster_probe.cu` | 7 GPC cores (thread-block clusters) confirm the GPC boundary | Obs. 8 |
| `invalidation/fence_granularity.cu` | Acquire fence invalidates a cached descriptor | Obs. 9 |

The L1 address-field split is reconstructed by combining probes, not read off a
single bit scan:

- **Set index `[11:7]` (32 sets).** From the capacity (1024), set count (32),
  and 128 B set granularity (`wss_curve.cu`, `desc_cache_structure.cu`).
- **Bank `[13:12]` (4 banks × 8 ways).** `policy_clean.cu` cleanly decomposes one
  set into 4 banks of 8 ways; `repl_clean_stride.cu` corroborates across strides.
- **Tag from bit 14.** Follows by complement; `tag_probe.cu` confirms bits ≥ 14
  never alias.
- **Set-associative.** `paircheck.cu` shows real replacement.

`figures/addr_fields.py` draws this layout.

## Build and run

Each `.cu` is standalone. Build with the CUDA driver API against `sm_90a`:

```sh
cd microbench/latency_tiers
nvcc -arch=sm_90a -O2 -o tier_latency tier_latency.cu -lcuda
./tier_latency > tier_latency.csv      # programs emit CSV on stdout
```

The same pattern builds every microbenchmark. On a GPU, regenerate the figure
inputs by redirecting each program's stdout into `figures/data/<name>.csv`.

**Lock the SM clock before measuring — `sudo nvidia-smi -lgc 1980`.** Most probes
classify a hit vs. miss with a fixed `< 500`-cycle threshold tuned for the H20
boost clock (tiers ≈ 368 / 406 / 639).

```sh
sudo nvidia-smi -lgc 1980      # H20 boost clock; needs privilege
# ... build and run the microbenchmarks ...
sudo nvidia-smi -rgc           # restore default clocks when done
```

## Requirements

- An NVIDIA Hopper GPU for measurement (measured on an H20, NVIDIA driver
  `570.133`). CUDA `12.8` with `nvcc` targeting `sm_90a`, linking the driver
  API (`-lcuda`).
- Python 3 with `numpy` and `matplotlib` for the figures.

## License

MIT (see [`LICENSE`](LICENSE)).
