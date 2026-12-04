"""Cross-SM descriptor-cache sharing: heatmap + text summary.

Turns the raw sm_pair_sharing output (389k rows of per-probe latencies) into one
readable result. Each round an attacker SM fills 32 descriptors (attacker_desc)
and leaves 32 others untouched (control_desc); every other SM probes both groups.
A victim that hits the attacker's 32 descriptors shares the same L1 descriptor
cache with the attacker; control stays MISS, which rules out an L2 artifact.

Reducing to one number per (attacker, victim) pair -- att_hits out of 32 -- and
reordering SMs by their recovered sharing group turns the data into a clean
block-diagonal heatmap: each block is one GPC. The within-GPC vs across-GPC mean
hit rate is printed alongside.

Default input is the shipped compact capture data/sm_pair_sharing.csv
(attacker_smid,victim_smid,att_hits,ctl_hits), so the figure regenerates without
a GPU. To rebuild it from a fresh run on hardware:

    ./sm_pair_sharing > sm_pair_sharing.csv        # quiet; add -v for progress
    python gpc_sharing.py --raw sm_pair_sharing.csv

build-independent; needs numpy + matplotlib.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import _style; _style.apply()

NUM_ATTACK = 32          # descriptors the attacker fills (hit-count denominator)
HIT_THR = 500            # < 500 cycles counts as a HIT (matches sm_pair_sharing.cu)
SHARE_FRAC = 0.5         # a victim "shares" if it hits >= this fraction of the 32

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "data" / "sm_pair_sharing.csv"


def load_compact(path):
    """Read attacker_smid,victim_smid,att_hits,ctl_hits -> dicts keyed by (a, v)."""
    att, ctl = {}, {}
    for r in csv.DictReader(open(path)):
        a, v = int(r["attacker_smid"]), int(r["victim_smid"])
        att[(a, v)] = int(r["att_hits"])
        ctl[(a, v)] = int(r["ctl_hits"])
    return att, ctl


def load_auto(path):
    """Load either schema by sniffing the header: the compact capture
    (att_hits/ctl_hits) or a raw sm_pair_sharing.csv (group/latency)."""
    with open(path) as f:
        header = f.readline()
    cols = {c.strip() for c in header.split(",")}
    if "att_hits" in cols:
        return load_compact(path)
    if "group" in cols and "latency" in cols:
        return load_raw(path)
    raise SystemExit(
        f"{path}: unrecognized header {sorted(cols)}\n"
        "expected the compact capture (attacker_smid,victim_smid,att_hits,ctl_hits)\n"
        "or a raw sm_pair_sharing run (round,attacker_smid,victim_smid,group,idx,latency)")


def load_raw(path):
    """Reduce raw round,attacker_smid,victim_smid,group,idx,latency to hit counts."""
    att = defaultdict(int)
    ctl = defaultdict(int)
    for r in csv.DictReader(open(path)):
        a, v = int(r["attacker_smid"]), int(r["victim_smid"])
        hit = int(r["latency"]) < HIT_THR
        if int(r["group"]) == 0:
            att[(a, v)] += 1 if hit else 0
        else:
            ctl[(a, v)] += 1 if hit else 0
    # ensure every observed pair has an entry (0 if no hit was counted)
    for key in list(att) + list(ctl):
        att.setdefault(key, 0)
        ctl.setdefault(key, 0)
    return dict(att), dict(ctl)


def recover_groups(att, sms):
    """Union-find over 'shares' (att_hits >= SHARE_FRAC*32, both directions).
    Returns a list of sorted SM groups, each group sorted, groups by min member."""
    parent = {s: s for s in sms}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def unite(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    thr = SHARE_FRAC * NUM_ATTACK
    for (a, v), h in att.items():
        if a != v and h >= thr and a in parent and v in parent:
            unite(a, v)
    groups = defaultdict(list)
    for s in sms:
        groups[find(s)].append(s)
    out = [sorted(g) for g in groups.values()]
    out.sort(key=lambda g: g[0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", help="raw sm_pair_sharing.csv to reduce instead of the shipped capture")
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="compact capture to read")
    ap.add_argument("--out", default="gpc_sharing", help="output basename")
    args = ap.parse_args()

    if args.raw:
        att, ctl = load_raw(args.raw)
        print(f"reduced raw capture: {args.raw}")
    else:
        att, ctl = load_auto(args.csv)   # accepts the compact capture or a raw run
        print(f"capture: {args.csv}")

    sms = sorted({a for a, _ in att} | {v for _, v in att})
    groups = recover_groups(att, sms)

    # ---- text summary ----
    print(f"\nRecovered {len(groups)} sharing group(s) (= GPCs):")
    for k, g in enumerate(groups):
        print(f"  GPC {k} ({len(g):2d} SMs): " + " ".join(str(s) for s in g))

    grp_of = {s: k for k, g in enumerate(groups) for s in g}
    within, across, within_ctl = [], [], []
    for (a, v), h in att.items():
        if a == v:
            continue                       # skip attacker self-probe
        (within if grp_of[a] == grp_of[v] else across).append(h / NUM_ATTACK)
        if grp_of[a] == grp_of[v]:
            within_ctl.append(ctl[(a, v)] / NUM_ATTACK)
    wm = 100 * np.mean(within) if within else float("nan")
    am = 100 * np.mean(across) if across else float("nan")
    cm = 100 * np.mean(within_ctl) if within_ctl else float("nan")
    print(f"\ncross-SM attacker-desc hit rate:")
    print(f"  within GPC : {wm:5.1f}%  (n={len(within)} SM pairs)")
    print(f"  across GPC : {am:5.1f}%  (n={len(across)} SM pairs)")
    print(f"  control (within GPC): {cm:4.1f}%  -> ~0 confirms L2 is isolated, hits are the desc cache")

    # ---- heatmap: SMs reordered by group so sharing is block-diagonal ----
    order = [s for g in groups for s in g]
    pos = {s: i for i, s in enumerate(order)}
    n = len(order)
    M = np.full((n, n), np.nan)            # rows = victim, cols = attacker
    for (a, v), h in att.items():
        if a in pos and v in pos:
            M[pos[v], pos[a]] = h

    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    # pcolormesh draws each cell as a vector rectangle, so the heatmap renders
    # cleanly in PDF; imshow embeds a raster image that some PDF viewers shear.
    im = ax.pcolormesh(M, cmap="Blues", vmin=0, vmax=NUM_ATTACK,
                       edgecolors="face", linewidth=0.4)
    ax.set_aspect("equal")
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)            # row 0 (first SM) at the top, like imshow

    # group separators + GPC labels at block centers (cell i spans [i, i+1])
    boundaries, c = [], 0
    for g in groups:
        boundaries.append(c)
        c += len(g)
    boundaries.append(c)
    for b in boundaries[1:-1]:
        ax.axhline(b, color="#D55E00", lw=0.5)
        ax.axvline(b, color="#D55E00", lw=0.5)
    centers = [(boundaries[k] + boundaries[k + 1]) / 2 for k in range(len(groups))]
    labels = [f"G{k}" for k in range(len(groups))]
    ax.set_xticks(centers); ax.set_xticklabels(labels, fontsize=6)
    ax.set_yticks(centers); ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Attacker SM (grouped by GPC)", fontsize=8)
    ax.set_ylabel("Victim SM (grouped by GPC)", fontsize=8)
    ax.tick_params(length=0)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(f"attacker-desc hits / {NUM_ATTACK}", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    fig.tight_layout(pad=0.3)
    fig.savefig(f"{args.out}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{args.out}.pdf", bbox_inches="tight")
    print(f"\nwrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
