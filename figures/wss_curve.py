"""
Working-set-size (WSS) capacity curve for the descriptor cache.

The "oldest descriptor" probe latency stays low while the working set fits in a
tier and jumps when it spills. Plotting normalized occupancy (N x stride/128) on
a log2 axis collapses all six stride sweeps onto a single knee at the tier
capacity -- the signature of a fixed-capacity structure.

This view is scoped to the L1 capacity knee and the L1->miss spill. The capture
also records L0-tier hits for the largest strides at tiny working sets; those are
characterized in the dedicated L0 figures (tier_hist.py, l0_assoc.py) and are
excluded here, so the plotted samples stay within the displayed tier range.

HPCA/IEEE style: single-column width, embedded fonts, all tier thresholds and
label positions centralized in CONFIG so the figure never drifts from the data.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import csv, os
from collections import defaultdict

# Optional local style; harmless if absent.
try:
    import _style; _style.apply()
except Exception:
    pass

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "savefig.dpi": 600,
})

CSV = os.path.join(os.path.dirname(__file__), "data", "wss_curve.csv")

# ----------------------------------------------------------------------
# CONFIG: thresholds and knee. EDIT to match the paper's measured values.
# ----------------------------------------------------------------------
THETA    = 505     # hit/miss threshold (per-run calibrated in the algorithm)
L0L1     = 385     # L0/L1 split; also the latency floor of this L1->miss view
KNEE     = 1024    # L1 capacity in entries (vertical marker)
YLO, YHI = 385, 645   # zoom on the L1 (~405) and miss (~639) platforms; L0 shown elsewhere
Y_MISS_LABEL = 625
Y_L1_LABEL   = 448

# Okabe-Ito palette, one color+marker per stride
STY = [
    (128,  "#0072B2", "o", "128 B"),
    (256,  "#E69F00", "s", "256 B"),
    (512,  "#009E73", "^", "512 B"),
    (1024, "#CC79A7", "D", "1024 B"),
    (2048, "#D55E00", "v", "2048 B"),
    (4096, "#56B4E9", "P", "4096 B"),
]

# ----------------------------------------------------------------------
# Load data. wss_curve.csv is produced by microbench/l1_capacity/wss_curve.cu and
# shipped with the repo; it is required, so a missing file is a hard error rather
# than a silent synthetic stand-in.
# ----------------------------------------------------------------------
if not os.path.exists(CSV):
    raise SystemExit(
        f"missing {CSV}; regenerate it by running microbench/l1_capacity/wss_curve.cu")
data = defaultdict(list)   # stride -> [(N, lat)]
with open(CSV) as f:
    for r in csv.DictReader(f):
        data[int(r["stride"])].append((int(r["N"]), int(r["lat"])))
# Keep only the L1 and miss tiers this figure displays. The capture also holds a
# few L0-tier hits (~364-368 cyc) for the largest strides at tiny working sets;
# they belong to the dedicated L0 figures (tier_hist.py, l0_assoc.py), so drop them
# here rather than let the y-range clip them silently.
for s in data:
    data[s] = sorted((N, lat) for N, lat in data[s] if lat >= L0L1)


def band(l):
    return "L0" if l < L0L1 else ("L1" if l < THETA else "miss")


# ----------------------------------------------------------------------
# Figure: single IEEE column.
#
# Shared type scale, identical to policy_evidence.py. The canvas is drawn at
# exactly \columnwidth and saved without a tight bounding box, so the figure is
# included at scale 1.0 and these drawn point sizes are the printed point sizes.
# ----------------------------------------------------------------------
COL_W = 3.33
FS_LABEL, FS_TICK, FS_LEG, FS_ANNOT = 8.5, 7.5, 7.5, 7.5

fig, ax = plt.subplots(figsize=(COL_W, 2.35))

for s, c, m, lab in STY:
    k = s // 128
    pts = [(n * k, l) for n, l in data[s]]        # x = normalized occupancy
    xs = [x for x, _ in pts]
    ys = [l for _, l in pts]

    # faint connector only WITHIN a latency band (suppresses the cross-band
    # diagonal that otherwise clutters the plot)
    for i in range(len(pts) - 1):
        if band(ys[i]) == band(ys[i + 1]):
            ax.plot(xs[i:i+2], ys[i:i+2], color=c, lw=1.2, alpha=0.45, zorder=2)
    # bold near-vertical spill: last L1 point -> first miss point
    for i in range(len(pts) - 1):
        if band(ys[i]) == "L1" and band(ys[i + 1]) == "miss":
            ax.plot(xs[i:i+2], ys[i:i+2], color=c, lw=2.4, alpha=0.95, zorder=4)
    ax.plot(xs, ys, ls="none", marker=m, color=c, ms=6.0, mew=0,
            zorder=5, label=lab)

# knee (tier capacity) + hit/miss threshold
ax.axvline(KNEE, ls=":", color="#333", lw=1.6, zorder=1)
ax.axhline(THETA, ls="--", color="#888", lw=1.5, zorder=1)

# tier band labels: method A shows only the L1 platform and the miss platform
tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
ax.text(0.995, Y_MISS_LABEL, "Miss", transform=tr, ha="right", va="center",
        fontsize=FS_ANNOT, color="#555", style="italic")
ax.text(0.02, Y_L1_LABEL, "L1 Hit", transform=tr, ha="left", va="center",
        fontsize=FS_ANNOT, color="#555", style="italic")

# knee annotation, left of the vertical line
ax.text(KNEE * 0.88, 470, f"{KNEE}\nEntries", ha="right", va="center",
        fontsize=FS_ANNOT, color="#333")
# threshold label
ax.text(0.015, THETA + 5, r"$\theta$", transform=tr, ha="left", va="bottom",
        fontsize=FS_LABEL + 0.5, color="#666")

ax.set_xscale("log", base=2)
ax.set_xlabel("Normalized Working Set Size (Entries)", fontsize=FS_LABEL, labelpad=1.5)
ax.set_ylabel("Oldest Descriptor Latency (cyc)", fontsize=FS_LABEL, labelpad=1.5)
ax.set_ylim(YLO, YHI)
ax.set_xlim(42, 1650)
ax.tick_params(labelsize=FS_TICK, pad=1.5)

# horizontal legend above the plot so it never overlaps the miss platform
handles, labels = ax.get_legend_handles_labels()
# matplotlib fills the legend column-major; reorder so rows read
# 128/256/512 (top) and 1024/2048/4096 (bottom).
order = [0, 3, 1, 4, 2, 5]
handles = [handles[i] for i in order]
labels = [labels[i] for i in order]
ax.legend(handles, labels, fontsize=FS_LEG, ncol=3, loc="upper left",
          handlelength=1.0, columnspacing=0.8, handletextpad=0.25,
          labelspacing=0.25, borderpad=0.2, frameon=False,
          bbox_to_anchor=(0.0, 1.0))

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout(pad=0.35)
# The legend sits inside the axes, so no blank strip is reserved above them.
fig.subplots_adjust(top=0.988)
# Saved without a tight bbox so the canvas stays exactly \columnwidth wide.
fig.savefig("wss_curve.pdf")
fig.savefig("wss_curve.png", dpi=300)
print("wrote wss_curve.pdf / .png")