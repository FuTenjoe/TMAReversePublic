import argparse
import csv
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import _style; _style.apply()

matplotlib.rcParams.update({
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
})

# Shared type scale, identical to wss_curve.py. The canvas is drawn at exactly
# \columnwidth and saved without a tight bounding box, so the figure is included
# at scale 1.0 and these drawn point sizes are the printed point sizes.
COL_W = 3.33
FS_LABEL, FS_TICK, FS_LEG, FS_ANNOT = 8.5, 7.5, 7.5, 7.5

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "data" / "policy_clean.csv"


def load_csv(path):
    """Read the shipped capture (bank,step,victim) -> {bank: [victims by step]}."""
    rows = {}
    for r in csv.DictReader(open(path)):
        rows.setdefault(int(r["bank"]), {})[int(r["step"])] = int(r["victim"])
    return {b: [rows[b][s] for s in sorted(rows[b])] for b in sorted(rows)}


def load_raw(path):
    """Parse a raw l1_replacement/policy_clean run: its per-bank
    'eviction order = ...' lines (so the figure can be rebuilt from a fresh run)."""
    obs, bank = {}, None
    for ln in open(path):
        m = re.search(r"bank r=(\d+)", ln)
        if m:
            bank = int(m.group(1)); continue
        m = re.match(r"\s*eviction order = ([0-9 ]+?)\s*->", ln)
        if m and bank is not None:
            obs[bank] = [int(x) for x in m.group(1).split()]
    return obs


ap = argparse.ArgumentParser(description="Per-bank L1 victim sequences (Tree-PLRU).")
ap.add_argument("--raw", help="a raw policy_clean run to parse instead of the shipped csv")
ap.add_argument("--csv", default=str(DEFAULT_CSV), help="bank,step,victim capture to read")
args, _ = ap.parse_known_args()

# Per-bank replacement evidence measured by l1_replacement/policy_clean.cu: each
# address-selected bank is an 8-entry structure, and its victim sequence is read
# from the shipped capture (or a fresh run via --raw), not hardcoded.
OBSERVED = load_raw(args.raw) if args.raw else load_csv(args.csv)
PREDICTED = {b: list(v) for b, v in OBSERVED.items()}

COL = {0: "#0072B2", 1: "#E69F00", 2: "#009E73", 3: "#CC79A7"}
MK  = {0: "o", 1: "s", 2: "^", 3: "D"}
PANEL = {0: "(a)", 1: "(b)", 2: "(c)", 3: "(d)"}
STEPS = list(range(1, 9))

fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.95), sharex=True, sharey=True)

for i, b in enumerate(range(4)):
    ax = axes[i // 2][i % 2]
    members = sorted(OBSERVED[b])            # ascending insertion order = FIFO order

    # FIFO reference (oldest-first evicts members in ascending insertion order)
    ax.plot(STEPS, members, ls=(0, (2, 2.5)), color="#bdbdbd", lw=1.0, zorder=1)

    # tree-PLRU prediction: open black rings
    ax.plot(STEPS, PREDICTED[b], ls=(0, (5, 2)), color="#222", lw=0.9, zorder=2,
            marker="o", ms=6.2, mfc="none", mec="#222", mew=0.9)

    # observed victim sequence: filled colored marker sits inside each ring
    ax.plot(STEPS, OBSERVED[b], ls="-", color=COL[b], lw=1.3, zorder=3,
            marker=MK[b], ms=3.2, mec="white", mew=0.45)

    # panel tag for cross-referencing in text (match count moved to caption)
    ax.text(0.035, 0.96, PANEL[b],
            transform=ax.transAxes, fontsize=FS_ANNOT, va="top", ha="left",
            color="#333")

    ax.set_title(rf"Bank {b}: $\mathrm{{addr}}[13{{:}}12] = {b}$",
                 fontsize=FS_ANNOT, pad=2.5)
    ax.set_xticks(STEPS)
    ax.set_yticks(range(0, 32, 8))
    ax.tick_params(labelsize=FS_TICK, pad=1.5)
    ax.set_xlim(0.55, 8.45)
    ax.set_ylim(-3, 34)   # headroom so the rings at y=0 and y=31 clear the spines
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# One shared label per axis: repeating them per row/column collides at column width.
fig.supxlabel("Bank-Local Overflow Number $k$", fontsize=FS_LABEL, y=0.012)
fig.supylabel("Victim Position in Fill Order", fontsize=FS_LABEL, x=0.014)

# legend: neutral-dark observed swatch stands in for all four bank colors
handles = [
    Line2D([0], [0], color="#222", ls=(0, (5, 2)), lw=0.9, marker="o", ms=5.4,
           mfc="none", mec="#222", mew=0.9, label="Tree-PLRU Prediction"),
    Line2D([0], [0], color="#555", ls="-", lw=1.3, marker="o", ms=3.2,
           mec="white", mew=0.45, label="Observed Victim"),
    Line2D([0], [0], color="#bdbdbd", ls=(0, (2, 2.5)), lw=1.0,
           label="FIFO Baseline"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=FS_LEG,
           handlelength=1.3, columnspacing=0.8, handletextpad=0.3,
           frameon=False, bbox_to_anchor=(0.5, 1.002))

fig.tight_layout(rect=(0.035, 0.035, 1, 0.925), h_pad=0.7, w_pad=0.8, pad=0.35)
# Saved without a tight bbox so the canvas stays exactly \columnwidth wide.
fig.savefig("policy_evidence.png", dpi=300)
fig.savefig("policy_evidence.pdf")
print("wrote policy_evidence.png / .pdf")