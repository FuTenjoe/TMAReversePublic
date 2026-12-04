import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from collections import defaultdict
from pathlib import Path
import _style; _style.apply()

CSV = Path(__file__).resolve().parent / "data" / "l0_probe.csv"
d = defaultdict(dict)
for r in csv.DictReader(open(CSV)):
    d[int(r["stride"])][int(r["N"])] = int(r["lat"])
Ns = list(range(1, 17))

SER = [
    (128,    "#0072B2", "o", "$s=128$ B (across L1 sets)"),
    (131072, "#D55E00", "s", "$s=2^{17}$ B (same L1 set/bank)"),
]
L0L1, THETA = 385, 520
YMIN, YMAX = 345, 625

fig, ax = plt.subplots(figsize=(3.5, 1.8))

# --- tier bands: shaded regions replace the two anonymous dashed lines ---
# the thresholds are still drawn, but faintly, as band boundaries
ax.axhspan(YMIN, L0L1,  color="#0072B2", alpha=0.045, lw=0, zorder=0)
ax.axhspan(L0L1, THETA, color="#999999", alpha=0.070, lw=0, zorder=0)
ax.axhspan(THETA, YMAX, color="#D55E00", alpha=0.045, lw=0, zorder=0)
ax.axhline(L0L1,  ls="--", color="#aaa", lw=0.7, zorder=1)
ax.axhline(THETA, ls="--", color="#aaa", lw=0.7, zorder=1)

# L0 capacity boundary (between N=8 and N=9)
ax.axvline(8.5, ls=":", color="#333", lw=1.0, zorder=1)

for s, c, m, lab in SER:
    ys = [d[s][n] for n in Ns]
    ax.plot(Ns, ys, marker=m, color=c, lw=1.1, ms=3.8, mew=0,
            label=lab, zorder=3)

ax.set_xlabel("Descriptors Inserted $N$", fontsize=8)
ax.set_ylabel("Oldest Descriptor Latency (cycles)", fontsize=8)
ax.set_xticks(range(2, 17, 2))
ax.tick_params(labelsize=7)
ax.set_xlim(0.4, 16.6)
ax.set_ylim(YMIN, YMAX)
_style.hide_spines(ax)

# --- tier labels: outside the axes on the right, aligned with each band ---
# (no collision with data points; clearly label the bands, not the curves)
for y, txt in [((YMIN + L0L1) / 2, "L0 Hit"),
               ((L0L1 + THETA) / 2, "L1 Hit"),
               ((THETA + YMAX) / 2, "Miss")]:
    ax.text(1.015, y, txt, transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=6.6, color="#555",
            style="italic", clip_on=False)

# --- key annotation: arrow now points at the jump itself ---
jump_y = (d[128][8] + d[128][9]) / 2          # midpoint of the transition
ax.annotate("L0 fills at 8 for both\n(fully associative,\naddress-independent)",
            xy=(8.5, jump_y), xytext=(9.6, 475),
            fontsize=6.6, color="#333", ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color="#333", lw=0.7,
                            shrinkA=2, shrinkB=2))

ax.legend(fontsize=6.3, loc="upper left", handlelength=1.2, handletextpad=0.4,
          labelspacing=0.3, borderpad=0.3, borderaxespad=0.5)

fig.tight_layout(pad=0.3)
fig.savefig("l0_assoc.png", dpi=200, bbox_inches="tight")
fig.savefig("l0_assoc.pdf", bbox_inches="tight")
print("wrote l0_assoc.png / .pdf")
