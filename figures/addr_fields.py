import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.font_manager as fm
import _style; _style.apply()

# PT Mono for the field names and all monospace labels. Register the shipped TTF
# directly since the font is not installed system wide.
_PTMONO = "/data-hdd/opt/comsol62/multiphysics/ext/cadimport/glnxa64/acis/resources/fonts/TrueType/PTMono-Regular.ttf"
try:
    fm.fontManager.addfont(_PTMONO)
    PT = fm.FontProperties(fname=_PTMONO).get_name()
except Exception:
    PT = "monospace"
MONO = dict(family=PT)

# TMA descriptor-cache address decomposition (MSB -> LSB).
# Index fields (Bank, Set) are tinted; non-index fields (Tag, Offset) stay neutral.
# fields: (name, bit_hi, bit_lo, display_width, facecolor)
fields = [
    ("Tag",    47, 14, 2.4, "#ededed"),
    ("Bank",   13, 12, 1.4, "#f6dcac"),
    ("Set",    11,  7, 2.1, "#cfe0ef"),
    ("Offset",  6,  0, 2.1, "#f7f7f7"),
]

fig, ax = plt.subplots(figsize=(3.35, 0.86))
y, h = 1.00, 0.38
x = 0.0
edges = [0.0]
for name, hi, lo, w, fc in fields:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor="none", zorder=1))
    ax.text(x + w/2, y + h/2, name, ha="center", va="center",
            fontsize=8.6, color="#111", zorder=3, **MONO)
    # bit indices under the two edges of this field
    ax.text(x + 0.10,     y - 0.11, str(hi), ha="left",  va="top",
            fontsize=7.4, color="#222", **MONO)
    ax.text(x + w - 0.10, y - 0.11, str(lo), ha="right", va="top",
            fontsize=7.4, color="#222", **MONO)
    x += w
    edges.append(x)
total = x

# unified outline + thin interior dividers
ax.add_patch(Rectangle((0, y), total, h, facecolor="none", edgecolor="#333",
                       linewidth=1.2, zorder=4))
for e in edges[1:-1]:
    ax.plot([e, e], [y, y + h], color="#8a8a8a", lw=0.7, zorder=4)
# short ticks under each boundary
for e in edges:
    ax.plot([e, e], [y - 0.01, y - 0.10], color="#777", lw=0.8, zorder=2)

# MSB / LSB markers at the outer corners
ax.text(-0.06, y + h + 0.05, "MSB", ha="left", va="bottom",
        fontsize=6.6, color="#888", **MONO)
ax.text(total + 0.06, y + h + 0.05, "LSB", ha="right", va="bottom",
        fontsize=6.6, color="#888", **MONO)

# full-width span arrow + address label along the bottom
ax.annotate("", xy=(total, y - 0.28), xytext=(0, y - 0.28),
            arrowprops=dict(arrowstyle="<->", color="#888", lw=0.9))
ax.text(total/2, y - 0.37, "Descriptor Global Memory Address",
        ha="center", va="top", fontsize=7.4, style="italic", color="#555")

ax.set_xlim(-0.18, total + 0.18)
ax.set_ylim(0.55, 1.52)
ax.axis("off")
fig.tight_layout(pad=0.02)
fig.savefig("addr_fields.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
fig.savefig("addr_fields.pdf", bbox_inches="tight", pad_inches=0.02)
print("wrote addr_fields.png and addr_fields.pdf  (font:", PT, ")")
