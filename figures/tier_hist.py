"""
Descriptor-cache tier-latency histogram (HPCA / IEEE style, broken x-axis).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv, statistics, os
from collections import defaultdict

try:
    import _style; _style.apply()
except Exception:
    pass

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.6, "savefig.dpi": 600,
})

CSV = os.path.join(os.path.dirname(__file__), "data", "tier_latency.csv")
TIERS = [("L0","#0072B2","L0 Hit"),("L1","#009E73","L1 Hit"),("miss","#D55E00","Descriptor Cache Miss")]

d = defaultdict(list)
if os.path.exists(CSV):
    for r in csv.DictReader(open(CSV)):
        d[r["tier"]].append(int(r["lat"]))
    SYNTHETIC = False
else:
    import random; random.seed(0)
    for key, mu, n in [("L0",368,500),("L1",406,480),("miss",639,260)]:
        d[key] = [int(random.gauss(mu,4)) for _ in range(n)]
    SYNTHETIC = True

hit_vals=d["L0"]+d["L1"]; miss_vals=d["miss"]
hit_lo,hit_hi=min(hit_vals),max(hit_vals); miss_lo,miss_hi=min(miss_vals),max(miss_vals)
pad=6
left_lo,left_hi=hit_lo-pad,hit_hi+pad; right_lo,right_hi=miss_lo-pad,miss_hi+pad
BW=2
left_bins=range(int(left_lo),int(left_hi)+BW,BW); right_bins=range(int(right_lo),int(right_hi)+BW,BW)
left_span=left_hi-left_lo; right_span=right_hi-right_lo

fig,(axL,axR)=plt.subplots(1,2,sharey=True,figsize=(3.4,2.15),
    gridspec_kw={"width_ratios":[left_span,right_span],"wspace":0.06})
for key,c,lab in TIERS:
    axL.hist(d[key],bins=left_bins,color=c,alpha=0.85,edgecolor="none",label=lab)
    axR.hist(d[key],bins=right_bins,color=c,alpha=0.85,edgecolor="none")
axL.set_xlim(left_lo,left_hi); axR.set_xlim(right_lo,right_hi)
ymax=max(axL.get_ylim()[1],axR.get_ylim()[1]); axL.set_ylim(0,ymax*1.15)
for key,c,_ in TIERS:
    med=statistics.median(d[key]); target=axR if med>=right_lo else axL
    target.axvline(med,color=c,lw=0.8,ls="--",alpha=0.75,zorder=1)
    target.text(med,ymax*1.02,f"{med:.0f}",ha="center",va="bottom",fontsize=7.2,color=c,fontweight="bold")
axL.spines["right"].set_visible(False); axR.spines["left"].set_visible(False)
axL.spines["top"].set_visible(False); axR.spines["top"].set_visible(False)
axR.tick_params(left=False)
dkw=dict(transform=axL.transAxes,color="k",clip_on=False,lw=0.8)
axL.plot([1,1],[-0.02,0.02],**dkw); axL.plot([0.985,1.015],[-0.03,0.03],**dkw)
dkw=dict(transform=axR.transAxes,color="k",clip_on=False,lw=0.8)
axR.plot([0,0],[-0.02,0.02],**dkw); axR.plot([-0.015,0.015],[-0.03,0.03],**dkw)
axL.set_ylabel("Count",fontsize=8); axL.tick_params(labelsize=7); axR.tick_params(labelsize=7)
fig.supxlabel("Probe Latency (cycles)",fontsize=8,y=0.02)
axL.xaxis.set_major_locator(plt.MaxNLocator(4)); axR.xaxis.set_major_locator(plt.MaxNLocator(3))
handles=[plt.Rectangle((0,0),1,1,color=c) for _,c,_ in TIERS]
labels=[lab for _,_,lab in TIERS]
fig.legend(handles,labels,fontsize=6.6,loc="upper center",ncol=3,
           handlelength=1.0,handletextpad=0.4,columnspacing=1.2,
           borderpad=0.2,frameon=False,bbox_to_anchor=(0.55,1.02))
fig.subplots_adjust(left=0.13,right=0.97,top=0.84,bottom=0.20,wspace=0.06)
fig.savefig("tier_hist.pdf",bbox_inches="tight"); fig.savefig("tier_hist.png",dpi=300,bbox_inches="tight")
print("wrote tier_hist.pdf / .png","(SYNTHETIC data)" if SYNTHETIC else "")
for key,_,lab in TIERS:
    v=d[key]; print(f"  {lab:15s} N={len(v):4d}  median={statistics.median(v):.0f}  min={min(v)}  max={max(v)}")