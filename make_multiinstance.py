"""Multi-instance robustness: compute the distribution of the principal effects
across the 20 generated instances (seeds 101-120) and render the figure.
Reads campaign_results.json only."""
import json
import statistics as st

import matplotlib.pyplot as plt

R = json.load(open("campaign_results.json"))
seeds = range(101, 121)
DEP, RED, PLC, LOG = "#4878a8", "#7a2f2f", "#4a9060", "#d8a820"
plt.rcParams.update({"font.family": "serif", "font.size": 10})

win_ratio = [R[f"mi_win1_s{s}"]["objective"] / R[f"mi_base_s{s}"]["objective"] for s in seeds]
win23 = [(1 - R[f"mi_win3_s{s}"]["objective"] / R[f"mi_base_s{s}"]["objective"]) * 100 for s in seeds]
ss_pen = [(R[f"mi_ss_s{s}"]["objective"] / R[f"mi_base_s{s}"]["objective"] - 1) * 100 for s in seeds]
veh = [(1 - R[f"mi_veh500_s{s}"]["objective"] / R[f"mi_veh250_s{s}"]["objective"]) * 100 for s in seeds]


def row(name, v, unit):
    print(f"{name:42} {min(v):6.1f} {st.median(v):6.1f} {max(v):6.1f}   ({unit})")


print(f"{'effect':42} {'min':>6} {'med':>6} {'max':>6}")
row("One- vs two-window cost ratio", win_ratio, "x")
row("Third-window cost reduction", win23, "%")
row("Single-sourcing penalty", ss_pen, "%")
row("Vehicle 250 to 500 gal cost reduction", veh, "%")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.6),
                             gridspec_kw={"width_ratios": [1, 2.2]})
# Panel a: window ratio (its own scale, dimensionless)
bp1 = a1.boxplot([win_ratio], widths=0.5, patch_artist=True,
                 medianprops=dict(color="black"))
bp1["boxes"][0].set_facecolor(DEP)
a1.axhline(10, color="0.6", ls="--", lw=1)
a1.text(1.32, 10.3, "order of\nmagnitude", fontsize=7.5, color="0.4", ha="center")
a1.set_xticks([1]); a1.set_xticklabels(["1 vs 2\nwindows"])
a1.set_ylabel("Cost ratio")
a1.set_title("(a) Dispatch-window dominance", fontsize=9)
a1.set_ylim(0, 30)

# Panel b: three percentage effects
data = [win23, veh, ss_pen]
bp2 = a2.boxplot(data, widths=0.55, patch_artist=True,
                 medianprops=dict(color="black"))
for box, col in zip(bp2["boxes"], [DEP, PLC, LOG]):
    box.set_facecolor(col)
a2.set_xticks([1, 2, 3])
a2.set_xticklabels(["Third window\n(cost reduction)",
                    "Vehicle 250->500\n(cost reduction)",
                    "Multiple sourcing\n(penalty)"], fontsize=8.5)
a2.set_ylabel("Percent")
a2.set_title("(b) Percentage effects across 20 instances", fontsize=9)
plt.tight_layout()
plt.savefig("fig_multiinstance.png", dpi=220)
plt.close()
print("\nfigure written: fig_multiinstance.png")
