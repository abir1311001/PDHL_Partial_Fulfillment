"""Regenerate paper figures (fig2-fig6) from the population-weighted
campaign_results.json. Standalone and authoritative: the figures it writes
match the numbers in the manuscript tables exactly. Run:

    python make_figures.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from case_study import make_instance

R = json.load(open("campaign_results.json"))
plt.rcParams.update({"font.family": "serif", "font.size": 10})

DEP = "#4878a8"
LOG = "#d8a820"
PLC = "#4a9060"
RED = "#7a2f2f"


# ---- Figure 2: base case network -----------------------------------------
data, fxy, dxy = make_instance()
data["nearest"] = 3
base = R["base"]
opened = set(base["open"])

fig, ax = plt.subplots(figsize=(6.4, 5.4))
for j in data["J"]:
    x, y = dxy[j - 1]
    ax.scatter(x, y, s=data["pop"][j] * 1.1, c="#d9e6f2",
               edgecolors="#33567a", zorder=3, linewidths=1.2)
    ax.annotate(f"$j$={j}", (x, y), textcoords="offset points",
                xytext=(7, 7), fontsize=9)
for i in data["I"]:
    x, y = fxy[i - 1]
    ax.scatter(x, y, s=160, marker="s",
               c=RED if i in opened else "white",
               edgecolors=RED, zorder=4, linewidths=1.4)
    ax.annotate(f"$i$={i}", (x, y), textcoords="offset points",
                xytext=(8, -12), fontsize=9, color=RED)
for j in data["J"]:
    counts = {}
    for s in base["j"][str(j)]["shipments"]:
        counts[s["facility"]] = counts.get(s["facility"], 0) + 1
    for i, n in counts.items():
        ax.plot([fxy[i - 1][0], dxy[j - 1][0]],
                [fxy[i - 1][1], dxy[j - 1][1]],
                color="0.45", lw=0.9 * n, alpha=0.75, zorder=2)
ax.set_xlabel("km")
ax.set_ylabel("km")
ax.set_aspect("equal")
plt.title("Base case: POD placement and delivery strategy")
plt.tight_layout()
plt.savefig("fig2_network.png", dpi=220)
plt.close()


# ---- Figure 3: cost composition across four sweeps -----------------------
def cost_chart(ax, labels, rows, xlabel):
    idx = np.arange(len(rows))
    dep = [r["dep_cost"] / 1000 for r in rows]
    shp = [r["ship_cost"] / 1000 for r in rows]
    opn = [r["open_cost"] / 1000 for r in rows]
    ax.bar(idx, dep, 0.6, label="Deprivation", color=DEP)
    ax.bar(idx, shp, 0.6, bottom=dep, label="Logistics", color=LOG)
    ax.bar(idx, opn, 0.6, bottom=[a + b for a, b in zip(dep, shp)],
           label="Placement", color=PLC)
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cost (thousands)")


rows_a = [R["base"] if v == 1.0 else R[f"valuation_{v}"]
          for v in [0.001, 0.01, 0.1, 1.0, 5.0]]
rows_b = [R["base"] if c == 1500 else R[f"capacity_{c}"]
          for c in [900, 1000, 1200, 1500, 2400]]
rows_c = [R["base"] if o == 10000 else R[f"opencost_{o}"]
          for o in [1000, 10000, 50000, 150000, 400000]]
rows_d = [R["base"] if q == 400 else R[f"vehicle_{q}"]
          for q in [250, 300, 350, 400, 500]]

fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
cost_chart(axes[0, 0], ["0.001x", "0.01x", "0.1x", "1x", "5x"], rows_a,
           "(a) Deprivation cost scaling factor")
cost_chart(axes[0, 1], ["900", "1000", "1200", "1500", "2400"], rows_b,
           "(b) Facility capacity (gal)")
cost_chart(axes[1, 0], ["1k", "10k", "50k", "150k", "400k"], rows_c,
           "(c) Facility placement cost")
cost_chart(axes[1, 1], ["250", "300", "350", "400", "500"], rows_d,
           "(d) Vehicle load capacity (gal)")
axes[0, 0].legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig("fig3_sensitivity_costs.png", dpi=220)
plt.close()


# ---- Figure 4: vehicle capacity ------------------------------------------
fig, ax1 = plt.subplots(figsize=(6.4, 3.6))
qs = [250, 300, 350, 400, 500]
ship_counts = [r["summary"]["shipments"] for r in rows_d]
avg_dep = [r["summary"]["avg_total_dep_time"] for r in rows_d]
ax1.bar(range(len(qs)), ship_counts, 0.5, color=DEP)
ax1.set_xticks(range(len(qs)))
ax1.set_xticklabels(qs)
ax1.set_xlabel("Vehicle load capacity (gal)")
ax1.set_ylabel("Total shipments", color=DEP)
ax2 = ax1.twinx()
ax2.plot(range(len(qs)), avg_dep, "o-", color=RED)
ax2.set_ylabel("Avg. total deprivation time (h)", color=RED)
plt.tight_layout()
plt.savefig("fig4_vehicle_capacity.png", dpi=220)
plt.close()


# ---- Figure 5: dispatch windows ------------------------------------------
wrows = [R["windows_1"], R["base"], R["windows_3"]]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
labels = ["1 window", "2 windows", "3 windows"]
dep_t = [r["summary"]["avg_total_dep_time"] for r in wrows]
ax1.bar(labels, dep_t, 0.5, color=DEP)
ax1.set_ylabel("Avg. total deprivation time (h)")
tot = [r["objective"] for r in wrows]
ax2.bar(labels, tot, 0.5, color=RED)
ax2.set_yscale("log")
ax2.set_ylabel("Total social cost (log scale)")
plt.tight_layout()
plt.savefig("fig5_dispatch_windows.png", dpi=220)
plt.close()


# ---- Figure 6: HC-EA vs exact --------------------------------------------
sizes = ["5x8", "6x12", "8x16", "10x20", "12x25", "20x50"]
insts, exact_obj, heur_obj, impr = [], [], [], []
for s in sizes:
    e = R[f"exact_{s}"]
    hb = min(R[k]["objective"] for k in R if k.startswith(f"heur_{s}_s"))
    insts.append(s.replace("x", " x "))
    exact_obj.append(e["objective"])
    heur_obj.append(hb)
    impr.append(100 * (1 - hb / e["objective"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
idx = np.arange(len(insts))
w = 0.36
ax1.bar(idx - w / 2, [o / 1e6 for o in exact_obj], w,
        label="Exact (time budget)", color="#8a8a8a")
ax1.bar(idx + w / 2, [o / 1e6 for o in heur_obj], w,
        label="HC-EA heuristic", color=DEP)
ax1.set_xticks(idx)
ax1.set_xticklabels(insts, fontsize=8)
ax1.set_ylabel("Best objective (millions)")
ax1.legend(frameon=False, fontsize=8.5)
ax2.bar(idx, impr, 0.5, color=PLC)
ax2.axhline(0, color="black", lw=0.8)
ax2.set_xticks(idx)
ax2.set_xticklabels(insts, fontsize=8)
ax2.set_ylabel("Heuristic improvement over exact (%)")
plt.tight_layout()
plt.savefig("fig6_heuristic_vs_exact.png", dpi=220)
plt.close()

print("figures regenerated: fig2-fig6")
