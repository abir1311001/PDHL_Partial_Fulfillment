"""Revision-round analysis: build the new tables (printed) and figures from
campaign_results.json plus the carryover sensitivity. Reads only the
authoritative campaign file, so every number matches the manuscript."""
import json

import matplotlib.pyplot as plt
import numpy as np

from carryover_sensitivity import carryover_eval, instance_for

R = json.load(open("campaign_results.json"))
plt.rcParams.update({"font.family": "serif", "font.size": 10})
DEP, LOG, PLC, RED, GREY = "#4878a8", "#d8a820", "#4a9060", "#7a2f2f", "#8a8a8a"


def C(v):
    return f"{v:,.0f}"


def avg_dep(k):
    return R[k]["summary"]["avg_total_dep_time"]


# ===== Table A: fleet per-window cap on base =====
print("TABLE A  Fleet per-window cap (base config, 2 windows)")
print(f"{'cap':>8}{'PODs':>6}{'ships':>7}{'avgdep':>8}{'total':>10}")
for k, lab in [("fleet_F7", "7"), ("fleet_F8", "8"), ("fleet_F10", "10"),
               ("fleet_F12", "12"), ("base", "none")]:
    r = R[k]
    print(f"{lab:>8}{r['summary']['facilities']:>6}{r['summary']['shipments']:>7}"
          f"{avg_dep(k):>8.1f}{C(r['objective']):>10}")

# ===== Table B: fixed total dispatch budget vs windows =====
print("\nTABLE B  Fixed dispatch budget (16 trips), varying windows")
print(f"{'windows':>8}{'ships':>7}{'avgdep':>8}{'total':>12}")
for k, lab in [("fleettot_w1", "1"), ("fleettot_w2", "2"), ("fleettot_w3", "3")]:
    r = R[k]
    print(f"{lab:>8}{r['summary']['shipments']:>7}{avg_dep(k):>8.1f}{C(r['objective']):>12}")

# ===== Table C: single-sourcing across sizes =====
print("\nTABLE C  Single- vs multiple-sourcing across instances")
print(f"{'instance':>10}{'multi':>10}{'single':>10}{'penalty%':>10}")
pairs = [("base", "ss_base", "5 x 8 (base)")]
for s in ["5x8", "6x12", "8x16", "10x20", "12x25", "20x50"]:
    pairs.append((f"exact_{s}", f"ss_{s}", s.replace("x", " x ")))
for mk, sk, lab in pairs:
    mo, so = R[mk]["objective"], R[sk]["objective"]
    print(f"{lab:>10}{C(mo):>10}{C(so):>10}{(so/mo-1)*100:>9.1f}%")

# ===== Table D: HC-EA vs baseline (tight + loose) =====
def block(pre):
    xs = [R[k]["objective"] for k in R if k.startswith(pre)]
    return min(xs), max(xs), (max(xs) / min(xs) - 1) * 100

print("\nTABLE D  HC-EA vs naive baseline (best | seed spread%)")
print(f"{'instance':>14}{'exact':>10}{'HCEA':>10}{'HCsprd':>8}{'base':>10}{'basesprd':>9}")
rowsD = []
for fam, tag in [("tight", ""), ("loose", "loose_")]:
    for s in ["8x16", "12x25", "20x50"]:
        e = R[f"exact_{tag}{s}"]["objective"]
        hb, hw, hs = block(f"heur_{tag}{s}_s")
        bb, bw, bs = block(f"baseline_{tag}{s}_s")
        lab = f"{fam} {s}"
        print(f"{lab:>14}{C(e):>10}{C(hb):>10}{hs:>7.2f}%{C(bb):>10}{bs:>8.2f}%")
        rowsD.append((lab, e, hb, hs, bb, bs))

# ===== Table E: carryover sensitivity =====
print("\nTABLE E  Carryover sensitivity")
print(f"{'case':>12}{'dep no-carry':>14}{'dep carry':>12}{'reduction':>11}")
carry = {}
for key in ["base", "windows_1", "windows_3", "vehicle_500"]:
    data = instance_for(key)
    cc, _ = carryover_eval(data, R[key])
    carry[key] = cc
    nc = R[key]["dep_cost"]
    print(f"{key:>12}{C(nc):>14}{C(cc):>12}{(1-cc/nc)*100:>10.1f}%")

# ============ FIGURE 7: HC-EA vs baseline stability ============
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for ax, fam, tag, title in [(a1, "tight", "", "(a) Tight instances (optimum opens ~all)"),
                            (a2, "loose", "loose_", "(b) Location-hard instances (optimum opens a subset)")]:
    sizes = ["8x16", "12x25", "20x50"]
    idx = np.arange(len(sizes))
    for off, pre, col, lab in [(-0.18, f"heur_{tag}", DEP, "HC-EA"),
                               (0.18, f"baseline_{tag}", RED, "Naive multistart")]:
        lo = [min(R[k]["objective"] for k in R if k.startswith(f"{pre}{s}_s"))/1e6 for s in sizes]
        hi = [max(R[k]["objective"] for k in R if k.startswith(f"{pre}{s}_s"))/1e6 for s in sizes]
        mid = [(l+h)/2 for l, h in zip(lo, hi)]
        err = [[m-l for m, l in zip(mid, lo)], [h-m for m, h in zip(mid, hi)]]
        ax.errorbar(idx+off, mid, yerr=err, fmt="o", color=col, capsize=5,
                    label=lab, markersize=5, lw=1.5)
    ex = [R[f"exact_{tag}{s}"]["objective"]/1e6 for s in sizes]
    ax.plot(idx, ex, "_", color="black", markersize=22, label="Exact")
    ax.set_xticks(idx); ax.set_xticklabels([s.replace("x", " x ") for s in sizes])
    ax.set_title(title, fontsize=9); ax.set_ylabel("Objective (millions)")
a1.legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout(); plt.savefig("fig7_heuristic_stability.png", dpi=220); plt.close()

# ============ FIGURE 8: carryover sensitivity on windows ============
fig, ax = plt.subplots(figsize=(6.0, 3.6))
labels = ["1 window", "2 windows", "3 windows"]
keys = ["windows_1", "base", "windows_3"]
nc = [R[k]["dep_cost"] for k in keys]
cc = [carry[k] for k in keys]
idx = np.arange(len(keys)); w = 0.38
ax.bar(idx-w/2, nc, w, label="No carryover (model)", color=DEP)
ax.bar(idx+w/2, cc, w, label="Carryover (sensitivity)", color=PLC)
ax.set_yscale("log"); ax.set_xticks(idx); ax.set_xticklabels(labels)
ax.set_ylabel("Deprivation cost (log scale)")
ax.legend(frameon=False, fontsize=9)
ax.set_title("Deprivation under no-carryover vs carryover depletion", fontsize=9)
plt.tight_layout(); plt.savefig("fig8_carryover.png", dpi=220); plt.close()

print("\nfigures written: fig7_heuristic_stability.png, fig8_carryover.png")
