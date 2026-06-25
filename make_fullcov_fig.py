"""Figure: welfare value of partial fulfillment. Social-cost saving of the
partial-fulfillment model over an otherwise identical full-coverage model,
across the base case and the twenty replication instances. Built from
fullcov_results.json (run_fullcov.py). Run: python make_fullcov_fig.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.size": 10})
DEP, RED, PLC = "#4878a8", "#7a2f2f", "#4a9060"

R = json.load(open("fullcov_results.json"))
base = R["base"]["saving_pct"]
mi = sorted(R[k]["saving_pct"] for k in R if k != "base")
med = float(np.median(mi))

fig, ax = plt.subplots(figsize=(6.6, 3.6))
idx = np.arange(len(mi))
ax.bar(idx, mi, 0.7, color=DEP, label="Replication instances")
# base case as a separate bar, set off to the right
bx = len(mi) + 0.8
ax.bar([bx], [base], 0.7, color=RED, label="Base case")
ax.axhline(med, ls="--", lw=1.0, color="0.35")
ax.text(0.2, med + 1.5, f"median {med:.1f}%", fontsize=8.5, color="0.30")
ax.set_xticks(list(idx) + [bx])
ax.set_xticklabels([str(i + 1) for i in idx] + ["base"], fontsize=7.5)
ax.set_xlabel("Instance (replications sorted by saving)")
ax.set_ylabel("Social-cost saving from\npartial fulfillment (%)")
ax.set_ylim(0, max(max(mi), base) * 1.12)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.savefig("fig_fullcov.png", dpi=220)
plt.close()
print(f"fig_fullcov.png written | base {base:.1f}%  median {med:.1f}%  "
      f"min {min(mi):.1f}%  max {max(mi):.1f}%")
