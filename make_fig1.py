"""Figure 1: deprivation cost at a demand point under partial fulfillment.
Clean sawtooth style with correct r-notation on the cost axis (r is the
deprivation COST variable; delta is deprivation TIME along the horizontal
axis). Regenerated as a print-quality figure."""
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.size": 12})
fig, ax = plt.subplots(figsize=(9.2, 4.0))

r0, rs, rT = 1.0, 0.42, 0.42          # cost levels: initial, between, terminal
depl = 0.5                             # depletion time after each delivery
GRAY = "#c8c8c8"

# (rise-start, delivery-time, peak-height, has-depletion-triangle)
intervals = [(0.0, 4.0, r0, True),
             (4.5, 6.0, rs, True),
             (6.5, 8.0, rs, True),
             (8.5, 10.0, rT, False)]

def convex(a, d, h, k=0.55, n=200):
    x = np.linspace(a, d, n)
    y = h * (np.exp(k * (x - a)) - 1) / (np.exp(k * (d - a)) - 1)
    return x, y

for a, d, h, tri in intervals:
    x, y = convex(a, d, h)
    ax.plot(x, y, color="black", lw=1.6)        # convex rise to the peak
    ax.plot([d, d], [0, h], color="black", lw=1.6)   # solid drop at delivery
    if tri:
        ax.plot([d, d + depl], [h, 0], color="black", lw=1.4, ls="--")
        ax.fill([d, d + depl, d], [h, 0, 0], color=GRAY, zorder=1)

# cost-level dashed guides with arrowheads (r is COST)
ax.plot([0, 4], [r0, r0], ls="--", color="black", lw=1.0)
ax.annotate("", xy=(4, r0), xytext=(3.0, r0),
            arrowprops=dict(arrowstyle="->", lw=1.0))
ax.plot([0, 6], [rs, rs], ls="--", color="black", lw=1.0)
ax.annotate("", xy=(6, rs), xytext=(5.0, rs),
            arrowprops=dict(arrowstyle="->", lw=1.0))
ax.plot([10, 11.3], [rT, rT], ls="--", color="black", lw=1.0)
ax.annotate("", xy=(10, rT), xytext=(11.0, rT),
            arrowprops=dict(arrowstyle="->", lw=1.0))

ax.text(-0.35, r0, r"$r^{0}$", ha="right", va="center", fontsize=13)
ax.text(-0.35, rs, r"$r^{*}$", ha="right", va="center", fontsize=13)
ax.text(11.45, rT, r"$r^{T}$", ha="left", va="center", fontsize=13)

# axes as arrows
ax.annotate("", xy=(0, 1.18), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", lw=1.6))
ax.annotate("", xy=(11.6, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", lw=1.6))
ax.text(-0.55, 0.62, "cost ($)", rotation=90, va="center", ha="center")
ax.text(0.2, -0.16, "Time (hours)", ha="left")

for xt, lab in [(4, "4"), (6, "6"), (8, "8"), (10, "T")]:
    ax.plot([xt, xt], [0, -0.02], color="black", lw=1.2)
    ax.text(xt, -0.08, lab, ha="center", va="top")

ax.set_xlim(-1.0, 12.2)
ax.set_ylim(-0.2, 1.25)
ax.axis("off")
plt.tight_layout()
plt.savefig("fig1_deprivation_annotated.png", dpi=240, bbox_inches="tight")
plt.close()
print("Figure 1 regenerated (r-notation, clean style)")
