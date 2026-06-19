"""
Overnight experiment campaign for the v4 PD-HL paper.

Run on a machine with a full Gurobi license:

    python run_campaign.py

The script is resume safe: results are checkpointed to
campaign_results.json after every solve, so if it is interrupted,
running it again continues where it stopped. Progress is appended to
campaign_log.txt. Expected total runtime: roughly 6 to 10 hours.

Contents of the campaign:
  1. Hand calculated verification benchmarks (fast).
  2. Case study base instance, long budget.
  3. Sensitivity sweeps: deprivation valuation, facility capacity,
     placement cost, vehicle capacity, dispatch windows.
  4. Instance size series solved exactly (up to 20 x 50).
  5. HC-EA heuristic: 5 seeds per instance on the size series.
  6. Heuristic parameter tuning grid (q1, m) on the 8 x 16 instance.
"""

import copy
import json
import math
import os
import time

from case_study import make_instance
from pdhl_heuristic import baseline_random_multistart, heuristic_solve
from pdhl_v4 import build_and_solve, simulate, verify

RESULTS = "campaign_results.json"
LOG = "campaign_log.txt"
SOLVER = "gurobi"            # change to "highs" if Gurobi is unavailable
EXACT_LIMIT = 1800           # seconds per exact solve
EXACT_GAP = 0.005            # stop at 0.5 percent
HEUR_STAGE2 = 600
SIZES = [(5, 8), (6, 12), (8, 16), (10, 20), (12, 25), (20, 50)]
SEEDS = [1, 2, 3, 4, 5]


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def summarize(sol, data):
    n_ship = sum(len(sol["j"][j]["shipments"]) for j in data["J"])
    units = sum(s["qty"] for j in data["J"] for s in sol["j"][j]["shipments"])
    dts = []
    for j in data["J"]:
        dep = sol["j"][j]["deprivation"]
        dts.append(dep["initial"] + sum(dep["between"]) + dep["terminal"])
    return {"facilities": len(sol["open"]), "shipments": n_ship,
            "units": units, "avg_total_dep_time": sum(dts) / len(dts)}


def bench(I, t_row, Q, d=150):
    return {"I": I, "J": [1], "P": [1],
            "Cap": {i: 1000 for i in I}, "c_hat": {i: 2000 for i in I},
            "Q": Q, "rate": 1.0, "c": 10.0, "T": 10.0,
            "d": {1: d}, "I0": {1: 0.0}, "delta0": {1: 0.0},
            "B": {(i, 1): 0.0 for i in I},
            "t": {(i, 1): t_row[i] for i in I}}


def sized(nf, nd):
    d, _, _ = make_instance(seed=42, n_fac=nf, n_dem=nd)
    cap = int(1.5 * sum(d["d"].values()) / nf)
    d["Cap"] = {i: cap for i in d["I"]}
    d["nearest"] = 3
    return d


def sized_loose(nf, nd):
    """Location-hard variant: ample per-facility capacity so the optimum
    opens only a subset of candidates. On these instances the location
    decision is the binding difficulty, which is where HC-EA is meant to
    beat a naive location search (the tight `sized` instances force almost
    every facility open, so any method ties)."""
    d, _, _ = make_instance(seed=42, n_fac=nf, n_dem=nd)
    cap = int(0.5 * sum(d["d"].values()))
    d["Cap"] = {i: cap for i in d["I"]}
    d["nearest"] = 3
    return d


def make_jobs():
    base, _, _ = make_instance()
    base["nearest"] = 3
    jobs = []

    # 1. verification benchmarks
    b3 = bench([1, 2, 3], {1: 4.0, 2: 6.0, 3: 8.0}, 80)
    jobs.append(("bench_1", "exact", bench([1], {1: 4.0}, 150), {}))
    jobs.append(("bench_2", "exact", bench([1, 2, 3], {1: 4.0, 2: 6.0, 3: 8.0}, 50), {}))
    jobs.append(("bench_3", "exact", b3, {}))
    jobs.append(("bench_3b", "exact", b3, {"fixed_closed": [1]}))

    # 2. base case
    jobs.append(("base", "exact", base, {}))

    # 3. sensitivity sweeps
    for lam in [0.001, 0.01, 0.1, 5.0]:
        jobs.append((f"valuation_{lam}", "exact", base, {"gamma_scale": lam}))
    total_d = sum(base["d"].values())
    for cap in [900, 1000, 1200, 1500, 2400]:
        if cap * len(base["I"]) < total_d:
            continue
        d2 = copy.deepcopy(base)
        d2["Cap"] = {i: cap for i in base["I"]}
        jobs.append((f"capacity_{cap}", "exact", d2, {}))
    for ch in [1000, 50000, 150000, 400000]:
        d2 = copy.deepcopy(base)
        d2["c_hat"] = {i: ch for i in base["I"]}
        jobs.append((f"opencost_{ch}", "exact", d2, {}))
    for qv in [250, 300, 350, 500]:
        d2 = copy.deepcopy(base)
        d2["Q"] = qv
        jobs.append((f"vehicle_{qv}", "exact", d2, {}))
    for w in [1, 3]:
        d2, _, _ = make_instance(n_periods=w)
        d2["nearest"] = 3
        jobs.append((f"windows_{w}", "exact", d2, {}))

    # 4. size series, exact
    for nf, nd in SIZES:
        jobs.append((f"exact_{nf}x{nd}", "exact", sized(nf, nd), {}))

    # 5. heuristic, 5 seeds per size
    for nf, nd in SIZES:
        for sd in SEEDS:
            jobs.append((f"heur_{nf}x{nd}_s{sd}", "heur", sized(nf, nd),
                         {"q1": 10, "m": 4, "seed": sd}))

    # 6. tuning grid on 8x16
    for q1, m in [(5, 2), (10, 4), (20, 6)]:
        for sd in [1, 2, 3]:
            jobs.append((f"tune_q{q1}m{m}_s{sd}", "heur", sized(8, 16),
                         {"q1": q1, "m": m, "seed": sd}))

    # ---- Reviewer-requested additions (revision round) ----------------

    # 7. Fleet-constrained dispatch. Per-window fleet cap on the base config
    #    (does the welfare result survive limited vehicle availability?), and
    #    a fixed total-dispatch budget while varying the number of windows
    #    (isolates the timing benefit of windows from added capacity).
    for F in [7, 8, 10, 12]:
        jobs.append((f"fleet_F{F}", "exact", base, {"fleet": F}))
    for w in [1, 2, 3]:
        dw, _, _ = make_instance(n_periods=w)
        dw["nearest"] = 3
        jobs.append((f"fleettot_w{w}", "exact", dw, {"fleet_total": 16}))

    # 8. Single-sourcing baseline across the size series, so the value of
    #    multiple sourcing is measured on several instances, not one case.
    jobs.append(("ss_base", "exact", base, {"single_source": True}))
    for nf, nd in SIZES:
        jobs.append((f"ss_{nf}x{nd}", "exact", sized(nf, nd),
                     {"single_source": True}))

    # 9. Naive random-multistart baseline (no interchange, no concentration)
    #    to benchmark HC-EA against a simpler heuristic.
    for nf, nd in [(8, 16), (12, 25), (20, 50)]:
        for sd in [1, 2, 3]:
            jobs.append((f"baseline_{nf}x{nd}_s{sd}", "baseline",
                         sized(nf, nd), {"q1": 10, "seed": sd}))

    # 10. Location-hard family (loose capacity, optimum opens a subset),
    #     where the heuristic benchmark is meaningful: exact, HC-EA, baseline.
    for nf, nd in [(8, 16), (12, 25), (20, 50)]:
        dl = sized_loose(nf, nd)
        jobs.append((f"exact_loose_{nf}x{nd}", "exact", dl, {}))
        for sd in [1, 2, 3]:
            jobs.append((f"heur_loose_{nf}x{nd}_s{sd}", "heur", dl,
                         {"q1": 10, "m": 4, "seed": sd}))
        for sd in [1, 2, 3]:
            jobs.append((f"baseline_loose_{nf}x{nd}_s{sd}", "baseline", dl,
                         {"q1": 10, "seed": sd}))

    # 11. Multi-instance replication of the key effects (reviewer: report
    #     distributions, not single runs). Each seed is a fresh case-study
    #     geometry and population draw. We replicate the dispatch-window
    #     effect (1, 2, 3 windows), the multiple-sourcing penalty (single
    #     vs multi), and the vehicle-capacity effect (250 vs 500 gal).
    for seed in range(101, 121):
        b = make_instance(seed=seed)[0]; b["nearest"] = 3
        jobs.append((f"mi_base_s{seed}", "exact", b, {}))
        jobs.append((f"mi_ss_s{seed}", "exact", b, {"single_source": True}))
        w1 = make_instance(seed=seed, n_periods=1)[0]; w1["nearest"] = 3
        w3 = make_instance(seed=seed, n_periods=3)[0]; w3["nearest"] = 3
        jobs.append((f"mi_win1_s{seed}", "exact", w1, {}))
        jobs.append((f"mi_win3_s{seed}", "exact", w3, {}))
        v2 = make_instance(seed=seed)[0]; v2["nearest"] = 3; v2["Q"] = 250
        v5 = make_instance(seed=seed)[0]; v5["nearest"] = 3; v5["Q"] = 500
        jobs.append((f"mi_veh250_s{seed}", "exact", v2, {}))
        jobs.append((f"mi_veh500_s{seed}", "exact", v5, {}))

    # 12. Full-coverage comparison on a FEASIBLE instance (vehicle capacity
    #     above the largest demand point, 750 gal), to quantify what partial
    #     fulfillment buys when full coverage per delivery is also feasible.
    fc = make_instance()[0]; fc["nearest"] = 3; fc["Q"] = 800
    jobs.append(("fullcov_partial", "exact", fc, {}))
    jobs.append(("fullcov_restricted", "exact", fc, {"full_coverage": True}))

    # 13. Candidate-pruning sensitivity: base case with the three nearest
    #     facilities relaxed to four and five (five = no pruning), to quantify
    #     the objective cost of pruning (Section 3.5).
    for nn in [4, 5]:
        dp = make_instance()[0]; dp["nearest"] = nn
        jobs.append((f"prune_n{nn}", "exact", dp, {}))
    return jobs


def main():
    results = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    jobs = make_jobs()
    pending = [jb for jb in jobs if jb[0] not in results]
    log(f"campaign: {len(jobs)} jobs total, {len(pending)} pending")
    for tag, kind, data, kw in pending:
        t0 = time.time()
        try:
            if kind == "exact":
                sol = build_and_solve(data, solver=SOLVER,
                                      time_limit=EXACT_LIMIT,
                                      mip_gap=EXACT_GAP, **kw)
                gscale = kw.get("gamma_scale", 1.0)
            elif kind == "baseline":
                sol, info = baseline_random_multistart(
                    data, solver=SOLVER, stage2_time=HEUR_STAGE2, **kw)
                sol["heur_info"] = info
                gscale = 1.0
            else:
                sol, info = heuristic_solve(data, solver=SOLVER,
                                            stage2_time=HEUR_STAGE2, **kw)
                sol["heur_info"] = info
                gscale = 1.0
            verify(sol, data, gamma_scale=gscale)
            sol["summary"] = summarize(sol, data)
            sol["kind"] = kind
            results[tag] = sol
            json.dump(results, open(RESULTS, "w"), indent=1, default=float)
            log(f"{tag}: obj {sol['objective']:,.0f} gap {sol['gap']:.4f} "
                f"({time.time() - t0:.0f}s)")
        except Exception as e:
            log(f"{tag}: FAILED {e!r}")
    log("CAMPAIGN COMPLETE" if all(jb[0] in results for jb in jobs)
        else "campaign finished with failures, rerun to retry")


if __name__ == "__main__":
    main()
