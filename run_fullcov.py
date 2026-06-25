"""Head-to-head: partial fulfillment vs full-coverage-per-delivery.

For each instance we hold the vehicle capacity high enough that a single
delivery CAN cover the largest demand point (Q = 800 >= max demand 750), so
full coverage is feasible, then solve the model twice on the identical
instance: once with partial fulfillment (the proposed model) and once with
the full_coverage constraint (each delivery must serve the whole residual
demand, the per-delivery reset of the prior deprivation literature). The
difference in social cost is the welfare value of modelling partial
fulfillment. Resume-safe: rerun until COMPLETE.
"""
import json
import os
import time

from case_study import make_instance
from pdhl_v4 import build_and_solve, verify
from run_campaign import summarize

OUT = "fullcov_results.json"
Q_HEAD = 800           # >= max demand (750) so full coverage is feasible
GAP = 1e-3
TLIM = 120


def instance(seed):
    d, _, _ = make_instance(seed=seed)
    d["nearest"] = 3
    d["Q"] = Q_HEAD
    return d


def jobs():
    js = [("base", 42)]
    for s in range(101, 121):
        js.append((f"mi_s{s}", s))
    return js


def solve(data, full):
    sol = build_and_solve(data, solver="gurobi", time_limit=TLIM,
                          mip_gap=GAP, full_coverage=full)
    verify(sol, data)
    sol["summary"] = summarize(sol, data)
    return sol


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for tag, seed in jobs():
        if tag in res:
            continue
        data = instance(seed)
        t0 = time.time()
        try:
            part = solve(data, False)
            full = solve(data, True)
            po, fo = part["objective"], full["objective"]
            res[tag] = {
                "partial": {"obj": po, "dep": part["dep_cost"],
                            "ship": part["ship_cost"], "open": part["open_cost"],
                            "ships": part["summary"]["shipments"],
                            "fac": part["summary"]["facilities"],
                            "avgdep": part["summary"]["avg_total_dep_time"],
                            "gap": part["stats"]["gap"]},
                "full": {"obj": fo, "dep": full["dep_cost"],
                         "ship": full["ship_cost"], "open": full["open_cost"],
                         "ships": full["summary"]["shipments"],
                         "fac": full["summary"]["facilities"],
                         "avgdep": full["summary"]["avg_total_dep_time"],
                         "gap": full["stats"]["gap"]},
                "saving_pct": 100.0 * (fo - po) / fo,
                "dep_saving_pct": 100.0 * (full["dep_cost"] - part["dep_cost"])
                / full["dep_cost"] if full["dep_cost"] else 0.0,
            }
            json.dump(res, open(OUT, "w"), indent=1, default=float)
            print(f"{tag}: partial {po:,.0f}  full {fo:,.0f}  "
                  f"saving {res[tag]['saving_pct']:.1f}%  ({time.time()-t0:.0f}s)")
        except Exception as e:
            print(f"{tag}: FAILED {e!r}")
            break
    done = all(t in res for t, _ in jobs())
    print("COMPLETE" if done else "partial; rerun to continue")


if __name__ == "__main__":
    main()
