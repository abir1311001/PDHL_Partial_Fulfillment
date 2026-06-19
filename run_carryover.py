"""Re-optimize the base case and the dispatch-window sweep under the carryover
depletion rule (carryover_model.py), to complement the post-hoc re-evaluation
in carryover_sensitivity.py. Solve on a machine with Gurobi:

    python run_carryover.py

Results are saved to carryover_results.json and each is verified against the
independent carryover simulator. The script also prints the comparison with
the no-carryover optima in campaign_results.json.
"""
import json
import os

from case_study import make_instance
from carryover_model import build_carryover
from carryover_sensitivity import spells_carryover
from pdhl_v4 import gamma

SOLVER = "gurobi"          # change to "highs" if Gurobi is unavailable
TIME_LIMIT = 1800
GAP = 0.005
OUT = "carryover_results.json"


def summarize(sol, data):
    n = sum(len(sol["j"][j]["shipments"]) for j in data["J"])
    units = sum(s["qty"] for j in data["J"] for s in sol["j"][j]["shipments"])
    dep_time = []
    dep_cost_exact = 0.0
    for j in data["J"]:
        cons = data["rate"] * data["d"][j]
        sh = [(s["arrival"], s["qty"]) for s in sol["j"][j]["shipments"]]
        sp = spells_carryover(data["T"], cons, sh, data["I0"][j])
        dep_time.append(sum(sp))
        dep_cost_exact += data["pop"][j] * sum(gamma(x) for x in sp)
    return {"shipments": n, "units": units,
            "avg_total_dep_time": sum(dep_time) / len(dep_time),
            "dep_cost_exact": dep_cost_exact}


def verify_carryover(sol, data, tol=1e-2):
    for j in data["J"]:
        cons = data["rate"] * data["d"][j]
        sh = [(s["arrival"], s["qty"]) for s in sol["j"][j]["shipments"]]
        sim = sorted(x for x in spells_carryover(data["T"], cons, sh, data["I0"][j]) if x > tol)
        md = sol["j"][j]["deprivation_model"]
        ms = sorted(x for x in [md["initial"]] + md["between"] + [md["terminal"]] if x > tol)
        assert len(ms) == len(sim) and all(abs(a - b) < tol for a, b in zip(ms, sim)), \
            f"carryover accounting mismatch at demand point {j}"
    return True


def jobs():
    base = make_instance()[0]; base["nearest"] = 3
    w1 = make_instance(n_periods=1)[0]; w1["nearest"] = 3
    w3 = make_instance(n_periods=3)[0]; w3["nearest"] = 3
    return [("co_base", base), ("co_win1", w1), ("co_win3", w3)]


def main():
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    nc = json.load(open("campaign_results.json")) if os.path.exists("campaign_results.json") else {}
    for tag, data in jobs():
        if tag in results:
            continue
        sol = build_carryover(data, solver=SOLVER, time_limit=TIME_LIMIT, mip_gap=GAP)
        verify_carryover(sol, data)
        sol["summary"] = summarize(sol, data)
        results[tag] = sol
        json.dump(results, open(OUT, "w"), indent=1, default=float)
        print(f"{tag}: carryover obj {sol['objective']:,.0f} gap {sol['gap']:.4f} "
              f"verified | open {sol['open']}")
    # comparison report
    print("\n=== carryover (re-optimized) vs no-carryover optima ===")
    nc_map = {"co_base": "base", "co_win1": "windows_1", "co_win3": "windows_3"}
    for tag, nctag in nc_map.items():
        if tag in results and nctag in nc:
            co = results[tag]["objective"]; n0 = nc[nctag]["objective"]
            print(f"  {nctag}: no-carryover {n0:,.0f} | carryover {co:,.0f} "
                  f"({(1 - co / n0) * 100:.1f}% lower)")
    if all(t in results for t in ("co_win1", "co_base", "co_win3")):
        r = results["co_win1"]["objective"] / results["co_base"]["objective"]
        print(f"\n  window dominance under carryover (1 vs 2 windows): {r:.1f}x")
    print("\nCARRYOVER COMPLETE")


if __name__ == "__main__":
    main()
