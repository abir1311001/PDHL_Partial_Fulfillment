"""
Heuristic Concentration with exact allocation (HC-EA) for the PD-HL
location allocation model.

Lineage: interchange heuristics (Teitz & Bart, 1968), heuristic
concentration (Rosing & ReVelle, 1997), heuristic concentration integer
(Marianov, Mizumori & ReVelle, 2009), and the HCI adaptation used by
Loree & Aros-Vera (2018) for POD location with deprivation costs.

Structure exploited: once the set of open facilities is fixed, the model
separates by demand point into small shipment scheduling MILPs that are
coupled only through facility capacities. Stage 1 therefore evaluates a
facility configuration by solving each demand point subproblem exactly
(capacities relaxed) and improves configurations by one-opt interchange
with memoized subproblem solutions. Stage 2 builds concentration sets
from the m best configurations and solves the full capacitated MILP
restricted to the concentration set.
"""

import itertools
import math
import random
import time

from pdhl_v4 import build_and_solve, gamma, simulate


def _point_subproblem(j, open_set, data, gamma_scale, cache, time_limit=10,
                      solver="highs"):
    """Exact shipment schedule cost for demand point j served by its
    nearest open facilities, capacities relaxed. Memoized on the candidate
    signature."""
    t = data["t"]
    nearest = data.get("nearest", 3)
    cands = tuple(sorted(sorted(open_set, key=lambda i: t[i, j])[:nearest]))
    key = (j, cands)
    if key in cache:
        return cache[key]
    sub = {
        "I": list(cands), "J": [j], "P": data["P"],
        "Cap": {i: 10 ** 9 for i in cands},      # relaxed in stage 1
        "c_hat": {i: 0 for i in cands},          # placement counted globally
        "Q": data["Q"], "rate": data["rate"], "c": data["c"], "T": data["T"],
        "d": {j: data["d"][j]}, "I0": {j: data["I0"][j]},
        "pop": {j: data.get("pop", data["d"])[j]},
        "delta0": {j: data["delta0"][j]},
        "B": {(i, p): data["B"][i, p] for i in cands for p in data["P"]},
        "t": {(i, j): t[i, j] for i in cands},
        "qmin": {j: data.get("qmin", {}).get(j, 1)},
        "nearest": nearest,
    }
    sol = build_and_solve(sub, solver=solver, gamma_scale=gamma_scale,
                          time_limit=time_limit, mip_gap=1e-3)
    res = (sol["dep_cost"] + sol["ship_cost"], sol)
    cache[key] = res
    return res


def _eval_config(S, data, gamma_scale, cache, solver="highs"):
    """Total social cost of configuration S with capacities relaxed."""
    cost = sum(data["c_hat"][i] for i in S)
    for j in data["J"]:
        cost += _point_subproblem(j, S, data, gamma_scale, cache, solver=solver)[0]
    return cost


def _min_open(data):
    """Smallest number of facilities whose aggregate capacity covers
    total demand (capacity-based lower bound on configuration size)."""
    caps = sorted((data["Cap"][i] for i in data["I"]), reverse=True)
    need = sum(data["d"].values()) - sum(data["I0"].values())
    tot, k = 0.0, 0
    for c in caps:
        if tot >= need:
            break
        tot += c
        k += 1
    return max(k, 1)


def stage1(data, gamma_scale=1.0, q1=12, m=4, seed=0, log=False,
           budget=None, solver="highs"):
    """Stage 1 of HC-EA: random starts improved by one-opt interchange with
    memoized exact point subproblems. Returns (top, stage1_time) where top
    is the list of the m best (cost, configuration) pairs."""
    rng = random.Random(seed)
    I = list(data["I"])
    t0 = time.time()
    cache = {}
    pmin = _min_open(data)
    pmax = len(I)

    # ---------------- Stage 1: random starts + one-opt interchange ------
    pool = []
    for start in range(q1):
        p = rng.randint(pmin, pmax)
        S = set(rng.sample(I, p))
        best = _eval_config(S, data, gamma_scale, cache, solver=solver)
        improved = True
        while improved:
            improved = False
            moves = []
            closed = [i for i in I if i not in S]
            # one-for-one interchanges
            moves += [(o, c) for o in S for c in closed]
            # add and drop moves let the heuristic search over p as well
            moves += [(None, c) for c in closed]
            moves += [(o, None) for o in S if len(S) > pmin]
            rng.shuffle(moves)
            for o, c in moves:
                S2 = (S - {o} if o else set(S)) | ({c} if c else set())
                if not S2:
                    continue
                v = _eval_config(S2, data, gamma_scale, cache, solver=solver)
                if v < best - 1e-6:
                    S, best = S2, v
                    improved = True
                    break
        pool.append((best, frozenset(S)))
        if log:
            print(f"  start {start + 1}/{q1}: p={len(S)} cost={best:,.0f}")
        if budget is not None and time.time() - t0 > budget and len(pool) >= m:
            break

    pool.sort()
    seen, top = set(), []
    for v, S in pool:
        if S not in seen:
            seen.add(S)
            top.append((v, S))
        if len(top) == m:
            break
    return top, time.time() - t0, len(cache)


def heuristic_solve(data, gamma_scale=1.0, q1=12, m=4, seed=0,
                    stage2_time=60, log=False, top=None, stage1_time=0.0,
                    n_sub=0, solver="highs"):
    """Run HC-EA. Returns (solution dict from the restricted exact solve,
    info dict with timings and concentration sets). If `top` is given,
    stage 1 is skipped and the supplied elite configurations are used."""
    I = list(data["I"])
    t0 = time.time()
    if top is None:
        top, stage1_time, n_sub = stage1(data, gamma_scale, q1, m, seed, log,
                                         solver=solver)

    # ---------------- Stage 2: concentration set restricted MILP --------
    # Facilities common to every elite configuration are fixed open; the
    # placement decision for all remaining facilities stays free. Stage 1
    # relaxes capacities, so configurations it rejects can still contain
    # facilities the capacitated problem needs; leaving them free protects
    # the final solve from that bias.
    cs_open = frozenset.intersection(*[frozenset(S) for _, S in top])
    cs_free = frozenset(I) - cs_open

    sol = build_and_solve(
        data, solver=solver, gamma_scale=gamma_scale,
        fixed_open=sorted(cs_open),
        time_limit=stage2_time, mip_gap=0.005,
    )
    info = {
        "stage1_time": stage1_time,
        "stage2_time": sol["stats"]["runtime"],
        "total_time": stage1_time + sol["stats"]["runtime"],
        "cs_open": sorted(cs_open), "cs_free": sorted(cs_free),
        "subproblems_solved": n_sub,
        "stage1_best": top[0][0],
    }
    return sol, info


def baseline_random_multistart(data, gamma_scale=1.0, q1=12, seed=0,
                               stage2_time=60, solver="highs"):
    """Reviewer baseline: random multistart WITHOUT interchange or
    concentration. Sample q1 random feasible facility sets, evaluate each by
    exact relaxed-capacity allocation, take the single best set, and solve the
    full capacitated MILP with that set fixed open and the remaining
    facilities free. Because the random set is forced open it cannot be
    closed, so a poor draw inflates placement cost the solver cannot recover.
    Isolates the contribution of HC-EA's interchange and concentration
    machinery: same exact allocation, naive location search."""
    rng = random.Random(seed)
    I = list(data["I"])
    cache = {}
    pmin = _min_open(data)
    pmax = len(I)
    t0 = time.time()
    best = None
    for _ in range(q1):
        p = rng.randint(pmin, pmax)
        S = frozenset(rng.sample(I, p))
        v = _eval_config(set(S), data, gamma_scale, cache, solver=solver)
        if best is None or v < best[0]:
            best = (v, S)
    stage1_time = time.time() - t0
    sol = build_and_solve(data, solver=solver, gamma_scale=gamma_scale,
                          fixed_open=sorted(best[1]),
                          time_limit=stage2_time, mip_gap=0.005)
    info = {
        "stage1_time": stage1_time,
        "stage2_time": sol["stats"]["runtime"],
        "total_time": stage1_time + sol["stats"]["runtime"],
        "best_config": sorted(best[1]),
        "stage1_best": best[0],
    }
    return sol, info
