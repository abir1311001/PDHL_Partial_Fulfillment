"""
PD-HL Location Allocation MILP (v4).

Multi source point to point relief distribution with deprivation costs.
Candidate shipments (i, p) to a demand point j have data arrival times
AR = B_ip + t_ij. Selection is endogenous. Deprivation intervals are
measured between consecutive SELECTED shipments through first (f),
last (l), and consecutive-pair (u) binaries with chain-consistency
constraints. The convex deprivation cost gamma is handled with epigraph
secant cuts, so the model is a pure MILP.
"""

import itertools
import math

import gurobipy as gp
from gurobipy import GRB

GAMMA_A = 1.5031   # Holguin-Veras et al. (2013), deprivation cost of water,
GAMMA_B = 0.1172   # time measured in hours


def gamma(delta, scale=1.0):
    """Deprivation cost per person for a spell of delta hours."""
    return scale * (math.exp(GAMMA_A + GAMMA_B * delta) - math.exp(GAMMA_A))


def secant_cuts(breakpoints, scale=1.0):
    """Slope/intercept pairs of the secants of gamma between breakpoints."""
    cuts = []
    for b0, b1 in zip(breakpoints, breakpoints[1:]):
        s = (gamma(b1, scale) - gamma(b0, scale)) / (b1 - b0)
        cuts.append((s, gamma(b0, scale) - s * b0))
    return cuts


def default_breakpoints(T):
    """Nonuniform breakpoints, finer where gamma curves hardest relative
    to the horizon scale."""
    pts = [0, 2, 4, 6, 9, 12, 16, 20, 26, 32, 40, 50, 62, 76, 92, 110, 130]
    return [b for b in pts if b < T] + [T]


def build_and_solve(data, fixed_closed=(), fixed_open=(), gamma_scale=1.0,
                    breakpoints=None, verbose=False, time_limit=120,
                    solver="gurobi", mip_gap=1e-4, single_source=False,
                    fleet=None, fleet_total=None, full_coverage=False):
    """Solve the PD-HL location allocation model. Returns a solution dict.

    solver: "gurobi" optimizes directly with Gurobi. "highs" builds the
    model with gurobipy, exports MPS, and solves with the open-source HiGHS
    solver (useful where no full Gurobi license is available). The MILP and
    its optimal solutions are identical either way.
    """
    I, J, P = data["I"], data["J"], data["P"]
    Q, rate, c, T = data["Q"], data["rate"], data["c"], data["T"]
    d, I0, delta0 = data["d"], data["I0"], data["delta0"]
    B, t, Cap, c_hat = data["B"], data["t"], data["Cap"], data["c_hat"]
    if breakpoints is None:
        breakpoints = default_breakpoints(T + max(delta0.values()))
    cuts = secant_cuts(breakpoints, gamma_scale)

    m = gp.Model("PDHL_v4")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap

    y = m.addVars(I, vtype=GRB.BINARY, name="y")
    for i in fixed_closed:
        y[i].UB = 0
    for i in fixed_open:
        y[i].LB = 1

    dep_terms, ship_terms = [], []
    acc = {}

    nearest = data.get("nearest")  # optionally limit each demand point to
    # its closest available facilities (candidate pruning)
    avail = [i for i in I if i not in set(fixed_closed)]
    for j in J:
        allowed = set(avail) if not nearest else set(
            sorted(avail, key=lambda i: t[i, j])[:nearest])
        cands = sorted(
            [(i, p) for i in I for p in P
             if i in allowed and B[i, p] + t[i, j] <= T],
            key=lambda ip: (B[ip[0], ip[1]] + t[ip[0], j], ip),
        )
        n = len(cands)
        AR = {k: B[i, p] + t[i, j] for k, (i, p) in enumerate(cands)}
        cons = rate * d[j]
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]

        x = m.addVars(n, vtype=GRB.BINARY, name=f"x_{j}")
        q = m.addVars(n, vtype=GRB.INTEGER, lb=0, ub=Q, name=f"q_{j}")
        f = m.addVars(n, vtype=GRB.BINARY, name=f"f_{j}")
        l = m.addVars(n, vtype=GRB.BINARY, name=f"l_{j}")
        u = m.addVars(pairs, vtype=GRB.BINARY, name=f"u_{j}")
        d0 = m.addVars(n, lb=0, name=f"d0_{j}")
        dg = m.addVars(pairs, lb=0, name=f"dg_{j}")
        dt = m.addVars(n, lb=0, name=f"dt_{j}")
        r0 = m.addVars(n, lb=0, name=f"r0_{j}")
        rg = m.addVars(pairs, lb=0, name=f"rg_{j}")
        rt = m.addVars(n, lb=0, name=f"rt_{j}")

        m.addConstr(f.sum() == 1)
        m.addConstr(l.sum() == 1)
        for k in range(n):
            m.addConstr(f[k] <= x[k])
            m.addConstr(l[k] <= x[k])
            m.addConstr(f[k] >= x[k] - gp.quicksum(x[a] for a in range(k)))
            m.addConstr(l[k] >= x[k] - gp.quicksum(x[b] for b in range(k + 1, n)))
            m.addConstr(gp.quicksum(u[k, b] for b in range(k + 1, n)) == x[k] - l[k])
            m.addConstr(gp.quicksum(u[a, k] for a in range(k)) == x[k] - f[k])
        for a, b in pairs:
            m.addConstr(u[a, b] >= x[a] + x[b] - 1
                        - gp.quicksum(x[mid] for mid in range(a + 1, b)))

        qmin = data.get("qmin", {}).get(j, 1)
        # full-coverage comparison baseline: each delivery must serve the whole
        # residual demand at its destination (the per-delivery reset assumption
        # of the prior deprivation literature). Off by default.
        if full_coverage:
            qmin = d[j]
        for k in range(n):
            m.addConstr(q[k] >= qmin * x[k])
            m.addConstr(q[k] <= Q * x[k])
            M0 = delta0[j] + AR[k]
            m.addConstr(d0[k] >= delta0[j] + AR[k] - I0[j] / cons - M0 * (1 - f[k]))
            Mt = max(0.0, T - AR[k])
            m.addConstr(dt[k] >= T - AR[k] - q[k] / cons - Mt * (1 - l[k]))
        for a, b in pairs:
            Mg = AR[b] - AR[a]
            m.addConstr(dg[a, b] >= AR[b] - AR[a] - q[a] / cons - Mg * (1 - u[a, b]))

        for s, ic in cuts:
            for k in range(n):
                if ic < 0 or s > 0:
                    m.addConstr(r0[k] >= s * d0[k] + ic)
                    m.addConstr(rt[k] >= s * dt[k] + ic)
            for a, b in pairs:
                m.addConstr(rg[a, b] >= s * dg[a, b] + ic)

        m.addConstr(q.sum() + I0[j] >= d[j])
        # valid inequality: minimum number of shipments needed to cover demand
        m.addConstr(x.sum() >= math.ceil((d[j] - I0[j]) / Q))
        # valid inequality: total deprivation time at j is at least the
        # horizon minus the total coverage time of everything delivered
        m.addConstr(
            d0.sum() + dg.sum() + dt.sum()
            >= T + delta0[j] - (q.sum() + I0[j]) / cons
        )
        for k, (i, p) in enumerate(cands):
            m.addConstr(x[k] <= y[i])
        if single_source:
            facs = sorted({i for i, p in cands})
            z = m.addVars(facs, vtype=GRB.BINARY, name=f"z_{j}")
            for k, (i, p) in enumerate(cands):
                m.addConstr(x[k] <= z[i])
            m.addConstr(z.sum() <= 1)

        pop = data.get("pop", d)  # eq. (1): deprivation weighted by population
        dep_terms.append(pop[j] * (r0.sum() + rg.sum() + rt.sum()))
        ship_terms.extend(2 * c * t[i, j] * x[k] for k, (i, p) in enumerate(cands))
        acc[j] = dict(cands=cands, AR=AR, x=x, q=q, u=u, d0=d0, dg=dg, dt=dt)

    for i in I:
        m.addConstr(
            gp.quicksum(acc[j]["q"][k] for j in J
                        for k, (ii, p) in enumerate(acc[j]["cands"]) if ii == i)
            <= Cap[i] * y[i]
        )

    # Optional fleet limits (reviewer robustness check). `fleet` caps the
    # number of vehicle dispatches (shipments) in each window; `fleet_total`
    # caps the total dispatches across the whole horizon. Both default off,
    # so existing results are unaffected.
    if fleet is not None:
        for p in P:
            m.addConstr(
                gp.quicksum(acc[j]["x"][k] for j in J
                            for k, (ii, pp) in enumerate(acc[j]["cands"])
                            if pp == p) <= fleet
            )
    if fleet_total is not None:
        m.addConstr(
            gp.quicksum(acc[j]["x"][k] for j in J
                        for k in range(len(acc[j]["cands"]))) <= fleet_total
        )

    dep = gp.quicksum(dep_terms)
    ship = gp.quicksum(ship_terms)
    opn = gp.quicksum(c_hat[i] * y[i] for i in I)
    m.setObjective(dep + ship + opn, GRB.MINIMIZE)

    if solver == "gurobi":
        m.optimize()
        if m.status not in (GRB.OPTIMAL, GRB.TIME_LIMIT) or m.SolCount == 0:
            if m.status == GRB.INFEASIBLE:
                m.computeIIS()
                m.write("infeasible_v4.ilp")
            raise RuntimeError(f"status {m.status}")
        val = lambda v: v.X
        stats = {"vars": m.NumVars, "constrs": m.NumConstrs,
                 "binaries": m.NumBinVars, "runtime": m.Runtime,
                 "nodes": m.NodeCount, "gap": m.MIPGap, "solver": "Gurobi"}
        objective = m.objVal
    elif solver == "highs":
        import os
        import tempfile

        import highspy

        m.update()
        fd, path = tempfile.mkstemp(suffix=".mps")
        os.close(fd)
        m.write(path)
        h = highspy.Highs()
        h.setOptionValue("output_flag", verbose)
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", mip_gap)
        h.readModel(path)
        h.run()
        status = h.getModelStatus()
        info = h.getInfo()
        if info.primal_solution_status != 2:  # no feasible solution
            raise RuntimeError(f"HiGHS status {h.modelStatusToString(status)}")
        lp = h.getLp()
        colvals = h.getSolution().col_value
        name2val = {}
        for ci in range(lp.num_col_):
            name2val[h.getColName(ci)[1]] = colvals[ci]
        os.remove(path)
        val = lambda v: name2val[v.VarName]
        stats = {"vars": m.NumVars, "constrs": m.NumConstrs,
                 "binaries": m.NumBinVars, "runtime": h.getRunTime(),
                 "nodes": info.mip_node_count, "gap": info.mip_gap,
                 "solver": "HiGHS"}
        objective = info.objective_function_value
    else:
        raise ValueError(solver)

    def expr_value(e):
        return e.getConstant() + sum(
            e.getCoeff(i_) * val(e.getVar(i_)) for i_ in range(e.size()))

    sol = {
        "objective": objective,
        "gap": stats["gap"],
        "dep_cost": expr_value(dep),
        "ship_cost": expr_value(ship),
        "open_cost": expr_value(opn),
        "open": [i for i in I if val(y[i]) > 0.5],
        "stats": stats,
        "j": {},
    }
    for j in J:
        a = acc[j]
        n = len(a["cands"])
        sel = [k for k in range(n) if val(a["x"][k]) > 0.5]
        shipments = [
            {"facility": a["cands"][k][0], "period": a["cands"][k][1],
             "arrival": a["AR"][k], "qty": round(val(a["q"][k]))}
            for k in sel
        ]
        # Reported intervals are recomputed exactly from the delivery plan.
        # At incumbents within the MIP gap tolerance the model variables can
        # carry harmless upward slack, so they are kept separately below.
        spells, _ = simulate(T, rate, d[j], delta0[j], I0[j],
                             [(sh["arrival"], sh["qty"]) for sh in shipments])
        sol["j"][j] = {
            "shipments": shipments,
            "deprivation": {
                "initial": spells[0],
                "between": spells[1:-1] if len(spells) > 1 else [],
                "terminal": spells[-1] if len(spells) > 1 else 0.0,
            },
            "deprivation_model": {
                "initial": sum(val(a["d0"][k]) for k in range(n)),
                "between": [val(a["dg"][p_]) for p_ in a["dg"]
                            if val(a["u"][p_]) > 0.5],
                "terminal": sum(val(a["dt"][k]) for k in range(n)),
            },
        }
    return sol


def simulate(T, rate, pop, delta0, I0, shipments, gamma_scale=1.0):
    """Recompute deprivation spells and per-person cost for a delivery plan,
    independently of the optimization model."""
    sh = sorted(shipments)
    if not sh:
        spells = [delta0 + T - I0 / (rate * pop)]
    else:
        spells = [max(0.0, delta0 + sh[0][0] - I0 / (rate * pop))]
        for (a0, q0), (a1, _) in zip(sh, sh[1:]):
            spells.append(max(0.0, a1 - a0 - q0 / (rate * pop)))
        a_l, q_l = sh[-1]
        spells.append(max(0.0, T - a_l - q_l / (rate * pop)))
    return spells, sum(gamma(s, gamma_scale) for s in spells)


def verify(sol, data, gamma_scale=1.0, tol=1e-4):
    """Validate a solution against the data, independently of the model:
    reported intervals must equal the simulator's exactly, the model's own
    interval variables may not understate them (validity), demand must be
    covered, and shipment sizes and facility capacities must be respected.
    Returns True or raises AssertionError."""
    cap_used = {i: 0.0 for i in data["I"]}
    for j in data["J"]:
        r = sol["j"][j]
        ship = [(s["arrival"], s["qty"]) for s in r["shipments"]]
        spells, _ = simulate(data["T"], data["rate"], data["d"][j],
                             data["delta0"][j], data["I0"][j], ship, gamma_scale)
        rep = ([r["deprivation"]["initial"]]
               + sorted(r["deprivation"]["between"])
               + [r["deprivation"]["terminal"]])
        sim = [spells[0]] + sorted(spells[1:-1]) + [spells[-1]]
        if len(sim) == 1:
            sim = [spells[0], 0.0]
            rep = [r["deprivation"]["initial"], r["deprivation"]["terminal"]]
        assert len(rep) == len(sim) and all(
            abs(a - b) < tol for a, b in zip(rep, sim)
        ), f"demand point {j}: reported {rep} vs simulator {sim}"
        dm = r.get("deprivation_model")
        if dm is not None:
            tot_model = dm["initial"] + sum(dm["between"]) + dm["terminal"]
            assert tot_model >= sum(spells) - tol, (
                f"demand point {j}: model intervals understate the truth")
        qmin = data.get("qmin", {}).get(j, 1)
        for s_ in r["shipments"]:
            assert qmin - tol <= s_["qty"] <= data["Q"] + tol, (
                f"demand point {j}: shipment size {s_['qty']} out of bounds")
            cap_used[s_["facility"]] += s_["qty"]
        assert (sum(s_["qty"] for s_ in r["shipments"]) + data["I0"][j]
                >= data["d"][j] - tol), f"demand point {j}: demand not covered"
    for i, used in cap_used.items():
        assert used <= data["Cap"][i] + tol, f"facility {i}: capacity exceeded"
    return True
