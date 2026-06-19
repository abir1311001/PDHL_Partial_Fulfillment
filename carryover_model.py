"""Carryover reformulation of the PD-HL model.

The released model (pdhl_v4.py) uses a no-carryover depletion rule: each
shipment's coverage is counted from its own arrival and inventory still on
hand when the next shipment arrives is discarded. This module re-optimizes
with explicit inventory carryover: leftover inventory from one delivery
extends coverage into the next interval.

Per demand point, inventory just after each selected arrival is tracked along
the first/last/consecutive-pair chain. For each consecutive pair (a, b) a
stockout binary s_ab fixes which regime holds: either the population runs out
before b arrives (deprivation dg_ab > 0, leftover La_ab = 0) or it does not
(dg_ab = 0, leftover La_ab > 0). The stockout binary is essential: without it
the linking equality would let the convex objective trade deprivation for
fictitious leftover. Assumes zero initial inventory and zero prior deprivation
(the experimental setting).
"""
import math

import gurobipy as gp
from gurobipy import GRB

from pdhl_v4 import gamma, secant_cuts, default_breakpoints


def build_carryover(data, fixed_closed=(), fixed_open=(), gamma_scale=1.0,
                    breakpoints=None, time_limit=120, solver="gurobi",
                    mip_gap=1e-4, verbose=False):
    I, J, P = data["I"], data["J"], data["P"]
    Q, rate, c, T = data["Q"], data["rate"], data["c"], data["T"]
    d, I0, delta0 = data["d"], data["I0"], data["delta0"]
    B, t, Cap, c_hat = data["B"], data["t"], data["Cap"], data["c_hat"]
    if breakpoints is None:
        breakpoints = default_breakpoints(T)
    cuts = secant_cuts(breakpoints, gamma_scale)

    m = gp.Model("PDHL_carryover")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap

    y = m.addVars(I, vtype=GRB.BINARY, name="y")
    for i in fixed_closed:
        y[i].UB = 0
    for i in fixed_open:
        y[i].LB = 1

    dep_terms, ship_terms, acc = [], [], {}
    nearest = data.get("nearest")
    avail = [i for i in I if i not in set(fixed_closed)]

    for j in J:
        allowed = set(avail) if not nearest else set(
            sorted(avail, key=lambda i: t[i, j])[:nearest])
        cands = sorted([(i, p) for i in I for p in P
                        if i in allowed and B[i, p] + t[i, j] <= T],
                       key=lambda ip: (B[ip[0], ip[1]] + t[ip[0], j], ip))
        n = len(cands)
        AR = {k: B[i, p] + t[i, j] for k, (i, p) in enumerate(cands)}
        cons = rate * d[j]
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]

        x = m.addVars(n, vtype=GRB.BINARY, name=f"x_{j}")
        q = m.addVars(n, vtype=GRB.INTEGER, lb=0, ub=Q, name=f"q_{j}")
        f = m.addVars(n, vtype=GRB.BINARY, name=f"f_{j}")
        l = m.addVars(n, vtype=GRB.BINARY, name=f"l_{j}")
        u = m.addVars(pairs, vtype=GRB.BINARY, name=f"u_{j}")
        inv = m.addVars(n, lb=0, name=f"inv_{j}")              # after arrival k
        La = m.addVars(pairs, lb=0, name=f"L_{j}")             # leftover a->b
        s = m.addVars(pairs, vtype=GRB.BINARY, name=f"s_{j}")  # stockout a->b
        d0 = m.addVars(n, lb=0, name=f"d0_{j}")
        dg = m.addVars(pairs, lb=0, name=f"dg_{j}")
        dt = m.addVars(n, lb=0, name=f"dt_{j}")
        r0 = m.addVars(n, lb=0, name=f"r0_{j}")
        rg = m.addVars(pairs, lb=0, name=f"rg_{j}")
        rt = m.addVars(n, lb=0, name=f"rt_{j}")

        # selection chain (constraints 2-6 of the paper)
        m.addConstr(f.sum() == 1)
        m.addConstr(l.sum() == 1)
        for k in range(n):
            m.addConstr(f[k] <= x[k]); m.addConstr(l[k] <= x[k])
            m.addConstr(f[k] >= x[k] - gp.quicksum(x[a] for a in range(k)))
            m.addConstr(l[k] >= x[k] - gp.quicksum(x[b] for b in range(k + 1, n)))
            m.addConstr(gp.quicksum(u[k, b] for b in range(k + 1, n)) == x[k] - l[k])
            m.addConstr(gp.quicksum(u[a, k] for a in range(k)) == x[k] - f[k])
        for a, b in pairs:
            m.addConstr(u[a, b] >= x[a] + x[b] - 1
                        - gp.quicksum(x[mid] for mid in range(a + 1, b)))

        qmin = data.get("qmin", {}).get(j, 1)
        Mt = T
        Mla = Q * n + I0[j] + 1
        Mlink = cons * T + Q * n + 1
        for k in range(n):
            m.addConstr(q[k] >= qmin * x[k])
            m.addConstr(q[k] <= Q * x[k])
            # inventory just after arrival k = its quantity + leftover carried in
            m.addConstr(inv[k] == q[k] + gp.quicksum(La[a, k] for a in range(k)))
            # initial deprivation (I0 = 0): only the first selected arrival
            m.addConstr(d0[k] >= AR[k] - AR[k] * (1 - f[k]))
            # terminal deprivation from inventory on hand at the last arrival
            m.addConstr(cons * dt[k] >= cons * (T - AR[k]) - inv[k] - Mt * cons * (1 - l[k]))
        for a, b in pairs:
            dab = AR[b] - AR[a]
            # linking equality (active when the pair is consecutive)
            m.addConstr(cons * dg[a, b] - La[a, b]
                        >= cons * dab - inv[a] - Mlink * (1 - u[a, b]))
            m.addConstr(cons * dg[a, b] - La[a, b]
                        <= cons * dab - inv[a] + Mlink * (1 - u[a, b]))
            # stockout switch: deprivation XOR leftover
            m.addConstr(dg[a, b] <= Mt * s[a, b])
            m.addConstr(La[a, b] <= Mla * (1 - s[a, b]))
            m.addConstr(La[a, b] <= Mla * u[a, b])
            m.addConstr(s[a, b] <= u[a, b])

        for sl, ic in cuts:
            for k in range(n):
                if ic < 0 or sl > 0:
                    m.addConstr(r0[k] >= sl * d0[k] + ic)
                    m.addConstr(rt[k] >= sl * dt[k] + ic)
            for a, b in pairs:
                m.addConstr(rg[a, b] >= sl * dg[a, b] + ic)

        m.addConstr(q.sum() + I0[j] >= d[j])
        m.addConstr(x.sum() >= math.ceil((d[j] - I0[j]) / Q))
        for k, (i, p) in enumerate(cands):
            m.addConstr(x[k] <= y[i])

        pop = data.get("pop", d)
        dep_terms.append(pop[j] * (r0.sum() + rg.sum() + rt.sum()))
        ship_terms.extend(2 * c * t[i, j] * x[k] for k, (i, p) in enumerate(cands))
        acc[j] = dict(cands=cands, AR=AR, x=x, q=q, u=u, d0=d0, dg=dg, dt=dt,
                      inv=inv, La=La, s=s)

    for i in I:
        m.addConstr(gp.quicksum(acc[j]["q"][k] for j in J
                    for k, (ii, p) in enumerate(acc[j]["cands"]) if ii == i)
                    <= Cap[i] * y[i])

    dep = gp.quicksum(dep_terms); ship = gp.quicksum(ship_terms)
    opn = gp.quicksum(c_hat[i] * y[i] for i in I)
    m.setObjective(dep + ship + opn, GRB.MINIMIZE)

    if solver == "gurobi":
        m.optimize()
        if m.SolCount == 0:
            raise RuntimeError(f"status {m.status}")
        val = lambda v: v.X
        stats = {"vars": m.NumVars, "constrs": m.NumConstrs,
                 "binaries": m.NumBinVars, "runtime": m.Runtime,
                 "gap": m.MIPGap, "solver": "Gurobi"}
        objective = m.objVal
    else:
        import os
        import tempfile
        import highspy
        m.update()
        fd, path = tempfile.mkstemp(suffix=".mps"); os.close(fd)
        m.write(path)
        h = highspy.Highs(); h.setOptionValue("output_flag", verbose)
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", mip_gap)
        h.readModel(path); h.run()
        info = h.getInfo()
        if info.primal_solution_status != 2:
            raise RuntimeError("HiGHS infeasible")
        lp = h.getLp(); cv = h.getSolution().col_value
        name2val = {h.getColName(ci)[1]: cv[ci] for ci in range(lp.num_col_)}
        os.remove(path)
        val = lambda v: name2val[v.VarName]
        stats = {"vars": m.NumVars, "constrs": m.NumConstrs,
                 "binaries": m.NumBinVars, "runtime": h.getRunTime(),
                 "gap": info.mip_gap, "solver": "HiGHS"}
        objective = info.objective_function_value

    def ev(e):
        return e.getConstant() + sum(e.getCoeff(i_) * val(e.getVar(i_))
                                     for i_ in range(e.size()))
    sol = {"objective": objective, "gap": stats["gap"],
           "dep_cost": ev(dep), "ship_cost": ev(ship), "open_cost": ev(opn),
           "open": [i for i in I if val(y[i]) > 0.5], "stats": stats, "j": {}}
    for j in J:
        a = acc[j]; n = len(a["cands"])
        sel = [k for k in range(n) if val(a["x"][k]) > 0.5]
        sol["j"][j] = {
            "shipments": [{"facility": a["cands"][k][0], "period": a["cands"][k][1],
                           "arrival": a["AR"][k], "qty": round(val(a["q"][k]))}
                          for k in sel],
            "deprivation_model": {
                "initial": sum(val(a["d0"][k]) for k in range(n)),
                "between": [val(a["dg"][p_]) for p_ in a["dg"]
                            if val(a["u"][p_]) > 0.5],
                "terminal": sum(val(a["dt"][k]) for k in range(n))},
        }
    return sol
