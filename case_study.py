"""Case study instance for the v4 paper: 5 facility candidates, 8 demand
points, coordinates seeded for reproducibility, Euclidean travel times."""
import math
import random

import numpy as np


def make_instance(seed=42, n_fac=5, n_dem=8, T=72.0, n_periods=2, cap=1500):
    """Case study instance, calibrated for drinking water distribution.

    Units: 1 unit = 1 gallon of potable water.
    - Demand: FEMA mass care planning uses one gallon per person per day
      for drinking and basic hygiene, so demand over the 72 h horizon is
      3 gallons per person and the consumption rate is 1/24 gal/person/h.
    - Vehicle load Q = 400 gallons, approximately two standard pallets of
      bottled water (each pallet ~ 1,872 half-liter bottles ~ 230 gal).
    - Facility capacity 1,500 gallons reflects a staging area holding a
      partial truckload of palletized water after losses.
    - Travel at 30 km/h reflects reduced speeds on a damaged network.
    - Placement cost 10,000 and transport cost 300 per travel hour are
      planning assumptions consistent with the PD-HL literature.
    - Minimum dispatch quantity: one gallon per person at the destination,
      i.e. a shipment must carry at least one day of relief per person.
    """
    rng = random.Random(seed)
    fac_xy = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n_fac)]
    dem_xy = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n_dem)]
    I = list(range(1, n_fac + 1))
    J = list(range(1, n_dem + 1))
    speed = 30.0  # km/h on a damaged network
    t = {(i, j): round(math.dist(fac_xy[i - 1], dem_xy[j - 1]) / speed, 2)
         for i in I for j in J}
    pops = [rng.choice([100, 120, 150, 180, 200, 220, 250]) for _ in J]
    periods = list(range(1, n_periods + 1))
    data = {
        "I": I, "J": J, "P": periods,
        "Cap": {i: cap for i in I},
        "c_hat": {i: 10000 for i in I},
        "Q": 400, "rate": 1.0 / 24.0, "c": 300.0, "T": T,
        "d": {j: pops[j - 1] * 3 for j in J},   # 3 gal/person over 72 h
        "pop": {j: pops[j - 1] for j in J},
        "I0": {j: 0.0 for j in J},
        "delta0": {j: 0.0 for j in J},
        "B": {(i, p): (p - 1) * T / n_periods for i in I for p in periods},
        "t": t,
        # minimum dispatch quantity: one gallon per person at the demand point
        "qmin": {j: pops[j - 1] for j in J},
    }
    return data, fac_xy, dem_xy


if __name__ == "__main__":
    import time
    from pdhl_v4 import build_and_solve, verify

    data, fxy, dxy = make_instance()
    print("travel times sample:", sorted(data["t"].values())[:5],
          sorted(data["t"].values())[-3:])
    print("demands:", data["d"])
    t0 = time.time()
    sol = build_and_solve(data, verbose=False, time_limit=100)
    verify(sol, data)
    print("verified OK | obj", round(sol["objective"]),
          "| dep", round(sol["dep_cost"]), "| ship", round(sol["ship_cost"]),
          "| open", round(sol["open_cost"]))
    print("open:", sol["open"], "| stats:", sol["stats"])
    for j in data["J"]:
        r = sol["j"][j]
        print(f"  j={j} pop={data['d'][j]//4} dem={data['d'][j]}:",
              [(s['facility'], s['period'], s['arrival'], s['qty']) for s in r['shipments']],
              "| spells", round(r['deprivation']['initial'], 1),
              [round(g, 1) for g in r['deprivation']['between']],
              round(r['deprivation']['terminal'], 1))
