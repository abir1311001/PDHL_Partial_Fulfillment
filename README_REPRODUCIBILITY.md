# Reproducibility Guide

Paper: *Locating Points of Distribution and Scheduling Shipments under Partial Fulfillment with Deprivation Costs*

This guide lists the code, data, and scripts behind the manuscript and shows how to regenerate every reported number, table, and figure from scratch. The model, instance generator, and heuristic are deterministic and seeded, so results are reproducible.

## Environment

- Python 3.10 or later.
- Solver: Gurobi (via `gurobipy`) for the full campaign, or the open-source HiGHS (`highspy`) as a drop-in fallback. The formulation is solver independent and gives identical optima either way.
- Packages: `gurobipy` or `highspy`, `numpy`, `matplotlib`, `pandas`, `python-docx`.

Install (HiGHS path): `pip install highspy numpy matplotlib pandas python-docx`

## Source modules

- `pdhl_v4.py` — the MILP. `build_and_solve(...)` builds and solves the model; `simulate(...)` and `verify(...)` independently recompute deprivation intervals from a delivery plan (the verification routine of Section 3.5). Supports `single_source`, `fleet` (per-window cap), and `fleet_total` (horizon dispatch budget).
- `case_study.py` — `make_instance(seed, n_fac, n_dem, n_periods, ...)` builds a seeded case-study instance. Deprivation is weighted by population (objective 1); demand floor is 3 gal/person, use rate 1/24 gal/person/hour.
- `pdhl_heuristic.py` — `heuristic_solve(...)` is HC-EA (heuristic concentration with exact allocation); `baseline_random_multistart(...)` is the naive benchmark of Section 5.2.
- `run_campaign.py` — defines all experiments (`make_jobs()`) and runs them resume-safely (`main()`).

## One-command reproduction

```
python run_campaign.py
```

This solves all 233 jobs and checkpoints to `campaign_results.json` after every solve (resume-safe: rerun to continue). Set `SOLVER = "highs"` at the top of the file to use HiGHS. Contents: hand-calculated verification benchmarks; the base case; five sensitivity sweeps; the size series (exact); HC-EA (5 seeds) and tuning grid; fleet and fixed-budget-window runs; single-sourcing across sizes; the naive baseline; a location-hard family; and 20 multi-instance replications (seeds 101-120).

`campaign_results.json` is the authoritative results file the manuscript is built from. `campaign_results_demandweighted_ARCHIVE.json` is the superseded demand-weighted run, kept for the record.

## Regenerating tables and figures from results

After `campaign_results.json` exists:

- `python make_figures.py` -> Figures 2-5 (network, sensitivity cost composition, vehicle capacity, dispatch windows): `fig2_network.png`, `fig3_sensitivity_costs.png`, `fig4_vehicle_capacity.png`, `fig5_dispatch_windows.png`.
- `python make_revision_artifacts.py` -> the fleet, single-sourcing, baseline, and carryover tables (printed) plus `fig8_carryover.png` (manuscript Figure 6) and `fig7_heuristic_stability.png` (manuscript Figure 10).
- `python make_multiinstance.py` -> the multi-instance distribution table (printed) and `fig_multiinstance.png` (manuscript Figure 7).
- `python carryover_sensitivity.py` -> the depletion-rule sensitivity (manuscript Table 12), a post-hoc re-evaluation of optimal plans (no solver needed).
- `python run_carryover.py` -> re-optimizes the base case and the window sweep under the explicit carryover formulation in `carryover_model.py` (inventory-state variables with a per-interval stockout binary), verifies each solution against the carryover simulator, and saves `carryover_results.json`. This produces the re-optimized depletion-rule result reported in Section 4.2.8 (carryover lowers the base case to 99,640 and the single-window case to 206,594, so the one-to-two window ratio falls from 23.7 to 2.1). Needs Gurobi; the model is heavier than the base model.

- `python run_fullcov.py` -> the full-coverage versus partial-fulfillment head-to-head (Section 4.2.10). For the base case and the twenty replication instances it raises the vehicle capacity to 800 gal so full coverage is feasible, solves each instance twice (partial fulfillment and a `full_coverage` constraint), verifies both against the simulator, and saves `fullcov_results.json`. Partial fulfillment lowers social cost by 23.5 percent on the base case and a median of 45.3 percent across the twenty instances. Needs Gurobi (the model exceeds the size-limited license). The notebook `Run_FullCoverage.ipynb` runs this and prints the per-instance table and the distribution.
- `python make_fullcov_fig.py` -> manuscript Figure 8 (`fig_fullcov.png`), the social-cost saving from partial fulfillment across the base case and the twenty instances, from `fullcov_results.json`.
- `python make_fig1.py` -> Figure 1, the deprivation-cost schematic (illustrative, not computed from results): `fig1_deprivation_annotated.png`.

Note: PNG file names do not all match manuscript figure numbers. Mapping: Figure 1 = fig1_deprivation_annotated.png; Figures 2-5 = fig2_network.png, fig3_sensitivity_costs.png, fig4_vehicle_capacity.png, fig5_dispatch_windows.png; Figure 6 = fig8_carryover.png; Figure 7 = fig_multiinstance.png; Figure 8 = fig_fullcov.png; Figure 9 = fig6_heuristic_vs_exact.png; Figure 10 = fig7_heuristic_stability.png.

## Verification

Every solve is checked by `verify(...)`, which reconstructs the deprivation intervals at each demand point by direct simulation of arrivals and consumption, with no reference to any optimization variable, and accepts the solution only when the model and simulation agree. All reported results pass this check. The hand-calculated benchmarks (`bench_*`) reproduce known interval durations exactly, including the regression test that closing facility 1 yields an initial deprivation of 6 hours.

## Notebook

`V4_PDHL_Paper_Analysis.ipynb` imports the modules above and reads `campaign_results.json`, reproducing the tables and figures interactively. Restart and Run All on a machine with Gurobi (or the HiGHS fallback) regenerates the analysis end to end.

## Manuscript and review artifacts

- `v4_PD-HL Location Allocation.docx` — the manuscript (Tables 1-17, Figures 1-9).
- `Response_to_Reviewers.docx` — point-by-point response matrix.
- `Simulated_Peer_Review.md` — the simulated multi-reviewer report and revision status.
