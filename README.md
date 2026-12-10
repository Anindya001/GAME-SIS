# GAME-SIS

Code and data for the paper "A game-theoretic framework for dependability-constrained design and proof testing of voted safety instrumented systems".

GAME-SIS treats hardware design, operations and qualification of a voted safety instrumented system as departments that commit their decisions in turn. Each department works within a shared admissible domain, which is set by a periodic Markov dependability screen and by departmental capacities. The code enumerates a finite menu of 414,720 profiles (207,360 physical configurations, each with two qualification workflows) and computes the following:

- the central optimum;
- the sequential (backward-induction) and simultaneous (generalised Nash) outcomes;
- their attribution to departments;
- the sensitivity and verification studies reported in the paper.

All costs and capacities are synthetic and expressed in illustrative currency units (CU).

## Requirements

Python 3.12 with the packages in `requirements.txt`:

```sh
python -m pip install -r requirements.txt
```

## Reproducing the results

```sh
python reproduce.py
python verification/verify_ress_sis_numbers.py
python verification/verify_extended_numbers.py
```

`reproduce.py` copies the code to a temporary folder and reruns every analysis. It then compares each regenerated CSV and LaTeX table with the reference files in `data/` and `sections/`, and redraws the 14 figures. The default run takes about three minutes. Regenerated files are written to `reproduced/`; the reference files are not modified.

Three studies are long, so by default `reproduce.py` reads their stored results. Rerun them with:

```sh
python reproduce.py --coupled-bands --workers 4  # coupled PFD re-screen of the +/-20% boundary bands
python reproduce.py --wide-bands --workers 2     # coupled re-screen at +/-10, 20, 30 and 50%
python reproduce.py --joint                      # 64-point joint physical-economic Sobol study
python reproduce.py --tight-band                 # dense matrix-exponential check of the 1e-5 band
```

Each of these needs between ten minutes and about an hour, depending on the number of workers.

The two verification scripts check the numbers printed in the paper:

- `verify_ress_sis_numbers.py` checks values that can be derived from other printed numbers, model properties, the abstract and the highlights.
- `verify_extended_numbers.py` checks the numbers quoted from the extended analyses against the CSVs in `data/`.

## Layout

| Path | Content |
|---|---|
| `model/dependability/physical_model.py` | Periodic dependability screen: imperfect surveillance, partial and full tests, reinstatement error, common causes, degraded-state limits |
| `model/dependability/coupled.py` | Coupled labelled-channel CTMC, test transitions and cycle-average PFD |
| `model/dependability/governance.py` | Backward induction and simultaneous-equilibrium checks |
| `model/dependability/{screening_studies,quadrature_check,profile_validation}.py` | Ranked-profile studies, quadrature check and local physical sensitivity |
| `model/decision/solve.py` | Lifecycle cost, departmental utilisation and engineering gates |
| `model/decision/compute_physics.py` | Scenario-extreme screen used by the decision layer |
| `scripts/threshold.py` | Bounded menu, central least-cost reference and sequential choices |
| `scripts/game_checks.py`, `scripts/ress_checks.py` | Decision orders, equilibria, budget thresholds, ties and attribution |
| `scripts/sensitivity.py`, `scripts/global_cost.py`, `scripts/preferences.py` | Economic variations, Sobol cost study and preference rules |
| `scripts/coupled_bands.py`, `scripts/band_convergence.py` | Coupled boundary-band re-screens |
| `scripts/extended_analyses.py` | The analyses listed after this table |
| `scripts/summary_tables.py`, `scripts/extended_tables.py`, `scripts/lookup_table.py` | LaTeX table bodies |
| `scripts/make_ress_figures.py`, `scripts/narrative_figures.py`, `scripts/visual_summary.py` | Figures |
| `data/` | Reference CSV outputs |
| `sections/` | Reference LaTeX table bodies |
| `verification/` | Number checks and the reproduction log |

`scripts/extended_analyses.py` produces:

- the screening funnel;
- the architecture matrix and the competing architectures;
- the dependability margins;
- the counterfactual decomposition;
- the hardware–test-interval trade-off;
- the qualification-capacity study;
- the exact and IEC 61508-6 benchmarks;
- the reserve, service-life and discount-rate study;
- the central trade-off set;
- the joint sensitivity study.

To inspect the assumptions, the best starting points are:

- `build_menu()` in `scripts/threshold.py`;
- `menus()`, `params()` and `SC` (the nine physical scenarios) in `model/dependability/physical_model.py`;
- `costs()` and `REF` (the engineering limits) in `model/decision/solve.py`.
