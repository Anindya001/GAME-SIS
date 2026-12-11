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

There are three levels, in increasing order of run time.

### Level 1: check the printed numbers (seconds)

```sh
python verification/verify_ress_sis_numbers.py
python verification/verify_extended_numbers.py
```

- `verify_ress_sis_numbers.py` recomputes the values that can be derived from other printed numbers, together with model properties (the propositions, the leading-order law and the cycle-map contraction) and the submission limits on the abstract and highlights. Its inputs are themselves rounded, so each tolerance allows for that rounding.
- `verify_extended_numbers.py` compares each number quoted from the extended analyses with the full-precision CSVs in `data/`. A check passes only when the computed value rounds to the printed digits; a printed count must match exactly.

With a copy of the manuscript source, add `--manuscript DIR` to either script. The first then reads the abstract and highlights from `DIR/frontmatter.tex` and `DIR/Highlights.txt` instead of its own copies; the second confirms that every printed value it checks appears in the article or the supplementary material (`frontmatter.tex`, `main_body.tex` and `supplement_body.tex`).

### Level 2: standard reproduction (about three minutes)

```sh
python reproduce.py
```

`reproduce.py` copies the code to a temporary folder and recomputes the following:

- the dependability screen of all 207,360 physical configurations;
- the central, sequential and simultaneous solutions;
- the economic, budget and preference studies;
- the extended analyses.

It then checks the regenerated files against the reference files:

- 31 CSV files in `data/` with `pandas.testing.assert_frame_equal(rtol=1e-7, atol=1e-14)`; the largest relative difference for each file is printed;
- 13 LaTeX table bodies in `sections/`, which must be identical character for character.

Finally it redraws the 15 figures.

Between platforms and library builds the matrix-exponential results can differ in their last digits. On the reference machine and in a clean Python 3.12 environment, every file was identical except `worked_case_ctmc.csv`, which differed by 2e-9 relative. The tolerance of 1e-7 allows for this and is well below the precision of any number printed in the paper. The figures are not compared with reference images. Regenerated files go to `reproduced/`; the reference files are not modified.

For speed, the default run reads stored results for the studies listed below instead of recomputing them. Level 3 says how to recompute each one.

- `data/screening_*.csv`: ranked-profile, quadrature and local physical-sensitivity studies, from `model/dependability/`.
- `data/coupled_bands.csv` and `data/coupled_outcomes.csv`: coupled PFD re-screen of the ±20% boundary bands.
- `data/tight_band_ctmc.csv`: dense matrix-exponential check of the 1e-5 band.
- `data/joint_sensitivity.csv`: 64-point joint physical-economic Sobol study.
- `data/coupled_bands_wide.csv` and `data/band_convergence.csv`: coupled re-screen at ±10, 20, 30 and 50%.

### Level 3: extended reproduction (tens of minutes to hours)

```sh
python reproduce.py --coupled-bands --wide-bands --joint --tight-band --workers 4
```

Each option can also be given on its own:

| Option | What it recomputes | Approximate time |
|---|---|---|
| `--coupled-bands` | ±20% coupled band re-screen | 10 min to 1 h, depending on `--workers` |
| `--wide-bands` | ±10, 20, 30 and 50% band convergence | about 15 min per worker |
| `--joint` | 64-point joint Sobol study | about 15 min |
| `--tight-band` | 1e-5 near-limit batch | about 6 min on two cores, in addition to Level 2 |

When `--coupled-bands` and `--wide-bands` are given together, the convergence study uses the regenerated ±20% band. Each recomputed file is compared with its reference in the same way as at Level 2.

The screening studies that feed the default run are run directly from the repository folder. The last three read the ranked profiles written by `screening_studies.py` (a stored copy is in `model/evidence/`):

| Command | Writes | Time |
|---|---|---|
| `python model/dependability/screening_studies.py` | ranked profiles, planner, summary, effort, equity and contracts | about 10 s |
| `python model/dependability/quadrature_check.py` | `screening_quadrature.csv` | about 5 s |
| `python model/dependability/profile_validation.py sobol` | `screening_sobol_winners.csv` and `screening_sobol_profiles.csv` | about 10 s |
| `python model/dependability/profile_validation.py` | `screening_coupled.csv` (coupled check of the ranked profiles) | about 4 min |

The times were measured on two CPU cores. The scripts write to `model/evidence/`. Their stored copies are in `data/screening_*.csv` (ranked profiles and competitors in `model/evidence/`). Compare each new file with its copy using the Level 2 tolerances.

The record of the last clean-environment run is in `verification/reproduction.log`.

Every push to `main` runs Levels 1 and 2 on a fresh GitHub runner with the pinned packages (`.github/workflows/verify.yml`).

## Citation

Citation metadata are in `CITATION.cff`. Please cite the paper as well as the code.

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
