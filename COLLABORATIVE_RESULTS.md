# Collaborative design: first computational sweep (11 December 2026)

Reproduce from this branch with `python scripts/collaborative_design.py`.
The local run used NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. The reference
counts and costs were reproduced, and the strict agreements satisfied the
budget-balance and Nash-product assertions. The five generated CSVs contain
12 count, 116 policy, 66 agreement, 615 map and 216 capability-scenario rows.
This note is a rounded extract, not a substitute for the generated CSVs.

## Scope

Type B channel-block screening using IEC 61508-2:2010 Table 3 and the
conditional Route 2H HFT/DC rules. SIL and allocated PFD are independent inputs.
The illustrative pairs are SIL 3 / 1e-4 and SIL 4 / 1e-5. HFT is the ideal
channel-level N-k, not a claim about shared voters or the complete subsystem.
Field evidence for Route 2H, actual SFF/FMEDA, systematic capability and
qualification of the complete function are not demonstrated.

The reference menu has 414720 profiles; the extended menu has 995328 profiles.
The latter adds 3e-7 /h and DC=90,95,99%. The existing synthetic effort laws
are extrapolated; high coverage and reliability must be independently justified.

## Admitted counts

| Menu | SIL | p | Quantitative only | 1H | 2H conditional |
|---|---:|---:|---:|---:|---:|
| Reference | 3 | 1e-4 | 11028 | 7692 | 8268 |
| Reference | 4 | 1e-5 | 148 | 0 | 116 |
| Extended | 3 | 1e-4 | 49156 | 39404 | 42096 |
| Extended | 4 | 1e-5 | 4354 | 1772 | 2730 |

## Extended menu, Route 1H

| SIL | Rule | Vote | DC | Rate /h | Surveillance mo | Partial mo | Full yr | PFD | CU/yr | D/O/Q utilisation (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 3 | Least cost | 2oo3 | .90 | 1e-6 | 12 | 12 | 5 | 7.46040423e-5 | 38250.4263 | 45.65/15.86/53.10 |
| 3 | Minimax | 2oo3 | .90 | 3e-6 | 3 | 12 | 1 | 8.99970739e-5 | 40478.4219 | 40.92/27.27/50.83 |
| 3 | Maximum minimum four margins | 2oo3 | .90 | 1e-6 | 6 | 6 | 1 | 2.37339848e-5 | 41647.2440 | 46.59/22.42/54.57 |
| 3 | Design first | 2oo3 | .90 | 3e-6 | 6 | 6 | 1 | 7.23081767e-5 | 38531.0878 | 39.98/22.78/51.41 |
| 3 | Operations first | 2oo3 | .90 | 1e-6 | 12 | 12 | 5 | 7.46040423e-5 | 38250.4263 | 45.65/15.86/53.10 |
| 4 | Least cost | 2oo3 | .99 | 3e-7 | 6 | 12 | 1 | 8.95762776e-6 | 50804.7911 | 64.06/20.14/67.76 |
| 4 | Minimax | 2oo4 | .90 | 3e-7 | 6 | 12 | 1 | 8.56760424e-6 | 51764.5223 | 59.36/28.83/64.85 |
| 4 | Maximum minimum four margins | 2oo4 | .95 | 3e-7 | 3 | 6 | 1 | 5.72671319e-6 | 54512.0350 | 61.83/30.71/68.64 |
| 4 | Design first / operations first | 2oo3 | .99 | 3e-7 | 6 | 12 | 1 | 8.95762776e-6 | 51221.5567 | 63.92/20.41/68.96 |

## Extended menu: strict participation with a 10% owner allowance

Counts are profiles, not distinct architectures. No-transfer and money-transfer
tests are relative to the specified feasible disagreement outcome.

| SIL | Route | Disagreement | Strict without transfer | Strict with transfer | Agreement vote |
|---|---|---|---:|---:|---|
| 3 | 1H | Design first | 0 | 0 | None |
| 3 | 1H | Operations first | 0 | 0 | None |
| 3 | 1H | Adverse GNE | 2 | 54 | 2oo3 |
| 3 | 2H | Design first | 0 | 5 | 2oo3 |
| 3 | 2H | Operations first | 0 | 4 | 2oo3 |
| 3 | 2H | Adverse GNE | 0 | 5 | 2oo3 |
| 4 | 1H | Design first | 0 | 2 | 2oo3 |
| 4 | 1H | Operations first | 0 | 2 | 2oo3 |
| 4 | 1H | Adverse GNE | 0 | 2 | 2oo3 |
| 4 | 2H | Design first | 0 | 0 | None |
| 4 | 2H | Operations first | 0 | 32 | 2oo4 |
| 4 | 2H | Adverse GNE | 0 | 32 | 2oo4 |

The extended 1H SIL4 agreement uses the least-cost profile, changes net charges
by (-188.16336,-31.47967,+219.64303) CU/year, and changes burdens from
(63.916,20.410,68.957)% to (63.519,20.063,68.494)%.
This reverses the original quantitative-only no-agreement result at 1e-5.
It is conditional on the disagreement outcome and technology menu, not universal.

## Capability effects (extended 1H, least cost)

| Constraint | SIL3 vote | SIL4 vote | SIL4 admitted |
|---|---|---|---:|
| Reference | 2oo3 | 2oo3 | 1772 |
| Development capacity 50% | 2oo3 | None | 0 |
| Operations capacity 50% | 2oo3 | 2oo3 | 1680 |
| Qualification capacity 50% | None | None | 0 |
| Qualification capacity 75% | 2oo3 | 2oo3 | 308 |
| Surveillance at least 12 months | 2oo3 | 2oo4-D | 160 |
| Full PTI at least 2 years | 2oo3 | 2oo4 | 768 |
| Full PTI at least 5 years | 2oo3 | 2oo4-D | 256 |
| DC limited to 80% | 2oo4 | None | 0 |
| DC limited to 95% | 2oo3 | 2oo4 | 1332 |
| Rate no better than 1e-6/h | 2oo3 | 2oo4-D | 176 |
| No diversity | 2oo3 | 2oo3 | 864 |

## Outstanding verification

The extended results have not undergone coupled-CTMC boundary re-screening,
joint physical/economic stress sampling, coalition-core analysis, contract
enforcement/deviation verification, or independent FMEDA evidence review.
No manuscript changes are implied by this branch. Do not present this
screening exercise as certified or plant-validated design advice.
