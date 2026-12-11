# Selected-policy coupled verification (11 December 2026)

Run in order:

    python scripts/collaborative_design.py
    python verification/verify_collaborative.py
    python scripts/collaborative_coupled.py
    python scripts/collaborative_shortlist.py

The generated-record audit passed 9426 checks. It does not independently
validate the physical model. The coupled calculations use the unchanged
repository CTMC, nine scenarios, two shock allocations, full-test detection
0.99 and reinstatement error 1e-4.

## Selected additive policies

The SIL3 2oo3 least-cost and maximum-minimum-margin choices pass both coupled
variants. The SIL3 minimax fails pair/all-leg (9.851623226e-5 > 9e-5).
The SIL4 2oo3 least-cost and both sequential choices fail pair/all-leg
(1.020234286e-5 > 9e-6). SIL4 2oo4 minimax and max-min margin pass both variants.
Consequently the preliminary SIL4 1H cooperative agreement using the
least-cost profile is not accepted by the coupled model. The disagreement
profiles also fail, so bargaining must be solved again on a common
coupled-admissible domain.

## Restricted least-cost comparison

Each static 2oo3 or 2oo4 additive-admitted menu was traversed in increasing cost
until the first physical policy passed both variants. Identical physical
policies were evaluated once. Results:

| SIL | Vote | DC | Rate /h | Surveillance mo | Partial mo | Full yr | Max coupled PFD | Cost CU/yr | D/O/Q utilisation % | Checked |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 3 | 2oo3 | 90% | 1e-6 | 12 | 12 | 5 | 8.268917282e-5 | 38250.42625 | 45.65/15.86/53.10 | 1 |
| 3 | 2oo4 | 60% | 1e-6 | 12 | 12 | 5 | 7.933537560e-5 | 40458.05234 | 47.08/18.37/55.44 | 1 |
| 4 | 2oo3 | 99% | 3e-7 | 6 | 6 | 1 | 7.322770428e-6 | 52022.79113 | 64.06/22.69/68.42 | 3 |
| 4 | 2oo4 | 90% | 3e-7 | 3 | 12 | 1 | 8.356609859e-6 | 51308.52047 | 59.36/27.14/65.58 | 1 |

Within this restricted comparison, 2oo3 has lower cost for SIL3; 2oo4 has
lower cost for SIL4. The 2oo3 SIL4 alternative has greater PFD margin and
lower operations effort, but requires higher diagnostic coverage, development
and qualification effort. This supports a genuine collaborative trade-off.

This is not a global coupled optimum: previously additive-rejected options
have not been re-admitted and the other architecture families have not been
searched with the coupled model. All results remain conditional channel-block
screens, not SIL compliance claims. Complete re-screening, re-solving
bargaining, coalition/enforcement analysis and joint uncertainty analysis
remain open. No change to the original paper or main branch.
