# GAME-SIS: independent check of the R4 study and completion of the open calculations (R5)

*11 December 2026. Branch `collaborative-sil` (commit 0d00678), extended menu, Route 1H.*

*`verify_r5.py` checks every number in this report against the result files and re-evaluates the decisive configurations with the branch's own `coupled.cycle_pfd` (86/86 checks pass).*

## 1. Verdict on R4

The R4 archive and its checkpoints were not available here. I therefore reproduced the R4 results independently from the branch's own model:
- the menu builder, gates, cost model and bargaining code;
- `coupled.cycle_pfd` as the admissibility test, worst over both coupled variants and the nine parameter scenarios, at most 0.9p.

**Reproduced exactly**
- All eight central selections: least cost and minimax, SIL 3 and SIL 4, both effort laws.
- The least-cost profile of each of the seven SIL 4 architecture families, and the absence of 2oo3, 3oo4 and 2oo3-D under the exponential law.
- The admitted-profile counts per family. The SIL 4 domain is now classified completely: 1,872 profiles under the quadratic law and 660 under the exponential law.
- The SIL 4 game:
  - no strict improvement without transfers;
  - 2 strictly improving admissible profiles with transfers;
  - the agreement is unstable, and development gains 0.724 percentage points by deviating;
  - no agreement under the exponential law.
- The two minimax configurations, including their worst coupled PFDs (7.920 × 10⁻⁵ and 8.842 × 10⁻⁶) and margins (12.00% and 1.76%).

My certificates do not use R4's common-shock bound. The two methods are independent and agree.

**Completed here; R4 had left these open or unstated**
1. **Disagreement outcomes.** R4 does not say which disagreement outcome its bargaining used. I computed the sequential outcomes exactly on the coupled domain, under the manuscript's owner rule and under the branch's cost-first rule.
2. **The full SIL 3 game.** It is now complete under both effort laws and both move orders.
3. **The cause of the SIL 4 instability.** The data identify it; R4 does not report it.
4. **Test-quality corners for the selected profiles.**

**Still outstanding**
- Whole-menu uncertainty analysis.
- The adverse-GNE disagreement outcome.
- Route 2H.
- Capability scenarios on the coupled domain.

Section 7 covers these.

## 2. Method

For each effort law and SIL, the domain is every profile that passes all non-PFD gates of `collaborative_design.feasible`. Coupled admissibility is decided lazily: a physical configuration is evaluated only when a game step needs it. Every result below is exact on the coupled domain, not a shortlist.

| Object | Computation | Why it is exact |
|---|---|---|
| Least cost; minimax (cost within 1.1 × least cost) | Walk gated profiles in the rule's own order; the first coupled-admissible profile is the answer | Every profile ranked above the answer was evaluated and fails |
| Sequential outcomes (design-first, operations-first) | Lazy backward induction, using lower bounds on each mover's payoff to prune | Matches `game_checks.backwards` in 150/150 cases on the additive domain |
| Nash bargaining with transfers | Proposition 1 selects the only candidates that can give strict gains; candidates are walked in order of Nash product | At SIL 4 every candidate is evaluated. At SIL 3 the walk stops at the first admissible candidate, which is the solution; in three of the four SIL 3 cases no candidate is admissible. Matches the branch's `agreement()` in 2/2 cases |
| Stability | Each institution changes only its own decisions, with the others and the transfers held fixed. Its improving alternatives are checked in order of its gain | The first admissible improving alternative is its best deviation |

**Speed-ups.** The coupled generator does not depend on the vote k, the modification flag, the online test or the test schedule; this was asserted on every evaluation. So the matrix exponentials are computed once per generator group, with every reward column of the group carried in one augmented matrix.
- The results agree with `cycle_pfd` to 3.2 × 10⁻¹⁵ relative.
- The decisive configurations are re-evaluated with `cycle_pfd` itself in `verify_r5.py`.

In total 34,042 physical configurations were classified, 4,996 of them evaluated in full (all 18 coupled values).

## 3. Central selections

| Law | SIL | Rule | Vote | Base rate (/h) | DC | Modular | Surveillance / partial / full | Cost (kCU/yr) | Peak (%) | Worst coupled PFD | Margin to 0.9p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Quadratic | 3 | Least cost | 2oo3 | 1 × 10⁻⁶ | 90% | no | 12 mo / 12 mo / 5 y | 38.250 | 53.10 | 8.269 × 10⁻⁵ | 8.12% |
| Quadratic | 3 | Minimax | 2oo3 | 3 × 10⁻⁶ | 90% | yes | 6 / 6 / 1 | 38.558 | 50.94 | 7.920 × 10⁻⁵ | 12.00% |
| Exponential | 3 | Least cost | 2oo3 | 3 × 10⁻⁶ | 90% | no | 6 / 6 / 1 | 38.735 | 51.41 | 7.920 × 10⁻⁵ | 12.00% |
| Exponential | 3 | Minimax | 2oo3 | 3 × 10⁻⁶ | 90% | yes | 6 / 6 / 1 | 38.762 | 50.94 | 7.920 × 10⁻⁵ | 12.00% |
| Quadratic | 4 | Least cost = minimax | 2oo4 | 3 × 10⁻⁷ | 90% | yes | 6 / 12 / 1 | 49.805 | 64.85 | 8.842 × 10⁻⁶ | 1.76% |
| Exponential | 4 | Least cost | 2oo4 | 3 × 10⁻⁷ | 90% | yes | 6 / 12 / 1 | 51.927 | 65.62 | 8.842 × 10⁻⁶ | 1.76% |
| Exponential | 4 | Minimax | 2oo4 | 3 × 10⁻⁷ | 90% | no | 6 / 12 / 1 | 52.074 | 65.54 | 8.842 × 10⁻⁶ | 1.76% |

The selected vote moves from 2oo3 at SIL 3 to 2oo4 at SIL 4 at the same DC of 90%, under both effort laws. The earlier SIL 4 picture of 2oo3 against 2oo4 (52.023 against 51.309 kCU) came from the additive screen. Re-screening with the coupled model admits a cheaper 2oo4 profile at 49.805 kCU, which the additive screen had rejected.

## 4. SIL 4 architecture families

| Family | Least cost, quadratic (kCU/yr) | Least cost, exponential (kCU/yr) | Admitted profiles, quadratic | Admitted profiles, exponential |
|---|---|---|---|---|
| 2oo4 | 49.805 | 51.927 | 384 | 256 |
| 2oo3 (DC 99%) | 52.023 | none | 48 | 0 |
| 2oo4-M | 52.079 | 54.202 | 368 | 256 |
| 3oo4 | 57.815 | none | 32 | 0 |
| 2oo4-D | 60.735 | 61.927 | 544 | 108 |
| 2oo4-M-D | 63.031 | 64.224 | 488 | 40 |
| 2oo3-D | 70.052 | none | 8 | 0 |
| **Total** | | | **1,872** | **660** |

**Preference split.** Comparing the least-cost 2oo3 and 2oo4 profiles under the quadratic law:

| Institution | 2oo3 | 2oo4 | Lower burden |
|---|---|---|---|
| Development | 64.06% | 59.36% | 2oo4 |
| Operations | 22.69% | 23.93% | 2oo3 |
| Qualification | 68.42% | 64.85% | 2oo4 |

So development and qualification prefer 2oo4 and operations prefers 2oo3, as R4 says. Two limits apply:
- Operations' preference is 1.24 percentage points.
- Under the exponential law, 2oo3 has no admissible SIL 4 profile at all, so the split exists only under the quadratic law.

## 5. Games

### 5.1 Disagreement outcomes (sequential, on the coupled domain)

| Law | SIL | Design-first | Operations-first |
|---|---|---|---|
| Quadratic | 3 | 2oo3, 3 × 10⁻⁶, 6/6/1, 38.531 kCU; burdens 39.98 / 22.78 / 51.41% | 2oo3, 1 × 10⁻⁶, 12/12/5, 38.250 kCU (the least-cost profile); 45.65 / 15.86 / 53.10% |
| Exponential | 3 | 2oo3, 3 × 10⁻⁶, 6/6/1, 38.735 kCU (the least-cost profile) | 2oo3, 1 × 10⁻⁶, 12/12/5, 38.847 kCU; 47.36 / 15.86 / 53.10% |
| Quadratic | 4 | 2oo4, non-modular, 6/12/1, 49.870 kCU; 58.64 / 24.21 / 65.54% | same profile |
| Exponential | 4 | 2oo4, non-modular, 6/12/1, 51.993 kCU | same profile |

Burdens are listed as development / operations / qualification.

**SIL 4.** The disagreement outcome is the same under both move orders and both owner rules, so R4's unstated convention does not affect its SIL 4 result.

**SIL 3.** The move order matters, and it reproduces the original paper's mechanism on the coupled domain:
- Moving first, development chooses the cheaper base-rate class (3 × 10⁻⁶) and operations must test every 6 months, with a yearly full test.
- Moving first, operations chooses long intervals (12/12/5) and development must supply 1 × 10⁻⁶ hardware.

### 5.2 Agreement and stability

Transfers are each institution's net payment minus its own cost; a negative value means it is paid.

| Law | SIL | Disagreement | Strict gain without transfers | Proposition 1 candidates | Admissible with transfers | Agreement | Stable |
|---|---|---|---|---|---|---|---|
| Quadratic | 3 | design-first | none (722 candidates) | 2,854 | 0 | none | — |
| Quadratic | 3 | operations-first | none (11) | 2,558 | 0 | none | — |
| Exponential | 3 | design-first | none (613) | 2,682 | 0 | none | — |
| Exponential | 3 | operations-first | none (10) | 2,965 | yes (rank 2,846) | 2oo3, 3 × 10⁻⁶, 6/6/1, 38.735 kCU | **yes** |
| Quadratic | 4 | either order | 0 | 8,995 | 2 | 2oo4, modular, 6/12/1, 49.805 kCU | **no** |
| Exponential | 4 | either order | 0 | 6,285 | 0 | none | — |

All three outcomes the paper needs therefore occur on the nominal coupled domain:
- **no agreement** (SIL 3 quadratic; SIL 4 exponential);
- **an unstable agreement** (SIL 4 quadratic);
- **a stable agreement** (SIL 3 exponential, operations-first).

This supports the principal finding with three concrete cases: admissibility does not guarantee participation, and participation does not guarantee stability.

**Why the SIL 4 agreement is unstable.**
- The agreed profile differs from the disagreement profile in modular design (and slightly in the operations option). Modularity lowers operations' and qualification's costs but adds development hours.
- The agreement therefore compensates development: it receives 275.28 CU/yr, paid by operations (90.08) and qualification (185.20). Burdens fall from 58.64 / 24.21 / 65.54% to 58.58 / 24.16 / 65.47%.
- Development's best deviation keeps the payment and drops modularity (design row 14), which lowers its burden by 0.724 percentage points.
- Operations has 20 improving alternatives, but none is coupled-admissible. Qualification has none.

The agreement needs either an enforceable commitment to modular design or a transfer conditional on it. That gives the paper a concrete engineering reading of strategic stability.

**Why the SIL 3 exponential agreement is stable.**
- Against the operations-first outcome (long intervals, 1 × 10⁻⁶ hardware), the agreement moves to 3 × 10⁻⁶ hardware with 6/6/1 testing.
- Development and qualification pay operations: transfers are +2,339.31 (development), −2,808.05 (operations) and +468.74 (qualification) CU/yr.
- The gains are small: about 0.1 percentage point for each institution.
- No institution has an admissible improving deviation.

## 6. Test-quality corners for the selected profiles

Worst coupled PFD over both variants and the nine scenarios, divided by 0.9p:

| Profile | Nominal (q_full 0.99, p_HE 10⁻⁴) | q_full 0.98 | q_full 0.999 | p_HE 10⁻⁵ | p_HE 10⁻³ |
|---|---|---|---|---|---|
| SIL 3 least cost | 0.919 | 0.920 | 0.918 | 0.898 | **1.46** |
| SIL 3 minimax | 0.880 | 0.882 | 0.879 | 0.867 | **1.083** |
| SIL 4 least cost = minimax | 0.982 | 0.982 | 0.982 | 0.982 | 0.986 |

**SIL 3.** Both selected profiles fail if the reinstatement-error probability is 10⁻³, which lies inside R4's uncertainty range. R4's "SIL 3 architecture 64/64" therefore says the selected vote stays 2oo3. It does not say the selected configuration survives. The paper must keep architecture robustness and configuration robustness apart.

**SIL 4.** The profile is insensitive to test quality. Its 1.76% margin is set by the base-rate and common-cause corners already in the nine scenarios.

## 7. What remains, and its cost here

| Item | Status | Estimate on two cores |
|---|---|---|
| Capability scenarios (26) on the coupled domain, SIL 4 | Ready to run: the SIL 4 domain is fully classified, so the scenarios only filter it | minutes |
| Capability scenarios, SIL 3 | 20,102 SIL 3 configurations (quadratic law) remain unclassified | 3–6 h |
| Adverse-GNE disagreement outcome | Needs the equilibrium test over the admissible domain; exact at SIL 4 now, SIL 3 needs the classification above | under 1 h (SIL 4) |
| Route 2H | Same machinery, different gate | 1–2 h per SIL |
| Whole-menu uncertainty (re-select under each Sobol draw) | Each draw needs a new coupled classification; the SIL 4 classification took about 40 min of computing | 32 draws × 2 SILs: 1–2 days |

## 8. Files

| File | Content |
|---|---|
| `scripts/r5/engine.py` | Lazy coupled oracle with shared exponentials; least cost, minimax, sequential games, bargaining, deviations |
| `scripts/r5/run_r5.py`, `scripts/r5/run_r5_extra.py` | The runs reported here |
| `scripts/r5/validate_induction.py`, `validate_bargain.py`, `validate_shared.py`, `validate_union.py` | Checks of each component against the branch's own routines |
| `results/r5/r5_*.json`, `results/r5/r5_*.csv` | Results: `r5_selections`, `r5_families_sil4`, `r5_games`, `r5_deviations` |
| `results/r5/coupled_cache.pkl` | Every coupled value computed (34,042 configurations); later runs resume from it |
| `verification/verify_r5.py` | 86 checks |

To reproduce:
1. From the repository root, run `python scripts/r5/run_r5.py quadratic 4`, and likewise for the other law and SIL combinations. Results go to `results/r5/`; the coupled cache there lets runs resume.
2. Run `python scripts/r5/run_r5_extra.py`.
3. Run `python scripts/r5/tabulate_r5.py`.
4. Run `python verification/verify_r5.py`.
