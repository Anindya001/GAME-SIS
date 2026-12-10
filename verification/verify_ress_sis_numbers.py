#!/usr/bin/env python3
"""verify_ress_sis_numbers.py
Recomputes every quantity in 'A game-theoretic framework for dependability-constrained
design and proof testing of voted safety instrumented systems' that can be derived
from other numbers printed in the manuscript. Inputs are the manuscript's own
printed values, so tolerances allow for the rounding of those inputs.

    python verification/verify_ress_sis_numbers.py [--manuscript DIR]

Table, figure, section and proposition numbers refer to the submitted manuscript;
the LaTeX label is given beside each so that the reference survives renumbering.
With --manuscript, the abstract is read from DIR/frontmatter.tex and the
highlights from DIR/Highlights.txt, and both are compared with the copies held
here. Exit status 1 if any check fails.
"""
import csv
from pathlib import Path
import math, re, sys  # numpy and scipy are needed for sections 14-15
from itertools import permutations

TOL = 5e-4          # default relative tolerance
results = []

def check(name, computed, reported, tol=TOL, absolute=False):
    """absolute=True:  |computed - reported| <= tol, where tol is set from the
                       printed precision (half a unit in the last digit, widened
                       slightly where the inputs are themselves rounded).
       absolute=False: relative tolerance tol, with no absolute floor."""
    if absolute:
        ok = math.isclose(computed, reported, rel_tol=0.0, abs_tol=tol)
    else:
        ok = math.isclose(computed, reported, rel_tol=tol, abs_tol=0.0)
    results.append((ok, name, computed, reported))

def pct(a, b):
    return 100.0 * (a / b - 1.0)

# ---- 1. Menu sizes (Table 2, tab:actions; Section 2.1) ---------------------------------
design = 5 * 3 * 2 * 2
check("Design actions 5x3x2^2", design, 60, absolute=True, tol=0)
sched = [(S, P) for S in (3, 6, 12) for P in (3, 6, 12) if P >= S and P % S == 0]
check("Surveillance/partial pairs (nested)", len(sched), 6, absolute=True, tol=0)
check("Maintenance schedules x full {1,2,5}", len(sched) * 3, 18, absolute=True, tol=0)
check("Operations actions 18x2^4", 18 * 16, 288, absolute=True, tol=0)
check("Profiles 12x60x288x2", 12 * 60 * 288 * 2, 414720, absolute=True, tol=0)

# ---- 2. Premiums in Table 12 (tab:targets) and Table 20 (tab:lookup) ---
T4 = {  # p: (W0, central, Ws, eps_min %)
    "1e-2": (28.184, 29.483, 28.537, 1.25),
    "1e-3": (31.526, 31.837, 36.735, 16.52),
    "1e-4": (36.299, 38.413, 39.572, 9.02),
    "1e-5": (59.989, 61.310, 60.762, 1.29),
}
T9_central = {"1e-2": 4.61, "1e-3": 0.99, "1e-4": 5.82, "1e-5": 2.20}
for p, (W0, Wc, Ws, e) in T4.items():
    check(f"Table 12 eps_min at {p}", pct(Ws, W0), e, tol=0.006, absolute=True)
    check(f"Table 20 central minimax premium at {p}", pct(Wc, W0), T9_central[p], tol=0.006, absolute=True)

W0, Ws = 31.526, 36.735
ceiling = 1.10 * W0
check("Ceiling 1.10 W0 (kCU/yr)", ceiling, 34.679, tol=6e-4, absolute=True)
check("Binding-cap premium 33.644", pct(33.644, W0), 6.72, tol=0.006, absolute=True)
check("Operations-first premium 32.722", pct(32.722, W0), 3.79, tol=0.006, absolute=True)
check("Price of anarchy 2oo3", Ws / W0, 1.1652, tol=6e-5, absolute=True)

# ---- 3. Fig. 8a bar labels (fig:limits) --------------------------------
check("Fig. 8a least cost / allowance (%)", 100 * W0 / ceiling, 90.9, tol=0.06, absolute=True)
check("Fig. 8a final check / allowance (%)", 100 * Ws / ceiling, 105.9, tol=0.06, absolute=True)
check("Fig. 8a binding cap / allowance (%)", 100 * 33.644 / ceiling, 97.0, tol=0.06, absolute=True)
for lab, P in (("least cost", 8.135), ("final check", 7.145), ("binding cap", 8.534)):
    print(f"  Fig. 8a PFD bar, {lab}: {100*P/9.0:.1f}% of 0.90p (read against the figure)")

# ---- 4. Cost shifts and attribution (Sections 6.4, 6.5 and 6.7) --------
dD, dO, dQ = -1.148, 5.755, 0.602
check("Departmental shifts sum to premium (kCU)", dD + dO + dQ, Ws - W0, tol=0.0015, absolute=True)
check("Fig. 9a operations utilisation rise 31.2-16.8 (pp) from 5.755/40",
      100 * dO / 40.0, 31.2 - 16.8, tol=0.06, absolute=True)
hw, mo = 5052.66, 156.18
check("Ordered terms sum (CU/yr)", hw + mo, 5208.85, tol=0.02, absolute=True)
check("Hardware share (%)", 100 * hw / 5208.85, 97.0, tol=0.06, absolute=True)
check("Ordered sum vs Table 12 premium (CU/yr)", hw + mo, 1000 * (Ws - W0), tol=1.0, absolute=True)

# Shapley consistency: Q null; D-before-O orders give (hw, mo); recover O-first terms
phiD, phiO = 2630.73, 2578.12
check("Shapley sum (CU/yr)", phiD + phiO, 5208.85, tol=0.02, absolute=True)
check("Shapley design share (%)", 100 * phiD / 5208.85, 50.5, tol=0.06, absolute=True)
x = (6 * phiD - 3 * hw) / 3          # D's increment when O already fixed
y = (6 * phiO - 3 * mo) / 3          # O's increment when it is fixed first
check("Shapley closure: y + x equals hw + mo", y + x, hw + mo, tol=0.05, absolute=True)
print(f"  Implied M({{O}})-M(0) = {y:.2f} CU/yr; M({{D,O}})-M({{O}}) = {x:.2f} CU/yr")

# ---- 5. Two-action example (Section 2.4) and Proposition 5 counterexample (prop:allowance)
leaves = {("dL", "oS"): (2, 7, 2), ("dH", "oS"): (5, 7, 2), ("dH", "oL"): (5, 2, 2)}
W0_ex = min(sum(v) for v in leaves.values())
def reply(d, allowed):
    opts = [o for (dd, o) in allowed if dd == d]
    return min(opts, key=lambda o: allowed[(d, o)][1]) if opts else None
def design_first(allowed):
    best = None
    for d in ("dL", "dH"):
        o = reply(d, allowed)
        if o is None:
            continue
        if best is None or allowed[(d, o)][0] < allowed[best][0]:
            best = (d, o)
    return best
sel = design_first(leaves)
check("Example: design-first premium (%)", pct(sum(leaves[sel]), W0_ex), 22.22, tol=0.006, absolute=True)
capped = {k: v for k, v in leaves.items() if sum(v) <= 1.1 * W0_ex}
check("Example: binding cap selects (dH,oL) cost", sum(leaves[design_first(capped)]), 9, absolute=True, tol=0)
print(f"  Example selections: final check {sel}, binding cap {design_first(capped)}")
# Proposition 5: design picks the lower own burden among viable leaves
prof = {10: (0.4, 0.4, 0.3), 11: (0.3, 0.7, 0.3)}
pk10 = max(prof[10]); viable = [c for c in prof if c <= 11]
pick = min(viable, key=lambda c: prof[c][0])
check("Prop. 5 peak rises 0.4 -> 0.7", max(prof[pick]) - pk10, 0.3, tol=1e-12, absolute=True)

# ---- 6. Eq. (2) (eq:uch) leading orders for 2oo3 --------------------------------
eta, L = 1e-6, 8760.0
n = 200000
s = sum(3 * (eta * (i + 0.5) * L / n) ** 2 - 2 * (eta * (i + 0.5) * L / n) ** 3 for i in range(n)) / n
check("2oo3 time-averaged PFD / (eta L)^2 -> 1", s / (eta * L) ** 2, 1.0, tol=0.01, absolute=True)
check("Cycle-average substitution 3(eta L/2)^2/(eta L)^2", 3 * (0.5) ** 2, 0.75, absolute=True, tol=1e-12)

# ---- 7. Margins (Section 6.2), availability (Table 17), re-screen (Section 7.4.3)
check("10^-5 margin (8.886 vs 9.0) %", 100 * (9.0 - 8.886) / 9.0, 1.27, tol=0.006, absolute=True)
with (Path(__file__).resolve().parents[1] / "data" / "worked_case_ctmc.csv").open() as stream:
    raw_pair = max(float(row["coupled"]) for row in csv.DictReader(stream)
                   if row["policy"] == "cheapest_global" and row["variant"] == "partial_common_shocks")
m_pair = 100 * (1-raw_pair/.0009)
results.append((round(m_pair, 2) == 0.55, "Pair-shock margin from archived full precision (%)", m_pair, 0.55))
check("Availability loss 1-0.999971 (h/yr)", (1 - 0.999971) * 8760, 0.25, tol=0.006, absolute=True)
check("Re-screened 10^-5 premium 60.762/56.766", pct(60.762, 56.766), 7.04, tol=0.006, absolute=True)

# ---- 8. Table 21 (tab:economic) economic sensitivity -------------------
T6 = [(31.526, 36.735, 16.52), (30.401, 32.985, 8.50), (33.776, 44.235, 30.97),
      (24.480, 29.742, 21.50), (44.633, 50.444, 13.02), (31.072, 36.410, 17.18)]
for i, (a, b, e) in enumerate(T6):
    check(f"Table 21 row {i+1} premium", pct(b, a), e, tol=0.006, absolute=True)

# ---- 9. Order effects (Fig. 10, fig:orders) ------------------------------------------
check("Order effect saving (CU/yr) 36.735-32.722", 1000 * (36.735 - 32.722), 4013, tol=0.5, absolute=True)

# ---- 10. Appendix A (eq:counts) ------------------------------------------------------
def counts(N, S, P, L):
    return N * (12 / S - 12 / P), N * (12 / P - 1 / L), N / L
ns, np_, nF = counts(3, 3, 3, 1)
check("A.1 N=3,S=P=3,L=1: np", np_, 9, absolute=True, tol=1e-12)
check("A.1 N=3,S=P=3,L=1: nF", nF, 3, absolute=True, tol=1e-12)
ns, np_, nF = counts(3, 12, 12, 2)
check("A.1 N=3,S=P=12,L=2: np", np_, 1.5, absolute=True, tol=1e-12)
check("A.1 nested identity ns+np+nF=12N/S", sum(counts(4, 3, 6, 5)), 12 * 4 / 3, absolute=True, tol=1e-12)
AH = (1 - 1.04 ** -30) / 0.04
check("Annuity factor A_30 at 4%", AH, 17.292, tol=6e-4, absolute=True)

# ---- 11. Fig. 4 (fig:calendar) proof-test opportunities over 24 months
def opportunities(P, Lyr, months=24):
    part = full = 0
    for m in range(P, months + 1, P):
        if m % (12 * Lyr) == 0: full += 1
        else: part += 1
    return part, full
check("Fig. 4 least cost (12 mo / 2 yr) total", sum(opportunities(12, 2)), 2, absolute=True, tol=0)
check("Fig. 4 final check (3 mo / 1 yr) partial", opportunities(3, 1)[0], 6, absolute=True, tol=0)
check("Fig. 4 final check total", sum(opportunities(3, 1)), 8, absolute=True, tol=0)
check("Fig. 4 binding cap (6 mo / 1 yr) total", sum(opportunities(6, 1)), 4, absolute=True, tol=0)

# ---- 12. Appendix C MTTF, Eq. (C.1) (fs = 1 nominal) ------------------------------
lam, c = 1e-6, 0.60
z = (c - 0.30) / 0.69
lD = lam * (1 + 0.10 * z * z); lS = lam * (1 + 0.08 * z * z)
check("MTTF for 1e-6 /h, c=0.6 (years)", 1 / (lD + lS) / 8760, 56.1, tol=0.06, absolute=True)

# ---- 13. Submission limits (RESS guide: abstract <=200 words; highlights 3-5, <=85 chars)
ABSTRACT_SUBMITTED = """The design and operation of voted safety instrumented systems involve interdependent decisions concerning hardware reliability, diagnostic coverage, proof testing, restoration and qualification. Although conventional optimisation treats these decisions jointly, engineering responsibilities are frequently distributed among departments with distinct resource objectives. A game-theoretic framework, GAME-SIS, is developed to examine the consequences of distributed decision authority under common dependability constraints. Periodic Markov models establish the admissible engineering domain, within which centralised optimisation, sequential games and generalised Nash equilibria are evaluated. A synthetic engineering case comprising 414,720 candidate profiles demonstrates the influence of dependability requirements on architecture selection, departmental utilisation and lifecycle expenditure. At an allocated probability of failure on demand of 10-3, design-first selection increases annual equivalent expenditure by 16.52%, raises the estimated spurious-trip frequency by 89.7% and reduces intrinsic one-year channel reliability by 15.49 percentage points, despite reducing the screened probability of failure on demand. Operations-first selection reduces the expenditure premium to 3.79%. Analytical benchmarks, coupled Markov calculations and joint physical-economic sensitivity studies establish the robustness and limitations of these findings. The framework provides a quantitative basis for coordinating engineering decisions and identifying configurations whose system-level advantages may not be realised through independent departmental optimisation."""
HIGHLIGHTS = [
    "Game theory links departmental decisions to shared SIS dependability constraints",
    "Distributed design authority changes RAMS performance and proof-test obligations",
    "The order of departmental commitments changes the lifecycle cost premium",
    "Centrally optimal configurations need not be stable for each department",
    "Joint sensitivity analysis separates robust findings from model-dependent ones",
]


def latex_to_text(s):
    """Plain-text form of the LaTeX abstract, as it reads in the PDF."""
    s = re.sub(r"\$10\^\{(-?\d+)\}\$", r"10\1", s)
    s = s.replace("\\%", "%").replace("---", "-").replace("--", "-").replace("~", " ")
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    s = s.replace("$", "").replace("{", "").replace("}", "")
    return " ".join(s.split())


manuscript = None
if "--manuscript" in sys.argv:
    manuscript = Path(sys.argv[sys.argv.index("--manuscript") + 1])
if manuscript is not None:
    front = (manuscript / "frontmatter.tex").read_text(encoding="utf-8")
    abstract = latex_to_text(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", front, re.S).group(1))
    results.append((abstract == " ".join(ABSTRACT_SUBMITTED.split()),
                    "Abstract held here matches the manuscript", len(abstract.split()), len(ABSTRACT_SUBMITTED.split())))
    hl_file = manuscript / "Highlights.txt"
    if hl_file.exists():
        highlights = [x.strip() for x in hl_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        results.append((highlights == HIGHLIGHTS, "Highlights held here match the manuscript", len(highlights), len(HIGHLIGHTS)))
    else:
        highlights = HIGHLIGHTS
        print(f"  {hl_file} not found; highlights checked from the copy held here")
    print(f"  abstract and highlights read from {manuscript}")
else:
    abstract, highlights = ABSTRACT_SUBMITTED, HIGHLIGHTS
    print("  abstract and highlights checked from the copies held here (use --manuscript DIR to read the manuscript)")

wc = lambda t: len(re.findall(r"\S+", t))
results.append((wc(abstract) <= 200, "Submitted abstract <= 200 words", wc(abstract), 200))
for h in highlights:
    results.append((len(h) <= 85, f"Highlight <= 85 chars: '{h[:40]}...'", len(h), 85))
results.append((3 <= len(highlights) <= 5, "Highlight count 3-5", len(highlights), 5))


# ---- 14. Periodic regime, leading-order law, scaling (single leg, nominal least-cost 2oo3) ----
# Illustrative rates: alarm terms omitted; independent safe-failure fraction (1-0.2 beta).
import numpy as np
from scipy.linalg import expm
from numpy.polynomial.legendre import leggauss
def _leg(lam=3e-6, c=0.6, beta=0.02, tau=4.0, qs=0.45, qp=0.95):
    z = (c - 0.30) / 0.69
    lD = lam * (1 + 0.10 * z * z); lS = lam * (1 + 0.08 * z * z)
    eta = (1 - beta) * lD * (1 - c); r = (1 - beta) * lD * c + (1 - 0.2 * beta) * lS
    Q = np.zeros((5, 5))
    Q[0] = [-(r + eta), r, qs * eta, (qp - qs) * eta, (1 - qp) * eta]
    Q[1, 0] = 1 / tau; Q[1, 1] = -1 / tau
    return Q, eta
def _kernel(kind, qF, pH):
    K = np.eye(5)
    if kind in ("s", "p", "F"): K[2] = [1, 0, 0, 0, 0]
    if kind in ("p", "F"): K[3] = [1, 0, 0, 0, 0]
    if kind == "F":
        K[1] = [1, 0, 0, 0, 0]
        for s_ in (2, 3, 4): K[s_] = 0; K[s_, 0] = qF; K[s_, s_] = 1 - qF
    R = np.eye(5); R[0] = [1 - pH, 0, 0, 0, pH]
    return K @ R
qs_, qp_, qF_, pH_ = 0.45, 0.95, 0.99, 1e-4
def _pind(Q, T, kinds, nodes=40):
    E = expm(Q * T); Ks = [_kernel(k, qF_, pH_) for k in kinds]
    G = np.eye(5)
    for K in Ks: G = G @ E @ K
    pi = np.array([1.0, 0, 0, 0, 0]); n_it = 0
    while True:
        new = pi @ G; n_it += 1
        if np.max(abs(new - pi)) < 1e-13 or n_it > 200: break
        pi = new
    x, wq = leggauss(nodes); Et = [expm(Q * t) for t in 0.5 * T * (x + 1)]
    tot = 0.0; p = new
    for K in Ks:
        for e, ww in zip(Et, wq):
            pt = p @ e; U = 1 - pt[0] - pt[1]; tot += 0.5 * T * ww * (3 * U**2 - 2 * U**3)
        p = p @ E @ K
    return tot / (len(Ks) * T), G, n_it
Tp = 8760.0; kinds = ["p", "F"]                 # partial = surveillance 12 months, full 2 years
Q0, eta0 = _leg(); P0, G0, n_it = _pind(Q0, Tp, kinds)
dob = 1 - min(np.minimum(G0[i], G0[j]).sum() for i in range(5) for j in range(5))
delta = qF_ * (1 - pH_)
results.append((dob <= 1 - delta, "Prop. 1: Dobrushin coefficient <= 1-qF(1-pH)", dob, 1 - delta))
results.append((n_it <= int(np.ceil(np.log(1e-13) / np.log(1 - delta))) + 1,
                "Prop. 1: cycles to 1e-13 within geometric bound", n_it, np.log(1e-13) / np.log(1 - delta)))
Lf = 2 * Tp; tt = np.linspace(0, Lf, 200001)[:-1]
aa = qp_ * (tt % Tp) + (1 - qp_) * (tt % Lf)
u0 = (2 * pH_ + (1 - qF_) * eta0 * (1 - qp_) * Lf) / qF_
Ulo = eta0 * aa + u0; Plo = np.mean(3 * Ulo**2 - 2 * Ulo**3)
check("Prop. 2: leading-order 3<U^2> vs Markov Pind (ratio)", Plo / P0, 1.0, tol=0.02, absolute=True)
Q1, _ = _leg(lam=3e-6 * 1.01); P1, _, _ = _pind(Q1, Tp, kinds)
el = np.log(P1 / P0) / np.log(1.01)
results.append((1.8 <= el <= 2.0, "Prop. 2: elasticity of Pind in lambda (2oo3, -> 2)", el, 2.0))
Q2, _ = _leg(lam=1.5e-6); P2, _, _ = _pind(Q2, 2 * Tp, kinds)
check("Prop. 2: scaling P(lambda/2, 2T) / P(lambda, T)", P2 / P0, 1.0, tol=1e-3, absolute=True)
_, eta_fc = _leg(lam=1e-5, c=0.8)
print(f"  eta: least cost {eta0:.4e}/h, final check {eta_fc:.4e}/h, ratio {eta_fc/eta0:.3f}")
print(f"  Pind (independent part only, nominal) = {P0:.4e}; leading order {Plo:.4e}; cycles {n_it}")

# ---- 15. Proposition 6 (prop:separable): stylised premium vanishes at both ends of the allocation range ----
lams = np.array([1, 3, 10, 30, 100]) * 1e-6
Ts = np.array([3, 6, 12]) * 730.0               # partial interval in hours
JD = lambda lam: (80 / 17.292) * (180 * np.log10(1e-4 / lam) + 170 * np.log10(1e-4 / lam) ** 2)
JO = lambda T: 3 * 500 * 8760 / T              # N = 3 legs, standard partial charge
def stylised(K):
    feas = [(l, T) for l in lams for T in Ts if l * T <= K]
    if not feas: return None
    W0s = min(JD(l) + JO(T) for l, T in feas)
    lbar = max(l for l, T in feas)              # design: cheapest own cost = largest feasible rate
    Tbar = max(T for l, T in feas if l == lbar) # operations: longest feasible interval
    return 100 * ((JD(lbar) + JO(Tbar)) / W0s - 1), len(feas)
Kgrid = np.logspace(np.log10(lams[0] * Ts[0]) - 0.2, np.log10(lams[-1] * Ts[-1]) + 0.2, 400)
prem = [(K, *stylised(K)) for K in Kgrid if stylised(K) is not None]
lo = [p for K, p, nf in prem if nf == 1]; hi = [p for K, p, nf in prem if K >= lams[-1] * Ts[-1]]
mid = max(p for K, p, nf in prem)
results.append((all(abs(p) < 1e-9 for p in lo), "Prop. 6: premium zero when one profile is feasible", max(lo), 0))
results.append((all(abs(p) < 1e-9 for p in hi), "Prop. 6: premium zero when every profile is feasible", max(hi), 0))
results.append((mid > 0, "Prop. 6: premium positive at an intermediate allocation", mid, ">0"))
Kmax = [K for K, p, nf in prem if p == mid][0]
print(f"  stylised premium peaks at {mid:.2f}% for lambda*T <= {Kmax:.3e} (dimensionless)")

# ---- report -------------------------------------------------------------
fails = 0
for ok, name, comp, rep in results:
    fails += (not ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: computed {comp:.6g}, reported {rep}")
print(f"\n{len(results)-fails}/{len(results)} checks pass")
sys.exit(1 if fails else 0)
