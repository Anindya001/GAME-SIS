"""Draw the fifteen manuscript figures from the GAME-SIS outputs in data/.

Usage (from the GAME_SIS_Codebase folder, or pass its path):
    python make_ress_figures.py [path/to/GAME_SIS_Codebase] [output_folder]

Reads data/*.csv only and writes figures/fig01.pdf ... fig15.pdf (vector PDF,
Type 42 fonts). Widths follow Elsevier double-column pages: 7.0 in for
full-width figures, 3.5 in for the single-column fig08 and fig15. Smallest text
is 7 pt at the printed size. Colours are colour-vision safe (Okabe-Ito / Tol)
and each policy and department keeps one colour across all figures.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / "data"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titleweight": "regular", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
})
WIDE, NARROW = 7.0, 3.5
C = dict(least="#0072B2", minimax="#7F7F7F", final="#D55E00", binding="#009E73",
         design="#332288", operations="#997700", qualification="#AA4499",
         ink="#1A1A1A", grey="#6E6E6E", light="#D9D9D9", pale="#F2F2F2", pair="#CC79A7", passes="#44546A")
NAMES = ["Least cost", "Final check", "Binding cap"]
PC = [C["least"], C["final"], C["binding"]]
T = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
TL = [rf"$10^{{-{k}}}$" for k in range(2, 7)]


def read(name):
    return pd.read_csv(D / f"{name}.csv")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, weight="bold", va="bottom", ha="left")


def blank(wd, ht):
    fig, ax = plt.subplots(figsize=(wd, ht))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def node(ax, x, y, wd, ht, title, body, col):
    ax.add_patch(FancyBboxPatch((x - wd / 2, y - ht / 2), wd, ht, boxstyle="round,pad=0.006,rounding_size=0.015",
                                lw=1.0, ec=col, fc="white", zorder=3))
    ax.text(x, y + ht * 0.20, title, ha="center", va="center", fontsize=9, weight="bold", color=col, zorder=4)
    ax.text(x, y - ht * 0.17, body, ha="center", va="center", fontsize=8, color=C["ink"], zorder=4, linespacing=1.15)


def arr(ax, a, b, col, lw=1.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=col, lw=lw, zorder=2))


lk = read("results_lookup")
w = lk[lk.target.eq(0.001)].set_index("policy")
b0, b1 = w.loc["Least cost"], w.loc["Final check"]

# Fig. 1 - decision structure, screening funnel and premium by decision rule at p = 1e-3
fig = plt.figure(figsize=(WIDE, 4.3))
ax = fig.add_axes([0.0, 0.535, 1.0, 0.445])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")


def box(x, y, wd, ht, title, body, col, lw=1.0):
    ax.add_patch(plt.Rectangle((x - wd / 2, y - ht / 2), wd, ht, lw=lw, ec=col, fc="white", zorder=3))
    ax.text(x, y + ht * 0.25, title, ha="center", va="center", fontsize=9, color=col, weight="bold", zorder=4)
    ax.text(x, y - ht * 0.17, body, ha="center", va="center", fontsize=7, color=C["ink"], zorder=4, linespacing=1.2)


def gate(x, y, label, col):
    ax.add_patch(plt.Polygon([(x, y + 0.07), (x + 0.022, y), (x, y - 0.07), (x - 0.022, y)], closed=True,
                             fc=col, ec=col, zorder=4))
    ax.text(x, y - 0.095, label, ha="center", va="top", fontsize=7, color=col, linespacing=1.15)


yb, hb = 0.60, 0.30
box(0.055, yb, 0.11, hb, "Owner", "vote $a$, PFD\nallocation $p$,\nallowance $\\epsilon$", C["ink"])
box(0.29, yb, 0.16, hb, "Design $d$", "60 actions: base rate $\\lambda$,\ncoverage $c$, common-\ncause controls", C["design"])
box(0.50, yb, 0.17, hb, "Operations $o$", "288 actions: surveillance,\npartial and full test\nintervals, repair", C["operations"])
box(0.705, yb, 0.15, hb, "Qualification $q$", "2 workflows:\nmanual or\nautomation-assisted", C["qualification"])
box(0.935, yb, 0.13, hb, "Proposal $x^s$", "compared with the\ncentral optimum:\npremium $\\epsilon_{\\min}$", C["ink"])
for a_, b_ in ((0.11, 0.21), (0.37, 0.415), (0.585, 0.63), (0.78, 0.87)):
    arr(ax, (a_, yb), (b_, yb), C["ink"], 1.0)
gate(0.16, yb, "binding cap:\nprune\n$W>(1+\\epsilon)W_0$", C["binding"])
gate(0.825, yb, "final check:\n$W\\leq(1+\\epsilon)W_0$?", C["final"])
# physical couplings
ax.add_patch(FancyArrowPatch((0.30, yb + hb / 2), (0.49, yb + hb / 2), connectionstyle="arc3,rad=-0.38",
                             arrowstyle="-|>", mutation_scale=7, color=C["grey"], lw=0.8, ls=(0, (3, 2)), zorder=2))
ax.text(0.395, 0.905, "$\\lambda$ and $c$ bound the\nadmissible test interval", ha="center", va="bottom", fontsize=7, color=C["grey"], linespacing=1.15)
ax.add_patch(FancyArrowPatch((0.51, yb + hb / 2), (0.70, yb + hb / 2), connectionstyle="arc3,rad=-0.38",
                             arrowstyle="-|>", mutation_scale=7, color=C["grey"], lw=0.8, ls=(0, (3, 2)), zorder=2))
ax.text(0.605, 0.905, "hardware and tests set\nthe evidence hours", ha="center", va="bottom", fontsize=7, color=C["grey"], linespacing=1.15)
# shared screen
ax.add_patch(plt.Rectangle((0.235, 0.03), 0.535, 0.25, lw=0.6, ec=C["grey"], fc=C["pale"], zorder=1))
ax.text(0.5025, 0.215, "Shared admissible set (Definition 1): all nine scenarios, every department", ha="center", va="center",
        fontsize=7, color=C["ink"], weight="bold")
ax.text(0.5025, 0.10, "$P_{\\mathrm{scr}}\\leq0.90p$, $A\\geq0.999$, $R_{\\mathrm{NT}}\\geq0.99$, $\\nu_{\\mathrm{spur}}\\leq0.01$/yr, "
        "$\\nu_L\\leq0.001$/yr, $M(24\\,\\mathrm{h})\\geq0.45$, $B_i\\leq1$", ha="center", va="center", fontsize=7, color=C["ink"])
for xx in (0.29, 0.50, 0.705):
    ax.plot([xx, xx], [0.28, yb - hb / 2], color=C["grey"], lw=0.6, ls=":", zorder=0)
fig.text(0.005, 0.985, "a", fontsize=10, weight="bold", va="top", ha="left")

# b - screening funnel at 1e-3, counted as profiles (two qualification workflows per configuration)
g3 = read("architecture_funnel")
g3 = g3[np.isclose(g3.target, 1e-3)].sum(numeric_only=True)
stages = [("Before screening", 2 * g3.physical), ("PFD within $0.90p$", 2 * g3.pfd_admissible),
          ("All six limits", g3.profiles_with_q), ("Departmental capacities", g3.admitted),
          ("Within $1.10W_0$", g3.competitive)]
bx = fig.add_axes([0.215, 0.1, 0.285, 0.33])
yy = np.arange(len(stages))[::-1]
for (lab, n), y_ in zip(stages, yy):
    bx.plot([1e2, n], [y_, y_], color=C["light"], lw=1.2, zorder=1)
    bx.scatter(n, y_, s=22, color=C["passes"], zorder=3)
    bx.text(n * 1.45, y_, f"{int(n):,}", va="center", ha="left", fontsize=7)
bx.set_xscale("log")
bx.set(yticks=yy, yticklabels=[s_[0] for s_ in stages], xlim=(1e2, 6e6), ylim=(-0.6, len(stages) - 0.4),
       xlabel="Profiles at $p=10^{-3}$")
bx.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e2: "100", 1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}.get(v, "")))
bx.tick_params(axis="y", length=0)
bx.spines["left"].set_visible(False)
bx.set_title("Non-PFD limits remove most profiles")
fig.text(0.005, 0.475, "b", fontsize=10, weight="bold", va="top", ha="left")

# c - premium over W0 by decision rule at 1e-3
cx = fig.add_axes([0.70, 0.1, 0.285, 0.33])
lk3 = lk[np.isclose(lk.target, 1e-3)].set_index("policy")
W03 = float(lk3.loc["Least cost", "cost"])
od = read("orders")
of3 = float(od[np.isclose(od.target, 1e-3) & od.order.eq("ODQ")].cost.iloc[0])
rules = [("Central minimax", lk3.loc["Central minimax", "cost"], C["minimax"]),
         ("Operations first", of3, C["operations"]),
         ("Design first,\nbinding cap", lk3.loc["Binding cap", "cost"], C["binding"]),
         ("Design first,\nfinal check", lk3.loc["Final check", "cost"], C["final"])]
yc = np.arange(len(rules))[::-1]
cx.axvspan(10, 20, color="#FBE3D6", lw=0, zorder=0)
cx.axvline(10, color=C["ink"], lw=0.7, ls="--", zorder=1)
for (lab, cost, col), y_ in zip(rules, yc):
    v = 100 * (cost / W03 - 1)
    cx.plot([0, v], [y_, y_], color=col, lw=1.2, zorder=2)
    cx.scatter(v, y_, s=26, color=col, zorder=3)
    cx.text(max(v, 1.3), y_ + 0.2, f"{v:.2f}%", va="bottom", ha="center", fontsize=7,
            color=C["ink"] if lab == "Central minimax" else col, weight="bold" if v > 10 else "normal")
cx.set(yticks=yc, yticklabels=[r_[0] for r_ in rules], xlim=(0, 20), ylim=(-0.6, len(rules) - 0.4),
       xlabel="Premium over the least cost $W_0$ (%)")
cx.text(10.4, len(rules) - 0.55, "beyond the 10%\nallowance", fontsize=7, va="top", ha="left", color=C["ink"])
cx.tick_params(axis="y", length=0)
cx.spines["left"].set_visible(False)
cx.set_title("Design first exceeds the allowance")
fig.text(0.545, 0.475, "c", fontsize=10, weight="bold", va="top", ha="left")
save(fig, "fig01")

# Fig. 2 - use of the applicable limits and dependability margins
fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 2.45), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1]))
x = np.arange(5)
for i, (n, col) in enumerate(zip(NAMES, PC)):
    r = w.loc[n]
    v = 100 * np.array([r.design_burden, r.operations_burden, r.qualification_burden, r.cost / r.budget_ceiling, r.pfd / r.pfd_limit])
    ax.bar(x + 0.26 * (i - 1), v, 0.24, color=col, label=n, zorder=3)
    if n == "Final check":
        ax.text(3, v[3] + 2.5, f"{v[3]:.1f}%", ha="center", va="bottom", fontsize=7, color=col)
ax.axhline(100, color=C["ink"], lw=0.8, ls="--", zorder=2)
ax.set(xticks=x, xticklabels=["Design", "Operations", "Qualifi-\ncation", "Project\nbudget", "Screened\nPFD"],
       ylabel="Share of the applicable\nlimit (%)", ylim=(0, 120), xlim=(-0.55, 4.55), yticks=[0, 25, 50, 75, 100])
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7, handlelength=1.0, columnspacing=0.9, borderaxespad=0.2)
mg = read("rams_margins").set_index("kind")
mcols = ["m_pfd", "m_str", "m_channel_R1y", "m_availability"]
for i, (k, col) in enumerate(zip(["cheapest_global", "sequential", "binding_cap"], PC)):
    v = 100 * mg.loc[k, mcols].astype(float).to_numpy()
    y = np.arange(4) + 0.26 * (i - 1)
    bx.barh(y, v, 0.24, color=col, zorder=3)
bx.set(yticks=np.arange(4), yticklabels=["PFD", "Trip\nfrequency", "Channel\nreliability", "Availability"],
       xlabel="Normalised margin (%)", xlim=(0, 100), ylim=(3.55, -0.55), xticks=[0, 25, 50, 75, 100])
letter(ax, "a", -0.2)
letter(bx, "b", -0.26)
save(fig, "fig02")

# Fig. 3 - proof-test calendar
fig, ax = plt.subplots(figsize=(WIDE, 1.55), layout="constrained")
for i, n in enumerate(NAMES):
    r = w.loc[n]
    y = 2 - i
    full = np.arange(r.full_years * 12, 24.01, r.full_years * 12).astype(int)
    part = np.setdiff1d(np.arange(r.partial_months, 24.01, r.partial_months).astype(int), full)
    ax.hlines(y, 0, 24, color=C["light"], lw=0.8, zorder=1)
    ax.scatter(part, np.full(len(part), y), marker="o", s=22, fc="white", ec=C["ink"], lw=0.9, zorder=3, label="Partial test" if i == 0 else None)
    ax.scatter(full, np.full(len(full), y), marker="D", s=22, color=C["ink"], zorder=3, label="Full test" if i == 0 else None)
    ax.text(25.0, y, f"{len(part)} partial + {len(full)} full", ha="left", va="center", fontsize=8, color=PC[i])
ax.set(yticks=[2, 1, 0], ylim=(-0.5, 2.5), xlim=(-0.5, 31), xticks=np.arange(0, 25, 3), xlabel="Calendar month")
ax.set_yticklabels(NAMES)
for t, col in zip(ax.get_yticklabels(), PC):
    t.set_color(col)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.spines["bottom"].set_bounds(0, 24)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7, handletextpad=0.3, borderaxespad=0.1)
letter(ax, "c", -0.13)
save(fig, "fig03")

# Fig. 4 - two orders of calculation
fig, ax = blank(WIDE, 1.45)
node(ax, 0.13, 0.5, 0.22, 0.52, "Engineering screen", "keep admissible profiles;\ncompute least cost $W_0$", C["ink"])
for y, name, d1, t2, d2, col in [
        (0.76, "Final check", "induce the departmental\nreply on the full tree", "Owner decision", "compare the reply\nwith the cap", C["final"]),
        (0.24, "Binding cap", "remove unaffordable\nprofiles first", "Backward induction", "induce the reply on\nthe reduced tree", C["binding"])]:
    arr(ax, (0.245, 0.5), (0.375, y), col)
    node(ax, 0.50, y, 0.24, 0.42, name, d1, col)
    arr(ax, (0.625, y), (0.705, y), col)
    node(ax, 0.83, y, 0.24, 0.42, t2, d2, col)
save(fig, "fig04")

# Fig. 5 - illustrative two-action game
toy = read("toy_case").set_index(["hardware", "operations"])
pf = lambda h, o: toy.loc[(h, o), "exact"]
sci = lambda v: f"{v / 10 ** np.floor(np.log10(v)):.1f}$\\times10^{{{int(np.floor(np.log10(v)))}}}$"
fig, ax = blank(WIDE, 1.85)
node(ax, 0.08, 0.5, 0.14, 0.30, "Design", "selects hardware", C["design"])
ys = [0.75, 0.25]
for i, y in enumerate(ys):
    arr(ax, (0.152, 0.5), (0.215, y), C["design"])
    node(ax, 0.29, y, 0.14, 0.30, "Operations", ["given $d_L$", "given $d_H$"][i], C["operations"])
leaves = [("short $o_S$", ("d_L", "o_S"), "11 CU", "proposed; rejected at the final check", C["final"]),
          ("long $o_L$", ("d_L", "o_L"), "\u2014", "removed by the PFD gate", C["grey"]),
          ("short $o_S$", ("d_H", "o_S"), "14 CU", "higher operations cost; over the cap", C["grey"]),
          ("long $o_L$", ("d_H", "o_L"), "9 CU", "only leaf within the 9.9 CU binding cap", C["binding"])]
ax.text(0.585, 0.99, "PFD", ha="center", va="top", fontsize=7, color=C["grey"])
for j, (tx, key, cost, out, col) in enumerate(leaves):
    y = [0.86, 0.61, 0.39, 0.14][j]
    arr(ax, (0.362, ys[j // 2]), (0.455, y), col)
    ax.text(0.462, y, tx, ha="left", va="center", fontsize=8)
    ax.text(0.585, y, sci(pf(*key)), ha="center", va="center", fontsize=7.5, color=C["ink"] if j != 1 else C["final"])
    ax.text(0.69, y, cost, ha="center", va="center", fontsize=8, weight="bold", color=col)
    ax.text(0.725, y, out, ha="left", va="center", fontsize=8, color=col)
save(fig, "fig05")

# Fig. 6 - admissible menu and premium by target
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.3), layout="constrained")
cnt = lk.groupby("target").profiles_admitted.first().reindex(T).to_numpy()
fc = lk[lk.policy.eq("Final check")].set_index("target").reindex(T)
xx = np.arange(5)
floor = 30
ksfx = lambda v: "0" if v == 0 else (f"{v / 1000:.1f}k" if v >= 1000 else f"{v:g}")
for i, c in enumerate(cnt):
    if c > 0:
        a.vlines(i, floor, c, color=C["least"], lw=1.2)
        a.scatter(i, c, s=26, color=C["least"], zorder=3)
        a.text(i, c * 1.6, ksfx(c), ha="center", va="bottom", fontsize=7)
    else:
        a.scatter(i, floor, s=26, fc="white", ec=C["least"], lw=1.0, zorder=3, clip_on=False)
        a.text(i, floor * 1.6, "0", ha="center", va="bottom", fontsize=7)
a.set(yscale="log", ylim=(floor, 3e5), xticks=xx, xticklabels=TL, xlim=(-0.5, 4.5), xlabel="Allocated PFD target $p$",
      ylabel="Admissible profiles", title="Admissible menu shrinks as $p$ tightens")
a.yaxis.set_major_locator(LogLocator(numticks=6))
a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e2: "100", 1e3: "1k", 1e4: "10k", 1e5: "100k"}.get(v, "")))
prem = fc.premium_pct.to_numpy()
cols = [C["final"] if p > 10 else "#F4BE9C" for p in prem[:4]]
b.bar(xx[:4], prem[:4], 0.55, color=cols, zorder=3)
for i, p in enumerate(prem[:4]):
    if 8 < p < 10.5:
        b.text(i, p - 0.4, f"{p:.2f}%", ha="center", va="top", fontsize=7, color=C["ink"])
    else:
        b.text(i, p + 0.4, f"{p:.2f}%", ha="center", va="bottom", fontsize=7, color=C["final"] if p > 10 else C["ink"])
b.text(4, 0.6, "no admissible\nprofile", ha="center", va="bottom", fontsize=7, color=C["grey"])
b.axhline(10, color=C["ink"], lw=0.8, ls="--", zorder=4)
b.text(4.45, 10.4, "10% allowance", ha="right", va="bottom", fontsize=7)
b.set(xticks=xx, xticklabels=TL, xlim=(-0.5, 4.5), ylim=(0, 19), xlabel="Allocated PFD target $p$",
      ylabel="Minimum premium (%)", title="Premium peaks at $p=10^{-3}$")
letter(a, "a")
letter(b, "b")
save(fig, "fig06")

# Fig. 7 - who pays, and attribution
d = read("decisions")
d = d[d.target.eq(.001) & d.architecture.eq("2oo3")].set_index("kind")
cols3 = ["D_cost", "OM_cost", "Q_cost"]
delta = (d.loc["sequential", cols3] - d.loc["cheapest_global", cols3]).astype(float).to_numpy() / 1000
th = read("threshold")
th = th[th.target.eq(.001) & th.architecture.eq("2oo3")].iloc[0]
sh = read("shapley").set_index("target").loc[.001]
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 1.95), layout="constrained")
yy = [2, 1, 0]
dc = [C["design"], C["operations"], C["qualification"]]
a.axvline(0, color=C["ink"], lw=0.7)
a.barh(yy, delta, 0.5, color=dc, zorder=3)
for y_, v in zip(yy, delta):
    a.text(v + (0.12 if v >= 0 else -0.12), y_, f"{v:+.2f}", ha="left" if v >= 0 else "right", va="center", fontsize=7)
a.set(yticks=yy, yticklabels=["Design", "Operations", "Qualification"], xlim=(-2.2, 6.8), ylim=(-0.6, 2.6),
      xlabel="Change in annual cost (kCU/year)", title="Operations carries the extra cost")
for t, col in zip(a.get_yticklabels(), dc):
    t.set_color(col)
for y_, dv, ov in [(1, th.design_gap / 1000, th.maintenance_gap / 1000), (0, sh.design / 1000, sh.operations / 1000)]:
    b.barh(y_, dv, 0.5, color=C["design"], zorder=3, label="Design" if y_ == 1 else None)
    b.barh(y_, ov, 0.5, left=dv, color=C["operations"], zorder=3, label="Operations" if y_ == 1 else None)
    b.text(dv / 2, y_, f"{dv:.2f}", ha="center", va="center", fontsize=7, color="white")
    if ov > 1:
        b.text(dv + ov / 2, y_, f"{ov:.2f}", ha="center", va="center", fontsize=7, color="white")
    else:
        b.text(dv + ov + 0.08, y_, f"{ov:.2f}", ha="left", va="center", fontsize=7, color=C["operations"])
b.set(yticks=[1, 0], yticklabels=["Design first\n(ordered)", "Order average\n(Shapley)"], xlim=(0, 5.9), ylim=(-0.6, 1.6),
      xlabel="Allocated premium (kCU/year)", title="Attribution depends on commitment order")
b.legend(loc="upper right", ncol=2, fontsize=7, handlelength=1.0, bbox_to_anchor=(1.0, 1.02))
for ax_ in (a, b):
    ax_.spines["left"].set_visible(False)
    ax_.tick_params(axis="y", length=0)
letter(a, "a", -0.25)
letter(b, "b", -0.25)
save(fig, "fig07")

# Fig. 8 - joint economic perturbations
vals = np.sort(read("joint_cost").premium_pct.dropna().to_numpy())
n_ = len(vals)
k10 = int((vals <= 10).sum())
fig, ax = plt.subplots(figsize=(NARROW, 2.3), layout="constrained")
ax.step(np.r_[0, vals, 40], np.r_[0, np.arange(1, n_ + 1) / n_, 1] * 100, where="post", color=C["final"], lw=1.3)
ax.axvline(10, color=C["ink"], lw=0.8, ls="--")
ax.scatter(10, 100 * k10 / n_, s=16, color=C["final"], zorder=4)
ax.annotate(f"{k10} of {n_} feasible draws\nwithin the 10% allowance", (10, 100 * k10 / n_), (19, 10), fontsize=7,
            ha="left", va="center", arrowprops=dict(arrowstyle="-", color=C["grey"], lw=0.6))
ax.set(xlim=(0, 40), ylim=(0, 102), xlabel="Minimum final-check premium (%)", ylabel="Draws at or below (%)")
save(fig, "fig08")

# Fig. 9 - decision order
O = read("orders")
O["earlier"] = O.order.map(lambda o: next(pl for pl in o if pl != "Q"))
g = O.groupby(["target", "earlier"]).premium
assert np.allclose(g.min(), g.max()), "qualification position changes the premium"
P = g.first().unstack().reindex(T[:4]) * 100
fig, ax = plt.subplots(figsize=(WIDE, 1.95), layout="constrained")
ax.axvspan(10, 18.5, color="#FBE5D6", zorder=0, lw=0)
ax.axvline(10, color=C["ink"], lw=0.8, ls="--")
ax.text(18.3, 3.45, "above the 10% allowance", ha="right", va="center", fontsize=7, color=C["final"])
for i, (tg, r) in enumerate(P.iterrows()):
    y = 3 - i
    ax.plot([r.D, r.O], [y, y], color=C["light"], lw=2, zorder=1)
    ax.scatter(r.D, y, marker="s", s=24, color=C["design"], zorder=3, label="Design before operations" if i == 0 else None)
    ax.scatter(r.O, y, marker="o", s=26, color=C["operations"], zorder=3, label="Operations before design" if i == 0 else None)
    ax.text(r.D, y + 0.2, f"{r.D:.2f}%", ha="center", va="bottom", fontsize=7, color=C["design"])
    ax.text(r.O, y - 0.2, f"{r.O:.2f}%", ha="center", va="top", fontsize=7, color=C["operations"])
ax.set(yticks=[3, 2, 1, 0], yticklabels=TL[:4], ylim=(-0.65, 3.7), xlim=(-0.3, 18.5), ylabel="PFD target $p$",
       xlabel="Minimum premium over the least-cost profile (%)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), ncol=1, fontsize=7, handletextpad=0.3)
save(fig, "fig09")

# Fig. 10 - exact binding-budget sweep
eb = read("exact_budget")
eb.loc[len(eb)] = eb.iloc[-1]
eb.loc[eb.index[-1], "allowance_pct"] = 22.0
fig, (a, b) = plt.subplots(2, 1, figsize=(WIDE, 2.6), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[2.3, 1]))
a.step(eb.allowance_pct, eb.peak_pct, where="post", color=C["binding"], lw=1.4, label="Binding cap (sequential reply)")
a.step(eb.allowance_pct, eb.central_pct, where="post", color=C["minimax"], lw=1.2, ls="--", label="Central minimax")
b.step(eb.allowance_pct, eb.partial_months, where="post", color=C["binding"], lw=1.4)
sw = eb.index[eb.partial_months.eq(6)].min()
f1, f0 = eb.loc[sw], eb.loc[sw - 1]
for ax_ in (a, b):
    ax_.axvline(10, color=C["ink"], lw=0.7, ls="--")
    ax_.axvline(f1.allowance_pct, color=C["grey"], lw=0.6, ls=":")
a.scatter(f1.allowance_pct, f1.peak_pct, s=16, color=C["binding"], zorder=4)
a.annotate(f"six-month interval first admitted at {f1.allowance_pct:.4f}%;\npeak utilisation rises by {f1.peak_pct - f0.peak_pct:.2f} percentage points",
           (f1.allowance_pct, f1.peak_pct), (0.6, 45.95), fontsize=7, ha="left", va="center",
           arrowprops=dict(arrowstyle="-", color=C["grey"], lw=0.6))
a.text(10.2, 46.35, "10% reference cap", fontsize=7, ha="left", va="center")
a.set(ylabel="Peak\nutilisation (%)", ylim=(43.3, 46.5), xlim=(0, 22))
a.legend(loc="lower right", fontsize=7, ncol=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
b.set(yticks=[3, 6, 12], ylim=(1.5, 13.5), ylabel="Partial-test\ninterval (mo)", xlabel="Binding owner allowance above the least cost (%)")
fig.align_ylabels([a, b])
save(fig, "fig10")

# Fig. 11 - coupled models and local variation
cc = read("worked_case_ctmc").groupby(["policy", "variant"])[["screen", "coupled"]].max()
mk = [("Additive screen", "x", C["grey"]), ("All-leg shocks", "s", C["ink"]), ("Pair and all-leg shocks", "o", C["pair"])]
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.15), layout="constrained", gridspec_kw=dict(width_ratios=[1.15, 1]))
for i, pol in enumerate(["cheapest_global", "sequential", "binding_cap"]):
    y = 2 - i
    h, pp = cc.loc[(pol, "homogeneous")], cc.loc[(pol, "partial_common_shocks")]
    v = np.array([h.screen, h.coupled, pp.coupled]) * 100 / 9e-4
    a.plot([v.min(), v.max()], [y, y], color=C["light"], lw=1.5, zorder=1)
    for val, (lab, m, col) in zip(v, mk):
        a.scatter(val, y, marker=m, s=22, color=col, zorder=3, label=lab if i == 0 else None, linewidths=1.0)
    if i == 0:
        marg, vpair = 100 - v[2], v[2]
a.axvline(100, color=C["ink"], lw=0.8, ls="--")
a.annotate(f"{marg:.2f}% margin", (vpair, 2), (95.5, 2.6), fontsize=7, ha="right", va="center", color=C["pair"],
           arrowprops=dict(arrowstyle="-", color=C["pair"], lw=0.6))
a.set(yticks=[2, 1, 0], yticklabels=NAMES, xlim=(70, 101.5), ylim=(-0.5, 2.95), xlabel="Worst PFD as a share of the ceiling (%)",
      title=r"Coupled models at $p=10^{-3}$")
for t, col in zip(a.get_yticklabels(), PC):
    t.set_color(col)
a.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(0.0, 1.0))
s = read("screening_sobol_winners")
cnt2 = s.groupby("target").winner.agg(total="size", passed=lambda z: z.ne("none").sum()).reindex(T[:4])
yb = np.arange(3, -1, -1)
fail = cnt2.total - cnt2.passed
b.barh(yb, cnt2.passed, 0.5, color=C["passes"], label="a retained candidate passes", zorder=3)
b.barh(yb, fail, 0.5, left=cnt2.passed, color=C["light"], label="none passes", zorder=3)
for y_, ok, no in zip(yb, cnt2.passed, fail):
    b.text(ok / 2, y_, str(ok), ha="center", va="center", fontsize=7, color="white")
    if no:
        b.text(ok + no / 2, y_, str(no), ha="center", va="center", fontsize=7, color=C["ink"])
b.set(yticks=yb, yticklabels=TL[:4], xticks=[0, 8, 16, 24, 32], xlim=(0, 32), ylim=(-0.5, 4.1), ylabel="PFD target $p$",
      xlabel="Local Sobol draws per target", title="Survival under $\\pm$20% parameter variation")
b.legend(loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.02), handlelength=1.0, columnspacing=0.8)
for ax_ in (a, b):
    ax_.tick_params(axis="y", length=0)
    ax_.spines["left"].set_visible(False)
letter(a, "a", -0.2)
letter(b, "b", -0.15)
save(fig, "fig11")


# Fig. 12 - hardware and proof-test interval
tr = read("physical_tradeoff")
tr = tr[np.isclose(tr.DC, 0.6)]
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.5), layout="constrained")
for tp, col, mk in [(3, C["final"], "o"), (6, C["binding"], "s"), (12, C["least"], "D")]:
    s = tr[tr.partial_months.eq(tp)].sort_values("lambda_class")
    a.plot(s.lambda_class, s.pfd, color=col, marker=mk, ms=3.5, lw=1.1)
    a.text(s.lambda_class.iloc[-1] * 1.15, s.pfd.iloc[-1], f"{tp} mo", ha="left", va="center", fontsize=7, color=col)
for p in (1e-3, 1e-4):
    a.axhline(0.9 * p, color=C["ink"], lw=0.7, ls="--")
    a.text(2.2e-5, 0.9 * p * 1.2, f"$0.90p$, $p=10^{{{int(np.log10(p))}}}$", ha="left", va="bottom", fontsize=7)
a.set(xscale="log", yscale="log", xlim=(0.8e-6, 2.2e-4), ylim=(5e-5, 0.5), xlabel=r"Base rate $\lambda$ (h$^{-1}$)",
      ylabel="Worst screened PFD", title="Higher rate needs shorter tests")
eta_fac = 0.98 * (1 + 0.10 * ((0.6 - 0.3) / 0.69) ** 2) * 0.4
eta = np.logspace(-7, -4, 200)
b.axhline(12, color=C["light"], lw=0.8, zorder=1)
b.text(1.15e-7, 13.5, "menu maximum", fontsize=7, color=C["grey"], va="bottom")
for p, col, mk, off in zip((1e-2, 1e-3, 1e-4), ("#56B4E9", C["ink"], C["pair"]), ("s", "o", "^"), (0.85, 1.0, 1.15)):
    Lm = np.sqrt(p) / eta / 8760 * 12
    b.plot(eta, Lm, color=col, lw=1.0, ls={1e-2: ":", 1e-3: "-", 1e-4: "--"}[p])
    pts = []
    for lam in sorted(tr.lambda_class.unique()):
        ok = tr[np.isclose(tr.lambda_class, lam) & (tr.pfd <= 0.9 * p)]
        if len(ok):
            pts.append((lam * eta_fac * off, ok.partial_months.max()))
    if pts:
        pts = np.array(pts)
        b.scatter(pts[:, 0], pts[:, 1], s=18, color=col, marker=mk, zorder=3)
b.scatter([1e-5], [np.sqrt(1e-3) / 1e-5 / 8760 * 12], s=30, fc="white", ec=C["final"], lw=1.1, zorder=4)
b.annotate("4.33 months at\n$\\eta=10^{-5}$ h$^{-1}$", (1e-5, np.sqrt(1e-3) / 1e-5 / 8760 * 12), (2.2e-5, 30),
           fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6, color=C["grey"]))
b.set(xscale="log", yscale="log", xlim=(1e-7, 1e-4), ylim=(0.5, 1000), xlabel=r"Independent latent rate $\eta$ (h$^{-1}$)",
      ylabel="Longest admissible\ninterval (months)", title="Leading term and full screen")
from matplotlib.lines import Line2D
b.legend([Line2D([], [], color=c_, ls=l_, marker=m_, ms=3.5) for c_, l_, m_ in
          (("#56B4E9", ":", "s"), (C["ink"], "-", "o"), (C["pair"], "--", "^"))],
         ["$p=10^{-2}$", "$p=10^{-3}$", "$p=10^{-4}$"], loc="upper right", fontsize=7, handlelength=2.2)
letter(a, "a")
letter(b, "b")
save(fig, "fig12")

# Fig. 13 - central trade-offs at 1e-3
ct = read("central_tradeoff")
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.5), layout="constrained", sharex=True)
is23 = ct.architecture.eq("2oo3")
for ax_, col in ((a, "peak"), (b, "min_margin")):
    ax_.scatter(100 * ct.premium[is23], 100 * ct[col][is23], s=5, color="#B5B5B5", lw=0, zorder=2, label="2oo3")
    ax_.scatter(100 * ct.premium[~is23], 100 * ct[col][~is23], s=7, fc="none", ec="#7A7A7A", lw=0.5, zorder=2, label="other votes")
    ax_.axvline(10, color=C["ink"], lw=0.7, ls="--", zorder=1)
dec = read("decisions")
dec = dec[np.isclose(dec.target, 1e-3) & dec.architecture.eq("2oo3")].set_index("kind")
mg = read("rams_margins").set_index("kind")
W0 = float(dec.loc["cheapest_global", "total"])
alt = read("alternative_objectives")
mm = alt[np.isclose(alt.target, 1e-3) & alt.rule.eq("min_peak")].iloc[0]
pts = [("Least cost", C["least"], "o", dec.loc["cheapest_global"], mg.loc["cheapest_global"]),
       ("Central minimax", C["minimax"], "s", None, None),
       ("Final check", C["final"], "D", dec.loc["sequential"], mg.loc["sequential"]),
       ("Binding cap", C["binding"], "^", dec.loc["binding_cap"], mg.loc["binding_cap"])]
for n, col, mk, r, m in pts:
    if r is None:
        prem, peak = 100 * (mm.cost / W0 - 1), 100 * mm.peak
        minm = 100 * min(mm.m_pfd, mm.m_str, mm.m_availability, mm.m_channel_R1y)
    else:
        prem, peak = 100 * (r.total / W0 - 1), 100 * r.peak
        minm = 100 * min(m.m_pfd, m.m_str, m.m_availability, m.m_channel_R1y)
    a.scatter(prem, peak, s=30, color=col, marker=mk, ec="white", lw=0.5, zorder=4, label=n)
    b.scatter(prem, minm, s=30, color=col, marker=mk, ec="white", lw=0.5, zorder=4)
a.set(xlabel="Premium over $W_0$ (%)", ylabel="Peak utilisation (%)", title="Peak utilisation rises slowly with cost", xlim=(-1, 26))
b.set(xlabel="Premium over $W_0$ (%)", ylabel="Smallest margin (%)", title="Margins vary widely within the allowance", ylim=(-2, 100))
a.legend(loc="upper left", fontsize=7, ncol=2, handletextpad=0.3, columnspacing=0.8, markerscale=1.0)
letter(a, "a")
letter(b, "b")
save(fig, "fig13")

# Fig. 14 - joint sampling
js = read("joint_sensitivity")
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
for p, ls in ((1e-3, "-"), (1e-4, "--")):
    s = js[np.isclose(js.target, p) & js.W0.notna()]
    for col, key in ((C["design"], "D_first_min"), (C["operations"], "O_first_min")):
        v = np.sort(100 * s[key].to_numpy())
        a.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=col, ls=ls, lw=1.1)
a.axvline(10, color=C["ink"], lw=0.7, ls=":")
a.text(10.5, 0.04, "10% allowance", fontsize=7, ha="left")
a.text(18, 0.62, "design first", color=C["design"], fontsize=8)
a.text(3.4, 0.66, "operations\nfirst", color=C["operations"], fontsize=8, va="center")
from matplotlib.lines import Line2D
a.legend([Line2D([], [], color=C["ink"], ls="-"), Line2D([], [], color=C["ink"], ls="--")],
         ["$p=10^{-3}$", "$p=10^{-4}$"], loc="center right", fontsize=7, handlelength=1.8)
a.set(xlabel="Least final-check premium (%)", ylabel="Fraction of sample points", xlim=(-0.5, 32), ylim=(0, 1.02),
      title="Operations first gives the lower premium")
order = ["2oo3", "2oo3-D", "2oo4", "2oo4-D"]
shade = {"2oo3": C["least"], "2oo3-D": "#56B4E9", "2oo4": "#7F7F7F", "2oo4-D": "#332288"}
xt = [1e-3, 1e-4, 1e-5]
for i, p in enumerate(xt):
    s = js[np.isclose(js.target, p)]
    base = 0
    for v in order:
        n = int((s.least_vote == v).sum())
        if n:
            b.bar(i, n, 0.6, bottom=base, color=shade[v], zorder=3, label=v if i == 2 else None)
            base += n
    n = int(s.W0.isna().sum())
    if n:
        b.bar(i, n, 0.6, bottom=base, fc="white", ec=C["grey"], hatch="////", lw=0.6, zorder=3, label="none admissible")
b.set(xticks=range(3), xticklabels=[r"$10^{-3}$", r"$10^{-4}$", r"$10^{-5}$"], ylim=(0, 70), yticks=[0, 16, 32, 48, 64],
      xlabel="Allocated PFD target $p$", ylabel="Sample points", title="Central vote by target")
b.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, handlelength=1.0)
letter(a, "a")
letter(b, "b", -0.22)
save(fig, "fig14")

# Fig. 15 - local survival of the retained candidates
s = read("screening_sobol_winners")
central = {1e-2: "2oo3", 1e-3: "2oo3", 1e-4: "2oo3", 1e-5: "2oo4-D"}
rows = []
for p in T[:4]:
    g = s[np.isclose(s.target, p)].winner
    rows.append((int(g.eq(central[p]).sum()), int((g.ne("none") & g.ne(central[p])).sum()), int(g.eq("none").sum())))
rows = np.array(rows)
fig, ax = plt.subplots(figsize=(NARROW, 2.25), layout="constrained")
yb = np.arange(3, -1, -1)
cols = [C["passes"], "#9AAFC7", C["light"]]
labs = ["central architecture wins", "another retained candidate", "none passes"]
left = np.zeros(4)
for k in range(3):
    ax.barh(yb, rows[:, k], 0.55, left=left, color=cols[k], label=labs[k], zorder=3)
    for y_, l_, v in zip(yb, left, rows[:, k]):
        if v >= 2:
            ax.text(l_ + v / 2, y_, str(v), ha="center", va="center", fontsize=7, color="white" if k == 0 else C["ink"])
    left += rows[:, k]
ax.set(yticks=yb, yticklabels=TL[:4], xticks=[0, 8, 16, 24, 32], xlim=(0, 32), ylim=(-0.5, 3.5),
       ylabel="PFD target $p$", xlabel="Local Sobol draws (of 32)")
ax.set_title("Survival falls sharply at $10^{-5}$")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2, fontsize=7, handlelength=1.0, columnspacing=0.8)
save(fig, "fig15")

print(f"wrote 15 figures to {OUT}")
