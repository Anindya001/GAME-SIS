"""Draw the decision diagrams and exact-policy lookup from the study outputs."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAVY = "#204763"
TEAL = "#008073"
OCHRE = "#a66416"
RED = "#982e39"
INK = "#182b39"
GREY = "#637888"
PALE = "#eaf0f3"
TARGETS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
TARGET_LABELS = [rf"$10^{{-{power}}}$" for power in range(2, 7)]
POLICIES = ["Least cost", "Central minimax", "Final check", "Binding cap"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})


def read(name):
    return pd.read_csv(ROOT / "data" / f"{name}.csv")


def save(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{name}.{extension}", dpi=350,
                    bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, **style):
    return ax.text(x, y, text, ha=style.pop("ha", "center"), va="center", **style)


def box(ax, x, y, width, height, title, description, colour=NAVY, face="white", scale=1):
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.008,rounding_size=0.018", lw=1.1,
        edgecolor=colour, facecolor=face, zorder=3,
    ))
    label(ax, x, y + height * 0.22, title, fontsize=10.5 * scale, weight="bold", color=colour, zorder=4)
    label(ax, x, y - height * 0.13, description, fontsize=9.1 * scale, zorder=4, linespacing=1.22)


def arrow(ax, start, end, colour=GREY, lw=1.15):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9,
                                color=colour, linewidth=lw, zorder=2))


def build_lookup():
    decisions = read("decisions")
    thresholds = read("threshold")
    central = read("screening_planner")
    counts = read("screening_summary").set_index("target")["feasible"]
    rows = []
    for target in TARGETS:
        count = int(counts.loc[target])
        local = decisions[decisions.target.eq(target)]
        limits = thresholds[thresholds.target.eq(target)]
        reference = local.loc[local.kind.eq("cheapest_global"), "total"]
        baseline = float(reference.iloc[0]) if count else np.nan
        if count:
            late_arch = limits.sort_values("seq_cost").iloc[0].architecture
            early_arch = limits.dropna(subset=["precommit_cost"]).sort_values(
                ["precommit_peak", "precommit_bsum", "precommit_cost"],
                kind="stable").iloc[0].architecture
            source = (
                local[local.kind.eq("cheapest_global")].iloc[0],
                central[central.target.eq(target)].iloc[0],
                local[local.kind.eq("sequential") & local.architecture.eq(late_arch)].iloc[0],
                local[local.kind.eq("binding_cap") & local.architecture.eq(early_arch)].iloc[0],
            )
        else:
            source = [None] * len(POLICIES)
        for policy, profile in zip(POLICIES, source):
            row = dict(target=target, profiles_admitted=count, policy=policy,
                       budget_ceiling=1.10 * baseline, pfd_limit=0.9 * target,
                       status="No admissible profile")
            if profile is not None:
                row.update(architecture=profile.architecture, cost=profile.total,
                           premium_pct=(profile.total / baseline - 1) * 100,
                           base_rate=profile.lambda_class, diagnostic_coverage=profile.DC,
                           surveillance_months=profile.surveillance_months,
                           partial_months=profile.partial_PTI_months,
                           full_years=profile.full_PTI_years, pfd=profile.pfd,
                           design_burden=profile.D_burden, operations_burden=profile.OM_burden,
                           qualification_burden=profile.Q_burden, peak_burden=profile.peak,
                           status=("Within 10%" if profile.total <= row["budget_ceiling"] + 1e-7
                                   else "Over 10%"))
            rows.append(row)
    lookup = pd.DataFrame(rows)
    lookup.to_csv(ROOT / "data" / "results_lookup.csv", index=False)
    return lookup


def lookup_figure(lookup):
    fig, ax = canvas(8.45, 3.11)
    xs = np.linspace(0.264, 0.907, 5)
    for x, target, title in zip(xs, TARGETS, TARGET_LABELS):
        label(ax, x, 0.936, title, fontsize=12, weight="bold", color=NAVY)
        label(ax, x, 0.870, f"{int(lookup[lookup.target.eq(target)].profiles_admitted.iloc[0]):,} admissible",
              fontsize=9.1, color=GREY)
    labels = ["Least cost", "Central\nminimax", "Final check\nCheapest reply", "Binding cap\nOwner's reply"]
    for index, (policy, title) in enumerate(zip(POLICIES, labels)):
        y = 0.738 - index * 0.178
        label(ax, 0.013, y, title, ha="left", fontsize=10.3, weight="bold", linespacing=1.15)
        for x, target in zip(xs, TARGETS):
            row = lookup[lookup.target.eq(target) & lookup.policy.eq(policy)].iloc[0]
            warning = row.status == "Over 10%"
            colour = "#fae6e4" if warning else "#e3f0ee" if target == 0.001 and policy == "Binding cap" else "#eef4f6"
            ax.add_patch(Rectangle((x - 0.076, y - 0.084), 0.152, 0.168,
                                   facecolor=colour, edgecolor="none"))
            if pd.isna(row.cost):
                label(ax, x, y, "No profile", fontsize=10, color=GREY)
                continue
            label(ax, x, y + 0.043, f"{row.architecture}   {row.cost / 1000:.2f}",
                  fontsize=10.3, weight="bold", color=RED if warning else INK)
            label(ax, x, y - 0.010, f"{row.partial_months:g} mo / {row.full_years:g} yr",
                  fontsize=9.8)
            label(ax, x, y - 0.056, f"+{row.premium_pct:.2f}%", fontsize=9.5,
                  color=RED if warning else GREY)
    label(ax, 0.013, 0.084, "Vote and cost (kCU/year)  ·  Partial / full test intervals  ·  Premium over least cost",
          ha="left", fontsize=10, color=GREY)
    save(fig, "results_lookup")


