"""Check order, unilateral incentives and the budget response on the common menu."""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import solve
import physical_model as physical
from threshold import build_menu
from compute_physics import SM
from governance import sequential

DATA = Path(__file__).resolve().parents[1] / "data"
PLAYERS = "DOQ"


def backwards(feasible, cost, order):
    """Keep one best terminal descendant of each surviving decision history."""
    leaves = np.argwhere(feasible)
    for stage in range(2, -1, -1):
        player = order[stage]
        parents = leaves[:, order[:stage]]
        index = tuple(leaves.T)
        keys = (leaves[:, player], cost["vals"][index][:, player],
                cost["B"][index][:, player], *parents.T[::-1])
        ranked = leaves[np.lexsort(keys)]
        prefix = ranked[:, order[:stage]]
        first = np.r_[True, (prefix[1:] != prefix[:-1]).any(axis=1)]
        leaves = ranked[first]
    return tuple(leaves[0])


def study():
    design, maintenance, architectures, nominal, worst, costs, gates = build_menu()
    order_rows, gne_rows, budget_rows, deviation_rows, margin_rows = [], [], [], [], []
    for target in physical.TARGETS:
        feasible = {a: gates[a] & (worst[a][:, :, SM["pfd"], None] <= 0.9 * target)
                    for a in architectures}
        feasible = {a: f for a, f in feasible.items() if f.any()}
        least = solve.global_pick(feasible, costs)
        if least is None:
            continue
        reference = costs[least[0]]["W"][least[1]]
        for order in permutations(range(3)):
            outcomes = []
            for a, f in feasible.items():
                c = costs[a]
                idx = backwards(f, c, order)
                if order == (0, 1, 2):
                    assert idx == sequential(f, c)
                outcomes.append((c["W"][idx], c["peak"][idx], a, idx))
            total, peak, a, idx = min(outcomes)
            d, o, q = idx
            order_rows.append((target, "".join(PLAYERS[i] for i in order),
                               physical.name(a), total, total / reference - 1, peak,
                               design[d, 0], design[d, 1], maintenance[o, 2]))
        for a, f in feasible.items():
            c = costs[a]
            equilibria, _ = solve.eq(f, c)
            if equilibria.any():
                low, high = c["W"][equilibria].min(), c["W"][equilibria].max()
                gne_rows.append((target, physical.name(a), equilibria.sum(), low, high))
        if target != 0.001:
            continue
        for pct in np.linspace(0, 22, 221):
            eligible = {a: f & (costs[a]["W"] <= reference * (1 + pct / 100) + 1e-7)
                        for a, f in feasible.items()}
            selected = {}
            for a, f in eligible.items():
                if f.any():
                    idx = sequential(f, costs[a])
                    c = costs[a]
                    selected[a] = (c["peak"][idx], c["bsum"][idx], c["W"][idx], idx)
            a = min(selected, key=lambda vote: selected[vote][:3])
            peak, _, total, idx = selected[a]
            central = solve.global_pick(eligible, costs, "peak")
            central_peak = costs[central[0]]["peak"][central[1]]
            assert central_peak <= peak + 1e-12
            budget_rows.append((pct, total / reference * 100 - 100, peak * 100,
                                central_peak * 100, physical.name(a), maintenance[idx[1], 2]))
        a = (2, 3, 0, 0)
        c = costs[a]
        f = feasible[a]
        capped = f & (c["W"] <= 1.1 * reference + 1e-7)
        plans = {"Least cost": least[1], "Central minimax": solve.pick(capped, c, "peak"),
                 "Final check": sequential(f, c), "Binding cap": sequential(capped, c)}
        for label, idx in plans.items():
            metrics = tuple(worst[a][idx[:2]][SM[key]] for key in
                            ("pfd", "availability", "mission_lb", "str", "restoration24", "channel_R1y"))
            margin_rows.append((label, *metrics))
            for i in range(3):
                row = list(idx)
                row[i] = slice(None)
                row = tuple(row)
                mask = f[row].copy()
                mask[idx[i]] = False
                alternatives = c["B"][row][mask, i]
                gain = max(0, c["B"][idx][i] - alternatives.min()) if len(alternatives) else 0
                deviation_rows.append((label, PLAYERS[i], mask.sum(), gain * 100))
    tables = {
        "orders": (order_rows, "target order architecture cost premium peak lambda dc partial_months"),
        "gne": (gne_rows, "target architecture equilibria min_cost max_cost"),
        "budget_response": (budget_rows, "budget cost_premium sequential_peak central_peak architecture partial_months"),
        "deviations": (deviation_rows, "policy player deviations gain_pp"),
        "worked_limits": (margin_rows, "policy pfd availability mission trip_frequency restore24 channel_r1"),
    }
    for name, (rows, columns) in tables.items():
        pd.DataFrame(rows, columns=columns.split()).to_csv(DATA / (name + ".csv"), index=False)


if __name__ == "__main__":
    study()
