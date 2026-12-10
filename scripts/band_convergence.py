"""Coupled PFD re-screen for boundary bands of +/-10, 20, 30 and 50 per cent.

Profiles whose additive screened PFD lies within the band around the admission
ceiling 0.9p are re-evaluated with the coupled labelled-channel CTMC of
coupled_bands.py. Values already archived in data/coupled_bands.csv are reused;
only new vote/schedule options are computed. Outputs:

    data/coupled_bands_wide.csv      every coupled value (screen, coupled, ratio)
    data/band_convergence.csv        decisions for each band width and target
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

import coupled_bands as cb
import physical_model as pm
import solve
from compute_physics import SM
from governance import sequential
from threshold import build_menu

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (1e-3, 1e-4, 1e-5)
WIDTHS = (.1, .2, .3, .5)


def main(workers):
    d, o, votes, _, worst, costs, gates = build_menu()
    archive = pd.read_csv(ROOT/"data"/"coupled_bands.csv")
    known = {(r.architecture, int(r.design_idx), int(r.operation_idx)): r.coupled
             for r in archive.itertuples()}
    wide = max(WIDTHS)
    group = defaultdict(set)
    points = []
    for p in TARGETS:
        ceiling = .9*p
        for a in votes:
            screen = worst[a][:, :, SM["pfd"]]
            band = gates[a].any(axis=-1) & (screen >= (1-wide)*ceiling) & (screen <= (1+wide)*ceiling)
            for i, j in np.argwhere(band):
                points.append((p, a, int(i), int(j)))
                if (pm.name(a), int(i), int(j)) not in known:
                    option = tuple(o[j])
                    group[(a[1], a[3], *d[i, :3], *option[3:6])].add((a, option))
    tasks = sorted(((k, sorted(v)) for k, v in group.items()), key=lambda t: len(t[1]), reverse=True)
    print(f"{len(points)} band points, {len(tasks)} groups, {sum(len(v) for _, v in tasks)} new options", flush=True)
    evidence = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (task, result) in enumerate(zip(tasks, pool.map(cb.evaluate, tasks)), start=1):
            designs = task[0][2:5]
            evidence.update({(a, designs, schedule): v for (a, schedule), v in result.items()})
            if n % 10 == 0 or n == len(tasks):
                print(f"evaluated {n}/{len(tasks)} groups", flush=True)
    records = []
    for p, a, i, j in points:
        key = (pm.name(a), i, j)
        value = known.get(key)
        if value is None:
            value = evidence[a, tuple(d[i, :3]), tuple(o[j])]
        s = worst[a][i, j, SM["pfd"]]
        records.append((p, pm.name(a), i, j, s, value, value/s))
    data = pd.DataFrame(records, columns="target architecture design_idx operation_idx screen coupled ratio".split())
    data.to_csv(ROOT/"data"/"coupled_bands_wide.csv", index=False)
    lookup = {(r.target, r.architecture, r.design_idx, r.operation_idx): r.coupled for r in data.itertuples()}
    rows = []
    for p in TARGETS:
        ceiling = .9*p
        for width in (0.,)+WIDTHS:
            masks = {}
            for a in votes:
                screen = worst[a][:, :, SM["pfd"]].copy()
                coupled = screen.copy()
                if width:
                    band = gates[a].any(axis=-1) & (screen >= (1-width)*ceiling) & (screen <= (1+width)*ceiling)
                    for i, j in np.argwhere(band):
                        coupled[i, j] = lookup[p, pm.name(a), int(i), int(j)]
                masks[a] = gates[a] & (coupled[:, :, None] <= ceiling)
            a0, x0 = solve.global_pick(masks, costs)
            W0 = costs[a0]["W"][x0]
            replies = [(a, sequential(f, costs[a])) for a, f in masks.items() if f.any()]
            a1, x1 = min(replies, key=lambda z: costs[z[0]]["W"][z[1]])
            capped = {a: f & (costs[a]["W"] <= 1.1*W0+1e-7) for a, f in masks.items()}
            cand = [(a, sequential(f, costs[a])) for a, f in capped.items() if f.any()]
            a2, x2 = min(cand, key=lambda z: tuple(costs[z[0]][k][z[1]] for k in ("peak", "bsum", "W")))
            sub = data[np.isclose(data.target, p) & (data.screen >= (1-width)*ceiling) & (data.screen <= (1+width)*ceiling)]
            rows.append(dict(target=p, width=width, rescreened=len(sub),
                             flips_in=int(((sub.screen > ceiling) & (sub.coupled <= ceiling)).sum()),
                             flips_out=int(((sub.screen <= ceiling) & (sub.coupled > ceiling)).sum()),
                             ratio_min=sub.ratio.min() if len(sub) else np.nan,
                             ratio_max=sub.ratio.max() if len(sub) else np.nan,
                             profiles=int(sum(f.sum() for f in masks.values())),
                             least_vote=pm.name(a0), least_profile=str(x0), W0=W0,
                             final_vote=pm.name(a1), final_profile=str(x1), final_pct=100*(costs[a1]["W"][x1]/W0-1),
                             binding_vote=pm.name(a2), binding_profile=str(x2),
                             binding_pct=100*(costs[a2]["W"][x2]/W0-1)))
    table = pd.DataFrame(rows)
    table.to_csv(ROOT/"data"/"band_convergence.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    main(parser.parse_args().workers)
