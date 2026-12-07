"""Reference-free roughness check: how big are the jumps between neighbouring
columns at the same depth?

A continuous temperature field must not jump sideways; the old fault handling
produced a 20 K wall across columns a metre apart.  This needs no reference, so
it works on `data2`, which has none.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def columns_at(path: Path, time: float) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    book = pd.read_excel(path, sheet_name=None)
    columns: dict[float, tuple[list[float], list[float]]] = {}
    for frame in book.values():
        for _, row in frame[frame["Time_Ma"] == time].iterrows():
            key = round(float(row["X"]), 3)
            z, t = columns.setdefault(key, ([], []))
            z.extend([float(row["Z_Top [m]"]), float(row["Z_Bot [m]"])])
            t.extend([float(row["Top [Celsius]"]), float(row["Bot [Celsius]"])])
    out = {}
    for x, (z, t) in columns.items():
        zs = np.asarray(z)
        ts = np.asarray(t)
        order = np.argsort(zs)
        out[x] = (zs[order], ts[order])
    return out


def roughness(path: Path, time: float, depth: float) -> tuple[float, float]:
    """max jump between neighbouring columns, and the overall range."""
    columns = columns_at(path, time)
    xs = sorted(columns)
    values = []
    for x in xs:
        zs, ts = columns[x]
        if zs[0] <= depth <= zs[-1]:
            values.append((x, float(np.interp(depth, zs, ts))))
    if len(values) < 2:
        return float("nan"), float("nan")
    jumps = [abs(values[i + 1][1] - values[i][1]) for i in range(len(values) - 1)]
    span = max(v for _, v in values) - min(v for _, v in values)
    return max(jumps), span


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--times", nargs="+", type=float, default=[0.0, 5.0, 10.0, 55.0])
    parser.add_argument("--depths", nargs="+", type=float, default=[1200.0, 2000.0, 3000.0])
    arguments = parser.parse_args()

    for run in arguments.runs:
        path = run / "Temperature_calc.xlsx"
        if not path.exists():
            print(f"{run.name}: no Temperature_calc.xlsx")
            continue
        print(f"\n=== {run.name} ===")
        print(f"{'t, Ma':>7} {'depth':>7} {'max jump':>10} {'span':>8}")
        worst = 0.0
        for time in arguments.times:
            for depth in arguments.depths:
                jump, span = roughness(path, time, depth)
                worst = max(worst, jump)
                print(f"{time:7.1f} {depth:7.0f} {jump:10.2f} {span:8.2f}")
        print(f"worst sideways jump: {worst:.2f} K")


if __name__ == "__main__":
    main()
