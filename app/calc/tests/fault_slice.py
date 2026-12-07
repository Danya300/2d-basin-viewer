"""Horizontal temperature slice across the fault, before and after the fix."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\Dan\Downloads\hakaton")
REF = ROOT / "Результаты эталона для первого набора данных" / "Temperature.xlsx"
NEW = ROOT / "app" / "run_mortar" / "Temperature_calc.xlsx"
OLD = ROOT / "app" / "field2d_out" / "Temperature_calc.xlsx"

TIME = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
DEPTH = float(sys.argv[2]) if len(sys.argv) > 2 else 1000.0
LO, HI = 280.0, 365.0


def slice_at(path: Path, time: float, depth: float) -> dict[float, float]:
    book = pd.read_excel(path, sheet_name=None)
    columns: dict[float, tuple[list[float], list[float]]] = {}
    for frame in book.values():
        for _, row in frame[frame["Time_Ma"] == time].iterrows():
            z, t = columns.setdefault(round(float(row["X"]), 3), ([], []))
            z.extend([float(row["Z_Top [m]"]), float(row["Z_Bot [m]"])])
            t.extend([float(row["Top [Celsius]"]), float(row["Bot [Celsius]"])])
    out = {}
    for x, (z, t) in columns.items():
        zs = np.asarray(z)
        ts = np.asarray(t)
        order = np.argsort(zs)
        zs, ts = zs[order], ts[order]
        if zs[0] <= depth <= zs[-1]:
            out[x] = float(np.interp(depth, zs, ts))
    return out


reference = slice_at(REF, TIME, DEPTH)
before = slice_at(OLD, TIME, DEPTH)
after = slice_at(NEW, TIME, DEPTH)

print(f"t = {TIME} Ma, z = {DEPTH} m\n")
print(f"{'X':>8} {'reference':>10} {'before':>9} {'after':>9}")
for x in sorted(reference):
    if LO <= x <= HI and x in before and x in after:
        print(f"{x:8.2f} {reference[x]:10.2f} {before[x]:9.2f} {after[x]:9.2f}")

band = [x for x in reference if LO <= x <= HI and x in before and x in after]
spread = lambda data: max(data[x] for x in band) - min(data[x] for x in band)
print(f"\nspread over x = {LO:.0f}..{HI:.0f} m:")
print(f"  reference {spread(reference):6.2f} K")
print(f"  before    {spread(before):6.2f} K")
print(f"  after     {spread(after):6.2f} K")
