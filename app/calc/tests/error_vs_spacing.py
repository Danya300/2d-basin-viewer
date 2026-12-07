"""Is the residual correlated with the horizontal mesh step?

If the remaining error were a resolution limit of the lateral coupling, it should
be systematically larger where the columns are 33 m apart than in the dense band
next to the fault (0.5…1 m).
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / "Результаты эталона для первого набора данных" / "Temperature.xlsx"
CALC = ROOT / "app" / "field2d_out" / "Temperature_calc.xlsx"


def book(path: Path) -> dict[str, pd.DataFrame]:
    return pd.read_excel(path, sheet_name=None)


reference = book(REF)
calculated = book(CALC)

# the union x grid of the dataset
xs = np.unique(
    np.concatenate([frame["X"].to_numpy(float) for frame in reference.values()])
)
spacing = np.full(xs.size, np.nan)
spacing[1:-1] = 0.5 * (xs[2:] - xs[:-2])

rows = []
for layer, ref_frame in reference.items():
    if layer not in calculated:
        continue
    calc_frame = calculated[layer]
    for time in sorted(ref_frame["Time_Ma"].unique()):
        r = ref_frame[ref_frame["Time_Ma"] == time].sort_values("X")
        c = calc_frame[calc_frame["Time_Ma"] == time].sort_values("X")
        if len(r) != len(c) or len(r) == 0:
            continue
        error = c["Aver [Celsius]"].to_numpy(float) - r["Aver [Celsius]"].to_numpy(float)
        x_values = r["X"].to_numpy(float)
        for x, e in zip(x_values, error):
            index = int(np.argmin(np.abs(xs - x)))
            rows.append((time, float(x), float(spacing[index]), float(e)))

frame = pd.DataFrame(rows, columns=["time", "x", "dx", "error"])

bins = [(0.0, 1.5), (1.5, 5.0), (5.0, 20.0), (20.0, 40.0)]
print(f"{'dx, м':>12s} {'n':>7s} {'mean err':>10s} {'mean|err|':>10s} {'rms':>8s}")
for low, high in bins:
    sel = frame[(frame["dx"] >= low) & (frame["dx"] < high)]
    if len(sel) == 0:
        continue
    print(
        f"{low:5.1f}…{high:5.1f} {len(sel):7d} {sel['error'].mean():+10.3f} "
        f"{sel['error'].abs().mean():10.3f} "
        f"{np.sqrt((sel['error'] ** 2).mean()):8.3f}"
    )

dense = frame[frame["dx"] < 5.0]
coarse = frame[frame["dx"] >= 20.0]
print(
    f"\nплотная полоса: mean|err| = {dense['error'].abs().mean():.3f} °C "
    f"({len(dense)} строк)"
)
print(
    f"крупная сетка : mean|err| = {coarse['error'].abs().mean():.3f} °C "
    f"({len(coarse)} строк)"
)
print(
    f"\nдоля строк с |err| > 1 °C: плотная {100 * (dense['error'].abs() > 1).mean():.1f} %, "
    f"крупная {100 * (coarse['error'].abs() > 1).mean():.1f} %"
)
