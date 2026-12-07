"""Side-by-side RMS per time for several solver outputs against the reference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from err_report import ROOT, aligned, load_book, value_columns  # noqa: E402


def rms_by_time(calc_dir: Path, ref: dict, ref_path: Path) -> dict[float, tuple[float, float]]:
    temp_calc = calc_dir / "Temperature_calc.xlsx"
    if not temp_calc.exists():
        return {}
    calc = load_book(temp_calc)
    out: dict[float, list[float]] = {}
    for layer, time, xs, zt, zb, val, ref_val, rzt, rzb in aligned(calc, ref):
        out.setdefault(time, []).append(val - ref_val)
    return {
        time: (
            float(np.sqrt(np.mean(np.concatenate(values) ** 2))),
            float(np.max(np.abs(np.concatenate(values)))),
        )
        for time, values in out.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "Результаты эталона для первого набора данных",
    )
    arguments = parser.parse_args()

    ref = load_book(arguments.reference / "Temperature.xlsx")
    reference = np.concatenate(
        [ref[layer][value_columns(ref[layer])[2]].to_numpy(float) for layer in ref]
    )

    results = {run: rms_by_time(run, ref, arguments.reference) for run in arguments.runs}
    times = sorted({t for r in results.values() for t in r}, reverse=True)
    names = [run.name for run in arguments.runs]

    print(f"{'t':>7s} " + " ".join(f"{n:>14s}" for n in names))
    for time in times:
        cells = []
        for run in arguments.runs:
            entry = results[run].get(time)
            cells.append(f"{entry[0]:6.2f}/{entry[1]:6.2f}" if entry else f"{'-':>14s}")
        print(f"{time:7.1f} " + " ".join(f"{c:>14s}" for c in cells))

    print("\nRMS/max|d| over everything")
    for run in arguments.runs:
        diff = []
        for entry in results[run].values():
            diff.append(entry)
        total_rms = float(np.sqrt(np.mean([e[0] ** 2 for e in diff])))
        print(f"  {run.name:16s} worst_rms={max(e[0] for e in diff):6.2f}  worst_max={max(e[1] for e in diff):7.2f}")
    print(f"\nreference L2 normaliser: {np.sqrt(np.sum(reference ** 2)):.1f}")


if __name__ == "__main__":
    main()
