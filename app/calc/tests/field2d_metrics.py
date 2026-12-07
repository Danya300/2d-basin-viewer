"""Compare the 2D `basin_forward model` output with the tournament reference.

Run from the repository root or from `app/calc`:
    uv run python app/calc/tests/field2d_metrics.py
    uv run python app/calc/tests/field2d_metrics.py \
        --calc app/field2d_out --reference "Результаты эталона для первого набора данных"
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REFERENCE = ROOT / "Результаты эталона для первого набора данных"
DEFAULT_CALC = ROOT / "app" / "field2d_out"

PROPERTIES = (
    ("Temperature_calc.xlsx", "Temperature.xlsx", "Aver [Celsius]", "C"),
    (
        "Sweeney_Burnham_1990_EASY_Ro_calc.xlsx",
        "Sweeney_Burnham_1990_EASY_Ro.xlsx",
        "Aver [%Ro]",
        "%Ro",
    ),
)


def compare(calc_path: Path, reference_path: Path, column: str, unit: str) -> int:
    print(f"\n=== {calc_path.name} vs {reference_path.name} ===")

    if not calc_path.exists():
        print(f"missing: {calc_path}")
        return 1
    if not reference_path.exists():
        print(f"missing: {reference_path}")
        return 1

    calc_book = pd.ExcelFile(calc_path)
    reference_book = pd.ExcelFile(reference_path)

    differences = []
    references = []
    worst = []
    mismatches = 0
    max_dx = 0.0

    for layer in reference_book.sheet_names:
        if layer not in calc_book.sheet_names:
            print(f"missing sheet: {layer}")
            mismatches += 1
            continue

        calc = pd.read_excel(calc_book, layer)
        reference = pd.read_excel(reference_book, layer)

        for time in sorted(reference["Time_Ma"].unique()):
            calc_slice = calc[calc["Time_Ma"] == time].sort_values("X")
            reference_slice = reference[reference["Time_Ma"] == time].sort_values("X")

            if len(calc_slice) != len(reference_slice):
                print(
                    f"{layer} at {time} Ma: rows {len(calc_slice)} != "
                    f"{len(reference_slice)}"
                )
                mismatches += 1
                continue

            if len(calc_slice) == 0:
                continue

            max_dx = max(
                max_dx,
                float(
                    np.max(
                        np.abs(
                            calc_slice["X"].to_numpy()
                            - reference_slice["X"].to_numpy()
                        )
                    )
                ),
            )

            difference = calc_slice[column].to_numpy(dtype=float) - reference_slice[
                column
            ].to_numpy(dtype=float)
            differences.append(difference)
            references.append(reference_slice[column].to_numpy(dtype=float))
            worst.append(
                (
                    float(np.max(np.abs(difference))),
                    layer,
                    float(time),
                )
            )

    if not differences:
        print("no comparable rows")
        return 1

    difference = np.concatenate(differences)
    reference = np.concatenate(references)

    print(
        f"rows={difference.size} mismatched_groups={mismatches} "
        f"max|dx|={max_dx:.3g}"
    )
    print(f"max|err| = {np.max(np.abs(difference)):.6f} {unit}")
    print(f"RMS      = {np.sqrt(np.mean(difference ** 2)):.6f} {unit}")
    print(
        f"L2       = "
        f"{np.sqrt(np.sum(difference ** 2) / np.sum(reference ** 2)) * 100:.4f}%"
    )
    print("worst groups:")
    for error, layer, time in sorted(worst, reverse=True)[:6]:
        print(f"  {layer:10s} t={time:6.1f} Ma  max|err|={error:.5f}")

    return 0 if mismatches == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calc", type=Path, default=DEFAULT_CALC)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    arguments = parser.parse_args()

    status = 0
    for calc_name, reference_name, column, unit in PROPERTIES:
        status |= compare(
            arguments.calc / calc_name,
            arguments.reference / reference_name,
            column,
            unit,
        )

    return status


if __name__ == "__main__":
    raise SystemExit(main())
