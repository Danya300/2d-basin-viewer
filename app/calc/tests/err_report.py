"""Per-time / per-layer error breakdown against the reference field.

Caches the reference and the calculated workbooks next to the sources as
`.npz` so repeated runs do not re-parse xlsx.

    python app/calc/tests/err_report.py --calc app/base_check
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def load_book(path: Path) -> dict[str, pd.DataFrame]:
    book = pd.ExcelFile(path)
    frames = {}
    for sheet in book.sheet_names:
        frame = pd.read_excel(book, sheet)
        keep = [
            c
            for c in ("X", "Time_Ma", "Z_Top [m]", "Z_Bot [m]", "Z_Aver [m]")
            + tuple(c for c in frame.columns if str(c).split(" ")[0] in ("Top", "Bot", "Aver"))
            if c in frame.columns
        ]
        frames[sheet] = frame[keep]
    return frames


def value_columns(frame: pd.DataFrame) -> tuple[str, str, str]:
    top = next(c for c in frame.columns if str(c).startswith("Top "))
    bot = next(c for c in frame.columns if str(c).startswith("Bot "))
    aver = next(c for c in frame.columns if str(c).startswith("Aver "))
    return top, bot, aver


def aligned(calc: dict[str, pd.DataFrame], ref: dict[str, pd.DataFrame]):
    for layer in ref:
        if layer not in calc:
            continue
        _, _, aver = value_columns(calc[layer])
        _, _, ref_aver = value_columns(ref[layer])
        for time in sorted(ref[layer]["Time_Ma"].unique()):
            c = calc[layer][calc[layer]["Time_Ma"] == time].sort_values("X")
            r = ref[layer][ref[layer]["Time_Ma"] == time].sort_values("X")
            if len(c) != len(r) or len(c) == 0:
                continue
            yield (
                layer,
                float(time),
                c["X"].to_numpy(float),
                c["Z_Top [m]"].to_numpy(float),
                c["Z_Bot [m]"].to_numpy(float),
                c[aver].to_numpy(float),
                r[ref_aver].to_numpy(float),
                r["Z_Top [m]"].to_numpy(float),
                r["Z_Bot [m]"].to_numpy(float),
            )


def stats(diff: np.ndarray) -> str:
    return (
        f"mean={diff.mean():+.4f} mean|d|={np.abs(diff).mean():.4f} "
        f"max|d|={np.abs(diff).max():.4f} rms={np.sqrt((diff ** 2).mean()):.4f}"
    )


def report(calc_dir: Path, ref_temp: Path, ref_ro: Path, calc_temp: Path, calc_ro: Path) -> None:
    for label, ref_path, calc_path in (
        ("Temperature", ref_temp, calc_temp),
        ("EASY%Ro", ref_ro, calc_ro),
    ):
        print(f"\n================ {label} ================")
        ref = load_book(ref_path)
        calc = load_book(calc_path)

        by_time: dict[float, list[np.ndarray]] = {}
        by_layer: dict[str, list[np.ndarray]] = {}
        by_cell: list[tuple[float, str, float, float, float]] = []
        for layer, time, xs, zt, zb, val, ref_val, rzt, rzb in aligned(calc, ref):
            diff = val - ref_val
            by_time.setdefault(time, []).append(diff)
            by_layer.setdefault(layer, []).append(diff)
            index = int(np.argmax(np.abs(diff)))
            dz = ((zt + zb) / 2) - ((rzt + rzb) / 2)
            by_cell.append(
                (float(np.abs(diff).max()), layer, time, float(xs[index]), float(dz[index]))
            )

        if not by_time:
            print("no comparable rows")
            continue

        print("\n-- by time (Aver, error = calc - ref) --")
        print(f"{'t':>7} {'mean':>9} {'mean|d|':>9} {'max|d|':>9} {'rms':>9} {'n':>7}")
        for time in sorted(by_time, reverse=True):
            diff = np.concatenate(by_time[time])
            print(
                f"{time:7.1f} {diff.mean():+9.3f} {np.abs(diff).mean():9.3f} "
                f"{np.abs(diff).max():9.3f} {np.sqrt((diff**2).mean()):9.3f} {diff.size:7d}"
            )

        print("\n-- by layer --")
        for layer in sorted(by_layer, key=lambda n: int(n.split("_")[1].split("_")[0])):
            diff = np.concatenate(by_layer[layer])
            print(f"{layer:10s} {stats(diff)}  n={diff.size}")

        print("\n-- worst cells (max|d|, layer, time, x, dz_geometry) --")
        for error, layer, time, x, dz in sorted(by_cell, reverse=True)[:12]:
            print(f"  {error:8.3f}  {layer:10s} t={time:6.1f} x={x:7.1f} dz={dz:+8.1f}")

        total = np.concatenate([np.concatenate(v) for v in by_time.values()])
        print(f"\nALL: {stats(total)}  n={total.size}")
        reference = np.concatenate(
            [
                r
                for layer in ref
                for r in [
                    ref[layer][value_columns(ref[layer])[2]].to_numpy(float)
                ]
            ]
        )
        print(f"L2 = {np.sqrt(np.sum(total**2) / np.sum(reference**2)) * 100:.4f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calc", type=Path, default=ROOT / "app" / "base_check")
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "Результаты эталона для первого набора данных"
    )
    arguments = parser.parse_args()
    report(
        arguments.calc,
        arguments.reference / "Temperature.xlsx",
        arguments.reference / "Sweeney_Burnham_1990_EASY_Ro.xlsx",
        arguments.calc / "Temperature_calc.xlsx",
        arguments.calc / "Sweeney_Burnham_1990_EASY_Ro_calc.xlsx",
    )


if __name__ == "__main__":
    main()
