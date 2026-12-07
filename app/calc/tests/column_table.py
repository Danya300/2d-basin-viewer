"""Column table on x = 0: geometry, properties and the heat flux per layer.

Reproduces exactly what the solver uses (Sekiguchi lambda at the cell mean
temperature, geometric porosity mixing with LAMBDA_FLUID = 0.7, radiogenic source
from the lithotype) and puts the reference next to it, so the residual can be
localised per layer and per lithotype.

    python app/calc/tests/column_table.py --time 0 --x 0
    python app/calc/tests/column_table.py --time 187.5 --x 0 --markdown out.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "прямаязадача" / "data1"
REF = ROOT / "Результаты эталона для первого набора данных"
CALC = ROOT / "app" / "field2d_out"

LAMBDA_FLUID = 0.7


def sekiguchi(t_k: float, lambda_20: float) -> float:
    return 1.84 + 358.0 * (1.0227 * lambda_20 - 1.882) * (1.0 / t_k - 0.00068)


def effective_lambda(t_c: float, lambda_20: float, phi: float) -> float:
    return sekiguchi(t_c + 273.15, lambda_20) ** (1.0 - phi) * LAMBDA_FLUID**phi


def load_properties() -> dict[int, tuple[str, float, float]]:
    frame = pd.read_excel(DATA / "lithotype_properties.xlsx", sheet_name=0)
    table = {}
    for _, row in frame.iterrows():
        table[int(row["ID"])] = (
            str(row["Name"]).split("_")[0],
            float(row["λ20 [W/(m·K)]"]),
            float(row["As [µW/m³]"]),
        )
    return table


def sheet_at(path: Path, sheet: str, time: float, x: float) -> pd.Series | None:
    frame = pd.read_excel(path, sheet_name=sheet)
    sel = frame[
        (frame["Time_Ma"].astype(float) == time) & (np.abs(frame["X"] - x) < 1e-6)
    ]
    return None if len(sel) == 0 else sel.iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", type=float, default=0.0)
    parser.add_argument("--x", type=float, default=0.0)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        default=REF / "Temperature.xlsx",
    )
    parser.add_argument(
        "--calc",
        type=Path,
        default=CALC / "Temperature_calc.xlsx",
    )
    arguments = parser.parse_args()

    properties = load_properties()
    depth = pd.read_excel(DATA / "Depth.xlsx", sheet_name=None, usecols="A:E")
    lith = pd.read_excel(DATA / "Lithology.xlsx", sheet_name=None)
    poro = pd.read_excel(DATA / "Porosity.xlsx", sheet_name=None)
    heat = pd.read_excel(DATA / "Heat_Flow_Basal.xlsx", sheet_name=None)

    time = arguments.time
    x = arguments.x
    layers = list(depth)

    rows = []
    for name in layers:
        d = sheet_at(DATA / "Depth.xlsx", name, time, x)
        if d is None:
            continue
        l = sheet_at(DATA / "Lithology.xlsx", name, time, x)
        p = sheet_at(DATA / "Porosity.xlsx", name, time, x)
        ref = sheet_at(arguments.reference, name, time, x)
        calc = sheet_at(arguments.calc, name, time, x)
        if calc is None or ref is None:
            continue

        lith_id = int(float(l["Aver [noUnit]"]))
        phi = float(p["Aver [percent]"]) / 100.0
        dz = float(d["Z_Bot [m]"]) - float(d["Z_Top [m]"])
        short, lambda_20, as_ = properties.get(lith_id, ("?", 0.0, 0.0))

        t_top = float(calc["Top [Celsius]"])
        t_bot = float(calc["Bot [Celsius]"])
        lam = effective_lambda(0.5 * (t_top + t_bot), lambda_20, phi)
        a_vol = (1.0 - phi) * as_ * 1.0e-6

        r_top = float(ref["Top [Celsius]"])
        r_bot = float(ref["Bot [Celsius]"])
        rows.append(
            dict(
                layer=name,
                lith=short,
                lith_id=lith_id,
                phi=phi,
                dz=dz,
                lam=lam,
                a_vol=a_vol,
                t_top=t_top,
                t_bot=t_bot,
                r_top=r_top,
                r_bot=r_bot,
                q_calc=lam * (t_bot - t_top) / dz,
                q_ref=lam * (r_bot - r_top) / dz,
            )
        )

    if not rows:
        print(f"no rows at t={time} Ma, x={x}")
        return

    q_basal = None
    for name, frame in heat.items():
        sel = frame[
            (frame["Time_Ma"].astype(float) == time) & (np.abs(frame["X"] - x) < 1e-6)
        ]
        if len(sel):
            q_basal = float(sel["Aver [mW/m^2]"].iloc[0]) * 1.0e-3
            break

    lines = []
    lines.append(f"# Колонка x = {x:g} м, t = {time:g} Ma, базис 1.0, lambda_f = {LAMBDA_FLUID}")
    lines.append("")
    if q_basal is not None:
        lines.append(f"`q_basal` по данным: **{q_basal * 1e3:.2f} мВт/м²**")
        lines.append("")
    lines.append(
        "`lam` — эффективная λ при температуре середины слоя; `A` — объёмное "
        "тепловыделение; `q = lam·ΔT/dz`; `ΔT_ср` — разность средних температур "
        "слоя (наш − эталон); `q_ref` — тот же `lam` на эталонных ΔT."
    )
    lines.append("")
    lines.append(
        "| слой | литотип | phi | dz, м | lam, Вт/(м·К) | A, мкВт/м³ | "
        "T_top наш | T_top эт | T_bot наш | T_bot эт | ΔT_ср | q наш, мВт/м² | q эт, мВт/м² |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['layer']} | {r['lith']} ({r['lith_id']}) | {r['phi']:.3f} | "
            f"{r['dz']:.1f} | {r['lam']:.3f} | {r['a_vol'] * 1e6:.3f} | "
            f"{r['t_top']:.2f} | {r['r_top']:.2f} | {r['t_bot']:.2f} | {r['r_bot']:.2f} | "
            f"{0.5 * ((r['t_top'] + r['t_bot']) - (r['r_top'] + r['r_bot'])):+.3f} | "
            f"{r['q_calc'] * 1e3:.2f} | {r['q_ref'] * 1e3:.2f} |"
        )

    top = rows[0]["t_top"]
    bottom = rows[-1]["t_bot"]
    ref_bottom = rows[-1]["r_bot"]
    total_a = sum(r["a_vol"] * r["dz"] for r in rows)
    lines.append("")
    lines.append(
        f"Суммарный радиогенный поток `∫A dz` = **{total_a * 1e3:.2f} мВт/м²**; "
        f"низ колонки: наш {bottom:.2f} °C, эталон {ref_bottom:.2f} °C "
        f"({bottom - ref_bottom:+.2f}). Кровля {top:.2f} °C."
    )
    if q_basal is not None:
        lines.append("")
        lines.append(
            f"Ожидаемый поток у кровли по балансу: `q_basal + ∫A dz` = "
            f"**{(q_basal + total_a) * 1e3:.2f} мВт/м²**; "
            f"наш по слою 1 — {rows[0]['q_calc'] * 1e3:.2f}, "
            f"эталонный — {rows[0]['q_ref'] * 1e3:.2f}."
        )

    text = "\n".join(lines)
    print(text)
    if arguments.markdown:
        arguments.markdown.write_text(text + "\n", encoding="utf-8")
        print(f"\nwritten: {arguments.markdown}")


if __name__ == "__main__":
    main()
