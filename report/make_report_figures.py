"""Build the figures and the numeric tables for the report.

Reads the reference workbooks and one calculated output directory, computes
everything the report quotes, writes PNG figures and a JSON of numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "Результаты эталона для первого набора данных"
ASSETS = ROOT / "report" / "assets"
STATS = Path(__file__).resolve().parent / "report_stats.json"
# directory written by `basin_forward model`, override with the first argument
CALC = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "out" / "field2d"

VALUE_COLUMNS = ("Top", "Bot", "Aver")


def read_book(path: Path) -> dict[str, pd.DataFrame]:
    book = pd.read_excel(path, sheet_name=None)
    return {name: frame for name, frame in book.items()}


def value_columns(frame: pd.DataFrame) -> tuple[str, str, str]:
    def pick(prefix: str) -> str:
        return next(c for c in frame.columns if str(c).startswith(prefix + " "))

    return pick("Top"), pick("Bot"), pick("Aver")


def paired(calc: dict[str, pd.DataFrame], ref: dict[str, pd.DataFrame]):
    """Yield (layer, time, x, z_top, z_bot, z_aver, calc, ref) aligned by row order."""
    for layer, ref_frame in ref.items():
        if layer not in calc:
            continue
        calc_frame = calc[layer]
        _, _, calc_aver = value_columns(calc_frame)
        _, _, ref_aver = value_columns(ref_frame)
        for time in sorted(ref_frame["Time_Ma"].unique()):
            c = calc_frame[calc_frame["Time_Ma"] == time].sort_values("X")
            r = ref_frame[ref_frame["Time_Ma"] == time].sort_values("X")
            if len(c) == 0 or len(c) != len(r):
                continue
            yield (
                layer,
                float(time),
                c["X"].to_numpy(float),
                c["Z_Top [m]"].to_numpy(float),
                c["Z_Bot [m]"].to_numpy(float),
                c["Z_Aver [m]"].to_numpy(float),
                c[calc_aver].to_numpy(float),
                r[ref_aver].to_numpy(float),
            )


def profile_at(book: dict[str, pd.DataFrame], x_target: float, time: float):
    """Depth-sorted (z, value) profile interpolated in x at one epoch.

    The books hold only their own grid nodes, and near x = 750 m the spacing is
    33 m, so snapping to the nearest node would silently move the profile.
    Interpolating in x reproduces what the solver itself does between columns;
    a layer whose x range does not cover the target is skipped.
    """
    zs, vs = [], []
    for frame in book.values():
        _, _, aver = value_columns(frame)
        rows = frame[frame["Time_Ma"] == time]
        if rows.empty:
            continue
        xs = rows["X"].to_numpy(float)
        depth = rows["Z_Aver [m]"].to_numpy(float)
        value = rows[aver].to_numpy(float)
        keep = np.isfinite(xs) & np.isfinite(depth) & np.isfinite(value)
        xs, depth, value = xs[keep], depth[keep], value[keep]
        if xs.size == 0 or x_target < xs.min() or x_target > xs.max():
            continue
        order = np.argsort(xs)
        zs.append(float(np.interp(x_target, xs[order], depth[order])))
        vs.append(float(np.interp(x_target, xs[order], value[order])))
    if not zs:
        return np.array([]), np.array([])
    order = np.argsort(zs)
    return np.asarray(zs)[order], np.asarray(vs)[order]


def slice_at(book: dict[str, pd.DataFrame], time: float, depth: float):
    """Horizontal temperature slice: interpolate every column onto one depth."""
    columns: dict[float, tuple[list[float], list[float]]] = {}
    for frame in book.values():
        top_col, bot_col, _ = value_columns(frame)
        rows = frame[frame["Time_Ma"] == time]
        for _, row in rows.iterrows():
            z, t = columns.setdefault(round(float(row["X"]), 3), ([], []))
            z.extend([float(row["Z_Top [m]"]), float(row["Z_Bot [m]"])])
            t.extend([float(row[top_col]), float(row[bot_col])])
    out: dict[float, float] = {}
    for x, (z, t) in columns.items():
        zs = np.asarray(z)
        ts = np.asarray(t)
        order = np.argsort(zs)
        zs, ts = zs[order], ts[order]
        if zs[0] <= depth <= zs[-1]:
            out[x] = float(np.interp(depth, zs, ts))
    return out


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    ref_t = read_book(REF_DIR / "Temperature.xlsx")
    calc_t = read_book(CALC / "Temperature_calc.xlsx")
    ref_r = read_book(REF_DIR / "Sweeney_Burnham_1990_EASY_Ro.xlsx")
    calc_r = read_book(CALC / "Sweeney_Burnham_1990_EASY_Ro_calc.xlsx")

    stats: dict[str, object] = {}

    # ---------------------------------------------------------------- per epoch
    def by_time(calc, ref) -> dict[float, dict[str, float]]:
        buckets: dict[float, list[np.ndarray]] = {}
        pooled = []
        for _layer, time, _x, _zt, _zb, _za, value, reference in paired(calc, ref):
            diff = value - reference
            buckets.setdefault(time, []).append(diff)
            pooled.append(diff)
        result = {}
        for time, parts in buckets.items():
            diff = np.concatenate(parts)
            result[time] = {
                "n": int(diff.size),
                "mean": float(diff.mean()),
                "mean_abs": float(np.abs(diff).mean()),
                "rms": float(np.sqrt((diff**2).mean())),
                "max_abs": float(np.abs(diff).max()),
            }
        return result

    def by_layer(calc, ref) -> dict[str, dict[str, float]]:
        buckets: dict[str, list[np.ndarray]] = {}
        for layer, _time, _x, _zt, _zb, _za, value, reference in paired(calc, ref):
            buckets.setdefault(layer, []).append(value - reference)
        return {
            layer: {
                "n": int(np.concatenate(parts).size),
                "mean": float(np.concatenate(parts).mean()),
                "mean_abs": float(np.abs(np.concatenate(parts)).mean()),
                "rms": float(np.sqrt((np.concatenate(parts) ** 2).mean())),
                "max_abs": float(np.abs(np.concatenate(parts)).max()),
            }
            for layer, parts in buckets.items()
        }

    def totals(calc, ref) -> dict[str, float]:
        errors, references = [], []
        for _layer, _time, _x, _zt, _zb, _za, value, reference in paired(calc, ref):
            errors.append(value - reference)
            references.append(reference)
        error = np.concatenate(errors)
        reference = np.concatenate(references)
        return {
            "n": int(error.size),
            "mean": float(error.mean()),
            "mean_abs": float(np.abs(error).mean()),
            "rms": float(np.sqrt((error**2).mean())),
            "max_abs": float(np.abs(error).max()),
            "l2_pct": float(np.sqrt(np.sum(error**2) / np.sum(reference**2)) * 100.0),
            "errors": error,
        }

    temp_by_time = by_time(calc_t, ref_t)
    temp_by_layer = by_layer(calc_t, ref_t)
    ro_by_time = by_time(calc_r, ref_r)
    ro_by_layer = by_layer(calc_r, ref_r)
    temp_total = totals(calc_t, ref_t)
    ro_total = totals(calc_r, ref_r)

    stats["temperature"] = {
        "by_time": {str(k): v for k, v in sorted(temp_by_time.items(), reverse=True)},
        "by_layer": temp_by_layer,
        "total": {k: v for k, v in temp_total.items() if k != "errors"},
    }
    stats["ro"] = {
        "by_time": {str(k): v for k, v in sorted(ro_by_time.items(), reverse=True)},
        "by_layer": ro_by_layer,
        "total": {k: v for k, v in ro_total.items() if k != "errors"},
    }

    # --------------------------------------------------------- figure: epochs
    times = sorted(temp_by_time, reverse=True)
    fig, axis = plt.subplots(figsize=(7.2, 3.1))
    rms = [temp_by_time[t]["rms"] for t in times]
    mean_abs = [temp_by_time[t]["mean_abs"] for t in times]
    worst = [temp_by_time[t]["max_abs"] for t in times]
    index = np.arange(len(times))
    axis.bar(index - 0.26, mean_abs, width=0.26, label="среднее |ΔT|", color="#4c78a8")
    axis.bar(index, rms, width=0.26, label="RMS", color="#f58518")
    axis.bar(index + 0.26, worst, width=0.26, label="максимум |ΔT|", color="#b0413e")
    axis.set_xticks(index)
    axis.set_xticklabels([f"{t:g}" for t in times], rotation=90)
    axis.set_xlabel("эпоха, млн лет назад")
    axis.set_ylabel("°C")
    axis.legend(frameon=False, ncols=3, fontsize=8)
    axis.set_title("Расхождение с эталоном по эпохам (Aver, все слои)")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_err_epochs.png")
    plt.close(fig)

    # ---------------------------------------------------------- figure: layers
    layers = sorted(temp_by_layer, key=lambda name: int(name.split("_")[1].split("_")[0]))
    fig, axis = plt.subplots(figsize=(7.2, 2.9))
    bias = [temp_by_layer[layer]["mean"] for layer in layers]
    spread = [temp_by_layer[layer]["max_abs"] for layer in layers]
    positions = np.arange(len(layers))
    axis.barh(positions, bias, color="#4c78a8", label="среднее смещение")
    axis.plot(spread, positions, "o", color="#b0413e", markersize=3, label="максимум |ΔT|")
    axis.set_yticks(positions)
    axis.set_yticklabels(layers, fontsize=7)
    axis.invert_yaxis()
    axis.set_xlabel("°C")
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Смещение по слоям: растёт с глубиной")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_err_layers.png")
    plt.close(fig)

    # --------------------------------------------------------- figure: profile
    xs_grid = np.concatenate(
        [t for t in [frame["X"].to_numpy(float) for frame in ref_t.values()]]
    )
    x_profile = 750.0
    z_t, v_t = profile_at(ref_t, x_profile, 0.0)
    z_tc, v_tc = profile_at(calc_t, x_profile, 0.0)
    z_r, v_r = profile_at(ref_r, x_profile, 0.0)
    z_rc, v_rc = profile_at(calc_r, x_profile, 0.0)
    stats["profile_x"] = x_profile

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    axes[0].plot(v_t, z_t, label="эталон", color="#b0413e", linewidth=1.4)
    axes[0].plot(v_tc, z_tc, "--", label="расчёт", color="#4c78a8", linewidth=1.4)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("температура, °C")
    axes[0].set_ylabel("глубина, м")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title(f"T, X = {x_profile:.0f} м, 0 Ma")
    axes[1].plot(v_r, z_r, label="эталон", color="#b0413e", linewidth=1.4)
    axes[1].plot(v_rc, z_rc, "--", label="расчёт", color="#4c78a8", linewidth=1.4)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("$R_o$, %")
    axes[1].set_title("EASY%Ro, 0 Ma")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_profile.png")
    plt.close(fig)

    # ------------------------------------------------------ figure: fault slice
    ref_slice = slice_at(ref_t, 10.0, 1000.0)
    calc_slice = slice_at(calc_t, 10.0, 1000.0)
    band = [x for x in ref_slice if 280.0 <= x <= 365.0 and x in calc_slice]
    band.sort()
    if band:
        spread = lambda data: max(data[x] for x in band) - min(data[x] for x in band)
        stats["fault_slice"] = {
            "x_from": band[0],
            "x_to": band[-1],
            "n": len(band),
            "reference_spread_k": spread(ref_slice),
            "calc_spread_k": spread(calc_slice),
        }
        fig, axis = plt.subplots(figsize=(7.0, 3.0))
        axis.plot(band, [ref_slice[x] for x in band], label="эталон", color="#b0413e", linewidth=1.4)
        axis.plot(
            band,
            [calc_slice[x] for x in band],
            "--",
            label="расчёт",
            color="#4c78a8",
            linewidth=1.4,
        )
        axis.set_xlabel("X, м")
        axis.set_ylabel("T, °C")
        axis.set_title("Срез через плоскость разлома: t = 10 млн лет, z = 1000 м")
        axis.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(ASSETS / "fig_fault_slice.png")
        plt.close(fig)

    # ------------------------------------------------------ figure: 2D field
    def scattered(book: dict[str, pd.DataFrame], time: float):
        xs, zs, vs = [], [], []
        for frame in book.values():
            _, _, aver = value_columns(frame)
            rows = frame[frame["Time_Ma"] == time]
            xs.append(rows["X"].to_numpy(float))
            zs.append(rows["Z_Aver [m]"].to_numpy(float))
            vs.append(rows[aver].to_numpy(float))
        x = np.concatenate(xs)
        z = np.concatenate(zs)
        v = np.concatenate(vs)
        keep = np.isfinite(x) & np.isfinite(z) & np.isfinite(v)
        return x[keep], z[keep], v[keep]

    xa, za, va = scattered(ref_t, 0.0)
    xb, zb, vb = scattered(calc_t, 0.0)
    levels = np.linspace(min(va.min(), vb.min()), max(va.max(), vb.max()), 40)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
    for axis, (gx, gz, gv), title in (
        (axes[0], (xa, za, va), "эталон"),
        (axes[1], (xb, zb, vb), "расчёт"),
    ):
        triangulation = matplotlib.tri.Triangulation(gx, gz)
        contour = axis.tricontourf(triangulation, gv, levels=levels, cmap="inferno")
        axis.set_title(f"{title}, t = 0 Ma")
        axis.set_xlabel("X, м")
        axis.invert_yaxis()
        axis.grid(False)
    axes[0].set_ylabel("глубина, м")
    fig.colorbar(contour, ax=axes, label="T, °C", shrink=0.9)
    fig.savefig(ASSETS / "fig_field.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------ figure: hist
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    axes[0].hist(temp_total["errors"], bins=80, color="#4c78a8")
    axes[0].set_xlabel("ΔT = расчёт − эталон, °C")
    axes[0].set_ylabel("точек")
    axes[0].set_yscale("log")
    axes[0].set_title("Распределение ошибки температуры")
    axes[1].hist(ro_total["errors"], bins=80, color="#f58518")
    axes[1].set_xlabel("Δ$R_o$, %")
    axes[1].set_yscale("log")
    axes[1].set_title("Распределение ошибки зрелости")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_error_hist.png")
    plt.close(fig)

    # ------------------------------------------- figure: error against depth
    depth_bins = np.arange(500.0, 5500.0, 250.0)
    pooled_z, pooled_err = [], []
    for _layer, _time, _x, _zt, _zb, za, value, reference in paired(calc_t, ref_t):
        pooled_z.append(za)
        pooled_err.append(value - reference)
    pooled_z = np.concatenate(pooled_z)
    pooled_err = np.concatenate(pooled_err)
    index = np.digitize(pooled_z, depth_bins) - 1
    centers, medians, lows, highs = [], [], [], []
    for bucket in range(len(depth_bins) - 1):
        mask = index == bucket
        if mask.sum() < 30:
            continue
        values = pooled_err[mask]
        centers.append(0.5 * (depth_bins[bucket] + depth_bins[bucket + 1]))
        medians.append(float(np.median(values)))
        lows.append(float(np.percentile(values, 10)))
        highs.append(float(np.percentile(values, 90)))
    fig, axis = plt.subplots(figsize=(7.0, 3.0))
    axis.fill_between(centers, lows, highs, alpha=0.25, color="#4c78a8", label="10–90 %")
    axis.plot(centers, medians, "o-", color="#4c78a8", markersize=3, label="медиана")
    axis.axhline(0.0, color="#b0413e", linewidth=0.9, linestyle=":")
    axis.set_xlabel("глубина, м")
    axis.set_ylabel("ΔT, °C")
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Ошибка температуры против глубины")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_err_depth.png")
    plt.close(fig)

    STATS.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("figures ->", ASSETS)
    print("total temperature:", {k: v for k, v in temp_total.items() if k != "errors"})
    print("total ro:", {k: v for k, v in ro_total.items() if k != "errors"})
    print("fault slice:", stats.get("fault_slice"))


if __name__ == "__main__":
    main()
