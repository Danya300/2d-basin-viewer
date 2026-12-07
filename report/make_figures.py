from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\Dan\Downloads\hakaton")
OUT = ROOT / "report" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

CALC = ROOT / "app" / "field2d_out"
REF = ROOT / "Результаты эталона для первого набора данных"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
    }
)

# ---------------------------------------------------------------------------
# Problem statement figures
# ---------------------------------------------------------------------------
for source, target in (
    (ROOT / "image.png", OUT / "fig_problem.png"),
    (ROOT / "image-1.png", OUT / "fig_geometry.png"),
):
    if source.exists():
        shutil.copy(source, target)


# ---------------------------------------------------------------------------
# Architecture diagram
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, text, face, edge="#4a5568", size=9):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        linewidth=1.1,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def arrow(ax, start, end, color="#4a5568", style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=12,
            linewidth=1.1,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


fig, ax = plt.subplots(figsize=(10, 6.2))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.axis("off")
ax.set_title("Архитектура приложения 2D Basin Viewer", fontsize=15, pad=8)

box(
    ax,
    3.6,
    7.6,
    6.8,
    0.9,
    "Tauri 2 · WebView UI\nTypeScript · Canvas / WebGPU",
    "#dbeafe",
    "#2563eb",
    11,
)

# Rust side
box(ax, 0.4, 1.2, 6.0, 5.7, "", "#f0fdf4", "#16a34a")
ax.text(3.4, 6.55, "Rust backend", ha="center", fontsize=13, weight="bold")
box(ax, 0.7, 5.2, 2.7, 0.95, "viewer.rs\ncalamine + rayon\nSummary/active", "#dcfce7", "#16a34a", 9)
box(ax, 3.8, 5.2, 2.3, 0.95, "basin.rs\nxlsx → слои", "#dcfce7", "#16a34a", 10)
box(ax, 0.7, 3.8, 2.7, 0.95, "field2d.rs\n2D FVM + Picard", "#dcfce7", "#16a34a", 10)
box(ax, 3.8, 3.8, 2.3, 0.95, "forward.rs\n1D + EASY%Ro", "#dcfce7", "#16a34a", 10)
box(ax, 0.7, 2.3, 5.4, 1.1, "xlsx.rs + WiX\nэкспорт xlsx → MSI", "#dcfce7", "#16a34a", 10)
box(ax, 0.7, 1.4, 5.4, 0.55, "Нативный диалог", "#ecfdf5", "#16a34a", 10)

# Python side
box(ax, 7.3, 1.2, 6.3, 5.7, "", "#fef3c7", "#d97706")
ax.text(10.45, 6.55, "Pyodide / Python (WebAssembly)", ha="center", fontsize=13, weight="bold")
box(ax, 7.6, 5.2, 5.7, 0.95, "analysis.py · Polars\nCalamine → DataFrame", "#fef9c3", "#d97706", 10)
box(ax, 7.6, 3.8, 5.7, 1.0, "PyArrow / Parquet\nDuckDB / Polars SQL", "#fef9c3", "#d97706", 10)
box(ax, 7.6, 2.4, 5.7, 0.95, "basin_solver.py\nPython-версия решателя", "#fef9c3", "#d97706", 10)
box(ax, 7.6, 1.4, 5.7, 0.55, "lazy SQL dataset", "#fffbeb", "#d97706", 10)

# Data
box(ax, 3.5, 0.1, 7.0, 0.8, "Depth · Lithology · Porosity · Tsurf\nHeat_Flow_Basal · lithotype_properties", "#e5e7eb", "#4b5563", 9)

# Arrows UI <-> backends
arrow(ax, (5.0, 7.6), (4.2, 6.2), "#2563eb")
arrow(ax, (9.0, 7.6), (9.8, 6.2), "#d97706")
arrow(ax, (4.2, 6.2), (5.0, 7.6), "#2563eb")
arrow(ax, (9.8, 6.2), (9.0, 7.6), "#d97706")

# Arrows data
arrow(ax, (6.9, 0.9), (4.2, 1.2), "#4b5563")
arrow(ax, (7.1, 0.9), (9.2, 1.2), "#4b5563")
arrow(ax, (3.0, 2.0), (3.1, 3.8), "#16a34a")
arrow(ax, (9.6, 2.4), (9.6, 1.95), "#d97706")

ax.text(
    7.0,
    8.75,
    "Графы — Rust; SQL/Polars/DuckDB — Pyodide по требованию",
    ha="center",
    fontsize=10,
    color="#374151",
)
fig.savefig(OUT / "fig_architecture.png")
plt.close(fig)


# ---------------------------------------------------------------------------
# Data flow diagram
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.set_xlim(0, 14)
ax.set_ylim(0, 3.2)
ax.axis("off")
ax.set_title("Потоки данных", fontsize=14)

steps = [
    (0.2, "Папка / файлы\n.xlsx", "#e5e7eb"),
    (2.6, "Нативный диалог\nTauri", "#ecfdf5"),
    (5.0, "Rust viewer\ncalamine + rayon", "#dcfce7"),
    (7.4, "Summary / active /\nburial", "#dbeafe"),
    (9.8, "Графики\nCanvas / WebGPU", "#dbeafe"),
]
for x, text, color in steps:
    box(ax, x, 1.25, 2.0, 0.9, text, color, "#4b5563", 8)
for x in (2.2, 4.6, 7.0, 9.4):
    arrow(ax, (x + 0.4, 1.7), (x + 0.4, 1.7), "#4b5563")

arrow(ax, (2.2, 1.7), (2.6, 1.7))
arrow(ax, (4.6, 1.7), (5.0, 1.7))
arrow(ax, (7.0, 1.7), (7.4, 1.7))
arrow(ax, (9.4, 1.7), (9.8, 1.7))

box(ax, 4.6, 0.15, 4.8, 0.65, "xlsx → base64 → Pyodide → Polars/PyArrow/Parquet → DuckDB/Polars SQL", "#fef3c7", "#d97706", 8)
arrow(ax, (5.8, 1.25), (5.8, 0.8), "#d97706")
arrow(ax, (7.0, 0.8), (7.0, 1.25), "#d97706")

fig.savefig(OUT / "fig_dataflow.png")
plt.close(fig)


# ---------------------------------------------------------------------------
# Profiles at x = 750 m, 0 Ma
# ---------------------------------------------------------------------------
def read_profile(path, value_prefix):
    workbook = pd.ExcelFile(path)
    points = []
    for sheet in workbook.sheet_names:
        frame = pd.read_excel(workbook, sheet)
        frame = frame[frame["Time_Ma"] == 0]
        if frame.empty:
            continue
        index = (frame["X"] - 750.0).abs().idxmin()
        row = frame.loc[index]
        points.append((float(row["Z_Top [m]"]), float(row[f"Top [{value_prefix}]"])))
        points.append((float(row["Z_Bot [m]"]), float(row[f"Bot [{value_prefix}]"])))
        points.append((float(row["Z_Aver [m]"]), float(row[f"Aver [{value_prefix}]"])))
    points.sort(key=lambda item: item[0])
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
for ax, prefix, unit, title in (
    (axes[0], "Celsius", "°C", "Температура"),
    (axes[1], "%Ro", "%Ro", "EASY%Ro"),
):
    ref_depth, ref_value = read_profile(REF / ("Temperature.xlsx" if prefix == "Celsius" else "Sweeney_Burnham_1990_EASY_Ro.xlsx"), prefix)
    calc_depth, calc_value = read_profile(CALC / ("Temperature_calc.xlsx" if prefix == "Celsius" else "Sweeney_Burnham_1990_EASY_Ro_calc.xlsx"), prefix)
    ax.plot(ref_value, ref_depth, color="#111827", linewidth=1.8, label="эталон")
    ax.plot(calc_value, calc_depth, color="#2563eb", linewidth=1.5, linestyle="--", label="Rust 2D")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25)
    ax.set_xlabel(f"{title}, {unit}")
    ax.set_title(f"{title} при X = 750 м, 0 Ma")
axes[0].set_ylabel("Глубина, м")
axes[0].legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_profile.png")
plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
labels = ["Temperature", "EASY%Ro"]
l2 = [3.4423, 2.3363]
rms = [2.5883, 0.011783]
maximum = [14.183, 0.045731]
colors = ["#2563eb", "#d97706"]

bars = axes[0].bar(labels, l2, color=colors)
axes[0].set_ylabel("относительная L2, %")
axes[0].set_title("Относительная L2-погрешность")
axes[0].set_ylim(0, 4.5)
for bar, value in zip(bars, l2):
    axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}%", ha="center", fontsize=9)

x = np.arange(len(labels))
width = 0.35
axes[1].bar(x - width / 2, maximum, width, color="#dc2626", label="max")
axes[1].bar(x + width / 2, rms, width, color="#16a34a", label="RMS")
axes[1].set_xticks(x, labels)
axes[1].set_yscale("log")
axes[1].set_ylabel("ошибка (log)")
axes[1].set_title("Максимальная и RMS-ошибка")
axes[1].legend(fontsize=8)
for index, value in enumerate(maximum):
    axes[1].text(index - width / 2, value * 1.2, f"{value:.3g}", ha="center", fontsize=8)
for index, value in enumerate(rms):
    axes[1].text(index + width / 2, value * 1.2, f"{value:.3g}", ha="center", fontsize=8)

fig.tight_layout()
fig.savefig(OUT / "fig_metrics.png")
plt.close(fig)


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 3.3))
names = ["Pyodide\n(было)", "Rust viewer\n(стало)", "SQL dataset\n(lazy, оценка)"]
values = [26.2, 2.41, 25.0]
colors = ["#dc2626", "#16a34a", "#f59e0b"]
bars = ax.barh(names, values, color=colors)
ax.invert_yaxis()
ax.set_xlabel("время, с")
ax.set_title("Загрузка data2: 1.49 млн строк, 64.2 МБ base64")
for bar, value in zip(bars, values):
    ax.text(value + 0.4, bar.get_y() + bar.get_height() / 2, f"{value:.1f} с", va="center", fontsize=9)
ax.set_xlim(0, 30)
ax.grid(True, axis="x", alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "fig_performance.png")
plt.close(fig)

print("figures:", sorted(path.name for path in OUT.glob("*.png")))
