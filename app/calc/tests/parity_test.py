"""Parity test: app/calc/src/analysis.py vs the reference basin_viewer.py logic.

Usage:
    python tests/parity_test.py "path/to/data1" ["path/to/another/dataset" ...]

Requires numpy, pandas, scipy, python-calamine, pyarrow, duckdb and openpyxl
(the reference loader uses openpyxl, like the original script).
The test exits with a non-zero code if any numeric difference is found.
"""

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'src' / 'analysis.py'

REQUIRED = {'X', 'Time_Ma', 'Z_Top [m]', 'Z_Bot [m]', 'Z_Aver [m]'}


# ---------------------------------------------------------------------------
# Reference implementation (non-GUI parts copied from basin_viewer.py)
# ---------------------------------------------------------------------------

def sheet_matches_schema(df):
    cols = set(df.columns)
    if not REQUIRED.issubset(cols):
        return False
    has_top = any(c.startswith('Top') and '[' in c for c in df.columns)
    has_bot = any(c.startswith('Bot') and '[' in c for c in df.columns)
    has_aver = any(c.startswith('Aver') and '[' in c for c in df.columns)
    return has_top and has_bot and has_aver


def reference_load(folder):
    data = {}
    properties = []
    units = {}
    skipped = []

    for fname in sorted(f for f in os.listdir(folder) if f.endswith('.xlsx')):
        path = os.path.join(folder, fname)
        prop = fname[:-5]

        try:
            book = pd.ExcelFile(path, engine='openpyxl')
        except Exception:
            skipped.append(fname)
            continue

        layers = {}
        unit = ''
        valid = True

        for sheet in book.sheet_names:
            df = pd.read_excel(book, sheet)
            if not sheet_matches_schema(df):
                valid = False
                break
            layers[sheet] = df
            if not unit:
                for col in df.columns:
                    if col.startswith('Aver') and '[' in col:
                        unit = col.split('[')[1].rstrip(']')
                        break

        if not valid or not layers:
            skipped.append(fname)
            continue

        properties.append(prop)
        data[prop] = layers
        units[prop] = unit

    return data, properties, units, skipped


def reference_times(layers):
    times = set()
    for df in layers.values():
        times.update(df.iloc[:, 1].unique())
    return sorted(times, reverse=True)


def reference_ranges(layers):
    z_min = np.inf
    z_max = -np.inf
    v_min = np.inf
    v_max = -np.inf

    for df in layers.values():
        z_top = df.iloc[:, 2].values
        z_bot = df.iloc[:, 3].values
        vals = df.iloc[:, 7].values
        z_min = min(z_min, np.nanmin(z_top), np.nanmin(z_bot))
        z_max = max(z_max, np.nanmax(z_top), np.nanmax(z_bot))
        v_min = min(v_min, np.nanmin(vals))
        v_max = max(v_max, np.nanmax(vals))

    margin = (z_max - z_min) * 0.03
    return {
        'zMin': float(z_min - margin),
        'zMax': float(z_max + margin),
        'vMin': float(v_min),
        'vMax': float(v_max),
    }


def reference_active(layers, time):
    out = {}
    for name, df in layers.items():
        sub = df[df.iloc[:, 1] == time]
        if len(sub) == 0:
            continue

        x = sub.iloc[:, 0].values.astype(np.float64)
        order = np.argsort(x)

        out[name] = {
            'x': x[order],
            'zTop': sub.iloc[:, 2].values.astype(np.float64)[order],
            'zBot': sub.iloc[:, 3].values.astype(np.float64)[order],
            'vTop': sub.iloc[:, 5].values.astype(np.float64)[order],
            'vBot': sub.iloc[:, 6].values.astype(np.float64)[order],
            'vAver': sub.iloc[:, 7].values.astype(np.float64)[order],
        }
    return out


def reference_sample(df, sx):
    x = df.iloc[:, 0].values
    if len(x) == 0 or sx < x[0] or sx > x[-1]:
        return None

    idx = int(np.searchsorted(x, sx, side='right') - 1)
    idx = int(np.clip(idx, 0, len(x) - 1))

    if idx >= len(x) - 1 or sx - x[idx] <= x[min(idx + 1, len(x) - 1)] - sx:
        nearest = idx
    else:
        nearest = idx + 1

    return {
        'zTop': float(df.iloc[nearest, 2]),
        'zBot': float(df.iloc[nearest, 3]),
        'vTop': float(df.iloc[nearest, 5]),
        'vBot': float(df.iloc[nearest, 6]),
    }


def reference_burial(layers_data, sx, times_desc):
    all_times = sorted(times_desc)
    time_layers = {}

    for time in all_times:
        entries = []
        for name, df in layers_data.items():
            sub = df[df.iloc[:, 1] == time]
            if len(sub) == 0:
                continue
            sample = reference_sample(sub, sx)
            if sample is None:
                continue
            entries.append(
                (sample['zTop'], sample['zBot'], sample['vTop'], sample['vBot'], name)
            )
        entries.sort(key=lambda item: item[0])
        time_layers[time] = entries

    all_z = [e[0] for entries in time_layers.values() for e in entries]
    all_z += [e[1] for entries in time_layers.values() for e in entries]

    if not all_z:
        return None

    z_min, z_max = min(all_z), max(all_z)
    ages = np.array(sorted(time_layers), dtype=float)

    n_depth = 300
    depths = np.linspace(z_min, z_max, n_depth)

    age_fine = np.unique(
        np.concatenate([np.arange(ages.min(), ages.max() + 0.5, 1.0), ages])
    )

    field = np.full((len(age_fine), n_depth), np.nan)

    layer_names = set()
    for entries in time_layers.values():
        for entry in entries:
            layer_names.add(entry[4])

    for name in layer_names:
        pts = []
        for time in ages:
            for zt, zb, vt, vb, layer_name in time_layers[time]:
                if layer_name == name:
                    pts.append((time, zt, zb, vt, vb))
        if not pts:
            continue

        pts.sort(key=lambda item: item[0])
        t_pts = np.array([p[0] for p in pts])
        zt_pts = np.array([p[1] for p in pts])
        zb_pts = np.array([p[2] for p in pts])
        vt_pts = np.array([p[3] for p in pts])
        vb_pts = np.array([p[4] for p in pts])

        mask = (age_fine >= t_pts.min()) & (age_fine <= t_pts.max())
        t_query = age_fine[mask]

        zt_q = np.interp(t_query, t_pts, zt_pts)
        zb_q = np.interp(t_query, t_pts, zb_pts)
        vt_q = np.interp(t_query, t_pts, vt_pts)
        vb_q = np.interp(t_query, t_pts, vb_pts)

        for i, time in enumerate(t_query):
            row = int(np.searchsorted(age_fine, time))
            if row >= len(age_fine):
                continue

            z0, z1 = zt_q[i], zb_q[i]
            v0, v1 = vt_q[i], vb_q[i]
            inside = (depths >= z0) & (depths <= z1)

            if z1 > z0:
                frac = (depths[inside] - z0) / (z1 - z0)
                field[row, inside] = v0 + frac * (v1 - v0)
            elif np.any(inside):
                field[row, inside] = v0

    horizons = {}
    for name in layer_names:
        pts = []
        for time in sorted(time_layers):
            for zt, zb, vt, vb, layer_name in time_layers[time]:
                if layer_name == name:
                    pts.append((time, zt, zb))
        if not pts:
            continue

        pts.sort(key=lambda item: item[0])
        t_pts = np.array([p[0] for p in pts])
        zt_pts = np.array([p[1] for p in pts])
        zb_pts = np.array([p[2] for p in pts])
        t_fine = np.linspace(t_pts.min(), t_pts.max(), 200)

        horizons[name] = {
            't': t_fine,
            'zTop': np.interp(t_fine, t_pts, zt_pts),
            'zBot': np.interp(t_fine, t_pts, zb_pts),
        }

    return {'ages': age_fine, 'depths': depths, 'field': field, 'horizons': horizons}


# ---------------------------------------------------------------------------
# Analysis module under test
# ---------------------------------------------------------------------------

def load_analysis(workdir):
    spec = importlib.util.spec_from_file_location('analysis_under_test', ANALYSIS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    real_join = os.path.join
    module.os = types.SimpleNamespace(
        path=types.SimpleNamespace(
            join=lambda a, b: real_join(workdir, b) if a == '/work' else real_join(a, b),
            splitext=os.path.splitext,
        )
    )

    return module


def horizon_diff(reference, mine):
    worst = 0.0
    for name, ref_h in reference.items():
        got = mine.get(name)
        if got is None:
            return float('inf')

        t = np.asarray(got['t'], dtype=float)
        for key in ('zTop', 'zBot'):
            values = np.asarray(got[key], dtype=float)
            interpolated = np.interp(ref_h['t'], t, values)
            worst = max(worst, float(np.max(np.abs(ref_h[key] - interpolated))))
    return worst


def compare_folder(folder, workdir):
    failures = []
    names = sorted(f for f in os.listdir(folder) if f.endswith('.xlsx'))

    manifest = []
    for index, name in enumerate(names):
        safe = f'book_{index}.xlsx'
        with open(os.path.join(folder, name), 'rb') as source:
            payload = source.read()
        with open(os.path.join(workdir, safe), 'wb') as target:
            target.write(payload)
        manifest.append({'orig': name, 'safe': safe})

    analysis = load_analysis(workdir)
    summary = analysis.parse_xlsx(json.dumps(manifest))

    ref_data, ref_props, ref_units, ref_skipped = reference_load(folder)

    if summary['properties'] != ref_props:
        failures.append(f'properties differ: {summary["properties"]} != {ref_props}')
    if summary['units'] != ref_units:
        failures.append('units differ')
    if sorted(item['name'] for item in summary['skipped']) != sorted(ref_skipped):
        failures.append('skipped file list differs')

    layers_checked = 0
    times_checked = 0

    for prop in ref_props:
        ref_times = reference_times(ref_data[prop])
        mine_times = summary['times'][prop]

        if not np.array_equal(np.asarray(ref_times, float), np.asarray(mine_times, float)):
            failures.append(f'{prop}: time grid differs')
            continue

        ref_ranges = reference_ranges(ref_data[prop])
        for key in ('zMin', 'zMax', 'vMin', 'vMax'):
            if not np.isclose(ref_ranges[key], summary['ranges'][prop][key], rtol=0, atol=1e-9):
                failures.append(f'{prop}: range {key} differs')

        for time in ref_times:
            times_checked += 1
            ref_layers = reference_active(ref_data[prop], time)
            mine = analysis.request_active(
                json.dumps({'prop': prop, 'time': float(time)})
            )
            mine_layers = {layer['name']: layer for layer in mine['layers']}

            if set(ref_layers) != set(mine_layers):
                failures.append(f'{prop}@{time}: layer set differs')
                continue

            for name, ref in ref_layers.items():
                layers_checked += 1
                for key in ('x', 'zTop', 'zBot', 'vTop', 'vBot', 'vAver'):
                    diff = float(np.max(np.abs(ref[key] - np.asarray(mine_layers[name][key]))))
                    if diff > 1e-12:
                        failures.append(f'{prop}@{time}/{name}.{key}: diff={diff:g}')

        x_all = np.concatenate([
            df.iloc[:, 0].values for df in ref_data[prop].values()
        ])
        x_min, x_max = float(np.min(x_all)), float(np.max(x_all))

        for fraction in (0.25, 0.5, 0.75):
            sx = x_min + (x_max - x_min) * fraction
            ref_burial = reference_burial(ref_data[prop], sx, ref_times)
            if ref_burial is None:
                continue

            ref32 = ref_burial['field'].astype('<f4').astype(float)

            for use_lapack in (False, True):
                payload = analysis.request_burial(
                    json.dumps({'prop': prop, 'x': sx, 'useLapack': use_lapack})
                )

                if payload['nAge'] != len(ref_burial['ages']):
                    failures.append(f'{prop}@{sx:.1f}: nAge differs')
                    continue
                if payload['nDepth'] != len(ref_burial['depths']):
                    failures.append(f'{prop}@{sx:.1f}: nDepth differs')
                    continue
                if not np.array_equal(np.asarray(payload['ages'], float), ref_burial['ages']):
                    failures.append(f'{prop}@{sx:.1f}: ages differ')
                if not np.array_equal(np.asarray(payload['depths'], float), ref_burial['depths']):
                    failures.append(f'{prop}@{sx:.1f}: depths differ')

                field = np.frombuffer(payload['field'], dtype='<f4').reshape(
                    payload['nAge'], payload['nDepth']
                )

                if not np.array_equal(np.isnan(ref32), np.isnan(field)):
                    failures.append(f'{prop}@{sx:.1f}: NaN mask differs')

                both = np.isfinite(ref32) & np.isfinite(field)
                if np.any(both):
                    diff = float(np.max(np.abs(ref32[both] - field[both])))
                    if diff > 1e-5:
                        failures.append(
                            f'{prop}@{sx:.1f}: field diff={diff:g} (lapack={use_lapack})'
                        )

                mine_horizons = {item['name']: item for item in payload['horizons']}
                diff = horizon_diff(ref_burial['horizons'], mine_horizons)
                if not np.isfinite(diff) or diff > 1e-9:
                    failures.append(
                        f'{prop}@{sx:.1f}: horizon diff={diff:g} (lapack={use_lapack})'
                    )

    print(
        f'{Path(folder).name}: properties={len(ref_props)} '
        f'times={times_checked} layer-arrays={layers_checked} '
        f'failures={len(failures)}'
    )
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folders', nargs='+', help='dataset folders with .xlsx files')
    args = parser.parse_args()

    total = 0
    for folder in args.folders:
        with tempfile.TemporaryDirectory(prefix='basin-parity-') as workdir:
            failures = compare_folder(folder, workdir)
        for failure in failures:
            print('  FAIL:', failure)
        total += len(failures)

    if total:
        print(f'FAILED: {total} difference(s)')
        return 1

    print('OK: 1:1 with reference')
    return 0


if __name__ == '__main__':
    sys.exit(main())
