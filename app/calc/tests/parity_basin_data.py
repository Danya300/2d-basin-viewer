"""Parity test: Rust `basin.rs` vs Python `basin_data.py` and the etalon workbooks.

Usage:
    python tests/parity_basin_data.py <data_dir> [<data_dir> ...]
    python tests/parity_basin_data.py --etalon "<etalon_dir>" <data_dir> ...

The test compares every geometry array, lithology code, porosity value,
boundary condition, lithotype property, EASY%Ro constant and formula sample.
With --etalon it also compares every non-empty cell of every xlsx in the
reference folder (Temperature.xlsx, Sweeney_Burnham_1990_EASY_Ro.xlsx).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DEFAULT_BIN = ROOT / 'src-tauri' / 'target' / 'debug' / 'examples' / 'basin_dump.exe'
DEFAULT_BASIN_DATA = REPO_ROOT / 'basin_data.py'


def load_python_basin_data(path):
    source = path.read_text(encoding='utf-8')
    source = source.split('# Пример использования')[0]
    namespace = {}
    exec(compile(source, str(path), 'exec'), namespace)
    return namespace


def run_rust(binary, args):
    result = subprocess.run(
        [str(binary), *args],
        capture_output=True,
        text=True,
        encoding='utf-8',
    )
    if result.returncode != 0:
        raise RuntimeError(
            f'Rust dump failed ({result.returncode}): {result.stderr.strip()}'
        )
    return json.loads(result.stdout)


def as_array(values):
    return np.array(
        [np.nan if value is None else value for value in values],
        dtype=float,
    )


class Report:
    def __init__(self):
        self.failures = []
        self.checks = 0

    def fail(self, message):
        self.failures.append(message)

    def close(self, expected, actual, label, atol=1e-12, rtol=0.0):
        self.checks += 1
        if not np.allclose(expected, actual, equal_nan=True, atol=atol, rtol=rtol):
            delta = np.nanmax(np.abs(np.asarray(expected) - np.asarray(actual)))
            self.fail(f'{label}: max_abs_diff={delta:g}')

    def exact(self, expected, actual, label):
        self.checks += 1
        if expected != actual:
            self.fail(f'{label}: {expected!r} != {actual!r}')


def compare_data_dir(report, python, rust, data_dir):
    data_dir = Path(data_dir)
    data = python['BasinData'](str(data_dir))

    report.exact(list(data.layers), rust['layers'], f'{data_dir.name}.layers')
    report.close(np.array(data.times, dtype=float), as_array(rust['times']), f'{data_dir.name}.times')

    rust_layer_times = {name: times for name, times in rust['layer_times']}

    for layer in data.layers:
        python_times = np.array(data._layer_times[layer], dtype=float)
        report.close(
            python_times,
            as_array(rust_layer_times[layer]),
            f'{data_dir.name}/{layer}.times',
        )

    for layer_dump in rust['layers_list']:
        layer = layer_dump['layer']

        for item in layer_dump['geometry']:
            time = item['time']
            gx, gz_top, gz_bot = data.geometry(layer, time)
            label = f'{data_dir.name}/{layer}@{time:g}'

            report.close(gx, as_array(item['geometry']['x']), f'{label}.x')
            report.close(gz_top, as_array(item['geometry']['z_top']), f'{label}.z_top')
            report.close(gz_bot, as_array(item['geometry']['z_bot']), f'{label}.z_bot')

        for item in layer_dump['lithology']:
            time = item['time']
            expected = data.lithology(layer, time)
            report.exact(
                [int(value) for value in expected],
                [int(value) for value in item['values']],
                f'{data_dir.name}/{layer}@{time:g}.lithology',
            )

        for item in layer_dump['porosity']:
            time = item['time']
            report.close(
                data.porosity(layer, time),
                as_array(item['values']),
                f'{data_dir.name}/{layer}@{time:g}.porosity',
            )

    for item in rust['tsurf']:
        time = item['time']
        expected_x, expected_values = data.tsurf(time)
        report.close(expected_x, as_array(item['x']), f'{data_dir.name}.tsurf@{time:g}.x')
        report.close(
            expected_values,
            as_array(item['values']),
            f'{data_dir.name}.tsurf@{time:g}.values',
        )

    for item in rust['heat_flow']:
        time = item['time']
        expected_x, expected_values = data.heat_flow(time)
        report.close(expected_x, as_array(item['x']), f'{data_dir.name}.heat_flow@{time:g}.x')
        report.close(
            expected_values,
            as_array(item['values']),
            f'{data_dir.name}.heat_flow@{time:g}.values',
        )

    rust_lithotypes = {int(item['id']): item for item in rust['lithotypes']}
    report.exact(
        sorted(data.lithotypes),
        sorted(rust_lithotypes),
        f'{data_dir.name}.lithotype_ids',
    )

    for code, expected in data.lithotypes.items():
        actual = rust_lithotypes[code]
        for key in ('name', 'rho_s', 'lambda_20', 'c20_kcal', 'c20_J',
                    'U_ppm', 'Th_ppm', 'K_pct', 'As'):
            if key == 'name':
                report.exact(expected[key], actual[key], f'{data_dir.name}.lithotype[{code}].{key}')
            else:
                report.close(
                    np.array([expected[key]]),
                    np.array([actual[key]]),
                    f'{data_dir.name}.lithotype[{code}].{key}',
                )

    for key, value in data.easy_ro.items():
        if isinstance(value, np.ndarray):
            report.close(value, as_array(rust['easy_ro'][key]), f'{data_dir.name}.easy_ro.{key}')
        else:
            report.close(
                np.array([value]),
                np.array([rust['easy_ro'][key]]),
                f'{data_dir.name}.easy_ro.{key}',
            )

    # Match formulas by lithotype id.
    for item in rust['formulas']:
        code = int(item['id'])
        lt = data.lithotypes[code]
        t_k = item['t_k']
        phi = item['phi']

        expected = {
            'sekiguchi': python['sekiguchi'](t_k, lt['lambda_20']),
            'waples': python['waples'](t_k, lt['c20_J']),
            'lambda': python['effective_lambda'](t_k, lt['lambda_20'], phi),
            'rho_c': python['effective_rho_c'](t_k, lt['c20_J'], lt['rho_s'], phi),
            'a': python['effective_A'](lt['As'], phi),
        }

        for key, value in expected.items():
            report.close(
                np.array([value]),
                np.array([item[key]]),
                f'{data_dir.name}.formula[{code}].{key}',
            )


def normalize_cell(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return ('bool', value)
    if isinstance(value, (int, float)):
        return ('number', float(value))
    return ('text', str(value))


def compare_workbook(report, rust, path):
    workbook = load_workbook(path, data_only=True, read_only=True)
    python_sheets = {}

    for sheet in workbook.worksheets:
        cells = {}
        for row_index, row in enumerate(sheet.iter_rows(values_only=True), start=1):
            for column_index, value in enumerate(row, start=1):
                if value is not None and value != '':
                    cells[(row_index, column_index)] = normalize_cell(value)
        python_sheets[sheet.title] = cells

    rust_sheets = {}

    for sheet in rust['sheets']:
        cells = {}
        for row_index, row in enumerate(sheet['rows'], start=1):
            for column_index, value in enumerate(row, start=1):
                if value is None or value == '':
                    continue
                if isinstance(value, bool):
                    cells[(row_index, column_index)] = ('bool', value)
                elif isinstance(value, (int, float)):
                    cells[(row_index, column_index)] = ('number', float(value))
                else:
                    cells[(row_index, column_index)] = ('text', str(value))
        rust_sheets[sheet['name']] = cells

    report.exact(sorted(python_sheets), sorted(rust_sheets), f'{path.name}.sheets')

    numeric = 0
    for name in sorted(set(python_sheets) & set(rust_sheets)):
        expected = python_sheets[name]
        actual = rust_sheets[name]

        for key in sorted(set(expected) | set(actual)):
            left = expected.get(key)
            right = actual.get(key)

            if left is None or right is None:
                if left != right:
                    report.fail(f'{path.name}/{name}{key}: {left!r} != {right!r}')
                continue

            if left[0] == 'number' and right[0] == 'number':
                numeric += 1
                if not np.isclose(left[1], right[1], rtol=0, atol=1e-12, equal_nan=True):
                    report.fail(f'{path.name}/{name}{key}: {left[1]!r} != {right[1]!r}')
            elif left != right:
                report.fail(f'{path.name}/{name}{key}: {left!r} != {right!r}')

    report.checks += 1
    return numeric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folders', nargs='+', help='input data folders')
    parser.add_argument('--etalon', default=None, help='reference results folder')
    parser.add_argument('--bin', default=str(DEFAULT_BIN), help='basin_dump binary')
    parser.add_argument('--basin-data', default=str(DEFAULT_BASIN_DATA), help='basin_data.py')
    args = parser.parse_args()

    python = load_python_basin_data(Path(args.basin_data))
    report = Report()

    for folder in args.folders:
        rust = run_rust(Path(args.bin), [folder])
        compare_data_dir(report, python, rust, folder)
        print(f'{Path(folder).name}: {report.checks} checks, {len(report.failures)} failures')

    if args.etalon:
        etalon = Path(args.etalon)
        total_cells = 0

        for path in sorted(etalon.glob('*.xlsx')):
            rust = run_rust(Path(args.bin), ['--book', str(path)])
            total_cells += compare_workbook(report, rust, path)
            print(f'{path.name}: {total_cells} numeric cells compared so far')

    for failure in report.failures:
        print('  FAIL:', failure)

    if report.failures:
        print(f'FAILED: {len(report.failures)} difference(s)')
        return 1

    print(f'OK: {report.checks} checks, 1:1')
    return 0


if __name__ == '__main__':
    sys.exit(main())
