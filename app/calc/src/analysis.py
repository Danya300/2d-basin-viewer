import json
import os
import re

import duckdb
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from python_calamine import CalamineWorkbook

X_COL = 'X'
TIME_COL = 'Time_Ma'
Z_TOP_COL = 'Z_Top [m]'
Z_BOT_COL = 'Z_Bot [m]'
Z_AVER_COL = 'Z_Aver [m]'

REQUIRED = {X_COL, TIME_COL, Z_TOP_COL, Z_BOT_COL, Z_AVER_COL}

DATA_FRAME = None
DATA_TABLE = None
SUMMARY = {}
_CONNECTION = None
_POLARS_CONTEXT = None

_POLARS_SCHEMA = {
    'prop': pl.Utf8,
    'layer': pl.Utf8,
    'unit': pl.Utf8,
    'x': pl.Float64,
    'time': pl.Float64,
    'z_top': pl.Float64,
    'z_bot': pl.Float64,
    'v_top': pl.Float64,
    'v_bot': pl.Float64,
    'v_avg': pl.Float64,
}


def _parquet_path():
    return os.path.join('/work', 'dataset.parquet')


def _header_text(value):
    return '' if value is None else str(value).strip()


def _to_float(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(',', '.')
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _find_col(headers, prefix):
    for index, name in enumerate(headers):
        if name.startswith(prefix) and '[' in name:
            return index
    return None


def _unit_from_col(name):
    if name is None or '[' not in name:
        return ''
    return name.split('[', 1)[1].rstrip(']')


def _sheet_matches_schema(headers):
    names = set(headers)
    if not REQUIRED.issubset(names):
        return False
    return (
        _find_col(headers, 'Top') is not None
        and _find_col(headers, 'Bot') is not None
        and _find_col(headers, 'Aver') is not None
    )


def _read_workbook(path):
    workbook = CalamineWorkbook.from_path(path)
    return {
        str(name): workbook.get_sheet_by_name(name).to_python()
        for name in workbook.sheet_names
    }


def _layer_frame(prop, layer_name, rows):
    if not rows:
        return None, ''

    headers = [_header_text(value) for value in rows[0]]
    if not _sheet_matches_schema(headers):
        return None, ''

    try:
        x_index = headers.index(X_COL)
        time_index = headers.index(TIME_COL)
        z_top_index = headers.index(Z_TOP_COL)
        z_bot_index = headers.index(Z_BOT_COL)
    except ValueError:
        return None, ''

    top_index = _find_col(headers, 'Top')
    bot_index = _find_col(headers, 'Bot')
    aver_index = _find_col(headers, 'Aver')
    if top_index is None or bot_index is None or aver_index is None:
        return None, ''

    unit = _unit_from_col(headers[aver_index])

    columns = {
        'x': [],
        'time': [],
        'z_top': [],
        'z_bot': [],
        'v_top': [],
        'v_bot': [],
        'v_avg': [],
    }

    for row in rows[1:]:
        if not row or all(value is None or str(value).strip() == '' for value in row):
            continue

        def cell(index):
            return row[index] if index < len(row) else None

        x = _to_float(cell(x_index))
        time = _to_float(cell(time_index))
        if x is None or time is None or not np.isfinite(x) or not np.isfinite(time):
            continue

        z_top = _to_float(cell(z_top_index))
        z_bot = _to_float(cell(z_bot_index))
        v_top = _to_float(cell(top_index))
        v_bot = _to_float(cell(bot_index))
        v_avg = _to_float(cell(aver_index))

        columns['x'].append(x)
        columns['time'].append(time)
        columns['z_top'].append(np.nan if z_top is None else z_top)
        columns['z_bot'].append(np.nan if z_bot is None else z_bot)
        columns['v_top'].append(np.nan if v_top is None else v_top)
        columns['v_bot'].append(np.nan if v_bot is None else v_bot)
        columns['v_avg'].append(np.nan if v_avg is None else v_avg)

    if not columns['x']:
        return None, ''

    count = len(columns['x'])
    frame = pl.DataFrame(columns)
    frame = frame.with_columns(
        [
            pl.lit(str(prop)).alias('prop'),
            pl.lit(str(layer_name)).alias('layer'),
            pl.lit(unit).alias('unit'),
        ]
    )
    frame = frame.select(list(_POLARS_SCHEMA.keys())).sort('x')

    return frame, unit


def _build_table(manifest):
    frames = []
    properties = []
    units = {}
    skipped = []

    for item in manifest:
        orig = str(item.get('orig', ''))
        safe = str(item.get('safe', ''))
        path = os.path.join('/work', safe)
        prop = os.path.splitext(orig)[0]

        try:
            sheets = _read_workbook(path)
        except Exception as exc:
            skipped.append({'name': orig, 'reason': str(exc)})
            continue

        layers = []
        unit = ''
        valid = True

        for sheet_name, rows in sheets.items():
            frame, sheet_unit = _layer_frame(prop, str(sheet_name), rows)
            if frame is None:
                valid = False
                break
            layers.append(frame)
            if not unit:
                unit = sheet_unit

        if not valid or not layers:
            skipped.append({'name': orig, 'reason': 'schema mismatch'})
            continue

        properties.append(prop)
        units[prop] = unit
        frames.extend(layers)

    table = (
        pl.concat(frames, how='vertical')
        if frames
        else pl.DataFrame(schema=_POLARS_SCHEMA)
    )

    metadata = {
        'properties': properties,
        'units': units,
        'skipped': skipped,
    }

    return table, metadata


def _reset_connection(frame):
    global DATA_FRAME, DATA_TABLE, _CONNECTION, _POLARS_CONTEXT

    DATA_FRAME = frame
    DATA_TABLE = frame.to_arrow()

    if _CONNECTION is None:
        _CONNECTION = duckdb.connect()
    else:
        try:
            _CONNECTION.unregister('dataset')
        except Exception:
            pass

    _CONNECTION.register('dataset', DATA_TABLE)

    _POLARS_CONTEXT = pl.SQLContext()
    _POLARS_CONTEXT.register('dataset', frame.lazy())

    parquet_path = _parquet_path()
    try:
        if os.path.exists(parquet_path):
            _POLARS_CONTEXT.register('parquet', pl.scan_parquet(parquet_path))
        else:
            _POLARS_CONTEXT.register('parquet', frame.lazy())
    except Exception:
        _POLARS_CONTEXT.register('parquet', frame.lazy())


def _finite_min_max(series):
    values = series.drop_nulls()
    values = values.filter(values.is_finite())
    if values.len() == 0:
        return None, None
    return float(values.min()), float(values.max())


def _compute_summary(properties, units, skipped):
    times_by_prop = {}
    ranges = {}

    for prop in properties:
        subset = DATA_FRAME.filter(pl.col('prop') == prop)

        times = (
            subset.get_column('time')
            .drop_nulls()
            .unique()
            .sort(descending=True)
            .to_list()
        )
        times_by_prop[prop] = [float(value) for value in times]

        zt_min, zt_max = _finite_min_max(subset.get_column('z_top'))
        zb_min, zb_max = _finite_min_max(subset.get_column('z_bot'))
        v_min, v_max = _finite_min_max(subset.get_column('v_avg'))

        z_lows = [value for value in (zt_min, zb_min) if value is not None]
        z_highs = [value for value in (zt_max, zb_max) if value is not None]

        z_min = min(z_lows) if z_lows else 0.0
        z_max = max(z_highs) if z_highs else 1.0
        v_min = v_min if v_min is not None else 0.0
        v_max = v_max if v_max is not None else 1.0

        if not np.isfinite(z_min) or not np.isfinite(z_max):
            z_min, z_max = 0.0, 1.0
        if not np.isfinite(v_min) or not np.isfinite(v_max):
            v_min, v_max = 0.0, 1.0

        margin = (z_max - z_min) * 0.03

        ranges[prop] = {
            'zMin': float(z_min - margin),
            'zMax': float(z_max + margin),
            'vMin': float(v_min),
            'vMax': float(v_max),
        }

    return {
        'properties': properties,
        'units': units,
        'times': times_by_prop,
        'ranges': ranges,
        'skipped': skipped,
    }


def _configure(frame, metadata=None):
    global SUMMARY

    metadata = metadata or {}

    _reset_connection(frame)

    properties = list(metadata.get('properties', []))
    units = dict(metadata.get('units', {}))
    skipped = list(metadata.get('skipped', []))

    if not properties:
        properties = [
            str(value)
            for value in frame.get_column('prop').unique(maintain_order=True).to_list()
            if value is not None
        ]

    if not units:
        for prop, unit in frame.group_by('prop').agg(pl.col('unit').first()).rows():
            if prop is not None:
                units[str(prop)] = unit or ''

    SUMMARY = _compute_summary(properties, units, skipped)
    return SUMMARY


def parse_xlsx(manifest_json):
    manifest = json.loads(manifest_json)
    frame, metadata = _build_table(manifest)

    path = _parquet_path()
    table = frame.to_arrow()
    try:
        pq.write_table(table, path, compression='snappy')
    except Exception:
        pq.write_table(table, path, compression='none')

    return _configure(frame, metadata)


def load_parquet(args_json=None):
    path = _parquet_path()

    if args_json:
        try:
            args = json.loads(args_json)
            path = args.get('path', path)
        except Exception:
            pass

    return _configure(pl.read_parquet(path))


def _layer_sort_key(name):
    nums = re.findall(r'\d+', str(name))
    if not nums:
        return (0,)
    return tuple(int(v) for v in nums)


def request_active(args_json):
    args = json.loads(args_json)
    prop = args.get('prop', '')
    time = float(args.get('time', 0.0))

    subset = DATA_FRAME.filter(
        (pl.col('prop') == prop)
        & ((pl.col('time') - time).abs() <= 1e-9)
    ).sort(['layer', 'x'])

    out = []
    for layer in subset.get_column('layer').unique(maintain_order=True).to_list():
        group = subset.filter(pl.col('layer') == layer)

        def values(column):
            return [
                float('nan') if value is None else float(value)
                for value in group.get_column(column).to_list()
            ]

        out.append(
            {
                'name': str(layer),
                'x': values('x'),
                'zTop': values('z_top'),
                'zBot': values('z_bot'),
                'vTop': values('v_top'),
                'vBot': values('v_bot'),
                'vAver': values('v_avg'),
            }
        )

    ranges = SUMMARY.get('ranges', {}).get(
        prop, {'zMin': 0.0, 'zMax': 1.0, 'vMin': 0.0, 'vMax': 1.0}
    )
    unit = SUMMARY.get('units', {}).get(prop, '')

    return {
        'prop': prop,
        'time': time,
        'unit': unit,
        'ranges': ranges,
        'layers': out,
    }


def request_query(args_json=None):
    """Execute a read-only DuckDB or Polars SQL query over the dataset."""
    if _CONNECTION is None:
        return {
            'columns': [],
            'rows': [],
            'rowCount': 0,
            'truncated': False,
            'error': 'Данные ещё не загружены',
        }

    try:
        args = json.loads(args_json or '{}')
    except Exception:
        args = {}

    sql = str(args.get('sql', '')).strip()
    engine = str(args.get('engine', 'duckdb')).lower()
    limit = int(args.get('limit', 200))
    limit = max(1, min(limit, 1000))

    if not sql:
        return {
            'columns': [],
            'rows': [],
            'rowCount': 0,
            'truncated': False,
            'error': 'Пустой SQL-запрос',
        }

    if engine not in ('duckdb', 'polars'):
        return {
            'columns': [],
            'rows': [],
            'rowCount': 0,
            'truncated': False,
            'error': 'Неизвестный движок запросов',
        }

    head = sql.split(None, 1)[0].lower()

    if engine == 'polars':
        if head not in ('select', 'with'):
            return {
                'columns': [],
                'rows': [],
                'rowCount': 0,
                'truncated': False,
                'error': 'Polars SQL поддерживает SELECT / WITH',
            }
    else:
        allowed = ('select', 'with', 'describe', 'show', 'pragma', 'explain')
        if head not in allowed:
            return {
                'columns': [],
                'rows': [],
                'rowCount': 0,
                'truncated': False,
                'error': 'Разрешены SELECT / WITH / DESCRIBE / SHOW / PRAGMA / EXPLAIN',
            }

    def convert(value):
        if value is None:
            return None
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bool):
            return value
        if isinstance(value, float):
            return value if np.isfinite(value) else None
        if isinstance(value, (int, str)):
            return value
        return str(value)

    try:
        if engine == 'polars':
            if _POLARS_CONTEXT is None:
                raise RuntimeError('Polars SQL context не инициализирован')
            result = _POLARS_CONTEXT.execute(sql, eager=True)
            columns = list(result.columns)
            fetched = result.head(limit).rows()
            rows = [[convert(value) for value in row] for row in fetched]
            return {
                'columns': columns,
                'rows': rows,
                'rowCount': len(rows),
                'truncated': result.height > limit,
            }

        cursor = _CONNECTION.execute(sql)
        columns = [item[0] for item in cursor.description] if cursor.description else []
        fetched = cursor.fetchmany(limit)
        rows = [[convert(value) for value in row] for row in fetched]
        return {
            'columns': columns,
            'rows': rows,
            'rowCount': len(rows),
            'truncated': len(rows) >= limit,
        }
    except Exception as exc:
        return {
            'columns': [],
            'rows': [],
            'rowCount': 0,
            'truncated': False,
            'error': str(exc),
        }


def _sample_at_x(xs, z_top, z_bot, v_top, v_bot, value):
    if xs.size == 0:
        return None

    if value < float(xs[0]) or value > float(xs[-1]):
        return None

    idx = int(np.searchsorted(xs, value, side='right') - 1)
    idx = max(0, min(idx, xs.size - 1))

    nearest = idx
    if idx + 1 < xs.size and value - float(xs[idx]) > float(xs[idx + 1]) - value:
        nearest = idx + 1

    return {
        'zTop': float(z_top[nearest]),
        'zBot': float(z_bot[nearest]),
        'vTop': float(v_top[nearest]),
        'vBot': float(v_bot[nearest]),
    }


def _lapack_smooth(t_known, series, t_query, window=2, degree=1):
    known_t = np.asarray(t_known, dtype=float)
    values = [np.asarray(item, dtype=float) for item in series]
    query = np.asarray(t_query, dtype=float)

    mask = np.isfinite(known_t)
    for value in values:
        mask &= np.isfinite(value)

    known_t = known_t[mask]
    values = [value[mask] for value in values]

    results = [np.full(query.shape, np.nan, dtype=float) for _ in values]

    if known_t.size == 0:
        return results

    order = np.argsort(known_t)
    known_t = known_t[order]
    values = [value[order] for value in values]

    if known_t.size == 1:
        return [np.full(query.shape, float(value[0]), dtype=float) for value in values]

    try:
        from scipy.linalg import lapack
    except Exception:
        return [np.interp(query, known_t, value) for value in values]

    for k in range(query.size):
        target = float(query[k])

        right = int(np.searchsorted(known_t, target))
        lo = max(0, right - window // 2)
        hi = min(known_t.size, lo + window)
        lo = max(0, hi - window)

        local_t = known_t[lo:hi]

        if local_t.size < 2:
            for index, value in enumerate(values):
                results[index][k] = float(value[-1])
            continue

        deg = min(degree, local_t.size - 1)
        center = float(local_t.mean())
        scale = max(float(local_t[-1] - local_t[0]), 1e-12)

        a = np.vander((local_t - center) / scale, N=deg + 1, increasing=True)
        b = np.column_stack([value[lo:hi] for value in values])

        solved = False

        try:
            solution = lapack.dgelsd(np.asfortranarray(a), np.asfortranarray(b))
            coef = np.asarray(solution[0], dtype=float)

            if coef.ndim == 1:
                coef = coef.reshape(-1, 1)

            if coef.shape[0] >= deg + 1:
                coef = coef[:deg + 1, :]
                q = np.vander(
                    np.array([(target - center) / scale]),
                    N=deg + 1,
                    increasing=True,
                )
                fitted = (q @ coef).ravel()

                if fitted.size == len(values) and np.all(np.isfinite(fitted)):
                    for index in range(len(values)):
                        results[index][k] = float(fitted[index])
                    solved = True
        except Exception:
            pass

        if not solved:
            for index, value in enumerate(values):
                results[index][k] = float(np.interp(target, local_t, value[lo:hi]))

    return results


def _empty_burial(prop, x, ranges, unit):
    return {
        'prop': prop,
        'x': x,
        'unit': unit,
        'title': f'{prop} — Burial Plot при X = {x:.0f} m',
        'ages': [],
        'depths': [],
        'field': b'',
        'nAge': 0,
        'nDepth': 0,
        'vMin': ranges['vMin'],
        'vMax': ranges['vMax'],
        'horizons': [],
    }


def run_forward_model(_args_json=None):
    """Solve the forward model on the files in /work and return the two xlsx files."""
    import base64

    import basin_solver

    data = basin_solver.BasinData('/work')
    solver = basin_solver.BasinForwardSolver(data, use_2d=True)
    temperature = solver.solve_temperature()
    vitrinite = basin_solver.BasinMaturitySolver(solver).solve(temperature)

    files = []
    for name, results, unit in (
        ('Temperature_calc.xlsx', temperature, 'Celsius'),
        ('Sweeney_Burnham_1990_EASY_Ro_calc.xlsx', vitrinite, '%Ro'),
    ):
        sheets = {}
        for layer in data.layers:
            rows = [
                [
                    X_COL,
                    TIME_COL,
                    Z_TOP_COL,
                    Z_BOT_COL,
                    Z_AVER_COL,
                    f'Top [{unit}]',
                    f'Bot [{unit}]',
                    f'Aver [{unit}]',
                ]
            ]
            frame = data._depth[layer]
            for time in sorted(frame[TIME_COL].unique()):
                values = results[float(time)][layer]
                subset = frame[frame[TIME_COL] == time]
                xs = subset[X_COL].to_numpy()
                z_top = subset[Z_TOP_COL].to_numpy()
                z_bot = subset[Z_BOT_COL].to_numpy()
                for index, x_value in enumerate(xs):
                    rows.append(
                        [
                            float(x_value),
                            float(time),
                            float(z_top[index]),
                            float(z_bot[index]),
                            0.5 * (float(z_top[index]) + float(z_bot[index])),
                            float(values['Top'][index]),
                            float(values['Bot'][index]),
                            float(values['Aver'][index]),
                        ]
                    )
            sheets[layer] = rows

        payload = _xlsx_bytes(sheets)
        files.append(
            {'name': name, 'bytes': base64.b64encode(payload).decode('ascii')}
        )

    return {'files': files}


def _xlsx_bytes(sheets):
    import io
    import zipfile
    from xml.sax.saxutils import escape

    def cell(value):
        if isinstance(value, (int, float)) and np.isfinite(value):
            return f'<c t="n"><v>{value!r}</v></c>'
        return f'<c t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'

    names = list(sheets)
    parts, rels, overrides = [], [], []

    for index, name in enumerate(names, start=1):
        body = ''.join(
            '<row>' + ''.join(cell(value) for value in row) + '</row>'
            for row in sheets[name]
        )
        parts.append(
            (
                f'xl/worksheets/sheet{index}.xml',
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{body}</sheetData></worksheet>',
            )
        )
        rels.append(
            f'<Relationship Id="rId{index}" Type="http://schemas.openxmlformats.org/'
            'officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{index}.xml"/>'
        )
        overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{index}.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )

    workbook = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
        + ''.join(
            f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>'
            for index, name in enumerate(names, start=1)
        )
        + '</sheets></workbook>'
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            '[Content_Types].xml',
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType='
            '"application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            + ''.join(overrides)
            + '</Types>',
        )
        archive.writestr(
            '_rels/.rels',
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
            '2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        archive.writestr('xl/workbook.xml', workbook)
        archive.writestr(
            'xl/_rels/workbook.xml.rels',
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + ''.join(rels)
            + '</Relationships>',
        )
        for path, xml in parts:
            archive.writestr(path, xml)

    return buffer.getvalue()


def export_workbooks(_args_json=None):
    """One xlsx per property, one sheet per layer, reference column layout."""
    import base64

    if DATA_FRAME is None:
        return {'files': []}

    files = []
    for prop in sorted(DATA_FRAME.get_column('prop').unique().to_list()):
        subset = DATA_FRAME.filter(pl.col('prop') == prop)
        unit = SUMMARY.get('units', {}).get(prop, '')
        sheets = {}

        for layer in sorted(
            subset.get_column('layer').unique().to_list(),
            key=_layer_sort_key,
        ):
            rows = subset.filter(pl.col('layer') == layer).sort(['time', 'x'])
            data = [
                [
                    X_COL,
                    TIME_COL,
                    Z_TOP_COL,
                    Z_BOT_COL,
                    Z_AVER_COL,
                    f'Top [{unit}]',
                    f'Bot [{unit}]',
                    f'Aver [{unit}]',
                ]
            ]
            for record in rows.iter_rows(named=True):
                data.append(
                    [
                        float(record['x']),
                        float(record['time']),
                        float(record['z_top']),
                        float(record['z_bot']),
                        0.5 * (float(record['z_top']) + float(record['z_bot'])),
                        float(record['v_top']),
                        float(record['v_bot']),
                        float(record['v_avg']),
                    ]
                )
            sheets[layer] = data

        payload = _xlsx_bytes(sheets)
        files.append(
            {
                'name': f'{prop}.xlsx',
                'bytes': base64.b64encode(payload).decode('ascii'),
            }
        )

    return {'files': files}


def request_burial(args_json):
    args = json.loads(args_json)

    prop = args.get('prop', '')
    x = float(args.get('x', 0.0))
    use_lapack = bool(args.get('useLapack', True))

    ranges = SUMMARY.get('ranges', {}).get(
        prop, {'zMin': 0.0, 'zMax': 1.0, 'vMin': 0.0, 'vMax': 1.0}
    )
    unit = SUMMARY.get('units', {}).get(prop, '')
    times = sorted(SUMMARY.get('times', {}).get(prop, []))

    layer_names = [
        row[0]
        for row in _CONNECTION.execute(
            """
            SELECT DISTINCT layer
            FROM dataset
            WHERE prop = ?
            ORDER BY layer
            """,
            [prop],
        ).fetchall()
    ]

    tracks = {}
    z_min = np.inf
    z_max = -np.inf

    for layer_name in layer_names:
        rows = _CONNECTION.execute(
            """
            SELECT time, x, z_top, z_bot, v_top, v_bot
            FROM dataset
            WHERE prop = ? AND layer = ?
            ORDER BY time, x
            """,
            [prop, layer_name],
        ).fetchall()

        if not rows:
            continue

        t_all = np.array([row[0] for row in rows], dtype=float)
        x_all = np.array([row[1] for row in rows], dtype=float)
        zt_all = np.array([row[2] for row in rows], dtype=float)
        zb_all = np.array([row[3] for row in rows], dtype=float)
        vt_all = np.array([row[4] for row in rows], dtype=float)
        vb_all = np.array([row[5] for row in rows], dtype=float)

        points = []

        for time in times:
            mask = np.isclose(t_all, float(time), rtol=0.0, atol=1e-9)
            if not np.any(mask):
                continue

            sample = _sample_at_x(
                x_all[mask],
                zt_all[mask],
                zb_all[mask],
                vt_all[mask],
                vb_all[mask],
                x,
            )

            if sample is None:
                continue

            if not np.isfinite(sample['zTop']) or not np.isfinite(sample['zBot']):
                continue

            points.append(
                (
                    float(time),
                    sample['zTop'],
                    sample['zBot'],
                    sample['vTop'],
                    sample['vBot'],
                )
            )
            z_min = min(z_min, sample['zTop'], sample['zBot'])
            z_max = max(z_max, sample['zTop'], sample['zBot'])

        if points:
            points.sort(key=lambda point: point[0])
            tracks[str(layer_name)] = points

    if not tracks or not np.isfinite(z_min) or not np.isfinite(z_max):
        return _empty_burial(prop, x, ranges, unit)

    age_set = set()
    for points in tracks.values():
        for point in points:
            age_set.add(point[0])

    ages = np.array(sorted(age_set), dtype=float)
    age_fine = np.unique(
        np.concatenate([np.arange(ages.min(), ages.max() + 0.5, 1.0), ages])
    )

    n_depth = 300
    depths = np.linspace(float(z_min), float(z_max), n_depth)
    field = np.full((age_fine.size, n_depth), np.nan, dtype=float)
    horizons = []

    for name, points in tracks.items():
        t_pts = np.array([p[0] for p in points], dtype=float)
        zt_pts = np.array([p[1] for p in points], dtype=float)
        zb_pts = np.array([p[2] for p in points], dtype=float)
        vt_pts = np.array([p[3] for p in points], dtype=float)
        vb_pts = np.array([p[4] for p in points], dtype=float)

        query_mask = (age_fine >= t_pts[0]) & (age_fine <= t_pts[-1])
        t_query = age_fine[query_mask]

        if t_query.size == 0:
            continue

        if use_lapack:
            zt_q, zb_q, vt_q, vb_q = _lapack_smooth(
                t_pts, [zt_pts, zb_pts, vt_pts, vb_pts], t_query
            )
        else:
            zt_q = np.interp(t_query, t_pts, zt_pts)
            zb_q = np.interp(t_query, t_pts, zb_pts)
            vt_q = np.interp(t_query, t_pts, vt_pts)
            vb_q = np.interp(t_query, t_pts, vb_pts)

        for i, time in enumerate(t_query):
            row = int(np.searchsorted(age_fine, time))
            if row >= age_fine.size:
                continue

            z0 = float(zt_q[i])
            z1 = float(zb_q[i])
            v0 = float(vt_q[i])
            v1 = float(vb_q[i])

            if not np.isfinite(z0) or not np.isfinite(z1):
                continue

            if z1 < z0:
                z0, z1 = z1, z0
                v0, v1 = v1, v0

            inside = (depths >= z0) & (depths <= z1)
            if not np.any(inside):
                continue

            if z1 > z0:
                frac = (depths[inside] - z0) / (z1 - z0)
                field[row, inside] = v0 + frac * (v1 - v0)
            else:
                field[row, inside] = v0

        t_draw = np.linspace(t_pts[0], t_pts[-1], 200)

        if use_lapack:
            zt_draw, zb_draw = _lapack_smooth(t_pts, [zt_pts, zb_pts], t_draw)
        else:
            zt_draw = np.interp(t_draw, t_pts, zt_pts)
            zb_draw = np.interp(t_draw, t_pts, zb_pts)

        horizons.append(
            {
                'name': str(name),
                't': t_draw.tolist(),
                'zTop': zt_draw.tolist(),
                'zBot': zb_draw.tolist(),
            }
        )

    horizons.sort(key=lambda horizon: _layer_sort_key(horizon['name']))

    return {
        'prop': prop,
        'x': x,
        'unit': unit,
        'title': f'{prop} — Burial Plot при X = {x:.0f} m',
        'ages': age_fine.tolist(),
        'depths': depths.tolist(),
        'field': field.astype('<f4').tobytes(),
        'nAge': int(age_fine.size),
        'nDepth': int(n_depth),
        'vMin': ranges['vMin'],
        'vMax': ranges['vMax'],
        'horizons': horizons,
    }
