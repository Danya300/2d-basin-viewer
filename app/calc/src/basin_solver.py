"""
Численный решатель прямой задачи бассейнового моделирования.

Реализует:
  * нестационарную двумерную задачу теплопереноса на подвижной
    стратиграфической сетке (конечно-объёмная схема, неявный Эйлер);
  * нелинейные теплофизические свойства пород по моделям
    Sekiguchi (1984) и Waples (2004);
  * кинетику созревания витринита EASY%Ro (Sweeney & Burnham, 1990);
  * экспорт результатов в формат эталонных файлов турнира.

Запуск:
    uv run basin_solver.py --data-dir "Данные_для_прямой_задачи/data1"
"""

import argparse
import os
import sys
import time as timer

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from basin_data import BasinData, effective_A, effective_lambda, effective_rho_c

SEC_PER_MA = 1.0e6 * 365.25 * 86400.0
RO_INIT = 0.200003
RO_PRE_200MA_DURATION = 12.5


class BasinForwardSolver:
    """Решатель прямой задачи теплопереноса и зрелости витринита."""

    def __init__(self, data: BasinData, use_2d: bool = True):
        self.data = data
        self.use_2d = use_2d

        self.times_ma = sorted((float(t) for t in data.times), reverse=True)
        self.layers = list(data.layers)
        self.x_grid = self._build_x_grid()
        self.nx = len(self.x_grid)
        self._q_override = None
        self._ts_override = None

        self.mesh = {}
        self._preload_mesh()

    def _build_x_grid(self):
        xs = []
        for lyr in self.layers:
            for t in self.data._layer_times[lyr]:
                x, _, _ = self.data.geometry(lyr, t)
                xs.append(np.asarray(x, dtype=np.float64))
        return np.unique(np.concatenate(xs))

    def _map_x(self, x_raw):
        idx = np.searchsorted(self.x_grid, x_raw)
        idx = np.clip(idx, 0, self.nx - 1)
        left = np.clip(idx - 1, 0, self.nx - 1)
        use_left = np.abs(self.x_grid[left] - x_raw) < np.abs(self.x_grid[idx] - x_raw)
        idx = np.where(use_left, left, idx)
        tol = 1e-6 * np.maximum(1.0, np.abs(x_raw))
        if np.any(np.abs(self.x_grid[idx] - x_raw) > tol):
            bad = int(np.argmax(np.abs(self.x_grid[idx] - x_raw) > tol))
            raise ValueError(f'Узел X={x_raw[bad]!r} не найден в опорной сетке')
        return idx

    def _preload_mesh(self):
        for t in self.times_ma:
            t_dict = {}
            for lyr in self.data.layers_at(t):
                x_raw, z_top, z_bot = self.data.geometry(lyr, t)
                x_raw = np.asarray(x_raw, dtype=np.float64)
                idx = self._map_x(x_raw)
                valid = np.zeros(self.nx, dtype=bool)
                valid[idx] = True

                zt = np.zeros(self.nx, dtype=np.float64)
                zb = np.zeros(self.nx, dtype=np.float64)
                lith = np.zeros(self.nx, dtype=int)
                phi = np.zeros(self.nx, dtype=np.float64)
                zt[idx] = z_top
                zb[idx] = z_bot
                lith[idx] = self.data.lithology(lyr, t)
                phi[idx] = self.data.porosity(lyr, t) / 100.0

                t_dict[lyr] = {
                    'x_raw': x_raw,
                    'idx': idx,
                    'valid': valid,
                    'z_top': zt,
                    'z_bot': zb,
                    'dz': np.maximum(zb - zt, 0.0),
                    'lith': lith,
                    'phi': phi,
                }
            self.mesh[t] = t_dict

    def _props(self, lith_code, phi, T_C):
        lith_code = int(lith_code)
        if lith_code == 0:
            return 0.0, 0.0, 0.0
        lt = self.data.lithotypes[lith_code]
        T_K = np.asarray(T_C) + 273.15
        lam = effective_lambda(T_K, lt['lambda_20'], phi)
        rc = effective_rho_c(T_K, lt['c20_J'], lt['rho_s'], phi)
        A = effective_A(lt['As'], phi) * 1.0e-6
        return lam, rc, A

    def _boundary(self, t):
        if self._ts_override is not None:
            if callable(self._ts_override):
                tsurf = np.asarray(self._ts_override(self.x_grid, t), dtype=np.float64)
            else:
                tsurf = np.asarray(self._ts_override[t], dtype=np.float64)
        else:
            xs, ts = self.data.tsurf(t)
            tsurf = np.interp(self.x_grid, xs, ts)

        if self._q_override is not None:
            if callable(self._q_override):
                qbasal = np.asarray(self._q_override(self.x_grid, t), dtype=np.float64) * 1.0e-3
            else:
                qbasal = np.asarray(self._q_override[t], dtype=np.float64) * 1.0e-3
        else:
            xq, qb = self.data.heat_flow(t)
            qbasal = np.interp(self.x_grid, xq, qb) * 1.0e-3
        return tsurf, qbasal

    def _first_valid(self, t_mesh, active, i):
        for k, lyr in enumerate(active):
            if t_mesh[lyr]['valid'][i]:
                return k
        return len(active) - 1

    def _initial_guess(self, t, active):
        t_mesh = self.mesh[t]
        tsurf, qbasal = self._boundary(t)
        n_layers = len(active)
        T = np.zeros((self.nx, n_layers + 1), dtype=np.float64)

        for i in range(self.nx):
            k_top = self._first_valid(t_mesh, active, i)
            T[i, :k_top + 1] = tsurf[i]

            q_up = np.zeros(n_layers + 1, dtype=np.float64)
            q_up[n_layers] = qbasal[i]
            for k in range(n_layers - 1, k_top - 1, -1):
                lyr = active[k]
                dz = t_mesh[lyr]['dz'][i]
                lam, _, A = self._props(t_mesh[lyr]['lith'][i], t_mesh[lyr]['phi'][i], 40.0)
                q_up[k] = q_up[k + 1] + A * dz

            for k in range(k_top, n_layers):
                lyr = active[k]
                dz = t_mesh[lyr]['dz'][i]
                if dz <= 1e-9:
                    T[i, k + 1] = T[i, k]
                    continue
                t_top = T[i, k]
                t_bot = t_top + q_up[k + 1] * dz / 2.0
                for _ in range(6):
                    lam, _, A = self._props(
                        t_mesh[lyr]['lith'][i], t_mesh[lyr]['phi'][i],
                        0.5 * (t_top + t_bot),
                    )
                    t_bot = t_top + (q_up[k + 1] * dz + 0.5 * A * dz * dz) / lam
                T[i, k + 1] = t_bot
        return T

    def _map_prev(self, prev_res, active, tsurf_prev):
        n_layers = len(active)
        T_prev = np.zeros((self.nx, n_layers + 1), dtype=np.float64)
        for k, lyr in enumerate(active):
            if lyr in prev_res:
                T_prev[:, k] = prev_res[lyr]['Top_full']
            else:
                T_prev[:, k] = tsurf_prev
        last = active[-1]
        if last in prev_res:
            T_prev[:, n_layers] = prev_res[last]['Bot_full']
        else:
            T_prev[:, n_layers] = T_prev[:, n_layers - 1]
        return T_prev

    def _solve_step(self, t, active, T_init, T_prev, dt_sec, max_iter=150, tol=1e-7):
        if self.use_2d:
            return self._solve_2d(t, active, T_init, T_prev, dt_sec, max_iter, tol)
        return self._solve_1d(t, active, T_init, T_prev, dt_sec, max_iter, tol)

    def _solve_1d(self, t, active, T_init, T_prev, dt_sec, max_iter, tol):
        t_mesh = self.mesh[t]
        tsurf, qbasal = self._boundary(t)
        n_layers = len(active)
        T = T_init.copy()

        for i in range(self.nx):
            k_top = self._first_valid(t_mesh, active, i)
            n_loc = n_layers - k_top + 1
            if n_loc <= 1:
                continue

            for _ in range(max_iter):
                T_old = T[i, k_top:].copy()
                mat = np.zeros((n_loc, n_loc), dtype=np.float64)
                rhs = np.zeros(n_loc, dtype=np.float64)

                mat[0, 0] = 1.0
                rhs[0] = tsurf[i]

                for loc in range(1, n_loc):
                    k = k_top + loc
                    row = loc

                    lyr_up = active[k - 1]
                    dz_up = t_mesh[lyr_up]['dz'][i]
                    if dz_up <= 1e-9:
                        cond_eq = 1.0e8
                        mat[row, row] += cond_eq
                        mat[row, row - 1] -= cond_eq
                        if row - 1 > 0:
                            mat[row - 1, row - 1] += cond_eq
                            mat[row - 1, row] -= cond_eq
                    else:
                        t_avg = 0.5 * (T[i, k - 1] + T[i, k])
                        lam_up, rc_up, A_up = self._props(
                            t_mesh[lyr_up]['lith'][i], t_mesh[lyr_up]['phi'][i], t_avg
                        )
                        cond = lam_up / dz_up
                        mat[row, row] += cond
                        mat[row, row - 1] -= cond
                        rhs[row] += 0.5 * A_up * dz_up
                        if dt_sec is not None:
                            cap = 0.5 * rc_up * dz_up / dt_sec
                            mat[row, row] += cap
                            rhs[row] += cap * T_prev[i, k]

                    if k < n_layers:
                        lyr_dn = active[k]
                        dz_dn = t_mesh[lyr_dn]['dz'][i]
                        if dz_dn > 1e-9:
                            t_avg = 0.5 * (T[i, k] + T[i, k + 1])
                            lam_dn, rc_dn, A_dn = self._props(
                                t_mesh[lyr_dn]['lith'][i], t_mesh[lyr_dn]['phi'][i], t_avg
                            )
                            cond = lam_dn / dz_dn
                            mat[row, row] += cond
                            mat[row, row + 1] -= cond
                            rhs[row] += 0.5 * A_dn * dz_dn
                            if dt_sec is not None:
                                cap = 0.5 * rc_dn * dz_dn / dt_sec
                                mat[row, row] += cap
                                rhs[row] += cap * T_prev[i, k]
                    else:
                        rhs[row] += qbasal[i]

                T_new = np.linalg.solve(mat, rhs)
                T_new = 0.7 * T_new + 0.3 * T_old
                T[i, k_top:] = T_new
                T[i, :k_top] = tsurf[i]
                if np.max(np.abs(T_new - T_old)) < tol:
                    break

        return T

    def _solve_2d(self, t, active, T_init, T_prev, dt_sec, max_iter, tol):
        t_mesh = self.mesh[t]
        tsurf, qbasal = self._boundary(t)
        n_layers = len(active)
        n_nodes = n_layers + 1
        T = T_init.copy()

        dx = np.diff(self.x_grid)
        dx_left = np.zeros(self.nx, dtype=np.float64)
        dx_right = np.zeros(self.nx, dtype=np.float64)
        dx_left[1:] = dx
        dx_right[:-1] = dx
        dx_cell = 0.5 * (dx_left + dx_right)

        for _ in range(max_iter):
            T_old = T.copy()
            lam_cell = np.zeros((self.nx, n_layers), dtype=np.float64)
            rc_cell = np.zeros((self.nx, n_layers), dtype=np.float64)
            A_cell = np.zeros((self.nx, n_layers), dtype=np.float64)
            dz_cell = np.zeros((self.nx, n_layers), dtype=np.float64)

            for k, lyr in enumerate(active):
                valid = t_mesh[lyr]['valid']
                dz_cell[:, k] = t_mesh[lyr]['dz']
                for i in range(self.nx):
                    if valid[i] and dz_cell[i, k] > 0.0:
                        t_avg = 0.5 * (T[i, k] + T[i, k + 1])
                        lam_cell[i, k], rc_cell[i, k], A_cell[i, k] = self._props(
                            t_mesh[lyr]['lith'][i], t_mesh[lyr]['phi'][i], t_avg
                        )

            z_node = np.full((self.nx, n_nodes), np.nan, dtype=np.float64)
            for k, lyr in enumerate(active):
                valid = t_mesh[lyr]['valid']
                z_node[valid, k] = np.where(
                    np.isnan(z_node[valid, k]), t_mesh[lyr]['z_top'][valid], z_node[valid, k]
                )
                z_node[valid, k + 1] = t_mesh[lyr]['z_bot'][valid]

            rows, cols, vals = [], [], []
            rhs = np.zeros(self.nx * n_nodes, dtype=np.float64)

            def nid(i, k):
                return i * n_nodes + k

            def add(row, col, val):
                rows.append(row)
                cols.append(col)
                vals.append(val)

            for i in range(self.nx):
                k_top = self._first_valid(t_mesh, active, i)
                w = dx_cell[i]

                for k in range(k_top + 1):
                    add(nid(i, k), nid(i, k), 1.0)
                    rhs[nid(i, k)] = tsurf[i]

                for k in range(k_top + 1, n_nodes):
                    row = nid(i, k)

                    dz_up = dz_cell[i, k - 1] if k > k_top else 0.0
                    if k > k_top and dz_up <= 1e-9:
                        cond_eq = 1.0e8 * w
                        add(row, row, cond_eq)
                        add(row, nid(i, k - 1), -cond_eq)
                        if k - 1 > k_top:
                            add(nid(i, k - 1), nid(i, k - 1), cond_eq)
                            add(nid(i, k - 1), row, -cond_eq)
                    elif k > k_top:
                        cond = w * lam_cell[i, k - 1] / dz_up
                        add(row, row, cond)
                        add(row, nid(i, k - 1), -cond)
                        rhs[row] += w * 0.5 * A_cell[i, k - 1] * dz_up
                        if dt_sec is not None:
                            cap = w * 0.5 * rc_cell[i, k - 1] * dz_up / dt_sec
                            add(row, row, cap)
                            rhs[row] += cap * T_prev[i, k]

                    if k < n_layers:
                        dz_dn = dz_cell[i, k]
                        if dz_dn > 1e-9:
                            cond = w * lam_cell[i, k] / dz_dn
                            add(row, row, cond)
                            add(row, nid(i, k + 1), -cond)
                            rhs[row] += w * 0.5 * A_cell[i, k] * dz_dn
                            if dt_sec is not None:
                                cap = w * 0.5 * rc_cell[i, k] * dz_dn / dt_sec
                                add(row, row, cap)
                                rhs[row] += cap * T_prev[i, k]
                    else:
                        rhs[row] += w * qbasal[i]

                    half_up = 0.5 * dz_cell[i, k - 1] if k > k_top else 0.0
                    half_dn = 0.5 * dz_cell[i, k] if k < n_layers else 0.0
                    h_i = half_up + half_dn
                    if h_i <= 0.0:
                        continue
                    lam_up_i = lam_cell[i, k - 1] if k > k_top else 0.0
                    lam_dn_i = lam_cell[i, k] if k < n_layers else 0.0
                    lam_i = (half_up * lam_up_i + half_dn * lam_dn_i) / h_i

                    for j, dxn in ((i - 1, dx_left[i]), (i + 1, dx_right[i])):
                        if j < 0 or j >= self.nx or dxn <= 0.0:
                            continue
                        k_top_j = self._first_valid(t_mesh, active, j)
                        if k < k_top_j:
                            continue
                        half_up_j = 0.5 * dz_cell[j, k - 1] if k > k_top_j else 0.0
                        half_dn_j = 0.5 * dz_cell[j, k] if k < n_layers else 0.0
                        h_j = half_up_j + half_dn_j
                        if h_j <= 0.0:
                            continue
                        zi = z_node[i, k]
                        zj = z_node[j, k]
                        if not (np.isfinite(zi) and np.isfinite(zj)):
                            continue
                        if abs(zi - zj) > 0.5 * min(h_i, h_j) + 1.0:
                            continue
                        lam_up_j = lam_cell[j, k - 1] if k > k_top_j else 0.0
                        lam_dn_j = lam_cell[j, k] if k < n_layers else 0.0
                        lam_j = (half_up_j * lam_up_j + half_dn_j * lam_dn_j) / h_j
                        lam_h = 2.0 * lam_i * lam_j / max(lam_i + lam_j, 1e-12)
                        cond = 0.5 * (h_i + h_j) * lam_h / dxn
                        add(row, nid(j, k), -cond)
                        add(row, row, cond)

            mat = coo_matrix(
                (vals, (rows, cols)), shape=(self.nx * n_nodes, self.nx * n_nodes)
            ).tocsr()
            T_vec = spsolve(mat, rhs)
            T_new = T_vec.reshape((self.nx, n_nodes))
            T_new = 0.7 * T_new + 0.3 * T_old

            for i in range(self.nx):
                k_top = self._first_valid(t_mesh, active, i)
                T_new[i, :k_top] = tsurf[i]

            T = T_new
            if np.max(np.abs(T - T_old)) < tol:
                break

        return T

    def _store_step(self, t, active, T):
        t_mesh = self.mesh[t]
        step = {}
        for k, lyr in enumerate(active):
            valid = t_mesh[lyr]['valid']
            top = T[:, k].copy()
            bot = T[:, k + 1].copy()
            aver = 0.5 * (top + bot)
            step[lyr] = {
                'Top': top[valid],
                'Bot': bot[valid],
                'Aver': aver[valid],
                'Top_full': top,
                'Bot_full': bot,
                'Aver_full': aver,
            }
        return step

    def solve_temperature(self, q_basal_override=None, t_surf_override=None):
        if q_basal_override is None and self.data._hf is None:
            raise ValueError(
                'В папке нет Heat_Flow_Basal.xlsx: задайте q_basal_override'
            )
        self._q_override = q_basal_override
        self._ts_override = t_surf_override
        temp_results = {}
        prev_t = None
        prev_tsurf = None
        max_iter = 150 if self.use_2d else 30

        try:
            for step_idx, t in enumerate(self.times_ma):
                active = self.data.layers_at(t)
                tsurf, _ = self._boundary(t)
                T_init = self._initial_guess(t, active)

                if step_idx == 0:
                    T = self._solve_step(
                        t, active, T_init, T_init, None, max_iter=max_iter
                    )
                else:
                    T_prev = self._map_prev(temp_results[prev_t], active, prev_tsurf)
                    T = self._solve_step(
                        t, active, T_prev, T_prev, (prev_t - t) * SEC_PER_MA,
                        max_iter=max_iter,
                    )

                temp_results[t] = self._store_step(t, active, T)
                prev_t = t
                prev_tsurf = tsurf
        finally:
            self._q_override = None
            self._ts_override = None

        return temp_results


class BasinMaturitySolver:
    """Интегрирование кинетики EASY%Ro вдоль траекторий материальных частиц."""

    def __init__(self, solver: BasinForwardSolver):
        self.solver = solver
        self.data = solver.data
        ero = self.data.easy_ro
        self.A = float(ero['A'])
        self.E_over_R = ero['E_kcal'] / ero['Rg_kcal']
        self.f = ero['f']
        self.n_react = len(self.f)
        self._xi, self._wi = np.polynomial.legendre.leggauss(16)

    def _integrate(self, I0, T_start, T_end, dt_ma):
        if dt_ma <= 0.0:
            return I0.copy()
        dt_sec = dt_ma * SEC_PER_MA
        s = 0.5 * (self._xi + 1.0)
        w = 0.5 * self._wi
        dI = np.zeros_like(I0)
        for si, wi in zip(s, w):
            T_K = (T_start + si * (T_end - T_start)) + 273.15
            rate = self.A * np.exp(-self.E_over_R[None, :] / T_K[:, None])
            dI += wi * rate * dt_sec
        return I0 + dI

    def _ro(self, I):
        F = np.sum(self.f[None, :] * (1.0 - np.exp(-I)), axis=-1)
        return RO_INIT * np.exp(3.7 * F)

    def solve(self, temp_results):
        solver = self.solver
        data = self.data
        nx = solver.nx
        times = solver.times_ma
        t0 = times[0]
        base = data.layers[-1]

        I_top = {base: np.zeros((nx, self.n_react), dtype=np.float64)}
        T_top_0 = temp_results[t0][base]['Top_full']
        T_bot_0 = temp_results[t0][base]['Bot_full']
        I_base = self._integrate(
            np.zeros((nx, self.n_react), dtype=np.float64),
            T_top_0, T_bot_0, RO_PRE_200MA_DURATION,
        )

        ro_results = {}
        active_0 = data.layers_at(t0)
        ro_results[t0] = self._store_ro(t0, active_0, I_top, I_base)

        for idx in range(1, len(times)):
            t_prev = times[idx - 1]
            t_curr = times[idx]
            dt_ma = t_prev - t_curr
            active_prev = data.layers_at(t_prev)
            active_curr = data.layers_at(t_curr)

            for lyr in active_prev:
                I_top[lyr] = self._integrate(
                    I_top[lyr],
                    temp_results[t_prev][lyr]['Top_full'],
                    temp_results[t_curr][lyr]['Top_full'],
                    dt_ma,
                )
            I_base = self._integrate(
                I_base,
                temp_results[t_prev][base]['Bot_full'],
                temp_results[t_curr][base]['Bot_full'],
                dt_ma,
            )
            for lyr in active_curr:
                if lyr not in I_top:
                    I_top[lyr] = np.zeros((nx, self.n_react), dtype=np.float64)

            ro_results[t_curr] = self._store_ro(t_curr, active_curr, I_top, I_base)

        return ro_results

    def _store_ro(self, t, active, I_top, I_base):
        solver = self.solver
        t_mesh = solver.mesh[t]
        step = {}
        for k, lyr in enumerate(active):
            valid = t_mesh[lyr]['valid']
            top = self._ro(I_top[lyr])
            if k + 1 < len(active):
                bot = self._ro(I_top[active[k + 1]])
            else:
                bot = self._ro(I_base)
            aver = 0.5 * (top + bot)
            step[lyr] = {
                'Top': top[valid],
                'Bot': bot[valid],
                'Aver': aver[valid],
                'Top_full': top,
                'Bot_full': bot,
                'Aver_full': aver,
            }
        return step


class BasinInverseSolver:
    """Калибровка базального теплового потока по скважинным замерам."""

    def __init__(self, solver: BasinForwardSolver):
        self.solver = solver

    @staticmethod
    def load_well_data(path):
        df = pd.read_excel(path)
        wells = []
        for col_idx in range(0, len(df.columns), 2):
            col_d = df.columns[col_idx]
            col_v = df.columns[col_idx + 1]
            name = col_d.split('(')[0].strip()
            x_val = float(col_d.split('(')[1].split('m')[0].strip())
            sub = df[[col_d, col_v]].dropna()
            wells.append({
                'name': name,
                'x': x_val,
                'z': sub[col_d].to_numpy(dtype=np.float64),
                'val': sub[col_v].to_numpy(dtype=np.float64),
            })
        return wells

    def extract_well_profile(self, field, x_well, z_points):
        solver = self.solver
        t_mesh = solver.mesh[0.0]
        x_grid = solver.x_grid
        i_r = int(np.clip(np.searchsorted(x_grid, x_well), 1, len(x_grid) - 1))
        i_l = i_r - 1
        denom = x_grid[i_r] - x_grid[i_l]
        w_r = np.clip((x_well - x_grid[i_l]) / denom if denom > 0 else 0.0, 0.0, 1.0)

        z_prof, v_prof = [], []
        for lyr in self.solver.data.layers_at(0.0):
            if not (t_mesh[lyr]['valid'][i_l] and t_mesh[lyr]['valid'][i_r]):
                continue
            zt = (1.0 - w_r) * t_mesh[lyr]['z_top'][i_l] + w_r * t_mesh[lyr]['z_top'][i_r]
            zb = (1.0 - w_r) * t_mesh[lyr]['z_bot'][i_l] + w_r * t_mesh[lyr]['z_bot'][i_r]
            vt = (1.0 - w_r) * field[lyr]['Top_full'][i_l] + w_r * field[lyr]['Top_full'][i_r]
            vb = (1.0 - w_r) * field[lyr]['Bot_full'][i_l] + w_r * field[lyr]['Bot_full'][i_r]
            z_prof.extend([zt, zb])
            v_prof.extend([vt, vb])

        z_prof = np.asarray(z_prof)
        v_prof = np.asarray(v_prof)
        order = np.argsort(z_prof)
        return np.interp(z_points, z_prof[order], v_prof[order])

    def calibrate_heat_flow(self, wells_ro=None, wells_temp=None, bounds=(30.0, 120.0), x0=None):
        from scipy.optimize import minimize

        if x0 is None:
            x0 = np.array([90.0, 75.0])

        def objective(theta):
            q_200, q_0 = float(theta[0]), float(theta[-1])
            q_func = lambda x, t_ma: q_0 + (q_200 - q_0) * (t_ma / 200.0) * np.ones_like(x)

            t_res = self.solver.solve_temperature(q_basal_override=q_func)
            loss = 0.0
            if wells_temp:
                for w in wells_temp:
                    calc = self.extract_well_profile(t_res[0.0], w['x'], w['z'])
                    loss += np.sum((calc - w['val']) ** 2)
            if wells_ro:
                ro_res = BasinMaturitySolver(self.solver).solve(t_res)
                for w in wells_ro:
                    calc = self.extract_well_profile(ro_res[0.0], w['x'], w['z'])
                    loss += np.sum((calc - w['val']) ** 2)
            return loss

        return minimize(
            objective, np.asarray(x0, dtype=np.float64),
            method='L-BFGS-B',
            bounds=[bounds] * len(x0),
        )


def _write_property_xlsx(data, results, path, column_names):
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for lyr in data.layers:
            df = data._depth[lyr].copy()
            cols = list(df.columns)
            cols[5:8] = column_names
            df.columns = cols
            for t_ma in pd.unique(df[cols[1]]):
                res = results.get(float(t_ma), {}).get(lyr)
                if res is None:
                    continue
                mask = df[cols[1]] == t_ma
                df.loc[mask, column_names[0]] = res['Top']
                df.loc[mask, column_names[1]] = res['Bot']
                df.loc[mask, column_names[2]] = res['Aver']
            df.to_excel(writer, sheet_name=lyr, index=False)


def _compare(data, results, ref_path, column):
    ref = pd.ExcelFile(ref_path)
    diffs, refs, per_layer = [], [], []
    for lyr in data.layers:
        if lyr not in ref.sheet_names:
            continue
        df = pd.read_excel(ref, lyr)
        for t_ma in pd.unique(df['Time_Ma']):
            res = results.get(float(t_ma), {}).get(lyr)
            if res is None:
                continue
            sub = df[df['Time_Ma'] == t_ma]
            calc = np.asarray(res['Aver'])
            obs = np.asarray(sub[column], dtype=np.float64)
            if calc.shape != obs.shape:
                raise ValueError(
                    f'{lyr} t={t_ma}: calc {calc.shape} != ref {obs.shape}'
                )
            diffs.append(calc - obs)
            refs.append(obs)
            per_layer.append((lyr, t_ma, np.max(np.abs(calc - obs))))
    d = np.concatenate(diffs)
    r = np.concatenate(refs)
    return {
        'max_abs': float(np.max(np.abs(d))),
        'rms': float(np.sqrt(np.mean(d * d))),
        'rel_l2': float(np.sqrt(np.sum(d * d) / np.sum(r * r))),
        'per_layer': per_layer,
    }


def _default_data_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(here, 'Данные_для_прямой_задачи', 'data1')
    return candidate if os.path.isdir(candidate) else '.'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--data-dir',
        default=_default_data_dir(),
        help='папка с Depth.xlsx, Lithology.xlsx, Porosity.xlsx, Tsurf.xlsx, Heat_Flow_Basal.xlsx',
    )
    parser.add_argument('--output-dir', default=None, help='куда писать *_calc.xlsx')
    parser.add_argument('--mode', choices=('1d', '2d'), default='2d')
    parser.add_argument('--reference-dir', default=None)
    parser.add_argument('--no-export', action='store_true')
    args = parser.parse_args(argv)

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.output_dir or data_dir)
    os.makedirs(out_dir, exist_ok=True)

    data = BasinData(data_dir)
    print(data)

    t_start = timer.perf_counter()
    solver = BasinForwardSolver(data, use_2d=(args.mode == '2d'))
    temp = solver.solve_temperature()
    ro = BasinMaturitySolver(solver).solve(temp)
    elapsed = timer.perf_counter() - t_start
    print(f'Прямая задача ({args.mode}) решена за {elapsed:.3f} с')

    ref_dir = args.reference_dir
    if ref_dir is None:
        cand = os.path.join(os.path.dirname(src_dir := os.path.dirname(data_dir)), 'Результаты эталона для первого набора данных')
        if os.path.isdir(cand):
            ref_dir = cand

    if ref_dir and os.path.isdir(ref_dir):
        t_ref = os.path.join(ref_dir, 'Temperature.xlsx')
        ro_ref = os.path.join(ref_dir, 'Sweeney_Burnham_1990_EASY_Ro.xlsx')
        if os.path.exists(t_ref):
            stats = _compare(data, temp, t_ref, 'Aver [Celsius]')
            print(
                f"T: max|err|={stats['max_abs']:.4f} °C, "
                f"RMS={stats['rms']:.4f} °C, "
                f"L2={stats['rel_l2'] * 100:.4f}%"
            )
            worst = sorted(stats['per_layer'], key=lambda x: -x[2])[:5]
            for lyr, t_ma, err in worst:
                print(f'   worst T: {lyr:10s} t={t_ma:6.1f}  max|err|={err:.4f}')
        if os.path.exists(ro_ref):
            stats = _compare(data, ro, ro_ref, 'Aver [%Ro]')
            print(
                f"Ro: max|err|={stats['max_abs']:.5f} %Ro, "
                f"RMS={stats['rms']:.5f} %Ro, "
                f"L2={stats['rel_l2'] * 100:.4f}%"
            )
            worst = sorted(stats['per_layer'], key=lambda x: -x[2])[:5]
            for lyr, t_ma, err in worst:
                print(f'   worst Ro: {lyr:10s} t={t_ma:6.1f}  max|err|={err:.5f}')

    if not args.no_export:
        t_path = os.path.join(out_dir, 'Temperature_calc.xlsx')
        ro_path = os.path.join(out_dir, 'Sweeney_Burnham_1990_EASY_Ro_calc.xlsx')
        _write_property_xlsx(data, temp, t_path, ['Top [Celsius]', 'Bot [Celsius]', 'Aver [Celsius]'])
        _write_property_xlsx(data, ro, ro_path, ['Top [%Ro]', 'Bot [%Ro]', 'Aver [%Ro]'])
        print(f'Сохранено: {t_path}')
        print(f'Сохранено: {ro_path}')

    return solver, temp, ro


if __name__ == '__main__':
    main()
