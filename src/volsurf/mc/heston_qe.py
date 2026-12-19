"""Numba-accelerated Andersen QE-M Heston path simulator and Euler-truncation baseline."""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from numpy.typing import NDArray

from volsurf.models.heston_cf import HestonParams


@nb.njit(cache=True)
def _norm_cdf_scalar(x: float) -> float:
    return 0.5 * math.erfc(-x * 0.7071067811865475)


@nb.njit(cache=True, inline="always")
def _path_row_and_sign(p: int, n_rows: int) -> tuple[int, int, float]:
    """Map a path index to (path index, draw row, sign): paths past n_rows mirror row p - n_rows.

    Casting to int64 first keeps the arithmetic signed (numba's prange index is unsigned, and
    mixing it with signed ints promotes to float).
    """
    i = np.int64(p)
    if i < n_rows:
        return i, i, 1.0
    return i, i - n_rows, -1.0


@nb.njit(cache=True, parallel=True)
def _simulate_qe_m_kernel(
    spot: float,
    maturity: float,
    carry: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    v0: float,
    z_v: NDArray[np.float64],
    z_s: NDArray[np.float64],
    psi_c: float,
    gamma1: float,
    gamma2: float,
    antithetic: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Simulate Heston paths via Andersen QE-M, one independent path per parallel iteration.

    With antithetic=True, the n_rows rows of (z_v, z_s) drive 2 * n_rows paths: path i < n_rows
    uses row i and path n_rows + i uses its negation (same ordering as stacking [z, -z]).

    Returns per-path arrays of length n_paths:
      s_terminal     : Heston terminal asset price S_T
      s_min          : Heston path minimum min_{k=1..M} S_{t_k} (daily discrete monitoring)
      s_arith_avg    : Heston arithmetic average (1/M) * sum_{k=1..M} S_{t_k}
      s_geom_avg     : Heston geometric average exp((1/M) * sum_{k=1..M} ln S_{t_k})
    """
    n_rows, n_steps = z_v.shape
    n_paths = 2 * n_rows if antithetic else n_rows
    dt = maturity / n_steps
    log_s0 = math.log(spot)

    exp_kdt = math.exp(-kappa * dt)
    one_minus_exp = 1.0 - exp_kdt
    s2_c1 = (xi * xi * exp_kdt / kappa) * one_minus_exp
    s2_c2 = (theta * xi * xi / (2.0 * kappa)) * one_minus_exp * one_minus_exp

    k_rho_over_xi = kappa * rho / xi
    k1 = gamma1 * dt * (k_rho_over_xi - 0.5) - rho / xi
    k2 = gamma2 * dt * (k_rho_over_xi - 0.5) + rho / xi
    k3 = gamma1 * dt * (1.0 - rho * rho)
    k4 = gamma2 * dt * (1.0 - rho * rho)
    k0_fallback = -(rho * kappa * theta / xi) * dt
    a_mgf = k2 + 0.5 * k4
    c_vt = k1 + 0.5 * k3

    s_terminal = np.empty(n_paths, dtype=np.float64)
    s_min = np.empty(n_paths, dtype=np.float64)
    s_arith_avg = np.empty(n_paths, dtype=np.float64)
    s_geom_avg = np.empty(n_paths, dtype=np.float64)

    for p in nb.prange(n_paths):
        i, row, sign = _path_row_and_sign(p, n_rows)
        x = log_s0
        v = v0
        min_s = 1e300
        sum_s = 0.0
        sum_x = 0.0

        for j in range(n_steps):
            zv = sign * z_v[row, j]
            zs = sign * z_s[row, j]

            m = theta + (v - theta) * exp_kdt
            s2 = v * s2_c1 + s2_c2
            psi = s2 / (m * m) if m > 1e-16 else 1e12

            if psi <= psi_c:
                inv_psi = 1.0 / psi
                b2 = 2.0 * inv_psi - 1.0 + math.sqrt(2.0 * inv_psi * max(2.0 * inv_psi - 1.0, 0.0))
                b = math.sqrt(max(b2, 0.0))
                a = m / (1.0 + b2)
                v_next = a * (b + zv) * (b + zv)

                # Andersen QE-M martingale correction for quadratic branch.
                denom_q = 1.0 - 2.0 * a_mgf * a
                if denom_q > 1e-12:
                    k0_star = -(a_mgf * b2 * a) / denom_q + 0.5 * math.log(denom_q) - c_vt * v
                else:
                    k0_star = k0_fallback
            else:
                p_zero = (psi - 1.0) / (psi + 1.0)
                beta_exp = (1.0 - p_zero) / m
                u_v = _norm_cdf_scalar(zv)
                if u_v <= p_zero:
                    v_next = 0.0
                else:
                    ratio = (1.0 - p_zero) / max(1.0 - u_v, 1e-15)
                    v_next = math.log(ratio) / beta_exp

                # Andersen QE-M martingale correction for exponential branch.
                if a_mgf < beta_exp - 1e-12:
                    mgf_e = p_zero + (beta_exp * (1.0 - p_zero)) / (beta_exp - a_mgf)
                    k0_star = -math.log(max(mgf_e, 1e-15)) - c_vt * v
                else:
                    k0_star = k0_fallback

            var_step = k3 * v + k4 * v_next
            x = x + carry * dt + k0_star + k1 * v + k2 * v_next + math.sqrt(max(var_step, 0.0)) * zs
            v = v_next

            s_now = math.exp(x)
            if s_now < min_s:
                min_s = s_now
            sum_s += s_now
            sum_x += x

        s_terminal[i] = math.exp(x)
        s_min[i] = min_s
        s_arith_avg[i] = sum_s / n_steps
        s_geom_avg[i] = math.exp(sum_x / n_steps)

    return s_terminal, s_min, s_arith_avg, s_geom_avg


@nb.njit(cache=True, parallel=True)
def _simulate_euler_truncation_kernel(
    spot: float,
    maturity: float,
    carry: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    v0: float,
    z_v: NDArray[np.float64],
    z_s: NDArray[np.float64],
    antithetic: bool,
) -> NDArray[np.float64]:
    """Full-truncation Euler-Maruyama baseline for QE-M bias comparison (antithetic as in QE-M)."""
    n_rows, n_steps = z_v.shape
    n_paths = 2 * n_rows if antithetic else n_rows
    dt = maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    log_s0 = math.log(spot)
    sqrt_one_minus_rho2 = math.sqrt(max(1.0 - rho * rho, 0.0))

    s_terminal = np.empty(n_paths, dtype=np.float64)
    for p in nb.prange(n_paths):
        i, row, sign = _path_row_and_sign(p, n_rows)
        x = log_s0
        v = v0
        for j in range(n_steps):
            zv = sign * z_v[row, j]
            zs = sign * z_s[row, j]
            v_pos = v if v > 0.0 else 0.0
            sqrt_v = math.sqrt(v_pos)
            z_asset = rho * zv + sqrt_one_minus_rho2 * zs
            x = x + (carry - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * z_asset
            v = v + kappa * (theta - v_pos) * dt + xi * sqrt_v * sqrt_dt * zv
        s_terminal[i] = math.exp(x)
    return s_terminal


def simulate_heston_qe(
    spot: float,
    forward: float,
    maturity: float,
    params: HestonParams,
    z_v: NDArray[np.float64],
    z_s: NDArray[np.float64],
    psi_c: float = 1.5,
    gamma1: float = 0.5,
    gamma2: float = 0.5,
    antithetic: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Run numba-accelerated Andersen QE-M Heston simulation, parallel across paths.

    With antithetic=True, (z_v, z_s) are base draws and 2 * len(z_v) mirrored paths are returned.
    """
    carry = float(math.log(forward / spot) / maturity)
    return _simulate_qe_m_kernel(
        float(spot),
        float(maturity),
        carry,
        float(params.kappa),
        float(params.theta),
        float(params.xi),
        float(params.rho),
        float(params.v0),
        z_v,
        z_s,
        float(psi_c),
        float(gamma1),
        float(gamma2),
        bool(antithetic),
    )


def simulate_heston_euler(
    spot: float,
    forward: float,
    maturity: float,
    params: HestonParams,
    z_v: NDArray[np.float64],
    z_s: NDArray[np.float64],
    antithetic: bool = False,
) -> NDArray[np.float64]:
    """Run numba-accelerated Euler full-truncation simulation (benchmark baseline)."""
    carry = float(math.log(forward / spot) / maturity)
    return _simulate_euler_truncation_kernel(
        float(spot),
        float(maturity),
        carry,
        float(params.kappa),
        float(params.theta),
        float(params.xi),
        float(params.rho),
        float(params.v0),
        z_v,
        z_s,
        bool(antithetic),
    )
