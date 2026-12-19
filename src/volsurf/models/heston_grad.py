"""Analytic Heston characteristic-function and COS price/IV gradients (Cui et al. 2017)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volsurf.bs import bs_vega
from volsurf.iv import implied_volatility
from volsurf.models.heston_cf import HestonParams
from volsurf.models.heston_cos import CosGrid, build_cos_grid, cos_truncation_bounds


def heston_cf_and_grad(
    u: ArrayLike,
    maturity: float,
    params: HestonParams,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Compute Heston CF phi(u) and its 5 analytic partial derivatives simultaneously.

    Returns
    -------
    phi : ndarray, shape (N,)
        Characteristic function values E[exp(i * u * ln(S_T / F_T))].
    dphi : ndarray, shape (N, 5)
        Partial derivatives w.r.t. (kappa, theta, xi, rho, v0).
    """
    u_arr = np.asarray(u, dtype=np.complex128)
    t = float(maturity)
    n = u_arr.size

    if t <= 0.0:
        return np.ones(n, dtype=np.complex128), np.zeros((n, 5), dtype=np.complex128)

    kappa = params.kappa
    theta = params.theta
    xi = params.xi
    rho = params.rho
    v0 = params.v0

    xi2 = xi * xi
    iu = 1j * u_arr
    u_poly = iu + u_arr * u_arr
    beta_u = kappa - rho * xi * iu
    d = np.sqrt(beta_u * beta_u + xi2 * u_poly)
    d = np.where(np.real(d) < 0.0, -d, d)

    b_minus = beta_u - d
    b_plus = beta_u + d
    g = b_minus / b_plus
    e_d = np.exp(-d * t)

    a_term = 1.0 - g * e_d
    b_term = 1.0 - g
    l_term = b_minus * t - 2.0 * np.log(a_term / b_term)
    r_term = (1.0 - e_d) / a_term

    c_term = (kappa * theta / xi2) * l_term
    d_term = (b_minus / xi2) * r_term
    phi = np.exp(c_term + d_term * v0)

    dphi = np.empty((n, 5), dtype=np.complex128)

    # dpsi / d(v0) = D,  dpsi / d(theta) = (kappa / xi^2) * L
    dphi[:, 4] = phi * d_term
    dphi[:, 1] = phi * (kappa / xi2) * l_term

    # Shared helper for p in {kappa (0), xi (2), rho (3)}.
    inv_b_plus2 = 1.0 / (b_plus * b_plus)
    inv_a = 1.0 / a_term
    inv_a2 = inv_a * inv_a
    inv_b = 1.0 / b_term
    one_minus_ed = 1.0 - e_d

    def _dpsi_chain(beta_p: np.ndarray | complex, d_p: np.ndarray, idx: int) -> None:
        b_minus_p = beta_p - d_p
        g_p = 2.0 * (d * beta_p - beta_u * d_p) * inv_b_plus2
        a_p = e_d * (t * g * d_p - g_p)
        b_p = -g_p
        l_p = b_minus_p * t - 2.0 * (a_p * inv_a - b_p * inv_b)
        r_p = (t * d_p * e_d * a_term - one_minus_ed * a_p) * inv_a2

        dc = (kappa * theta / xi2) * l_p
        dd = (b_minus_p * r_term + b_minus * r_p) / xi2
        if idx == 0:  # kappa
            dc = dc + (theta / xi2) * l_term
        elif idx == 2:  # xi
            dc = dc - (2.0 / xi) * c_term
            dd = dd - (2.0 / xi) * d_term
        dphi[:, idx] = phi * (dc + dd * v0)

    # kappa
    d_kappa = beta_u / d
    _dpsi_chain(1.0, d_kappa, 0)

    # xi
    beta_xi = -rho * iu
    d_xi = (beta_u * beta_xi + xi * u_poly) / d
    _dpsi_chain(beta_xi, d_xi, 2)

    # rho
    beta_rho = -xi * iu
    d_rho = (beta_u * beta_rho) / d
    _dpsi_chain(beta_rho, d_rho, 3)

    # At u = 0, phi(0) == 1 identically, so all partial derivatives are strictly zero.
    zero_u = np.abs(u_arr) < 1e-15
    if np.any(zero_u):
        dphi[zero_u, :] = 0.0

    return phi, dphi


def heston_cos_price_and_grad(
    forward: float,
    strikes: ArrayLike,
    maturity: float,
    discount: float,
    params: HestonParams,
    is_call: ArrayLike,
    n_terms: int = 512,
    truncation_l: float = 16.0,
    max_n_terms: int = 2048,
    grid: CosGrid | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute COS option prices and exact 5-parameter price Jacobian in one vectorized pass.

    With a fixed grid (see heston_cos_price) the Jacobian is the exact derivative of the
    priced values, because the interval [a, b] no longer moves with the parameters.

    Returns
    -------
    prices : ndarray, shape (M,)
        Option prices for each strike.
    grad : ndarray, shape (M, 5)
        dPrice / d(kappa, theta, xi, rho, v0). Identical for calls and puts because
        put-call parity offset D(T) * (F - K) is parameter-independent.
    """
    k_1d = np.atleast_1d(np.asarray(strikes, dtype=np.float64))
    call_1d = np.broadcast_to(np.asarray(is_call, dtype=bool), k_1d.shape)

    f = float(forward)
    t = float(maturity)
    d = float(discount)

    if grid is None:
        x = np.log(f / k_1d)
        a, b = cos_truncation_bounds(t, params, x, truncation_l=truncation_l)
        grid = build_cos_grid(x, a, b, n_terms, max_n_terms)
    elif grid.phase.shape[0] != k_1d.size:
        raise ValueError(
            f"CosGrid was built for {grid.phase.shape[0]} strikes, but got {k_1d.size} strikes."
        )

    phi, dphi = heston_cf_and_grad(grid.u, t, params)
    vk = grid.vk

    # Stack [phi, dphi_0..4] -> shape (N, 6) for one BLAS matrix multiply against phase (M, N).
    rhs = np.empty((grid.n_terms, 6), dtype=np.complex128)
    rhs[:, 0] = phi * vk
    rhs[:, 1:] = dphi * vk[:, None]

    proj = np.real(grid.phase @ rhs)  # (M, 6)
    scale = (d * k_1d)[:, None]

    put_prices = scale[:, 0] * proj[:, 0]
    put_prices = np.maximum(put_prices, d * np.maximum(k_1d - f, 0.0))
    call_prices = np.maximum(put_prices + d * (f - k_1d), d * np.maximum(f - k_1d, 0.0))
    prices = np.where(call_1d, call_prices, put_prices)

    grad = scale * proj[:, 1:]
    return prices, grad


def heston_cos_iv_and_grad(
    forward: float,
    strikes: ArrayLike,
    maturity: float,
    discount: float,
    params: HestonParams,
    is_call: ArrayLike,
    n_terms: int = 512,
    truncation_l: float = 16.0,
    vega_floor: float = 1e-4,
    max_n_terms: int = 2048,
    grid: CosGrid | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute Heston implied volatilities and analytic IV Jacobian via BS vega chain rule.

    Uses the implicit function theorem:
        d(IV) / d(theta_j) = (dPrice / d(theta_j)) / Vega_BS(IV)

    Returns (prices, ivs, iv_grad).
    """
    k_1d = np.atleast_1d(np.asarray(strikes, dtype=np.float64))
    call_1d = np.broadcast_to(np.asarray(is_call, dtype=bool), k_1d.shape)

    prices, price_grad = heston_cos_price_and_grad(
        forward=forward,
        strikes=k_1d,
        maturity=maturity,
        discount=discount,
        params=params,
        is_call=call_1d,
        n_terms=n_terms,
        truncation_l=truncation_l,
        max_n_terms=max_n_terms,
        grid=grid,
    )
    ivs = implied_volatility(prices, forward, k_1d, maturity, discount, call_1d)
    safe_iv = np.where(np.isfinite(ivs), ivs, 0.20)
    vega = bs_vega(forward, k_1d, maturity, discount, safe_iv)
    safe_vega = np.maximum(vega, vega_floor)
    iv_grad = price_grad / safe_vega[:, None]
    iv_grad = np.where(np.isfinite(ivs)[:, None], iv_grad, 0.0)
    return prices, ivs, iv_grad
