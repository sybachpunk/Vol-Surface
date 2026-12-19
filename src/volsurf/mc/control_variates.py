"""Strictly unbiased control variates: exact Heston discrete geometric Asian CF & COS vanilla."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volsurf.bs import bs_price
from volsurf.models.heston_cf import HestonParams
from volsurf.models.heston_cos import cos_put_payoff_coeffs


def discrete_geometric_asian_bs_price(
    spot: float,
    forward: float,
    strike: float,
    maturity: float,
    discount: float,
    vol: float,
    n_steps: int,
    is_call: bool = True,
) -> float:
    """Exact closed-form discrete-monitoring geometric Asian option price under Black-Scholes."""
    m = float(n_steps)
    carry = float(np.log(forward / spot) / maturity)
    mu_g = (carry - 0.5 * vol * vol) * maturity * (m + 1.0) / (2.0 * m)
    var_g = (vol * vol) * maturity * (m + 1.0) * (2.0 * m + 1.0) / (6.0 * m * m)
    std_g = float(np.sqrt(max(var_g, 0.0)))
    fwd_g = float(spot * np.exp(mu_g + 0.5 * var_g))
    return float(bs_price(fwd_g, strike, 1.0, discount, std_g, is_call=is_call))


def heston_discrete_geom_asian_cf(
    u: ArrayLike,
    maturity: float,
    carry: float,
    n_steps: int,
    params: HestonParams,
) -> NDArray[np.complex128]:
    """Exact characteristic function E[exp(i * u * ln(G / S0))] of discrete Heston geometric average.

    Uses backward Riccati recursion across the M monitoring intervals in the Albrecher et al.
    stable parameterization (Kim and Wee 2014 / affine discrete Asian recursion).
    """
    u_arr = np.asarray(u, dtype=np.complex128)
    dt = float(maturity) / float(n_steps)
    kappa = params.kappa
    theta = params.theta
    xi = params.xi
    rho = params.rho
    v0 = params.v0
    xi2 = xi * xi

    c_acc = np.zeros_like(u_arr, dtype=np.complex128)
    w = np.zeros_like(u_arr, dtype=np.complex128)
    for k in range(n_steps, 0, -1):
        alpha_k = u_arr * (float(n_steps - k + 1) / float(n_steps))
        ia = 1j * alpha_k
        beta = kappa - rho * xi * ia
        d = np.sqrt(beta * beta + xi2 * (alpha_k * alpha_k + ia))
        d = np.where(np.real(d) < 0.0, -d, d)
        r_minus = (beta - d) / xi2
        r_plus = (beta + d) / xi2
        g_k = (w - r_minus) / (w - r_plus)
        e_d = np.exp(-d * dt)
        c_acc = c_acc + ia * carry * dt + kappa * theta * (
            r_minus * dt - (2.0 / xi2) * np.log((1.0 - g_k * e_d) / (1.0 - g_k))
        )
        w = (r_minus - r_plus * g_k * e_d) / (1.0 - g_k * e_d)

    return np.exp(c_acc + w * v0)


def discrete_geometric_asian_heston_price(
    spot: float,
    forward: float,
    strike: float,
    maturity: float,
    discount: float,
    n_steps: int,
    params: HestonParams,
    is_call: bool = True,
    n_terms: int = 256,
) -> float:
    """Exact discrete-monitoring geometric Asian price under Heston via Riccati CF + COS."""
    if params.xi < 1e-3:
        # Smooth deterministic-variance Black-Scholes limit when xi -> 0.
        vol = float(np.sqrt(max(params.v0, 1e-8)))
        return discrete_geometric_asian_bs_price(
            spot=spot,
            forward=forward,
            strike=strike,
            maturity=maturity,
            discount=discount,
            vol=vol,
            n_steps=n_steps,
            is_call=is_call,
        )

    carry = float(np.log(forward / spot) / maturity)
    e_g_over_s0 = float(np.real(heston_discrete_geom_asian_cf(-1j, maturity, carry, n_steps, params)))
    f_g = spot * e_g_over_s0

    x = float(np.log(spot / strike))
    std_est = np.sqrt(max(params.v0, params.theta, 0.04) * maturity / 3.0) * (
        1.0 + 0.5 * params.xi * np.sqrt(maturity)
    )
    half_w = 16.0 * max(std_est, 0.05)
    a = min(0.0, x) - half_w
    b = max(0.0, x) + half_w

    effective_n = max(n_terms, int(np.ceil((b - a) * 64.0)))
    effective_n = min(effective_n, 1024)

    u = np.arange(effective_n, dtype=np.float64) * (np.pi / (b - a))
    phi = heston_discrete_geom_asian_cf(u, maturity, carry, n_steps, params)
    vk = cos_put_payoff_coeffs(a, b, effective_n)
    put_price = float(discount * strike * np.real(np.sum(phi * np.exp(1j * u * (x - a)) * vk)))
    put_price = max(put_price, discount * max(strike - f_g, 0.0))
    if is_call:
        return max(put_price + discount * (f_g - strike), discount * max(f_g - strike, 0.0))
    return put_price


def estimate_control_variate_beta(
    target_payoffs: NDArray[np.float64],
    cv_payoffs: NDArray[np.float64],
) -> float:
    """Estimate optimal control variate coefficient beta = Cov(X, Y) / Var(Y) on a pilot sample."""
    var_y = float(np.var(cv_payoffs, ddof=1))
    if var_y <= 1e-18:
        return 0.0
    cov_xy = float(np.cov(target_payoffs, cv_payoffs, ddof=1)[0, 1])
    return cov_xy / var_y


def apply_control_variate(
    target_payoffs: NDArray[np.float64],
    cv_payoffs: NDArray[np.float64],
    cv_exact: float,
    beta: float,
) -> NDArray[np.float64]:
    """Apply unbiased control variate adjustment X_cv = X - beta * (Y - E[Y])."""
    return target_payoffs - beta * (cv_payoffs - cv_exact)
