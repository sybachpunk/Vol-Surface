"""Heston characteristic function in Albrecher et al. stable form and 1993 benchmark form."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class HestonParams:
    """Five-parameter Heston stochastic volatility specification."""

    kappa: float  # mean-reversion speed
    theta: float  # long-run variance
    xi: float     # volatility of volatility
    rho: float    # correlation between asset and variance Brownian motions
    v0: float     # initial variance

    @property
    def feller_lhs(self) -> float:
        return 2.0 * self.kappa * self.theta

    @property
    def feller_rhs(self) -> float:
        return self.xi * self.xi

    @property
    def feller_ratio(self) -> float:
        return self.feller_lhs / max(self.feller_rhs, 1e-18)

    @property
    def feller_satisfied(self) -> bool:
        return self.feller_lhs > self.feller_rhs

    def as_array(self) -> NDArray[np.float64]:
        return np.array([self.kappa, self.theta, self.xi, self.rho, self.v0], dtype=np.float64)

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "kappa": float(self.kappa),
            "theta": float(self.theta),
            "xi": float(self.xi),
            "rho": float(self.rho),
            "v0": float(self.v0),
            "feller_ratio": float(self.feller_ratio),
            "feller_satisfied": bool(self.feller_satisfied),
        }

    @classmethod
    def from_array(cls, arr: ArrayLike) -> "HestonParams":
        v = np.asarray(arr, dtype=np.float64)
        return cls(kappa=float(v[0]), theta=float(v[1]), xi=float(v[2]), rho=float(v[3]), v0=float(v[4]))


def heston_integrated_variance_limit(params: HestonParams, maturity: float) -> float:
    """Exact deterministic integrated average variance as xi -> 0."""
    kappa_t = params.kappa * maturity
    if abs(kappa_t) < 1e-8:
        factor = 1.0 - 0.5 * kappa_t + (kappa_t * kappa_t) / 6.0
    else:
        factor = (1.0 - np.exp(-kappa_t)) / kappa_t
    return float(params.theta + (params.v0 - params.theta) * factor)


def heston_cf(
    u: ArrayLike,
    maturity: float,
    params: HestonParams,
) -> NDArray[np.complex128]:
    """Characteristic function E[exp(i * u * ln(S_T / F_T))] using Albrecher et al. (2007).

    Avoids the principal-logarithm branch-cut discontinuity ("The Little Heston Trap")
    by expressing all exponentials with decaying exp(-d * T).
    """
    u_arr = np.asarray(u, dtype=np.complex128)
    t = float(maturity)
    if t <= 0.0:
        return np.ones_like(u_arr, dtype=np.complex128)

    kappa = params.kappa
    theta = params.theta
    xi = params.xi
    rho = params.rho
    v0 = params.v0

    # Exact deterministic-variance limit as xi -> 0 to prevent 0/0 cancellation.
    if xi < 1e-7:
        avg_var = heston_integrated_variance_limit(params, t)
        return np.exp(-0.5 * (u_arr * u_arr + 1j * u_arr) * avg_var * t)

    xi2 = xi * xi
    iu = 1j * u_arr
    beta_u = kappa - rho * xi * iu
    d = np.sqrt(beta_u * beta_u + xi2 * (iu + u_arr * u_arr))

    # Enforce Re(d) >= 0 so exp(-d * T) never grows.
    d = np.where(np.real(d) < 0.0, -d, d)

    b_minus_d = beta_u - d
    b_plus_d = beta_u + d
    g = b_minus_d / b_plus_d
    exp_neg_dt = np.exp(-d * t)

    one_minus_g_exp = 1.0 - g * exp_neg_dt
    one_minus_g = 1.0 - g

    c_term = (kappa * theta / xi2) * (b_minus_d * t - 2.0 * np.log(one_minus_g_exp / one_minus_g))
    d_term = (b_minus_d / xi2) * ((1.0 - exp_neg_dt) / one_minus_g_exp)
    return np.exp(c_term + d_term * v0)


def heston_cf_1993_unstable(
    u: ArrayLike,
    maturity: float,
    params: HestonParams,
) -> NDArray[np.complex128]:
    """Original Heston (1993) branch-cut formulation kept strictly for trap benchmarks."""
    u_arr = np.asarray(u, dtype=np.complex128)
    t = float(maturity)
    if t <= 0.0:
        return np.ones_like(u_arr, dtype=np.complex128)

    kappa = params.kappa
    theta = params.theta
    xi = params.xi
    rho = params.rho
    v0 = params.v0

    if xi < 1e-7:
        avg_var = heston_integrated_variance_limit(params, t)
        return np.exp(-0.5 * (u_arr * u_arr + 1j * u_arr) * avg_var * t)

    xi2 = xi * xi
    iu = 1j * u_arr
    beta_u = kappa - rho * xi * iu
    d = np.sqrt(beta_u * beta_u + xi2 * (iu + u_arr * u_arr))
    b_plus_d = beta_u + d
    b_minus_d = beta_u - d

    zero_u = np.abs(u_arr) < 1e-15
    safe_b_minus = np.where(zero_u, 1.0 + 0j, b_minus_d)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g_orig = b_plus_d / safe_b_minus
        exp_pos_dt = np.exp(d * t)
        c_term = (kappa * theta / xi2) * (
            b_plus_d * t - 2.0 * np.log((1.0 - g_orig * exp_pos_dt) / (1.0 - g_orig))
        )
        d_term = (b_plus_d / xi2) * ((1.0 - exp_pos_dt) / (1.0 - g_orig * exp_pos_dt))
        out = np.exp(c_term + d_term * v0)
    return np.where(zero_u, 1.0 + 0j, out)


def heston_cumulants(maturity: float, params: HestonParams) -> tuple[float, float]:
    """First and second cumulants c1, c2 of Y_T = ln(S_T / F_T) (Fang and Oosterlee 2008)."""
    t = float(maturity)
    kappa = max(params.kappa, 1e-4)
    theta = params.theta
    xi = params.xi
    rho = params.rho
    v0 = params.v0

    exp_kt = np.exp(-kappa * t)
    one_minus_exp = 1.0 - exp_kt

    c1 = (one_minus_exp / (2.0 * kappa)) * (theta - v0) - 0.5 * theta * t

    term1 = xi * t * kappa * exp_kt * (v0 - theta) * (8.0 * kappa * rho - 4.0 * xi)
    term2 = kappa * rho * xi * one_minus_exp * (16.0 * theta - 8.0 * v0)
    term3 = 2.0 * theta * kappa * t * (-4.0 * kappa * rho * xi + xi * xi + 4.0 * kappa * kappa)
    term4 = xi * xi * ((theta - 2.0 * v0) * np.exp(-2.0 * kappa * t) + theta * (6.0 * exp_kt - 7.0) + 2.0 * v0)
    term5 = 8.0 * kappa * kappa * (v0 - theta) * one_minus_exp
    c2 = (term1 + term2 + term3 + term4 + term5) / (8.0 * kappa**3)

    # Guard against numerical noise at extreme tiny kappa or extreme xi.
    bs_var_floor = max(v0, theta, 0.04) * t
    c2_safe = float(max(abs(c2), bs_var_floor))
    return float(c1), c2_safe
