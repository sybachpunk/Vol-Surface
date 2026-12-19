"""Hagan (2002) SABR implied volatility approximation, per-expiry fitting, and density checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from volsurf.bs import bs_price


@dataclass(frozen=True)
class SABRParams:
    """Four-parameter SABR specification (alpha, beta, rho, nu)."""

    alpha: float
    beta: float
    rho: float
    nu: float

    def as_dict(self) -> dict[str, float]:
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "rho": float(self.rho),
            "nu": float(self.nu),
        }


@dataclass(frozen=True)
class SABRSliceResult:
    """Calibration result and butterfly-arbitrage diagnostics for one expiry slice."""

    expiry: str
    maturity: float
    forward: float
    discount: float
    params: SABRParams
    n_quotes: int
    median_err_vol_pts: float
    p90_err_vol_pts: float
    rmse_vol_pts: float
    in_spread_pct: float
    min_density: float
    n_negative_density_points: int
    has_butterfly_arbitrage: bool
    bound_hits: list[str]
    success: bool


def sabr_implied_vol(
    forward: float,
    strikes: ArrayLike,
    maturity: float,
    params: SABRParams,
) -> NDArray[np.float64]:
    """Hagan et al. (2002) lognormal implied volatility approximation.

    Handles both exact/near-ATM strikes (|F - K| / F < 1e-7) and near-zero vol-of-vol
    (z -> 0) smoothly via analytic Taylor limits without 0/0 numerical instability.
    """
    k_arr = np.asarray(strikes, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k = np.atleast_1d(k_arr)

    f = float(forward)
    t = float(maturity)
    alpha = float(params.alpha)
    beta = float(params.beta)
    rho = float(params.rho)
    nu = float(params.nu)
    one_minus_beta = 1.0 - beta

    # Exact ATM formula (K == F).
    f_pow = f**one_minus_beta
    atm_correction = (
        ((one_minus_beta**2) / 24.0) * (alpha * alpha) / (f_pow * f_pow)
        + 0.25 * (rho * beta * nu * alpha) / f_pow
        + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
    )
    sigma_atm = (alpha / f_pow) * (1.0 + atm_correction * t)

    # Off-ATM formula evaluated safely away from K == F.
    rel_diff = np.abs(f - k) / f
    is_atm = rel_diff < 1e-7
    k_safe = np.where(is_atm, f * 1.0001, k)

    fk = f * k_safe
    fk_pow = fk ** (0.5 * one_minus_beta)
    log_fk = np.log(f / k_safe)
    log_fk2 = log_fk * log_fk
    log_fk4 = log_fk2 * log_fk2

    denom_factor = (
        1.0
        + ((one_minus_beta**2) / 24.0) * log_fk2
        + ((one_minus_beta**4) / 1920.0) * log_fk4
    )

    z = (nu / alpha) * fk_pow * log_fk
    # Smooth Taylor limit for z / x(z) when |z| is tiny (covers nu -> 0 and K -> F).
    small_z = np.abs(z) < 1e-6
    z_safe = np.where(small_z, 1.0, z)
    sqrt_term = np.sqrt(np.maximum(1.0 - 2.0 * rho * z_safe + z_safe * z_safe, 1e-18))
    x_z = np.log((sqrt_term + z_safe - rho) / (1.0 - rho))
    z_over_xz_exact = z_safe / x_z
    z_over_xz_taylor = 1.0 - 0.5 * rho * z + ((2.0 - 3.0 * rho * rho) / 12.0) * z * z
    z_over_xz = np.where(small_z, z_over_xz_taylor, z_over_xz_exact)

    time_correction = (
        ((one_minus_beta**2) / 24.0) * (alpha * alpha) / (fk**one_minus_beta)
        + 0.25 * (rho * beta * nu * alpha) / fk_pow
        + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
    )
    sigma_off = (alpha / (fk_pow * denom_factor)) * z_over_xz * (1.0 + time_correction * t)

    out = np.where(is_atm, sigma_atm, sigma_off)
    return float(out[0]) if scalar else out


def check_sabr_butterfly_arbitrage(
    forward: float,
    maturity: float,
    discount: float,
    params: SABRParams,
    k_min: float,
    k_max: float,
    n_grid: int = 121,
) -> tuple[float, int, bool]:
    """Evaluate Breeden-Litzenberger implied density across [k_min, k_max]."""
    grid = np.linspace(k_min, k_max, n_grid)
    dk = float(grid[1] - grid[0])
    vols = np.maximum(sabr_implied_vol(forward, grid, maturity, params), 1e-6)
    calls = bs_price(forward, grid, maturity, discount, vols, is_call=True)
    # Second finite difference scaled by 1 / D(T) approximates risk-neutral density p(K).
    density = (calls[2:] - 2.0 * calls[1:-1] + calls[:-2]) / (discount * dk * dk)
    min_density = float(np.min(density))
    n_neg = int(np.sum(density < -1e-8))
    return min_density, n_neg, bool(n_neg > 0)


def fit_sabr_slice(
    expiry: str,
    forward: float,
    discount: float,
    maturity: float,
    strikes: ArrayLike,
    market_ivs: ArrayLike,
    beta: float = 0.5,
    iv_bid: ArrayLike | None = None,
    iv_ask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> SABRSliceResult:
    """Fit Hagan (2002) SABR parameters (alpha, rho, nu) for one expiry with fixed beta."""
    k = np.asarray(strikes, dtype=np.float64)
    mkt_iv = np.asarray(market_ivs, dtype=np.float64)
    w = np.ones_like(mkt_iv) if weights is None else np.asarray(weights, dtype=np.float64)

    # Smart initial guess anchored at ATM implied vol.
    atm_idx = int(np.argmin(np.abs(k - forward)))
    atm_iv = float(mkt_iv[atm_idx])
    alpha0 = float(np.clip(atm_iv * (forward ** (1.0 - beta)), 1e-3, 50.0))

    alpha_hi = max(50.0, 20.0 * alpha0)
    lb = np.array([1e-4, -0.995, 1e-4], dtype=np.float64)
    ub = np.array([alpha_hi, 0.995, 10.0], dtype=np.float64)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = SABRParams(alpha=float(x[0]), beta=beta, rho=float(x[1]), nu=float(x[2]))
        model_iv = sabr_implied_vol(forward, k, maturity, p)
        return w * (model_iv - mkt_iv)

    starts = [
        np.array([alpha0, -0.65, 0.60]),
        np.array([alpha0, -0.30, 1.20]),
        np.array([alpha0 * 0.9, -0.80, 0.35]),
    ]
    best = None
    for x0 in starts:
        x0_clipped = np.clip(x0, lb + 1e-5, ub - 1e-5)
        res = least_squares(residuals, x0_clipped, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12)
        if best is None or res.cost < best.cost:
            best = res

    assert best is not None
    fitted = SABRParams(alpha=float(best.x[0]), beta=beta, rho=float(best.x[1]), nu=float(best.x[2]))
    model_iv = sabr_implied_vol(forward, k, maturity, fitted)
    abs_err_vp = np.abs(model_iv - mkt_iv) * 100.0  # vol points

    if iv_bid is not None and iv_ask is not None:
        ib = np.asarray(iv_bid, dtype=np.float64)
        ia = np.asarray(iv_ask, dtype=np.float64)
        valid_ba = np.isfinite(ib) & np.isfinite(ia) & (ia >= ib)
        if np.any(valid_ba):
            in_ba = (model_iv[valid_ba] >= ib[valid_ba]) & (model_iv[valid_ba] <= ia[valid_ba])
            in_spread_pct = float(100.0 * np.mean(in_ba))
        else:
            in_spread_pct = float("nan")
    else:
        in_spread_pct = float("nan")

    min_dens, n_neg, has_arb = check_sabr_butterfly_arbitrage(
        forward=forward,
        maturity=maturity,
        discount=discount,
        params=fitted,
        k_min=float(np.min(k)),
        k_max=float(np.max(k)),
    )

    bound_hits: list[str] = []
    for name, val, lo_b, hi_b in zip(("alpha", "rho", "nu"), best.x, lb, ub):
        tol_b = 1e-4 * max(1.0, abs(hi_b - lo_b))
        if val <= lo_b + tol_b:
            bound_hits.append(f"{name}_lower")
        elif val >= hi_b - tol_b:
            bound_hits.append(f"{name}_upper")

    return SABRSliceResult(
        expiry=expiry,
        maturity=maturity,
        forward=forward,
        discount=discount,
        params=fitted,
        n_quotes=int(k.size),
        median_err_vol_pts=float(np.median(abs_err_vp)),
        p90_err_vol_pts=float(np.percentile(abs_err_vp, 90)),
        rmse_vol_pts=float(np.sqrt(np.mean(abs_err_vp**2))),
        in_spread_pct=in_spread_pct,
        min_density=min_dens,
        n_negative_density_points=n_neg,
        has_butterfly_arbitrage=has_arb,
        bound_hits=bound_hits,
        success=bool(best.success),
    )


def fit_sabr_surface(
    clean_df: pd.DataFrame,
    beta: float = 0.5,
) -> tuple[list[SABRSliceResult], pd.DataFrame, dict[str, float]]:
    """Fit SABR slice-by-slice across all expiries in a cleaned option surface.

    Beta is fixed (default 0.5, standard equity backbone choice) because beta and rho
    are nearly collinear on a static smile.
    """
    results: list[SABRSliceResult] = []
    all_abs_errs: list[np.ndarray] = []
    in_ba_flags: list[np.ndarray] = []

    for expiry, grp in clean_df.groupby("expiry", sort=True):
        f = float(grp["forward"].iloc[0])
        d = float(grp["discount"].iloc[0])
        t = float(grp["maturity"].iloc[0])
        k = grp["strike"].to_numpy(dtype=np.float64)
        iv = grp["iv"].to_numpy(dtype=np.float64)
        iv_b = grp["iv_bid"].to_numpy(dtype=np.float64) if "iv_bid" in grp.columns else None
        iv_a = grp["iv_ask"].to_numpy(dtype=np.float64) if "iv_ask" in grp.columns else None

        res = fit_sabr_slice(
            expiry=str(expiry),
            forward=f,
            discount=d,
            maturity=t,
            strikes=k,
            market_ivs=iv,
            beta=beta,
            iv_bid=iv_b,
            iv_ask=iv_a,
        )
        results.append(res)
        model_iv = sabr_implied_vol(f, k, t, res.params)
        all_abs_errs.append(np.abs(model_iv - iv) * 100.0)
        if iv_b is not None and iv_a is not None:
            valid = np.isfinite(iv_b) & np.isfinite(iv_a) & (iv_a >= iv_b)
            if np.any(valid):
                in_ba_flags.append((model_iv[valid] >= iv_b[valid]) & (model_iv[valid] <= iv_a[valid]))

    summary_rows = [
        {
            "expiry": r.expiry,
            "maturity": r.maturity,
            "n_quotes": r.n_quotes,
            "alpha": r.params.alpha,
            "beta": r.params.beta,
            "rho": r.params.rho,
            "nu": r.params.nu,
            "median_err_vol_pts": r.median_err_vol_pts,
            "p90_err_vol_pts": r.p90_err_vol_pts,
            "rmse_vol_pts": r.rmse_vol_pts,
            "in_spread_pct": r.in_spread_pct,
            "min_density": r.min_density,
            "has_butterfly_arbitrage": r.has_butterfly_arbitrage,
            "bound_hits": ",".join(r.bound_hits),
        }
        for r in results
    ]
    table = pd.DataFrame(summary_rows).sort_values("maturity").reset_index(drop=True)
    concat_err = np.concatenate(all_abs_errs)
    in_spread_all = float(100.0 * np.mean(np.concatenate(in_ba_flags))) if in_ba_flags else float("nan")
    agg = {
        "beta": float(beta),
        "median_err_vol_pts": float(np.median(concat_err)),
        "p90_err_vol_pts": float(np.percentile(concat_err, 90)),
        "rmse_vol_pts": float(np.sqrt(np.mean(concat_err**2))),
        "in_spread_pct": in_spread_all,
        "n_slices_with_butterfly_arb": int(sum(r.has_butterfly_arbitrage for r in results)),
        "n_slices": int(len(results)),
    }
    return results, table, agg
