"""Vectorized implied volatility solver with bracketed Halley and Brent fallback."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from volsurf.bs import bs_intrinsic, bs_price, bs_price_vega_volga


def implied_volatility(
    price: ArrayLike,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount: ArrayLike,
    is_call: ArrayLike,
    tol: float = 1e-12,
    max_iter: int = 40,
    vol_low: float = 1e-6,
    vol_high: float = 10.0,
) -> NDArray[np.float64]:
    """Invert European Black-Scholes prices to implied volatilities in one vectorized pass.

    Uses safeguarded Halley iterations initialized at the Manaster-Koehler inflection
    point, shrinking a strict [lo, hi] bracket on every step, with a scalar Brent
    fallback for any deep-wing extreme quotes. Quotes violating static arbitrage bounds
    (price <= intrinsic or price >= upper bound) return NaN.
    """
    p, f, k, t, d, call = np.broadcast_arrays(
        np.asarray(price, dtype=np.float64),
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(maturity, dtype=np.float64),
        np.asarray(discount, dtype=np.float64),
        np.asarray(is_call, dtype=bool),
    )
    orig_shape = p.shape
    p_flat = p.ravel()
    f_flat = f.ravel()
    k_flat = k.ravel()
    t_flat = t.ravel()
    d_flat = d.ravel()
    c_flat = call.ravel()

    n = p_flat.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out.reshape(orig_shape)

    intrinsic = bs_intrinsic(f_flat, k_flat, d_flat, c_flat)
    upper_bound = d_flat * np.where(c_flat, f_flat, k_flat)
    valid = (
        np.isfinite(p_flat)
        & np.isfinite(f_flat)
        & np.isfinite(k_flat)
        & np.isfinite(t_flat)
        & np.isfinite(d_flat)
        & (f_flat > 0.0)
        & (k_flat > 0.0)
        & (t_flat > 0.0)
        & (d_flat > 0.0)
        & (p_flat > intrinsic + 1e-15)
        & (p_flat < upper_bound - 1e-15)
    )

    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return out.reshape(orig_shape)

    pv = p_flat[idx]
    fv = f_flat[idx]
    kv = k_flat[idx]
    tv = t_flat[idx]
    dv = d_flat[idx]
    cv = c_flat[idx]

    lo = np.full(idx.size, vol_low, dtype=np.float64)
    hi = np.full(idx.size, vol_high, dtype=np.float64)

    # Ensure upper bracket exceeds target price for extreme short-dated quotes.
    p_hi = bs_price(fv, kv, tv, dv, hi, cv)
    for _ in range(6):
        need_higher = p_hi < pv
        if not np.any(need_higher):
            break
        hi = np.where(need_higher, hi * 2.0, hi)
        p_hi = bs_price(fv, kv, tv, dv, hi, cv)

    # Initialize at the Manaster-Koehler inflection point (vega maximum) or Brenner-Subrahmanyam ATM approx.
    log_fk = np.abs(np.log(fv / kv))
    sigma_mk = np.sqrt(2.0 * log_fk / tv)
    sigma_atm = np.sqrt(2.0 * np.pi / tv) * (pv / (dv * fv))
    sigma = np.where(log_fk > 1e-4, sigma_mk, sigma_atm)
    sigma = np.clip(sigma, lo + 1e-5, hi - 1e-5)

    active = np.ones(idx.size, dtype=bool)
    price_scale = np.maximum(pv, dv * fv * 1e-8)

    for _ in range(max_iter):
        act_idx = np.flatnonzero(active)
        if act_idx.size == 0:
            break

        s_a = sigma[act_idx]
        mp, vega, volga = bs_price_vega_volga(
            fv[act_idx], kv[act_idx], tv[act_idx], dv[act_idx], s_a, cv[act_idx]
        )
        diff = mp - pv[act_idx]

        # Tighten brackets monotonically using Black-Scholes monotonicity in sigma.
        lo_a = np.where(diff < 0.0, np.maximum(lo[act_idx], s_a), lo[act_idx])
        hi_a = np.where(diff > 0.0, np.minimum(hi[act_idx], s_a), hi[act_idx])
        lo[act_idx] = lo_a
        hi[act_idx] = hi_a

        price_tol = np.maximum(tol, 1e-14 * price_scale[act_idx])
        converged = (np.abs(diff) <= price_tol) | (
            (hi_a - lo_a) <= tol * np.maximum(1.0, s_a)
        )
        if np.any(converged):
            active[act_idx[converged]] = False

        rem = ~converged
        if not np.any(rem):
            break

        r_idx = act_idx[rem]
        s_r = s_a[rem]
        diff_r = diff[rem]
        vega_r = vega[rem]
        volga_r = volga[rem]
        lo_r = lo_a[rem]
        hi_r = hi_a[rem]

        # Safeguarded Halley step, falling back to Newton or bisection when outside bracket.
        denom = vega_r - 0.5 * diff_r * volga_r / np.where(vega_r > 1e-18, vega_r, 1.0)
        good_halley = (vega_r > 1e-15) & (np.abs(denom) > 1e-18)
        step = np.where(good_halley, diff_r / np.where(good_halley, denom, 1.0), np.nan)
        cand = s_r - step
        inside = np.isfinite(cand) & (cand > lo_r) & (cand < hi_r)
        sigma[r_idx] = np.where(inside, cand, 0.5 * (lo_r + hi_r))

    # Scalar Brent fallback for any stubborn extreme-wing quotes.
    still_active = np.flatnonzero(active)
    for j in still_active:
        def obj(s: float) -> float:
            return float(bs_price(fv[j], kv[j], tv[j], dv[j], s, cv[j])) - float(pv[j])

        f_lo = obj(float(lo[j]))
        f_hi = obj(float(hi[j]))
        if f_lo * f_hi <= 0.0:
            sigma[j] = brentq(obj, float(lo[j]), float(hi[j]), xtol=tol, rtol=tol, maxiter=100)
        else:
            sigma[j] = np.nan

    out[idx] = sigma
    return out.reshape(orig_shape)


def implied_volatility_scalar_loop(
    price: ArrayLike,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount: ArrayLike,
    is_call: ArrayLike,
    tol: float = 1e-12,
    vol_low: float = 1e-6,
    vol_high: float = 10.0,
) -> NDArray[np.float64]:
    """Baseline scalar Brent root-finder loop for benchmarking against vectorized inversion."""
    p, f, k, t, d, call = np.broadcast_arrays(
        np.asarray(price, dtype=np.float64),
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(maturity, dtype=np.float64),
        np.asarray(discount, dtype=np.float64),
        np.asarray(is_call, dtype=bool),
    )
    p_flat, f_flat, k_flat, t_flat, d_flat, c_flat = (
        p.ravel(),
        f.ravel(),
        k.ravel(),
        t.ravel(),
        d.ravel(),
        call.ravel(),
    )
    out = np.full(p_flat.size, np.nan, dtype=np.float64)
    intrinsic = bs_intrinsic(f_flat, k_flat, d_flat, c_flat)
    upper = d_flat * np.where(c_flat, f_flat, k_flat)

    for i in range(p_flat.size):
        pi = float(p_flat[i])
        if not (intrinsic[i] + 1e-15 < pi < upper[i] - 1e-15) or t_flat[i] <= 0.0:
            continue
        fi, ki, ti, di, ci = float(f_flat[i]), float(k_flat[i]), float(t_flat[i]), float(d_flat[i]), bool(c_flat[i])

        def obj(s: float) -> float:
            return float(bs_price(fi, ki, ti, di, s, ci)) - pi

        lo, hi = vol_low, vol_high
        while obj(hi) < 0.0 and hi < 640.0:
            hi *= 2.0
        if obj(lo) * obj(hi) <= 0.0:
            out[i] = brentq(obj, lo, hi, xtol=tol, rtol=tol, maxiter=100)
    return out.reshape(p.shape)
