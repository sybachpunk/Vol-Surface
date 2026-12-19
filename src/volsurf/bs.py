"""Vectorized Black-Scholes pricing and Greeks in forward-discount parameterization."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def norm_pdf(x: ArrayLike) -> NDArray[np.float64]:
    """Standard normal probability density function."""
    arr = np.asarray(x, dtype=np.float64)
    return _INV_SQRT_2PI * np.exp(-0.5 * arr * arr)


def bs_intrinsic(
    forward: ArrayLike,
    strike: ArrayLike,
    discount: ArrayLike,
    is_call: ArrayLike,
) -> NDArray[np.float64]:
    """Discounted intrinsic value under forward parameterization."""
    f, k, d, call = np.broadcast_arrays(
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(discount, dtype=np.float64),
        np.asarray(is_call, dtype=bool),
    )
    sign = np.where(call, 1.0, -1.0)
    return d * np.maximum(sign * (f - k), 0.0)


def bs_price(
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount: ArrayLike,
    vol: ArrayLike,
    is_call: ArrayLike,
) -> NDArray[np.float64]:
    """Vectorized European Black-Scholes option price in forward form.

    Parameters
    ----------
    forward : array-like
        Forward price F(T).
    strike : array-like
        Strike price K.
    maturity : array-like
        Time to expiry T in years.
    discount : array-like
        Discount factor D(T) = exp(-r * T).
    vol : array-like
        Annualized volatility sigma >= 0.
    is_call : array-like of bool
        True for calls, False for puts.
    """
    f, k, t, d, s, call = np.broadcast_arrays(
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(maturity, dtype=np.float64),
        np.asarray(discount, dtype=np.float64),
        np.asarray(vol, dtype=np.float64),
        np.asarray(is_call, dtype=bool),
    )
    std = s * np.sqrt(np.maximum(t, 0.0))
    intrinsic = bs_intrinsic(f, k, d, call)

    positive = (std > 1e-15) & (f > 0.0) & (k > 0.0)
    safe_std = np.where(positive, std, 1.0)
    safe_ratio = np.where(positive, f / k, 1.0)

    log_fk = np.log(safe_ratio)
    d1 = (log_fk + 0.5 * safe_std * safe_std) / safe_std
    d2 = d1 - safe_std

    call_price = d * (f * ndtr(d1) - k * ndtr(d2))
    put_price = d * (k * ndtr(-d2) - f * ndtr(-d1))
    model_price = np.where(call, call_price, put_price)
    return np.where(positive, np.maximum(model_price, intrinsic), intrinsic)


def bs_vega(
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount: ArrayLike,
    vol: ArrayLike,
) -> NDArray[np.float64]:
    """Vectorized Black-Scholes vega (dPrice / dvol) in forward form."""
    f, k, t, d, s = np.broadcast_arrays(
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(maturity, dtype=np.float64),
        np.asarray(discount, dtype=np.float64),
        np.asarray(vol, dtype=np.float64),
    )
    sqrt_t = np.sqrt(np.maximum(t, 0.0))
    std = s * sqrt_t
    positive = (std > 1e-15) & (f > 0.0) & (k > 0.0)
    safe_std = np.where(positive, std, 1.0)
    safe_ratio = np.where(positive, f / k, 1.0)
    d1 = (np.log(safe_ratio) + 0.5 * safe_std * safe_std) / safe_std
    vega = d * f * sqrt_t * norm_pdf(d1)
    return np.where(positive, vega, 0.0)


def bs_price_vega_volga(
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount: ArrayLike,
    vol: ArrayLike,
    is_call: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute Black-Scholes price, vega, and volga together in one pass."""
    f, k, t, d, s, call = np.broadcast_arrays(
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(maturity, dtype=np.float64),
        np.asarray(discount, dtype=np.float64),
        np.asarray(vol, dtype=np.float64),
        np.asarray(is_call, dtype=bool),
    )
    sqrt_t = np.sqrt(np.maximum(t, 0.0))
    std = s * sqrt_t
    intrinsic = bs_intrinsic(f, k, d, call)

    positive = (std > 1e-15) & (f > 0.0) & (k > 0.0)
    safe_std = np.where(positive, std, 1.0)
    safe_s = np.where(positive, s, 1.0)
    safe_ratio = np.where(positive, f / k, 1.0)

    d1 = (np.log(safe_ratio) + 0.5 * safe_std * safe_std) / safe_std
    d2 = d1 - safe_std

    call_price = d * (f * ndtr(d1) - k * ndtr(d2))
    put_price = d * (k * ndtr(-d2) - f * ndtr(-d1))
    price = np.where(positive, np.where(call, call_price, put_price), intrinsic)

    vega = np.where(positive, d * f * sqrt_t * norm_pdf(d1), 0.0)
    volga = np.where(positive, vega * d1 * d2 / safe_s, 0.0)
    return price, vega, volga
