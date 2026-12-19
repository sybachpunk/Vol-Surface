"""Vectorized Heston option pricing via the Fang-Oosterlee (2008) COS method."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volsurf.models.heston_cf import HestonParams, heston_cf, heston_cumulants

# Frequency resolution target: choose N so that u_max = N * pi / (b - a) stays above ~220.
_TERMS_PER_UNIT_WIDTH = 70.0


@dataclass(frozen=True)
class CosGrid:
    """Parameter-free part of a COS expansion for one expiry's strikes.

    Holds the truncation interval [a, b], the frequencies u_k, the put payoff
    coefficients V_k and the (M, N) strike phase matrix exp(i * u_k * (x_m - a)).
    None of these depend on the Heston parameters, so a calibration can build
    the grid once per expiry and reuse it while the parameters move, paying only
    for the characteristic function and one matrix-vector product per evaluation.
    """

    a: float
    b: float
    u: NDArray[np.float64]
    vk: NDArray[np.float64]
    phase: NDArray[np.complex128]

    @property
    def n_terms(self) -> int:
        return int(self.u.size)

    def covers(self, a: float, b: float) -> bool:
        """True when this grid's interval contains [a, b]."""
        return self.a <= a and self.b >= b


def cos_effective_n(a: float, b: float, n_terms: int, max_n_terms: int) -> int:
    """Number of COS terms for interval [a, b]: n_terms doubled in power-of-two tiers
    until u_max = N * pi / (b - a) >= ~220, capped at max_n_terms. Discrete tiers keep N
    constant across small parameter perturbations."""
    min_n = int(np.ceil((b - a) * _TERMS_PER_UNIT_WIDTH))
    effective_n = n_terms
    while effective_n < min_n and effective_n < max_n_terms:
        effective_n *= 2
    return min(effective_n, max_n_terms)


def cos_phase_matrix(x: NDArray[np.float64], a: float, b: float, n_terms: int) -> NDArray[np.complex128]:
    """Strike phase matrix exp(i * u_k * (x_m - a)) of shape (M, N) with u_k = k * pi / (b - a).

    Since u_k is an integer multiple of pi / (b - a), each row is the power sequence
    z_m^k of z_m = exp(i * pi * (x_m - a) / (b - a)). A cumulative product builds it with
    one complex multiply per entry instead of one complex exponential (about 3x faster;
    accumulated rounding stays near 1e-13 for N <= 2048).
    """
    z = np.exp(1j * (np.pi / (b - a)) * (np.asarray(x, dtype=np.float64) - a))
    powers = np.empty((n_terms, z.size), dtype=np.complex128)
    powers[0] = 1.0
    if n_terms > 1:
        powers[1:] = z
    return np.cumprod(powers, axis=0).T


def build_cos_grid(
    x: NDArray[np.float64],
    a: float,
    b: float,
    n_terms: int,
    max_n_terms: int,
) -> CosGrid:
    """Build the reusable COS grid for log-moneyness values x = ln(F / K) on [a, b]."""
    effective_n = cos_effective_n(a, b, n_terms, max_n_terms)
    u = np.arange(effective_n, dtype=np.float64) * (np.pi / (b - a))
    return CosGrid(
        a=float(a),
        b=float(b),
        u=u,
        vk=cos_put_payoff_coeffs(a, b, effective_n),
        phase=cos_phase_matrix(x, a, b, effective_n),
    )


def cos_truncation_bounds(
    maturity: float,
    params: HestonParams,
    log_moneyness_f_over_k: NDArray[np.float64],
    truncation_l: float = 16.0,
) -> tuple[float, float]:
    """Compute cumulant-based COS integration interval [a, b] covering all strikes."""
    c1, c2 = heston_cumulants(maturity, params)
    # Extra margin for heavy left-tail kurtosis/skew when xi is large or Feller is violated.
    vol_of_vol_scale = 1.0 + 0.5 * params.xi * np.sqrt(max(maturity, 1e-4))
    half_width = truncation_l * np.sqrt(c2) * min(vol_of_vol_scale, 2.5)
    x_min = float(np.min(log_moneyness_f_over_k))
    x_max = float(np.max(log_moneyness_f_over_k))
    a = min(0.0, x_min) + c1 - half_width
    b = max(0.0, x_max) + c1 + half_width
    # Guarantee a < 0 < b so put payoff integration over [a, 0] is always valid.
    a = min(a, -0.1)
    b = max(b, 0.1)
    return float(a), float(b)


def cos_put_payoff_coeffs(a: float, b: float, n_terms: int) -> NDArray[np.float64]:
    """Exact cosine-series coefficients V_k for a put payoff on [a, 0]."""
    k = np.arange(n_terms, dtype=np.float64)
    omega = k * np.pi / (b - a)

    # chi_k(a, 0) = integral_a^0 exp(y) cos(omega * (y - a)) dy
    chi = (np.cos(omega * a) - omega * np.sin(omega * a) - np.exp(a)) / (1.0 + omega * omega)

    # psi_k(a, 0) = integral_a^0 cos(omega * (y - a)) dy
    psi = np.empty(n_terms, dtype=np.float64)
    psi[0] = -a
    psi[1:] = -np.sin(omega[1:] * a) / omega[1:]

    vk = (2.0 / (b - a)) * (-chi + psi)
    vk[0] *= 0.5  # Half-weight on k=0 term of cosine expansion
    return vk


def heston_cos_price(
    forward: float,
    strikes: ArrayLike,
    maturity: float,
    discount: float,
    params: HestonParams,
    is_call: ArrayLike,
    n_terms: int = 512,
    truncation_l: float = 16.0,
    cf_func: Callable[[ArrayLike, float, HestonParams], NDArray[np.complex128]] = heston_cf,
    max_n_terms: int = 2048,
    grid: CosGrid | None = None,
) -> NDArray[np.float64]:
    """Price all strikes for a single expiry in one vectorized COS pass.

    Prices puts directly via COS (avoiding exponential payoff precision loss on calls)
    and recovers calls via put-call parity: C(K) = P(K) + D(T) * (F - K).

    When grid is given (built for these strikes with build_cos_grid), its interval, term
    count and phase matrix are used as-is and n_terms, truncation_l and max_n_terms are
    ignored; otherwise the interval adapts to params through the cumulants.
    """
    k_arr = np.asarray(strikes, dtype=np.float64)
    scalar_input = k_arr.ndim == 0
    k_1d = np.atleast_1d(k_arr)
    call_1d = np.broadcast_to(np.asarray(is_call, dtype=bool), k_1d.shape)

    f = float(forward)
    t = float(maturity)
    d = float(discount)

    if t <= 0.0:
        intrinsic = d * np.where(call_1d, np.maximum(f - k_1d, 0.0), np.maximum(k_1d - f, 0.0))
        return float(intrinsic[0]) if scalar_input else intrinsic

    if grid is None:
        x = np.log(f / k_1d)
        a, b = cos_truncation_bounds(t, params, x, truncation_l=truncation_l)
        grid = build_cos_grid(x, a, b, n_terms, max_n_terms)
    elif grid.phase.shape[0] != k_1d.size:
        raise ValueError(
            f"CosGrid was built for {grid.phase.shape[0]} strikes, but got {k_1d.size} strikes."
        )

    # Single matrix-vector multiply prices all strikes simultaneously.
    weighted_phi = cf_func(grid.u, t, params) * grid.vk  # shape (N,)
    put_prices = d * k_1d * np.real(grid.phase @ weighted_phi)
    put_prices = np.maximum(put_prices, d * np.maximum(k_1d - f, 0.0))

    call_prices = put_prices + d * (f - k_1d)
    call_prices = np.maximum(call_prices, d * np.maximum(f - k_1d, 0.0))

    prices = np.where(call_1d, call_prices, put_prices)
    return float(prices[0]) if scalar_input else prices


def heston_cos_price_single_strike_loop(
    forward: float,
    strikes: ArrayLike,
    maturity: float,
    discount: float,
    params: HestonParams,
    is_call: ArrayLike,
    n_terms: int = 512,
    truncation_l: float = 16.0,
) -> NDArray[np.float64]:
    """Naive per-strike COS loop for benchmarking against single-pass batch pricing."""
    k_1d = np.atleast_1d(np.asarray(strikes, dtype=np.float64))
    call_1d = np.broadcast_to(np.asarray(is_call, dtype=bool), k_1d.shape)
    out = np.empty_like(k_1d)
    for i in range(k_1d.size):
        out[i] = heston_cos_price(
            forward=forward,
            strikes=float(k_1d[i]),
            maturity=maturity,
            discount=discount,
            params=params,
            is_call=bool(call_1d[i]),
            n_terms=n_terms,
            truncation_l=truncation_l,
        )
    return out
