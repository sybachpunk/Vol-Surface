"""Tests for Heston COS pricing vs QuantLib, analytic gradients, and SABR limits/diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import QuantLib as ql

from volsurf.bs import bs_price
from volsurf.iv import implied_volatility
from volsurf.models.heston_cf import HestonParams, heston_integrated_variance_limit
from volsurf.models.heston_cos import heston_cos_price
from volsurf.models.heston_grad import heston_cos_iv_and_grad, heston_cos_price_and_grad
from volsurf.models.sabr import SABRParams, check_sabr_butterfly_arbitrage, sabr_implied_vol


def _quantlib_heston_prices(
    spot: float,
    strikes: np.ndarray,
    days: int,
    r: float,
    q: float,
    params: HestonParams,
    is_call: bool,
) -> tuple[np.ndarray, float]:
    today = ql.Date(14, 6, 2024)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    mat_date = today + days
    t_exact = dc.yearFraction(today, mat_date)
    r_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    q_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc))
    spot_h = ql.QuoteHandle(ql.SimpleQuote(spot))
    proc = ql.HestonProcess(r_ts, q_ts, spot_h, params.v0, params.kappa, params.theta, params.xi, params.rho)
    engine = ql.AnalyticHestonEngine(ql.HestonModel(proc), 192)
    out = []
    for k in strikes:
        opt = ql.VanillaOption(
            ql.PlainVanillaPayoff(ql.Option.Call if is_call else ql.Option.Put, float(k)),
            ql.EuropeanExercise(mat_date),
        )
        opt.setPricingEngine(engine)
        out.append(opt.NPV())
    return np.array(out, dtype=np.float64), float(t_exact)


@pytest.mark.parametrize(
    "params,days",
    [
        (HestonParams(2.0, 0.04, 0.80, -0.85, 0.035), 7),     # short maturity, Feller violated
        (HestonParams(1.8, 0.04, 0.90, -0.90, 0.050), 365),   # 1y strong neg rho, Feller violated
        (HestonParams(1.2, 0.05, 0.70, -0.88, 0.040), 1825),  # 5y long maturity, strong neg rho
        (HestonParams(3.0, 0.06, 1.50, -0.75, 0.080), 730),   # 2y high xi
        (HestonParams(4.0, 0.05, 0.40, -0.60, 0.040), 365),   # Feller satisfied
    ],
)
def test_heston_cos_matches_quantlib_stress_grid(params: HestonParams, days: int) -> None:
    spot, r, q = 500.0, 0.045, 0.013
    strikes = np.array([350.0, 425.0, 475.0, 500.0, 525.0, 575.0, 650.0])
    for is_call in (True, False):
        ql_prices, t_exact = _quantlib_heston_prices(spot, strikes, days, r, q, params, is_call)
        d = float(np.exp(-r * t_exact))
        f = float(spot * np.exp((r - q) * t_exact))
        cos_prices = heston_cos_price(f, strikes, t_exact, d, params, is_call)
        np.testing.assert_allclose(cos_prices, ql_prices, atol=1e-6)


def test_heston_put_call_parity_monotonicity_convexity() -> None:
    params = HestonParams(2.2, 0.045, 0.75, -0.78, 0.035)
    f, d, t = 540.0, 0.96, 0.75
    strikes = np.linspace(400.0, 680.0, 29)
    calls = heston_cos_price(f, strikes, t, d, params, True)
    puts = heston_cos_price(f, strikes, t, d, params, False)

    np.testing.assert_allclose(calls - puts, d * (f - strikes), atol=1e-10)
    assert np.all(np.diff(calls) <= 1e-9)
    assert np.all(np.diff(calls, n=2) >= -1e-9)
    assert np.all(np.diff(puts) >= -1e-9)
    assert np.all(np.diff(puts, n=2) >= -1e-9)


@pytest.mark.parametrize("v0,theta", [(0.04, 0.04), (0.02, 0.06), (0.09, 0.03)])
def test_heston_reduces_to_bs_as_xi_goes_to_zero(v0: float, theta: float) -> None:
    params = HestonParams(kappa=1.8, theta=theta, xi=1e-8, rho=-0.7, v0=v0)
    f, d, t = 500.0, 0.96, 1.25
    strikes = np.array([400.0, 450.0, 500.0, 550.0, 600.0])
    eff_vol = float(np.sqrt(heston_integrated_variance_limit(params, t)))
    for is_call in (True, False):
        h_prices = heston_cos_price(f, strikes, t, d, params, is_call)
        bs_prices = bs_price(f, strikes, t, d, eff_vol, is_call)
        np.testing.assert_allclose(h_prices, bs_prices, atol=1e-7)


def test_heston_analytic_gradient_matches_central_finite_differences() -> None:
    params = HestonParams(2.1, 0.045, 0.75, -0.78, 0.038)
    f, d, t = 580.0, 0.96, 0.75
    strikes = np.array([460.0, 520.0, 560.0, 580.0, 600.0, 640.0, 700.0])
    is_call = strikes >= f

    _p, p_grad = heston_cos_price_and_grad(f, strikes, t, d, params, is_call, n_terms=1024, truncation_l=18.0)
    _p2, _ivs, iv_grad = heston_cos_iv_and_grad(f, strikes, t, d, params, is_call, n_terms=1024, truncation_l=18.0)

    eps = np.array([1e-5, 1e-6, 1e-5, 1e-5, 1e-6])
    arr = params.as_array()
    for j in range(5):
        ap = arr.copy()
        ap[j] += eps[j]
        am = arr.copy()
        am[j] -= eps[j]
        pp = heston_cos_price(f, strikes, t, d, HestonParams.from_array(ap), is_call, n_terms=1024, truncation_l=18.0)
        pm = heston_cos_price(f, strikes, t, d, HestonParams.from_array(am), is_call, n_terms=1024, truncation_l=18.0)
        fd_p = (pp - pm) / (2.0 * eps[j])
        rel_p = np.max(np.abs(p_grad[:, j] - fd_p) / np.maximum(np.abs(fd_p), 1e-6))
        assert rel_p < 1e-7, f"Price grad mismatch for param {j}: rel_err={rel_p:.3e}"

        iv_p = implied_volatility(pp, f, strikes, t, d, is_call)
        iv_m = implied_volatility(pm, f, strikes, t, d, is_call)
        fd_iv = (iv_p - iv_m) / (2.0 * eps[j])
        rel_iv = np.max(np.abs(iv_grad[:, j] - fd_iv) / np.maximum(np.abs(fd_iv), 1e-6))
        assert rel_iv < 1e-7, f"IV grad mismatch for param {j}: rel_err={rel_iv:.3e}"


def test_sabr_atm_continuity_and_bs_limit() -> None:
    f, t = 540.0, 0.5
    p = SABRParams(alpha=4.2, beta=0.5, rho=-0.65, nu=0.8)
    strikes = np.array([f * (1.0 - 1e-6), f * (1.0 - 1e-9), f, f * (1.0 + 1e-9), f * (1.0 + 1e-6)])
    vols = sabr_implied_vol(f, strikes, t, p)
    assert np.all(np.isfinite(vols))
    assert np.ptp(vols) < 1e-5

    # SABR with beta = 1 and nu -> 0 reduces to flat Black-Scholes sigma = alpha.
    p_bs = SABRParams(alpha=0.23, beta=1.0, rho=-0.5, nu=1e-9)
    k_grid = np.linspace(400.0, 700.0, 15)
    np.testing.assert_allclose(sabr_implied_vol(f, k_grid, t, p_bs), 0.23, atol=1e-8)


def test_sabr_butterfly_diagnostic() -> None:
    f, t, d = 100.0, 1.0, 0.96
    # Calm smile has positive density everywhere.
    calm = SABRParams(alpha=0.20, beta=1.0, rho=-0.3, nu=0.25)
    _min_d, n_neg, has_arb = check_sabr_butterfly_arbitrage(f, t, d, calm, 70.0, 130.0)
    assert not has_arb and n_neg == 0

    # Extreme Hagan 2002 regime (long maturity + very high nu + beta=0) triggers negative density.
    extreme = SABRParams(alpha=20.0, beta=0.0, rho=-0.85, nu=2.5)
    min_d_ext, n_neg_ext, has_arb_ext = check_sabr_butterfly_arbitrage(f, 5.0, 0.82, extreme, 10.0, 200.0)
    assert has_arb_ext and n_neg_ext > 0 and min_d_ext < 0.0
