"""Tests for calibration recovery, bound-hit warnings, Monte Carlo COS match, and exotic bounds."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from volsurf.bs import bs_vega
from volsurf.calibrate import calibrate_heston
from volsurf.iv import implied_volatility
from volsurf.mc.control_variates import discrete_geometric_asian_heston_price
from volsurf.mc.exotics import ExoticSpecs, price_exotics_mc
from volsurf.mc.heston_qe import simulate_heston_qe
from volsurf.mc.paths import sample_heston_normals
from volsurf.models.heston_cf import HestonParams
from volsurf.models.heston_cos import heston_cos_price


def _build_synthetic_surface(params: HestonParams) -> pd.DataFrame:
    rows = []
    for i, t in enumerate((0.10, 0.25, 0.50, 1.0, 2.0)):
        f = float(500.0 * np.exp(0.03 * t))
        d = float(np.exp(-0.045 * t))
        ks = f * np.exp(np.linspace(-0.25, 0.20, 11))
        ic = ks >= f
        ps = heston_cos_price(f, ks, t, d, params, ic)
        ivs = implied_volatility(ps, f, ks, t, d, ic)
        vegas = bs_vega(f, ks, t, d, ivs)
        for k, c, pr, iv, vg in zip(ks, ic, ps, ivs, vegas):
            rows.append(
                {
                    "expiry": f"SYN_{i}",
                    "maturity": t,
                    "strike": float(k),
                    "forward": f,
                    "discount": d,
                    "option_type": "call" if c else "put",
                    "log_moneyness": float(np.log(k / f)),
                    "mid": float(pr),
                    "bid": float(pr * 0.995),
                    "ask": float(pr * 1.005),
                    "iv": float(iv),
                    "vega": float(vg),
                }
            )
    return pd.DataFrame(rows)


def test_synthetic_calibration_recovery() -> None:
    true_params = HestonParams(kappa=2.2, theta=0.045, xi=0.65, rho=-0.72, v0=0.032)
    syn_df = _build_synthetic_surface(true_params)
    res = calibrate_heston(
        syn_df,
        scheme="vega_weighted",
        use_global=False,
        use_analytic_grad=True,
        x0=np.array([1.2, 0.06, 0.45, -0.50, 0.05]),
        warn_on_issues=True,
    )
    assert res.converged
    assert not res.bound_hits
    assert res.rmse_vol_pts < 1e-3
    np.testing.assert_allclose(res.params.as_array(), true_params.as_array(), atol=1e-4)


def test_calibration_flags_bound_hits_loudly() -> None:
    true_params = HestonParams(kappa=3.5, theta=0.05, xi=0.90, rho=-0.80, v0=0.04)
    syn_df = _build_synthetic_surface(true_params)
    # Artificially cap xi at 0.30 so optimizer is forced onto the upper xi bound.
    tight_ub = np.array([20.0, 1.5, 0.30, 0.995, 1.5], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = calibrate_heston(
            syn_df,
            scheme="vega_weighted",
            use_global=False,
            upper_bounds=tight_ub,
            x0=np.array([2.0, 0.05, 0.20, -0.60, 0.04]),
            warn_on_issues=True,
        )
    assert "xi_upper" in res.bound_hits
    assert any("hit parameter bounds" in str(w.message) for w in caught)


def test_mc_vanilla_matches_cos_within_3_se_and_cv_unbiased() -> None:
    params = HestonParams(kappa=2.5, theta=0.04, xi=0.80, rho=-0.75, v0=0.03)
    spot, f, d = 540.0, 550.0, 0.975
    specs = ExoticSpecs(maturity=0.5, n_steps=126, strike_moneyness=1.0, barrier_spot_ratio=0.85)

    res_plain = price_exotics_mc(spot, f, d, params, specs=specs, mode="plain", n_paths_total=16384, seed=42)
    res_qmc = price_exotics_mc(spot, f, d, params, specs=specs, mode="sobol_bb", n_paths_total=16384, n_replicates=8, seed=42)
    res_cv = price_exotics_mc(spot, f, d, params, specs=specs, mode="sobol_bb_cv", n_paths_total=16384, n_replicates=8, seed=42)

    # Vanilla MC lies within 3 standard errors of COS for both plain and RQMC.
    assert abs(res_plain.vanilla_mc - res_plain.vanilla_cos) <= 3.0 * res_plain.vanilla_se
    assert abs(res_qmc.vanilla_mc - res_qmc.vanilla_cos) <= 3.0 * res_qmc.vanilla_se

    # Exact Heston discrete geometric Asian matches MC within 3 SE.
    exact_g = discrete_geometric_asian_heston_price(spot, f, f, specs.maturity, d, specs.n_steps, params)
    assert abs(res_qmc.asian_geom_heston_mc - exact_g) <= 3.0 * res_qmc.asian_se + 0.05

    # Control variate is unbiased (agrees with no-CV within 3 combined SE) and strictly reduces SE.
    comb_se_do = float(np.hypot(res_qmc.down_and_out_se, res_cv.down_and_out_se))
    comb_se_as = float(np.hypot(res_qmc.asian_se, res_cv.asian_se))
    assert abs(res_cv.down_and_out_price - res_qmc.down_and_out_price) <= 3.0 * comb_se_do + 1e-3
    assert abs(res_cv.asian_price - res_qmc.asian_price) <= 3.0 * comb_se_as + 1e-3
    assert res_cv.down_and_out_se < res_qmc.down_and_out_se < res_plain.down_and_out_se
    assert res_cv.asian_se < res_qmc.asian_se < res_plain.asian_se


def test_exotic_no_arbitrage_bounds_and_pathwise_am_gm() -> None:
    params = HestonParams(kappa=2.0, theta=0.04, xi=0.70, rho=-0.70, v0=0.035)
    spot, f, d = 500.0, 510.0, 0.975
    specs_mid = ExoticSpecs(maturity=0.5, n_steps=64, strike_moneyness=1.0, barrier_spot_ratio=0.85)
    specs_low_b = ExoticSpecs(maturity=0.5, n_steps=64, strike_moneyness=1.0, barrier_spot_ratio=0.10)
    specs_spot_b = ExoticSpecs(maturity=0.5, n_steps=64, strike_moneyness=1.0, barrier_spot_ratio=1.05)

    r_mid = price_exotics_mc(spot, f, d, params, specs=specs_mid, mode="sobol_bb_cv", n_paths_total=8192, n_replicates=8, seed=7)
    r_low = price_exotics_mc(spot, f, d, params, specs=specs_low_b, mode="sobol_bb_cv", n_paths_total=8192, n_replicates=8, seed=7)
    r_high = price_exotics_mc(spot, f, d, params, specs=specs_spot_b, mode="sobol_bb", n_paths_total=8192, n_replicates=8, seed=7)

    # Down-and-out call bounded between 0 and vanilla; approaches vanilla as B -> 0 and 0 as B >= S0.
    assert 0.0 <= r_mid.down_and_out_price <= r_mid.vanilla_cos + 3.0 * r_mid.down_and_out_se
    assert abs(r_low.down_and_out_price - r_low.vanilla_cos) < 0.05
    assert r_high.down_and_out_price < 0.01

    # Pathwise AM-GM inequality: arithmetic average >= geometric average on every single path.
    zv, zs = sample_heston_normals(2048, 64, method="sobol_bb", antithetic=True, seed=11)
    _st, _smin, s_arith, s_geom = simulate_heston_qe(spot, f, 0.5, params, zv, zs)
    assert np.all(s_arith >= s_geom - 1e-12)
    assert r_mid.asian_price >= r_mid.asian_geom_heston_mc - 3.0 * r_mid.asian_se
