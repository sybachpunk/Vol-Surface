"""Unit tests for COS grid reuse, cumprod phase precision, in-kernel antithetics, CRN cache, and process pool."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from volsurf.bs import bs_vega
from volsurf.calibrate import (
    _build_residual_and_jac,
    calibrate_many,
    prepare_expiry_slices,
)
from volsurf.iv import implied_volatility
from volsurf.mc.heston_qe import simulate_heston_euler, simulate_heston_qe
from volsurf.mc.paths import (
    clear_normals_cache,
    sample_heston_base_normals,
    sample_heston_normals,
)
from volsurf.models.heston_cf import HestonParams
from volsurf.models.heston_cos import (
    build_cos_grid,
    cos_phase_matrix,
    cos_truncation_bounds,
    heston_cos_price,
)
from volsurf.models.heston_grad import heston_cos_price_and_grad
from volsurf.parallel import make_process_pool


def test_cos_phase_matrix_cumprod_matches_exact_exp_up_to_2048() -> None:
    x = np.linspace(-0.5, 0.4, 25)
    a, b = -6.0, 6.0
    n_terms = 2048
    u = np.arange(n_terms, dtype=np.float64) * (np.pi / (b - a))
    exact = np.exp(1j * np.outer(x - a, u))
    fast = cos_phase_matrix(x, a, b, n_terms)
    assert fast.shape == exact.shape
    np.testing.assert_allclose(fast, exact, atol=1e-11, rtol=1e-11)


def test_cos_grid_reuse_matches_fresh_and_validates_shape() -> None:
    params = HestonParams(2.0, 0.04, 0.70, -0.75, 0.035)
    f, d, t = 540.0, 0.97, 0.5
    strikes = np.linspace(450.0, 620.0, 15)
    is_call = strikes >= f
    x = np.log(f / strikes)
    a, b = cos_truncation_bounds(t, params, x, truncation_l=16.0)
    grid = build_cos_grid(x, a, b, n_terms=512, max_n_terms=2048)

    p_fresh = heston_cos_price(f, strikes, t, d, params, is_call, n_terms=512, truncation_l=16.0)
    p_grid = heston_cos_price(f, strikes, t, d, params, is_call, grid=grid)
    np.testing.assert_allclose(p_grid, p_fresh, atol=1e-12)

    pf, gf = heston_cos_price_and_grad(f, strikes, t, d, params, is_call, n_terms=512, truncation_l=16.0)
    pg, gg = heston_cos_price_and_grad(f, strikes, t, d, params, is_call, grid=grid)
    np.testing.assert_allclose(pg, pf, atol=1e-12)
    np.testing.assert_allclose(gg, gf, atol=1e-12)

    with pytest.raises(ValueError, match="CosGrid was built for"):
        heston_cos_price(f, strikes[:-1], t, d, params, is_call[:-1], grid=grid)
    with pytest.raises(ValueError, match="CosGrid was built for"):
        heston_cos_price_and_grad(f, strikes[:-1], t, d, params, is_call[:-1], grid=grid)


def test_calibration_cos_grid_cache_reuses_and_rebuilds_on_large_move() -> None:
    params = HestonParams(2.0, 0.04, 0.70, -0.75, 0.035)
    rows = []
    for i, t in enumerate((0.25, 1.0)):
        f, d = 500.0 * np.exp(0.03 * t), np.exp(-0.04 * t)
        ks = f * np.linspace(0.85, 1.15, 9)
        ic = ks >= f
        ps = heston_cos_price(f, ks, t, d, params, ic)
        ivs = implied_volatility(ps, f, ks, t, d, ic)
        vgs = bs_vega(f, ks, t, d, ivs)
        for k, c, pr, iv, vg in zip(ks, ic, ps, ivs, vgs):
            rows.append(
                {
                    "expiry": f"E{i}",
                    "maturity": t,
                    "strike": float(k),
                    "forward": float(f),
                    "discount": float(d),
                    "option_type": "call" if c else "put",
                    "log_moneyness": float(np.log(k / f)),
                    "mid": float(pr),
                    "bid": float(pr * 0.99),
                    "ask": float(pr * 1.01),
                    "iv": float(iv),
                    "vega": float(vg),
                }
            )
    slices = prepare_expiry_slices(pd.DataFrame(rows))
    fun_fresh, jac_fresh, _ = _build_residual_and_jac(slices, scheme="vega_weighted", reuse_cos_grid=False)
    fun_reuse, jac_reuse, counters = _build_residual_and_jac(slices, scheme="vega_weighted", reuse_cos_grid=True)

    x1 = params.as_array()
    x2 = x1 * np.array([1.01, 1.01, 1.01, 0.99, 1.01])
    x_far = np.array([0.5, 0.35, 3.0, -0.85, 0.35])  # far wider interval forces grid rebuild

    r1_f, r1_r = fun_fresh(x1), fun_reuse(x1)
    assert counters["grid_builds"] == len(slices)
    np.testing.assert_allclose(r1_r, r1_f, atol=1e-7)

    r2_f, r2_r = fun_fresh(x2), fun_reuse(x2)
    assert counters["grid_builds"] == len(slices)  # small move reused all grids
    np.testing.assert_allclose(r2_r, r2_f, atol=1e-7)
    np.testing.assert_allclose(jac_reuse(x2), jac_fresh(x2), atol=1e-5)

    _ = fun_reuse(x_far)
    assert counters["grid_builds"] > len(slices)  # large move triggered rebuild


def test_in_kernel_antithetics_match_stacked_arrays_exactly() -> None:
    params = HestonParams(2.5, 0.04, 0.85, -0.78, 0.03)
    spot, f, t = 540.0, 550.0, 0.5
    n_base, n_steps = 512, 32

    zv_base, zs_base = sample_heston_base_normals(n_base, n_steps, method="sobol_bb", seed=123)
    zv_stack = np.ascontiguousarray(np.vstack((zv_base, -zv_base)))
    zs_stack = np.ascontiguousarray(np.vstack((zs_base, -zs_base)))

    qe_anti = simulate_heston_qe(spot, f, t, params, zv_base, zs_base, antithetic=True)
    qe_stack = simulate_heston_qe(spot, f, t, params, zv_stack, zs_stack, antithetic=False)
    for arr_a, arr_s in zip(qe_anti, qe_stack):
        np.testing.assert_array_equal(arr_a, arr_s)

    eu_anti = simulate_heston_euler(spot, f, t, params, zv_base, zs_base, antithetic=True)
    eu_stack = simulate_heston_euler(spot, f, t, params, zv_stack, zs_stack, antithetic=False)
    np.testing.assert_array_equal(eu_anti, eu_stack)


def test_crn_normals_cache_readonly_hit_and_clear() -> None:
    clear_normals_cache()
    zv1, zs1 = sample_heston_base_normals(128, 16, method="sobol_bb", seed=77)
    assert not zv1.flags.writeable
    assert not zs1.flags.writeable

    zv2, zs2 = sample_heston_base_normals(128, 16, method="sobol_bb", seed=77)
    assert zv1 is zv2
    assert zs1 is zs2

    zv_full, zs_full = sample_heston_normals(256, 16, method="sobol_bb", antithetic=True, seed=77)
    assert zv_full.flags.writeable
    np.testing.assert_array_equal(zv_full[:128], zv1)
    np.testing.assert_array_equal(zv_full[128:], -zv1)
    np.testing.assert_array_equal(zs_full[:128], zs1)

    clear_normals_cache()
    zv3, _ = sample_heston_base_normals(128, 16, method="sobol_bb", seed=77)
    assert zv3 is not zv1
    np.testing.assert_array_equal(zv3, zv1)


def test_process_pool_restores_env_and_matches_serial_calibration() -> None:
    sentinel = "test_sentinel_4"
    prev_omp = os.environ.get("OMP_NUM_THREADS")
    prev_numba = os.environ.get("NUMBA_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = sentinel
    os.environ.pop("NUMBA_NUM_THREADS", None)

    true_p = HestonParams(2.0, 0.045, 0.65, -0.72, 0.032)
    rows = []
    for i, t in enumerate((0.25, 0.75, 1.5)):
        f, d = 500.0 * np.exp(0.03 * t), np.exp(-0.04 * t)
        ks = f * np.linspace(0.85, 1.15, 9)
        ic = ks >= f
        ps = heston_cos_price(f, ks, t, d, true_p, ic)
        ivs = implied_volatility(ps, f, ks, t, d, ic)
        vgs = bs_vega(f, ks, t, d, ivs)
        for k, c, pr, iv, vg in zip(ks, ic, ps, ivs, vgs):
            rows.append(
                {
                    "expiry": f"P{i}",
                    "maturity": t,
                    "strike": float(k),
                    "forward": float(f),
                    "discount": float(d),
                    "option_type": "call" if c else "put",
                    "log_moneyness": float(np.log(k / f)),
                    "mid": float(pr),
                    "bid": float(pr * 0.99),
                    "ask": float(pr * 1.01),
                    "iv": float(iv),
                    "vega": float(vg),
                }
            )
    syn_df = pd.DataFrame(rows)
    jobs = [
        {"clean_df": syn_df, "scheme": "vega_weighted", "use_global": False, "x0": np.array([1.2, 0.06, 0.45, -0.5, 0.05]), "warn_on_issues": False},
        {"clean_df": syn_df, "scheme": "vega_weighted", "use_global": False, "x0": np.array([3.5, 0.03, 0.90, -0.8, 0.02]), "warn_on_issues": False},
    ]

    try:
        serial = calibrate_many(jobs, executor=None)
        with make_process_pool(max_workers=2) as pool:
            # Parent environment must already be restored right after pool startup.
            assert os.environ.get("OMP_NUM_THREADS") == sentinel
            assert "NUMBA_NUM_THREADS" not in os.environ
            parallel = calibrate_many(jobs, executor=pool)

        for r_s, r_p in zip(serial, parallel):
            np.testing.assert_allclose(r_p.params.as_array(), r_s.params.as_array(), atol=1e-6)
    finally:
        if prev_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = prev_omp
        if prev_numba is not None:
            os.environ["NUMBA_NUM_THREADS"] = prev_numba
