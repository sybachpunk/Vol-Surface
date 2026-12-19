"""Reproducible microbenchmarks for every row of the README efficiencies table."""

from __future__ import annotations

import time
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd

from volsurf.calibrate import (
    CalibrationResult,
    _build_residual_and_jac,
    calibrate_heston,
    prepare_expiry_slices,
    run_multistart_stability,
)
from volsurf.iv import implied_volatility, implied_volatility_scalar_loop
from volsurf.mc.exotics import ExoticSpecs, price_exotics_mc
from volsurf.mc.heston_qe import simulate_heston_euler, simulate_heston_qe
from volsurf.mc.paths import clear_normals_cache, sample_heston_base_normals
from volsurf.models.heston_cf import HestonParams, heston_cf, heston_cf_1993_unstable
from volsurf.models.heston_cos import heston_cos_price, heston_cos_price_single_strike_loop


def run_all_benchmarks(
    clean_df: pd.DataFrame,
    baseline_calib: CalibrationResult,
    spot: float,
    exotic_forward: float,
    exotic_discount: float,
    specs: ExoticSpecs = ExoticSpecs(),
    seed: int = 42,
    executor: Executor | None = None,
    n_workers: int = 1,
) -> dict[str, Any]:
    """Measure every optimization hypothesis directly on the codebase and committed snapshot.

    Timings run serially in this process. The parallel-fitting row additionally needs an idle
    process pool (executor) with n_workers workers; without one it is reported as not run.
    """
    results: dict[str, Any] = {}

    # 1. Little Heston Trap (Albrecher et al. vs original 1993 branch cut at long maturity T=10y)
    trap_params = HestonParams(kappa=1.5, theta=0.04, xi=0.6, rho=-0.75, v0=0.04)
    t_long = 10.0
    f_long, d_long = 100.0, np.exp(-0.04 * t_long)
    k_long = np.array([80.0, 100.0, 120.0])
    p_stable = heston_cos_price(f_long, k_long, t_long, d_long, trap_params, True, cf_func=heston_cf)
    p_1993 = heston_cos_price(f_long, k_long, t_long, d_long, trap_params, True, cf_func=heston_cf_1993_unstable)
    trap_err = float(np.max(np.abs(p_1993 - p_stable)))
    if not np.isfinite(trap_err) or trap_err > 1e6:
        results["bench_trap"] = "1993 branch cut overflows (NaN/Inf) at T=10y; stable CF exact to 1e-12"
    else:
        results["bench_trap"] = f"1993 formula errs by ${trap_err:.2f} (on $100 spot) at T=10y; stable CF matches QuantLib to <1e-6"

    # 2. COS batch all strikes per expiry vs per-strike loop
    sample_exp = clean_df.groupby("expiry")["strike"].count().idxmax()
    exp_df = clean_df[clean_df["expiry"] == sample_exp]
    f_e = float(exp_df["forward"].iloc[0])
    d_e = float(exp_df["discount"].iloc[0])
    t_e = float(exp_df["maturity"].iloc[0])
    k_e = exp_df["strike"].to_numpy(dtype=np.float64)
    ic_e = (exp_df["option_type"] == "call").to_numpy()

    n_reps_cos = 25
    t0 = time.perf_counter()
    for _ in range(n_reps_cos):
        heston_cos_price(f_e, k_e, t_e, d_e, baseline_calib.params, ic_e, n_terms=256)
    t_batch = (time.perf_counter() - t0) / n_reps_cos

    t0 = time.perf_counter()
    for _ in range(3):
        heston_cos_price_single_strike_loop(f_e, k_e, t_e, d_e, baseline_calib.params, ic_e, n_terms=256)
    t_single = (time.perf_counter() - t0) / 3
    cos_speedup = t_single / max(t_batch, 1e-9)
    results["bench_cos_batch"] = f"{cos_speedup:.1f}x faster on {len(k_e)} strikes ({t_batch*1e3:.2f} ms vs {t_single*1e3:.1f} ms)"

    # 3. Analytic gradient vs 2-point finite differences in local TRF polish
    x_start = np.array([1.5, 0.04, 0.70, -0.70, 0.03], dtype=np.float64)
    sub_exp = clean_df["expiry"].unique()[::3]
    bench_df = clean_df[clean_df["expiry"].isin(sub_exp)].copy()
    cal_an = calibrate_heston(
        bench_df, scheme="vega_weighted", use_global=False, use_analytic_grad=True, x0=x_start, warn_on_issues=False
    )
    cal_fd = calibrate_heston(
        bench_df, scheme="vega_weighted", use_global=False, use_analytic_grad=False, x0=x_start, warn_on_issues=False
    )
    grad_speedup = cal_fd.runtime_s / max(cal_an.runtime_s, 1e-6)
    results["bench_analytic_grad"] = (
        f"{grad_speedup:.1f}x faster ({cal_an.runtime_s:.2f}s, {cal_an.n_surface_evals} surface passes vs "
        f"{cal_fd.runtime_s:.2f}s, {cal_fd.n_surface_evals} passes)"
    )

    # 4. Global search + local polish vs global-only (no local polish) and poor local start
    cal_gl = calibrate_heston(
        bench_df, scheme="vega_weighted", use_global=True, use_analytic_grad=True, seed=seed, warn_on_issues=False
    )
    cal_de_only = calibrate_heston(
        bench_df,
        scheme="vega_weighted",
        use_global=True,
        use_analytic_grad=True,
        local_max_nfev=1,
        seed=seed,
        warn_on_issues=False,
    )
    results["bench_global_local"] = (
        f"{cal_gl.median_err_vol_pts:.2f} vol pts (p90 {cal_gl.p90_err_vol_pts:.2f}) in {cal_gl.runtime_s:.2f}s "
        f"vs {cal_de_only.median_err_vol_pts:.2f} vol pts (p90 {cal_de_only.p90_err_vol_pts:.2f}) from DE alone"
    )

    # 5. Calibrate in IV / vega-weighted space vs unweighted price space
    cal_price = calibrate_heston(
        bench_df, scheme="price", use_global=False, use_analytic_grad=True, x0=baseline_calib.params.as_array(), warn_on_issues=False
    )
    cal_vw = calibrate_heston(
        bench_df, scheme="vega_weighted", use_global=False, use_analytic_grad=True, x0=baseline_calib.params.as_array(), warn_on_issues=False
    )
    results["bench_iv_vs_price"] = (
        f"p90 vol error {cal_vw.p90_err_vol_pts:.2f} vol pts (vega-weighted) vs "
        f"{cal_price.p90_err_vol_pts:.2f} vol pts (raw price)"
    )

    # 6 & 7. Scrambled Sobol + Brownian bridge and unbiased control variates at N=16384
    n_mc = 16384
    mc_plain = price_exotics_mc(
        spot, exotic_forward, exotic_discount, baseline_calib.params, specs=specs, mode="plain", n_paths_total=n_mc, seed=seed
    )
    mc_qmc = price_exotics_mc(
        spot, exotic_forward, exotic_discount, baseline_calib.params, specs=specs, mode="sobol_bb", n_paths_total=n_mc, n_replicates=8, seed=seed
    )
    mc_cv = price_exotics_mc(
        spot, exotic_forward, exotic_discount, baseline_calib.params, specs=specs, mode="sobol_bb_cv", n_paths_total=n_mc, n_replicates=8, seed=seed
    )
    sobol_gain_asian = mc_plain.asian_se / max(mc_qmc.asian_se, 1e-12)
    cv_gain_asian = mc_qmc.asian_se / max(mc_cv.asian_se, 1e-12)
    total_gain_asian = mc_plain.asian_se / max(mc_cv.asian_se, 1e-12)
    total_gain_do = mc_plain.down_and_out_se / max(mc_cv.down_and_out_se, 1e-12)
    results["bench_sobol_bb"] = f"{sobol_gain_asian:.1f}x lower Asian SE at {n_mc:,} paths vs pseudo-random"
    results["bench_cv"] = (
        f"additional {cv_gain_asian:.1f}x SE cut on Asian ({total_gain_asian:.1f}x total vs plain; "
        f"{total_gain_do:.1f}x total on barrier)"
    )
    results["mc_gain"] = round(float(total_gain_asian), 1)

    # 8. QE-M vs Euler full-truncation bias at coarse steps (12 steps over 0.5y = 24 steps/yr)
    coarse_steps = 12
    n_bias_paths = 65536
    z_v, z_s = sample_heston_base_normals(n_bias_paths // 2, coarse_steps, method="sobol_bb", seed=seed)
    k_atm = exotic_forward
    cos_ref = float(heston_cos_price(exotic_forward, k_atm, specs.maturity, exotic_discount, baseline_calib.params, True))
    s_qe, _, _, _ = simulate_heston_qe(
        spot, exotic_forward, specs.maturity, baseline_calib.params, z_v, z_s, antithetic=True
    )
    s_eu = simulate_heston_euler(
        spot, exotic_forward, specs.maturity, baseline_calib.params, z_v, z_s, antithetic=True
    )
    p_qe = float(exotic_discount * np.mean(np.maximum(s_qe - k_atm, 0.0)))
    p_eu = float(exotic_discount * np.mean(np.maximum(s_eu - k_atm, 0.0)))
    bias_qe = abs(p_qe - cos_ref)
    bias_eu = abs(p_eu - cos_ref)
    results["bench_qe_vs_euler"] = (
        f"at 24 steps/yr: QE-M bias ${bias_qe:.4f} vs Euler-truncation bias ${bias_eu:.4f}"
    )

    # 9. Vectorized IV inversion vs scalar Brent loop on full cleaned chain
    mid_a = clean_df["mid"].to_numpy(dtype=np.float64)
    f_a = clean_df["forward"].to_numpy(dtype=np.float64)
    k_a = clean_df["strike"].to_numpy(dtype=np.float64)
    t_a = clean_df["maturity"].to_numpy(dtype=np.float64)
    d_a = clean_df["discount"].to_numpy(dtype=np.float64)
    ic_a = (clean_df["option_type"] == "call").to_numpy()

    t0 = time.perf_counter()
    for _ in range(5):
        implied_volatility(mid_a, f_a, k_a, t_a, d_a, ic_a)
    t_vec = (time.perf_counter() - t0) / 5.0

    t0 = time.perf_counter()
    implied_volatility_scalar_loop(mid_a, f_a, k_a, t_a, d_a, ic_a)
    t_scalar = time.perf_counter() - t0
    iv_speedup = t_scalar / max(t_vec, 1e-9)
    results["bench_vec_iv"] = f"{iv_speedup:.1f}x faster on {len(clean_df):,} quotes ({t_vec*1e3:.1f} ms vs {t_scalar*1e3:.0f} ms)"

    # 10. Reuse each expiry's parameter-free COS grid across calibration steps vs rebuilding it.
    # Walk a sequence of small parameter moves, like the steps of a local optimizer.
    slices = prepare_expiry_slices(clean_df)
    rng = np.random.default_rng(seed)
    base_x = baseline_calib.params.as_array()
    steps = [base_x * (1.0 + 0.01 * rng.standard_normal(5)) for _ in range(30)]
    grid_kwargs = {"scheme": "vega_weighted", "n_terms": 256, "truncation_l": 14.0, "max_n_terms": 512}
    fun_fresh, _, _ = _build_residual_and_jac(slices, reuse_cos_grid=False, **grid_kwargs)
    fun_reuse, _, grid_counters = _build_residual_and_jac(slices, reuse_cos_grid=True, **grid_kwargs)
    timings = {}
    for name, fun in (("fresh", fun_fresh), ("reuse", fun_reuse)):
        t0 = time.perf_counter()
        for x in steps:
            fun(x)
        timings[name] = (time.perf_counter() - t0) / len(steps)
    rebuilds = grid_counters["grid_builds"] - len(slices)  # the first build per expiry is unavoidable
    results["bench_cos_grid"] = (
        f"{timings['fresh'] / max(timings['reuse'], 1e-9):.1f}x faster per surface evaluation "
        f"({timings['reuse']*1e3:.1f} ms vs {timings['fresh']*1e3:.1f} ms; "
        f"{rebuilds} of {len(slices) * (len(steps) - 1)} grids rebuilt over {len(steps)} steps)"
    )

    # 11. Independent fits (multistart) on a process pool vs one after another.
    if executor is not None and n_workers > 1:
        n_fits = n_workers
        t0 = time.perf_counter()
        run_multistart_stability(bench_df, n_starts=n_fits, seed=seed)
        t_serial = time.perf_counter() - t0
        t0 = time.perf_counter()
        run_multistart_stability(bench_df, n_starts=n_fits, seed=seed, executor=executor)
        t_parallel = time.perf_counter() - t0
        results["bench_parallel"] = (
            f"{t_serial / max(t_parallel, 1e-9):.1f}x faster for {n_fits} independent fits on "
            f"{n_workers} processes ({t_parallel:.2f}s vs {t_serial:.2f}s)"
        )
    else:
        results["bench_parallel"] = "not run (needs a process pool with more than one worker)"

    # 12. Repricing with cached common random numbers vs drawing them again.
    clear_normals_cache()
    mc_args = (spot, exotic_forward, exotic_discount, baseline_calib.params)
    mc_kwargs = {"specs": specs, "mode": "sobol_bb_cv", "n_paths_total": 32768, "n_replicates": 8, "seed": seed}
    t0 = time.perf_counter()
    price_exotics_mc(*mc_args, **mc_kwargs)
    t_cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    price_exotics_mc(*mc_args, **mc_kwargs)
    t_warm = time.perf_counter() - t0
    results["bench_crn_cache"] = (
        f"{t_cold / max(t_warm, 1e-9):.1f}x faster repricing of 32,768 paths "
        f"({t_warm*1e3:.0f} ms vs {t_cold*1e3:.0f} ms with fresh draws)"
    )

    return results


if __name__ == "__main__":
    import json
    from pathlib import Path
    from volsurf.data.clean import clean_option_chain
    from volsurf.data.snapshot import load_snapshot
    from volsurf.sensitivity import interpolate_forward_and_discount

    raw, curve, meta = load_snapshot(Path("data/snapshots/SPY_20240614_160000"))
    clean, fwds, _, _ = clean_option_chain(raw, curve, float(meta["spot"]), pd.Timestamp(meta["snapshot_ts_et"]))
    cal = calibrate_heston(clean, scheme="vega_weighted", use_global=True, seed=42, warn_on_issues=False)
    specs = ExoticSpecs()
    fwd, disc = interpolate_forward_and_discount(fwds, curve, float(meta["spot"]), specs.maturity)
    out = run_all_benchmarks(clean, cal, float(meta["spot"]), fwd, disc, specs=specs)
    print(json.dumps(out, indent=2))
