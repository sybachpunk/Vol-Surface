"""End-to-end deterministic offline pipeline: clean -> SABR -> Heston -> MC -> model risk -> report."""

from __future__ import annotations

import functools
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from volsurf.benchmarks import run_all_benchmarks
from volsurf.calibrate import calibrate_heston, run_multistart_stability
from volsurf.data.clean import clean_option_chain
from volsurf.data.snapshot import list_snapshots, load_snapshot
from volsurf.mc.exotics import ExoticSpecs, run_mc_convergence_study
from volsurf.models.sabr import fit_sabr_surface
from volsurf.parallel import make_process_pool
from volsurf.report import (
    plot_heston_calibration_heatmap,
    plot_mc_convergence,
    plot_model_risk,
    plot_raw_iv_surface,
    plot_sabr_smiles,
    render_readme_from_summary,
    write_summary_json,
)
from volsurf.sensitivity import interpolate_forward_and_discount, run_model_risk_study

PRIMARY_SNAPSHOT = Path("data/snapshots/SPY_20240614_160000")
REPORTS_DIR = Path("reports")
DE_POPSIZE = 6
DE_POPULATION = DE_POPSIZE * 5  # de_popsize times the 5 Heston parameters


def _cross_snapshot_summary(snap_dir: Path, seed: int) -> dict[str, Any]:
    """Clean and calibrate one secondary snapshot (runs in a worker process)."""
    o_raw, o_curve, o_meta = load_snapshot(snap_dir)
    o_clean, o_fwds, _, o_arb = clean_option_chain(
        o_raw, o_curve, float(o_meta["spot"]), pd.Timestamp(o_meta["snapshot_ts_et"])
    )
    o_cal = calibrate_heston(o_clean, scheme="vega_weighted", use_global=True, seed=seed, warn_on_issues=False)
    return {
        "snapshot": snap_dir.name,
        "ticker": o_meta["ticker"],
        "date": o_meta["snapshot_date"],
        "n_raw": int(len(o_raw)),
        "n_clean": int(len(o_clean)),
        "n_expiries": int(len(o_fwds)),
        "heston_median_vp": round(o_cal.median_err_vol_pts, 3),
        "heston_p90_vp": round(o_cal.p90_err_vol_pts, 3),
        "heston_bound_hits": o_cal.bound_hits,
        "feller_satisfied": o_cal.feller_satisfied,
        "arbitrage_checks": o_arb,
    }


def run_pipeline(
    primary_snapshot: Path = PRIMARY_SNAPSHOT,
    reports_dir: Path = REPORTS_DIR,
    seed: int = 42,
    n_workers: int | None = None,
) -> dict[str, Any]:
    """Execute Phases 1 through 6 deterministically offline on committed snapshots.

    Independent calibrations (cross-snapshot checks, multistart, model-risk perturbations) and
    the baseline global search run on one shared process pool of n_workers (default: all cores);
    the timed benchmarks run serially in this process while the pool sits idle.
    """
    if not primary_snapshot.exists():
        snaps = list_snapshots("data/snapshots")
        if not snaps:
            raise FileNotFoundError("No committed snapshots found under data/snapshots/.")
        primary_snapshot = snaps[0]

    n_workers = n_workers or os.cpu_count() or 1
    with make_process_pool(n_workers) as pool:
        return _run_pipeline_on_pool(pool, n_workers, primary_snapshot, reports_dir, seed)


def _run_pipeline_on_pool(
    pool: ProcessPoolExecutor,
    n_workers: int,
    primary_snapshot: Path,
    reports_dir: Path,
    seed: int,
) -> dict[str, Any]:
    other_snapshots = [d for d in list_snapshots("data/snapshots") if d.resolve() != primary_snapshot.resolve()]
    de_chunksize = max(1, math.ceil(DE_POPULATION / n_workers))

    print(f"[Phase 1] Loading primary snapshot: {primary_snapshot}")
    raw_df, yield_curve, meta = load_snapshot(primary_snapshot)
    spot = float(meta["spot"])
    snap_ts = pd.Timestamp(meta["snapshot_ts_et"])
    clean_df, forwards_df, funnel_df, arb_report = clean_option_chain(raw_df, yield_curve, spot, snap_ts)
    print(f"  Cleaned {len(clean_df)} of {len(raw_df)} quotes across {len(forwards_df)} expiries.")

    plot_raw_iv_surface(clean_df, meta["ticker"], meta["snapshot_date"], reports_dir / "raw_iv_surface.png")

    print("[Phase 3] Fitting Hagan 2002 SABR slices (beta = 0.5)...")
    sabr_slices, _sabr_table, sabr_agg = fit_sabr_surface(clean_df, beta=0.5)
    print(
        f"  SABR median={sabr_agg['median_err_vol_pts']:.3f} vp, p90={sabr_agg['p90_err_vol_pts']:.3f} vp, "
        f"butterfly arb slices={sabr_agg['n_slices_with_butterfly_arb']}/{sabr_agg['n_slices']}"
    )

    # Run the timed baseline calibration with all workers uncontested before launching secondary snapshots.
    print("[Phase 4] Running global-then-local Heston calibration (vega-weighted, analytic gradient)...")
    heston_calib = calibrate_heston(
        clean_df,
        scheme="vega_weighted",
        use_global=True,
        use_analytic_grad=True,
        seed=seed,
        de_popsize=DE_POPSIZE,
        warn_on_issues=True,
        de_workers=functools.partial(pool.map, chunksize=de_chunksize),
    )
    print(
        f"  Heston med={heston_calib.median_err_vol_pts:.3f} vp, p90={heston_calib.p90_err_vol_pts:.3f} vp, "
        f"in_spread={heston_calib.in_spread_pct:.1f}%, time={heston_calib.runtime_s:.2f}s, "
        f"feller={heston_calib.feller_satisfied} (ratio={heston_calib.feller_ratio:.3f})"
    )

    cross_futures = [pool.submit(_cross_snapshot_summary, snap_dir, seed) for snap_dir in other_snapshots]

    print("[Phase 4b] Checking parameter stability across 10 random starts...")
    _, multistart_df = run_multistart_stability(
        clean_df, n_starts=10, scheme="vega_weighted", seed=seed, executor=pool
    )

    plot_sabr_smiles(clean_df, sabr_slices, heston_calib, reports_dir / "sabr_smiles.png")
    plot_heston_calibration_heatmap(heston_calib, reports_dir / "heston_calib_heatmap.png")

    print("[Phase 5] Running Monte Carlo exotic convergence study (QE-M + scrambled Sobol + exact Heston CV)...")
    specs = ExoticSpecs(maturity=0.5, n_steps=126, strike_moneyness=1.0, barrier_spot_ratio=0.85)
    exotic_fwd, exotic_disc = interpolate_forward_and_discount(forwards_df, yield_curve, spot, specs.maturity)
    mc_ref, mc_conv_rows = run_mc_convergence_study(
        spot=spot,
        forward=exotic_fwd,
        discount=exotic_disc,
        params=heston_calib.params,
        specs=specs,
        path_counts=(1024, 2048, 4096, 8192, 16384, 32768),
        ref_paths=131072,
        n_replicates=8,
        seed=seed,
    )
    plot_mc_convergence(mc_conv_rows, reports_dir / "mc_convergence.png")
    print(
        f"  Ref (N={mc_ref['ref_paths']}): Vanilla COS={mc_ref['vanilla_cos']:.4f}, "
        f"DO={mc_ref['down_and_out_price']:.4f}+/-{mc_ref['down_and_out_se']:.4f}, "
        f"Asian={mc_ref['asian_price']:.4f}+/-{mc_ref['asian_se']:.4f}"
    )

    print("[Phase 6] Running model-risk perturbation sweep & SABR-vs-Heston wing analysis...")
    model_risk = run_model_risk_study(
        raw_df=raw_df,
        clean_df=clean_df,
        forwards_df=forwards_df,
        yield_curve=yield_curve,
        spot=spot,
        snapshot_ts_et=snap_ts,
        baseline_calib=heston_calib,
        sabr_slices=sabr_slices,
        specs=specs,
        mc_paths=32768,
        mc_replicates=8,
        seed=seed,
        executor=pool,
    )
    plot_model_risk(model_risk, reports_dir / "model_risk.png")
    print(
        f"  Heston exotic spread: DO={model_risk.heston_do_spread_pct:.2f}%, "
        f"Asian={model_risk.heston_asian_spread_pct:.2f}%"
    )

    # Ensure secondary snapshot workers finish before timed benchmarks so the pool is genuinely idle.
    other_snapshots_summary: list[dict[str, Any]] = [fut.result() for fut in cross_futures]

    print("[Phase 6b] Measuring the efficiency benchmarks...")
    bench = run_all_benchmarks(
        clean_df=clean_df,
        baseline_calib=heston_calib,
        spot=spot,
        exotic_forward=exotic_fwd,
        exotic_discount=exotic_disc,
        specs=specs,
        seed=seed,
        executor=pool,
        n_workers=n_workers,
    )

    feller_str = (
        f"Yes (ratio = {heston_calib.feller_ratio:.2f})"
        if heston_calib.feller_satisfied
        else f"No (ratio = {heston_calib.feller_ratio:.2f}, typical for equity skew)"
    )

    readme_fields = {
        "snapshot_ticker": meta["ticker"],
        "snapshot_date": meta["snapshot_date"],
        "n_quotes": f"{len(clean_df):,}",
        "n_raw": f"{len(raw_df):,}",
        "h_med": f"{heston_calib.median_err_vol_pts:.2f}",
        "h_p90": f"{heston_calib.p90_err_vol_pts:.2f}",
        "h_in_spread_pct": f"{heston_calib.in_spread_pct:.1f}",
        "s_med": f"{sabr_agg['median_err_vol_pts']:.2f}",
        "s_p90": f"{sabr_agg['p90_err_vol_pts']:.2f}",
        "calib_s": f"{heston_calib.runtime_s:.2f}",
        "calib_cores": str(n_workers),
        "feller_status": feller_str,
        "mc_gain": f"{bench['mc_gain']:.1f}",
        "model_risk_pct": f"{model_risk.max_exotic_spread_pct:.1f}",
        "bench_trap": bench["bench_trap"],
        "bench_cos_batch": bench["bench_cos_batch"],
        "bench_analytic_grad": bench["bench_analytic_grad"],
        "bench_global_local": bench["bench_global_local"],
        "bench_iv_vs_price": bench["bench_iv_vs_price"],
        "bench_sobol_bb": bench["bench_sobol_bb"],
        "bench_cv": bench["bench_cv"],
        "bench_qe_vs_euler": bench["bench_qe_vs_euler"],
        "bench_vec_iv": bench["bench_vec_iv"],
        "bench_cos_grid": bench["bench_cos_grid"],
        "bench_parallel": bench["bench_parallel"],
        "bench_crn_cache": bench["bench_crn_cache"],
    }

    summary: dict[str, Any] = {
        "primary_snapshot": meta,
        "cleaning_funnel": funnel_df.to_dict(orient="records"),
        "static_arbitrage": arb_report,
        "forwards_diagnostics": {
            "n_expiries": int(len(forwards_df)),
            "median_parity_abs_res": float(forwards_df["parity_median_abs_res"].median()),
            "median_discount_diff_bps": float(forwards_df["discount_diff_bps"].median()),
        },
        "sabr": sabr_agg,
        "heston_calibration": {
            "params": heston_calib.params.as_dict(),
            "scheme": heston_calib.scheme,
            "converged": heston_calib.converged,
            "bound_hits": heston_calib.bound_hits,
            "runtime_s": round(heston_calib.runtime_s, 4),
            "median_err_vol_pts": round(heston_calib.median_err_vol_pts, 4),
            "p90_err_vol_pts": round(heston_calib.p90_err_vol_pts, 4),
            "rmse_vol_pts": round(heston_calib.rmse_vol_pts, 4),
            "in_spread_pct": round(heston_calib.in_spread_pct, 2),
        },
        "multistart_stability": {
            "n_starts": int(len(multistart_df)),
            "param_std": {
                col: round(float(multistart_df[col].std(ddof=1)), 5)
                for col in ("kappa", "theta", "xi", "rho", "v0")
            },
            "median_err_vp_min": round(float(multistart_df["median_err_vol_pts"].min()), 4),
            "median_err_vp_max": round(float(multistart_df["median_err_vol_pts"].max()), 4),
        },
        "monte_carlo_exotics": {
            "specs": {
                "maturity": specs.maturity,
                "n_steps": specs.n_steps,
                "strike": round(float(specs.strike_moneyness * exotic_fwd), 4),
                "barrier": round(float(specs.barrier_spot_ratio * spot), 4),
            },
            "reference": mc_ref,
            "convergence": mc_conv_rows,
        },
        "model_risk": {
            "heston_do_spread_pct": round(model_risk.heston_do_spread_pct, 3),
            "heston_asian_spread_pct": round(model_risk.heston_asian_spread_pct, 3),
            "max_exotic_spread_pct": round(model_risk.max_exotic_spread_pct, 3),
            "bs_vs_heston_do_diff_pct": round(model_risk.bs_vs_heston_do_diff_pct, 3),
            "bs_vs_heston_asian_diff_pct": round(model_risk.bs_vs_heston_asian_diff_pct, 3),
            "wing_digital_sabr_vs_heston_pct": round(model_risk.wing_digital_sabr_vs_heston_pct, 3),
            "perturbations": model_risk.perturbations_df.to_dict(orient="records"),
        },
        "benchmarks": bench,
        "cross_snapshots": other_snapshots_summary,
        "readme_fields": readme_fields,
    }

    summary_path = reports_dir / "summary.json"
    write_summary_json(summary, summary_path)
    render_readme_from_summary("README.template.md", summary_path, "README.md")
    print(f"[Done] Wrote {summary_path}, figures in {reports_dir}/, and rendered README.md.")
    return summary


if __name__ == "__main__":
    run_pipeline()
