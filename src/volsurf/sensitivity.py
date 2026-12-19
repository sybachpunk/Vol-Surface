"""Phase 6 model-risk analysis: exotic sensitivity to calibration choices and SABR vs Heston wings."""

from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from volsurf.bs import bs_price
from volsurf.calibrate import CalibrationResult, calibrate_many
from volsurf.data.clean import CleaningConfig, clean_option_chain
from volsurf.data.rates import YieldCurve
from volsurf.iv import implied_volatility
from volsurf.mc.exotics import ExoticSpecs, price_exotics_mc
from volsurf.models.heston_cf import HestonParams
from volsurf.models.heston_cos import heston_cos_price
from volsurf.models.sabr import SABRSliceResult, sabr_implied_vol


@dataclass(frozen=True)
class ModelRiskSummary:
    """Summary of exotic dispersion across reasonable calibrations and SABR vs Heston wings."""

    perturbations_df: pd.DataFrame
    wing_comparison_df: pd.DataFrame
    heston_do_spread_pct: float
    heston_asian_spread_pct: float
    max_exotic_spread_pct: float
    bs_vs_heston_do_diff_pct: float
    bs_vs_heston_asian_diff_pct: float
    wing_digital_sabr_vs_heston_pct: float


def interpolate_forward_and_discount(
    forwards_df: pd.DataFrame,
    yield_curve: YieldCurve,
    spot: float,
    maturity: float,
) -> tuple[float, float]:
    """Interpolate implied forward F(T) and discount factor D(T) at target exotic maturity."""
    d = float(yield_curve.discount_factor(maturity))
    mats = forwards_df["maturity"].to_numpy(dtype=np.float64)
    fwds = forwards_df["forward"].to_numpy(dtype=np.float64)
    # Interpolate continuously compounded implied carry (r - q) = ln(F/S0)/T smoothly in T.
    carry_pts = np.log(fwds / spot) / mats
    carry_t = float(np.interp(maturity, mats, carry_pts))
    f_t = float(spot * np.exp(carry_t * maturity))
    return f_t, d


def _atm_iv_at_maturity(clean_df: pd.DataFrame, target_maturity: float) -> float:
    expiries = clean_df.groupby("expiry")["maturity"].first()
    nearest_exp = (expiries - target_maturity).abs().idxmin()
    sub = clean_df[clean_df["expiry"] == nearest_exp]
    atm_idx = (sub["strike"] - sub["forward"]).abs().idxmin()
    return float(sub.loc[atm_idx, "iv"])


def run_model_risk_study(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    forwards_df: pd.DataFrame,
    yield_curve: YieldCurve,
    spot: float,
    snapshot_ts_et: pd.Timestamp,
    baseline_calib: CalibrationResult,
    sabr_slices: list[SABRSliceResult],
    specs: ExoticSpecs = ExoticSpecs(),
    mc_paths: int = 32768,
    mc_replicates: int = 8,
    seed: int = 42,
    executor: Executor | None = None,
) -> ModelRiskSummary:
    """Measure exotic price dispersion across calibration choices and SABR vs Heston wings.

    The perturbed calibrations are independent of each other; pass a process pool as executor
    to run them in parallel.
    """
    f_t, d_t = interpolate_forward_and_discount(forwards_df, yield_curve, spot, specs.maturity)
    atm_iv = _atm_iv_at_maturity(clean_df, specs.maturity)

    # 1. Build suite of reasonable Heston calibrations under realistic desk perturbations.
    base_x0 = baseline_calib.params.as_array()
    jobs: list[tuple[str, dict[str, Any]]] = [
        # IV-space weighting
        ("Heston (IV-space objective)",
         {"clean_df": clean_df, "scheme": "iv", "use_global": False, "x0": base_x0}),
        # Inverse bid-ask spread weighting
        ("Heston (inverse-spread weighted)",
         {"clean_df": clean_df, "scheme": "inv_spread", "use_global": False, "x0": base_x0}),
        # Feller-constrained fit
        ("Heston (Feller-constrained)",
         {"clean_df": clean_df, "scheme": "vega_weighted", "use_global": True, "enforce_feller": True, "seed": seed + 1}),
    ]

    # Exclude short-dated expiries (< 30 days)
    sub_30d = clean_df[clean_df["maturity"] >= 30.0 / 365.0].copy()
    if len(sub_30d) >= 50:
        jobs.append(("Heston (drop <30d expiries)",
                     {"clean_df": sub_30d, "scheme": "vega_weighted", "use_global": True, "seed": seed + 2}))

    # Tighter spread & open interest liquidity filter
    tight_cfg = CleaningConfig(max_rel_spread=0.15, min_open_interest=50, min_volume_if_low_oi=20)
    tight_df, _, _, _ = clean_option_chain(raw_df, yield_curve, spot, snapshot_ts_et, config=tight_cfg)
    if len(tight_df) >= 50:
        jobs.append(("Heston (tight liquidity filter)",
                     {"clean_df": tight_df, "scheme": "vega_weighted", "use_global": True, "seed": seed + 3}))

    # Alternate local starting point (testing local-minimum sensitivity)
    alt_x0 = np.array([1.2, atm_iv**2 * 1.1, 0.55, -0.65, atm_iv**2 * 0.9])
    jobs.append(("Heston (alternate local start)",
                 {"clean_df": clean_df, "scheme": "vega_weighted", "use_global": False, "x0": alt_x0}))

    results = calibrate_many([{**job, "warn_on_issues": False} for _label, job in jobs], executor=executor)
    calibs: list[tuple[str, bool, CalibrationResult | None, HestonParams]] = [
        ("Heston (vega-weighted baseline)", True, baseline_calib, baseline_calib.params),
    ]
    calibs.extend((label, True, res, res.params) for (label, _job), res in zip(jobs, results))

    # Flat-vol Black-Scholes baseline (matched 6M ATM vol, zero skew / vol-of-vol)
    bs_params = HestonParams(kappa=1.0, theta=atm_iv**2, xi=1e-4, rho=0.0, v0=atm_iv**2)
    calibs.append(("Black-Scholes (flat ATM vol)", False, None, bs_params))

    # 2. Price the same exotics under every perturbation with common random numbers (fixed seed).
    rows: list[dict[str, object]] = []
    for label, is_heston_pert, cal_res, params in calibs:
        mc = price_exotics_mc(
            spot=spot,
            forward=f_t,
            discount=d_t,
            params=params,
            specs=specs,
            mode="sobol_bb_cv",
            n_paths_total=mc_paths,
            n_replicates=mc_replicates,
            seed=seed,
        )
        rows.append(
            {
                "scenario": label,
                "is_heston_perturbation": is_heston_pert,
                "vanilla_med_err_vp": cal_res.median_err_vol_pts if cal_res is not None else float("nan"),
                "vanilla_p90_err_vp": cal_res.p90_err_vol_pts if cal_res is not None else float("nan"),
                "in_spread_pct": cal_res.in_spread_pct if cal_res is not None else float("nan"),
                "kappa": params.kappa,
                "theta": params.theta,
                "xi": params.xi,
                "rho": params.rho,
                "v0": params.v0,
                "feller_satisfied": params.feller_satisfied,
                "vanilla_cos": mc.vanilla_cos,
                "down_and_out_price": mc.down_and_out_price,
                "down_and_out_se": mc.down_and_out_se,
                "asian_price": mc.asian_price,
                "asian_se": mc.asian_se,
            }
        )

    pert_df = pd.DataFrame(rows)
    base_do = float(pert_df.loc[0, "down_and_out_price"])
    base_as = float(pert_df.loc[0, "asian_price"])
    pert_df["do_diff_pct"] = (pert_df["down_and_out_price"] - base_do) / base_do * 100.0
    pert_df["asian_diff_pct"] = (pert_df["asian_price"] - base_as) / base_as * 100.0

    h_only = pert_df[pert_df["is_heston_perturbation"]]
    heston_do_spread_pct = float((h_only["down_and_out_price"].max() - h_only["down_and_out_price"].min()) / base_do * 100.0)
    heston_asian_spread_pct = float((h_only["asian_price"].max() - h_only["asian_price"].min()) / base_as * 100.0)
    max_exotic_spread_pct = max(heston_do_spread_pct, heston_asian_spread_pct)

    bs_row = pert_df[~pert_df["is_heston_perturbation"]].iloc[0]
    bs_do_diff = float(abs(bs_row["do_diff_pct"]))
    bs_as_diff = float(abs(bs_row["asian_diff_pct"]))

    # 3. SABR vs Heston wing extrapolation comparison on the expiry nearest target maturity.
    nearest_sabr = min(sabr_slices, key=lambda s: abs(s.maturity - specs.maturity))
    f_w = nearest_sabr.forward
    d_w = nearest_sabr.discount
    t_w = nearest_sabr.maturity
    k_grid = f_w * np.linspace(0.65, 1.25, 41)
    is_call_grid = k_grid >= f_w

    sabr_iv_grid = sabr_implied_vol(f_w, k_grid, t_w, nearest_sabr.params)
    heston_p_grid = heston_cos_price(f_w, k_grid, t_w, d_w, baseline_calib.params, is_call_grid)
    heston_iv_grid = implied_volatility(heston_p_grid, f_w, k_grid, t_w, d_w, is_call_grid)

    wing_df = pd.DataFrame(
        {
            "expiry": nearest_sabr.expiry,
            "maturity": t_w,
            "strike": k_grid,
            "moneyness": k_grid / f_w,
            "sabr_iv_pct": sabr_iv_grid * 100.0,
            "heston_iv_pct": heston_iv_grid * 100.0,
            "iv_diff_vp": (sabr_iv_grid - heston_iv_grid) * 100.0,
        }
    )

    # Compare deep-OTM 75%-80% put spread (proxy for crash digital) between SABR and Heston.
    k_lo, k_hi = 0.75 * f_w, 0.80 * f_w
    sabr_ps = float(
        bs_price(f_w, k_hi, t_w, d_w, sabr_implied_vol(f_w, k_hi, t_w, nearest_sabr.params), False)
        - bs_price(f_w, k_lo, t_w, d_w, sabr_implied_vol(f_w, k_lo, t_w, nearest_sabr.params), False)
    )
    h_puts = heston_cos_price(f_w, np.array([k_lo, k_hi]), t_w, d_w, baseline_calib.params, np.array([False, False]))
    heston_ps = float(h_puts[1] - h_puts[0])
    wing_digital_diff_pct = float(abs(sabr_ps - heston_ps) / max(heston_ps, 1e-6) * 100.0)

    return ModelRiskSummary(
        perturbations_df=pert_df,
        wing_comparison_df=wing_df,
        heston_do_spread_pct=heston_do_spread_pct,
        heston_asian_spread_pct=heston_asian_spread_pct,
        max_exotic_spread_pct=max_exotic_spread_pct,
        bs_vs_heston_do_diff_pct=bs_do_diff,
        bs_vs_heston_asian_diff_pct=bs_as_diff,
        wing_digital_sabr_vs_heston_pct=wing_digital_diff_pct,
    )
