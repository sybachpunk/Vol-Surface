"""Plotting, summary.json export, and deterministic README.md rendering."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volsurf.calibrate import CalibrationResult
from volsurf.models.heston_cos import heston_cos_price
from volsurf.iv import implied_volatility
from volsurf.models.sabr import SABRSliceResult, sabr_implied_vol
from volsurf.sensitivity import ModelRiskSummary

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_raw_iv_surface(clean_df: pd.DataFrame, ticker: str, snap_date: str, out_path: Path) -> None:
    """Plot 3D raw implied volatility surface alongside representative expiry smiles."""
    fig = plt.figure(figsize=(13, 5.2))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sc = ax1.scatter(
        clean_df["log_moneyness"],
        clean_df["maturity"],
        clean_df["iv"] * 100.0,
        c=clean_df["iv"] * 100.0,
        cmap="viridis",
        s=8,
        alpha=0.85,
    )
    ax1.set_xlabel("Log-moneyness ln(K/F)")
    ax1.set_ylabel("Maturity (years)")
    ax1.set_zlabel("Implied Volatility (%)")
    ax1.set_title(f"{ticker} Raw OTM IV Surface ({snap_date})")
    fig.colorbar(sc, ax=ax1, shrink=0.65, pad=0.1, label="IV (%)")

    ax2 = fig.add_subplot(1, 2, 2)
    expiries = clean_df.groupby("expiry")["maturity"].first().sort_values()
    pick_idx = np.linspace(0, len(expiries) - 1, min(6, len(expiries)), dtype=int)
    picked = expiries.iloc[pick_idx]
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(picked)))
    for (exp, mat), col in zip(picked.items(), colors):
        sub = clean_df[clean_df["expiry"] == exp].sort_values("log_moneyness")
        ax2.plot(
            sub["log_moneyness"],
            sub["iv"] * 100.0,
            marker="o",
            markersize=3,
            linewidth=1.4,
            color=col,
            label=f"{exp} ({mat * 365:.0f}d)",
        )
    ax2.axvline(0.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xlabel("Log-moneyness ln(K/F)")
    ax2.set_ylabel("Implied Volatility (%)")
    ax2.set_title("Smile Term Structure Across Representative Expiries")
    ax2.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sabr_smiles(
    clean_df: pd.DataFrame,
    sabr_slices: list[SABRSliceResult],
    heston_calib: CalibrationResult,
    out_path: Path,
) -> None:
    """Plot SABR and Heston smiles against market quotes for four representative expiries."""
    sorted_slices = sorted(sabr_slices, key=lambda s: s.maturity)
    pick_idx = np.linspace(0, len(sorted_slices) - 1, min(4, len(sorted_slices)), dtype=int)
    chosen = [sorted_slices[i] for i in pick_idx]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    for ax, sl in zip(axes.ravel(), chosen):
        sub = clean_df[clean_df["expiry"] == sl.expiry].sort_values("strike")
        k_mkt = sub["strike"].to_numpy(dtype=np.float64)
        iv_mkt = sub["iv"].to_numpy(dtype=np.float64) * 100.0
        k_grid = np.linspace(k_mkt.min(), k_mkt.max(), 120)

        sabr_curve = sabr_implied_vol(sl.forward, k_grid, sl.maturity, sl.params) * 100.0
        ic_grid = k_grid >= sl.forward
        h_prices = heston_cos_price(sl.forward, k_grid, sl.maturity, sl.discount, heston_calib.params, ic_grid)
        h_curve = implied_volatility(h_prices, sl.forward, k_grid, sl.maturity, sl.discount, ic_grid) * 100.0

        ax.scatter(k_mkt / sl.forward, iv_mkt, s=16, color="#1f2937", label="Market mid IV", zorder=4)
        ax.plot(k_grid / sl.forward, sabr_curve, color="#2563eb", linewidth=2.0, label="SABR (Hagan 2002)")
        ax.plot(k_grid / sl.forward, h_curve, color="#dc2626", linestyle="--", linewidth=1.8, label="Heston (joint fit)")
        ax.axvline(1.0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(
            f"Expiry {sl.expiry} (T={sl.maturity:.2f}y)\n"
            f"SABR med={sl.median_err_vol_pts:.2f} vp, rho={sl.params.rho:.2f}, nu={sl.params.nu:.2f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Moneyness K / F")
        ax.set_ylabel("Implied Volatility (%)")
        ax.legend(fontsize=8)

    fig.suptitle("Per-Expiry SABR Smiles vs Joint Heston Surface Fit", y=1.01, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_heston_calibration_heatmap(heston_calib: CalibrationResult, out_path: Path) -> None:
    """Plot strike-by-expiry calibration error heatmap and per-expiry error breakdown."""
    qdf = heston_calib.quote_errors_df.copy()
    qdf["moneyness_bin"] = pd.cut(
        qdf["log_moneyness"],
        bins=np.linspace(-0.35, 0.25, 13),
    )

    # Select up to 14 evenly spaced expiries for readable y-axis labels.
    exp_order = heston_calib.per_expiry_df["expiry"].tolist()
    if len(exp_order) > 14:
        pick = np.linspace(0, len(exp_order) - 1, 14, dtype=int)
        exp_sub = [exp_order[i] for i in pick]
    else:
        exp_sub = exp_order

    piv = (
        qdf[qdf["expiry"].isin(exp_sub)]
        .pivot_table(index="expiry", columns="moneyness_bin", values="err_vol_pts", aggfunc="median", observed=False)
        .reindex(exp_sub)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    vmax = max(1.5, float(np.nanpercentile(np.abs(piv.to_numpy()), 95)))
    im = ax1.imshow(piv.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax1.set_yticks(np.arange(len(piv.index)))
    ax1.set_yticklabels(piv.index, fontsize=8)
    ax1.set_xticks(np.arange(len(piv.columns)))
    ax1.set_xticklabels([f"{c.mid:.2f}" for c in piv.columns], rotation=45, ha="right", fontsize=8)
    ax1.set_xlabel("Log-moneyness ln(K/F) bin midpoint")
    ax1.set_ylabel("Expiry")
    ax1.set_title("Heston Signed Fit Error (Model - Market, vol points)")
    fig.colorbar(im, ax=ax1, label="Error (vol points)")

    pe = heston_calib.per_expiry_df
    x_pos = np.arange(len(pe))
    ax2.bar(x_pos - 0.18, pe["median_err_vol_pts"], width=0.36, color="#2563eb", label="Median |error|")
    ax2.bar(x_pos + 0.18, pe["p90_err_vol_pts"], width=0.36, color="#f59e0b", alpha=0.85, label="90th pct |error|")
    tick_step = max(1, len(pe) // 8)
    ax2.set_xticks(x_pos[::tick_step])
    ax2.set_xticklabels([f"{m*365:.0f}d" for m in pe["maturity"].iloc[::tick_step]], rotation=45, ha="right", fontsize=8)
    ax2.set_xlabel("Time to expiry")
    ax2.set_ylabel("Fit error (vol points)")
    ax2.set_title(
        f"Error Across Expiries (overall med={heston_calib.median_err_vol_pts:.2f}, "
        f"p90={heston_calib.p90_err_vol_pts:.2f} vp)"
    )
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_mc_convergence(conv_rows: list[dict[str, object]], out_path: Path) -> None:
    """Plot log-log standard error and error vs path count for Plain, Sobol+BB, and Sobol+BB+CV."""
    df = pd.DataFrame(conv_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    styles = {
        "plain": ("Plain pseudo-random", "#6b7280", "o", "--"),
        "sobol_bb": ("Scrambled Sobol + Brownian bridge", "#2563eb", "s", "-."),
        "sobol_bb_cv": ("Scrambled Sobol + bridge + exact CV", "#059669", "^", "-"),
    }

    for ax, se_col, err_col, title in (
        (ax1, "do_se", "do_err", "Down-and-Out Call (COS Vanilla CV)"),
        (ax2, "asian_se", "asian_err", "Arithmetic Asian (Exact Heston Geom Asian CV)"),
    ):
        for mode, (label, color, marker, ls) in styles.items():
            sub = df[df["mode"] == mode].sort_values("n_paths")
            n_vals = sub["n_paths"].to_numpy(dtype=np.float64)
            se_vals = np.maximum(sub[se_col].to_numpy(dtype=np.float64), 1e-6)
            err_vals = np.maximum(sub[err_col].to_numpy(dtype=np.float64), 1e-6)
            ax.loglog(n_vals, se_vals, color=color, marker=marker, linestyle=ls, linewidth=2.0, label=f"{label} (SE)")
            ax.loglog(n_vals, err_vals, color=color, marker=marker, linestyle=":", alpha=0.45, linewidth=1.1)

        # Reference O(N^-1/2) slope anchored at first plain SE point.
        plain_sub = df[df["mode"] == "plain"].sort_values("n_paths")
        n0 = float(plain_sub["n_paths"].iloc[0])
        y0 = float(plain_sub[se_col].iloc[0])
        n_ref = plain_sub["n_paths"].to_numpy(dtype=np.float64)
        ax.loglog(n_ref, y0 * (n_ref / n0) ** (-0.5), color="black", linestyle=":", alpha=0.4, label=r"$O(N^{-1/2})$ slope")

        ax.set_xlabel("Total Monte Carlo paths N")
        ax.set_ylabel("Standard error / |price - reference| ($)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Monte Carlo Variance Reduction: Solid/Dashed = Replicate SE, Dotted = |Error vs Ref|", y=1.01, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_risk(model_risk: ModelRiskSummary, out_path: Path) -> None:
    """Plot exotic price sensitivity across calibrations and SABR vs Heston wing extrapolation."""
    pdf = model_risk.perturbations_df.copy()
    wdf = model_risk.wing_comparison_df.copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    y = np.arange(len(pdf))
    h = 0.36
    ax1.barh(y - h / 2, pdf["do_diff_pct"], height=h, color="#dc2626", alpha=0.88, label="Down-and-out call (% vs base)")
    ax1.barh(y + h / 2, pdf["asian_diff_pct"], height=h, color="#2563eb", alpha=0.88, label="Arithmetic Asian (% vs base)")
    ax1.axvline(0.0, color="black", linewidth=0.9)

    labels = []
    for _, row in pdf.iterrows():
        if np.isfinite(row["vanilla_med_err_vp"]):
            labels.append(f"{row['scenario']}\n(vanilla med={row['vanilla_med_err_vp']:.2f} vp)")
        else:
            labels.append(str(row["scenario"]))
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Exotic price shift relative to baseline Heston (%)")
    ax1.set_title(
        f"Exotic Price Sensitivity (Heston spread: DO={model_risk.heston_do_spread_pct:.1f}%, "
        f"Asian={model_risk.heston_asian_spread_pct:.1f}%)"
    )
    ax1.legend(fontsize=8, loc="lower right")

    ax2.plot(wdf["moneyness"], wdf["sabr_iv_pct"], color="#2563eb", linewidth=2.0, label="SABR (Hagan 2002)")
    ax2.plot(wdf["moneyness"], wdf["heston_iv_pct"], color="#dc2626", linestyle="--", linewidth=2.0, label="Heston (joint surface)")
    ax2.axvline(1.0, color="gray", linestyle=":", linewidth=0.9)
    ax2.axvspan(0.65, 0.80, color="#fef3c7", alpha=0.5, label="Deep crash wing (65%-80%)")
    ax2.set_xlabel("Moneyness K / F")
    ax2.set_ylabel("Implied Volatility (%)")
    ax2.set_title(
        f"Wing Extrapolation ({wdf['expiry'].iloc[0]}): 75-80% Put Spread Diff = "
        f"{model_risk.wing_digital_sabr_vs_heston_pct:.1f}%"
    )
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_summary_json(summary: dict[str, Any], out_path: Path) -> None:
    """Persist structured metrics to reports/summary.json."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)


def render_readme_from_summary(
    template_path: str | Path = "README.template.md",
    summary_path: str | Path = "reports/summary.json",
    output_path: str | Path = "README.md",
) -> str:
    """Render README.md deterministically from README.template.md and reports/summary.json."""
    template = Path(template_path).read_text(encoding="utf-8")
    with Path(summary_path).open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    flat_values: dict[str, str] = {}
    for k, v in summary.get("readme_fields", {}).items():
        flat_values[k] = str(v)

    rendered = template
    for key, val in flat_values.items():
        rendered = rendered.replace("{{" + key + "}}", val)

    unresolved = re.findall(r"\{\{[^}]+\}\}", rendered)
    if unresolved:
        raise RuntimeError(f"Unresolved placeholders remaining in README.md: {sorted(set(unresolved))}")

    Path(output_path).write_text(rendered, encoding="utf-8")
    return rendered
