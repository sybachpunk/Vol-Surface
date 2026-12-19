"""Option chain cleaning, OTM selection, IV inversion, and static no-arbitrage checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volsurf.bs import bs_intrinsic, bs_vega
from volsurf.data.forwards import extract_forwards
from volsurf.data.rates import YieldCurve
from volsurf.iv import implied_volatility


@dataclass(frozen=True)
class CleaningConfig:
    """Explicit filter thresholds for equity option chain cleaning."""

    min_maturity_days: float = 7.0
    max_maturity_days: float = 730.0
    min_bid: float = 0.05
    max_rel_spread: float = 0.35
    min_open_interest: int = 10
    min_volume_if_low_oi: int = 5
    min_intrinsic_buffer: float = 1e-3
    min_log_moneyness: float = -0.55
    max_log_moneyness: float = 0.35
    min_quotes_per_expiry: int = 6
    max_iv: float = 3.0
    min_iv: float = 0.01


def compute_maturity_act365(expiries: pd.Series, snapshot_ts_et: pd.Timestamp) -> np.ndarray:
    """Compute ACT/365F time to expiry from exact ET snapshot time to 16:00 ET expiry close."""
    snap = pd.Timestamp(snapshot_ts_et)
    if snap.tzinfo is None:
        snap = snap.tz_localize("America/New_York")
    else:
        snap = snap.tz_convert("America/New_York")

    exp_dates = pd.to_datetime(expiries).dt.strftime("%Y-%m-%d")
    exp_ts = pd.to_datetime(exp_dates + " 16:00:00").dt.tz_localize("America/New_York")
    delta_seconds = (exp_ts - snap).dt.total_seconds().to_numpy(dtype=np.float64)
    return delta_seconds / (365.0 * 86400.0)


def check_static_arbitrage(clean_df: pd.DataFrame, tol: float = 1e-4) -> dict[str, object]:
    """Check static no-arbitrage conditions on a cleaned OTM surface.

    Checks:
      1. Strike monotonicity of parity-converted call prices per expiry.
      2. Butterfly convexity (non-decreasing call slope in strike) per expiry.
      3. Calendar monotonicity of total implied variance w(k, T) = sigma^2 * T across expiries.
    """
    mono_violations = 0
    butterfly_violations = 0
    calendar_violations = 0
    calendar_pairs_checked = 0

    per_expiry_slices: list[tuple[float, np.ndarray, np.ndarray]] = []

    for _expiry, grp in clean_df.groupby("expiry", sort=True):
        g = grp.sort_values("strike")
        k = g["strike"].to_numpy(dtype=np.float64)
        f = float(g["forward"].iloc[0])
        d = float(g["discount"].iloc[0])
        t = float(g["maturity"].iloc[0])
        mid = g["mid"].to_numpy(dtype=np.float64)
        is_call = (g["option_type"] == "call").to_numpy()

        # Convert OTM puts to equivalent call prices via put-call parity: C = P + D * (F - K).
        call_eq = np.where(is_call, mid, mid + d * (f - k))

        if k.size >= 2:
            dk = np.diff(k)
            dc = np.diff(call_eq)
            # Call price must be non-increasing in strike, and slope >= -D.
            mono_violations += int(np.sum(dc > tol))
            slopes = dc / dk
            if slopes.size >= 2:
                # Convexity: slopes must be non-decreasing in strike.
                butterfly_violations += int(np.sum(np.diff(slopes) < -tol))

        log_m = g["log_moneyness"].to_numpy(dtype=np.float64)
        tot_var = (g["iv"].to_numpy(dtype=np.float64) ** 2) * t
        order = np.argsort(log_m)
        per_expiry_slices.append((t, log_m[order], tot_var[order]))

    per_expiry_slices.sort(key=lambda item: item[0])
    grid_k = np.linspace(-0.20, 0.15, 15)
    for i in range(len(per_expiry_slices) - 1):
        _t1, k1, w1 = per_expiry_slices[i]
        _t2, k2, w2 = per_expiry_slices[i + 1]
        lo = max(k1[0], k2[0])
        hi = min(k1[-1], k2[-1])
        pts = grid_k[(grid_k >= lo) & (grid_k <= hi)]
        if pts.size == 0:
            continue
        w1_interp = np.interp(pts, k1, w1)
        w2_interp = np.interp(pts, k2, w2)
        calendar_pairs_checked += int(pts.size)
        calendar_violations += int(np.sum(w2_interp < w1_interp - tol))

    return {
        "monotonicity_violations": mono_violations,
        "butterfly_violations": butterfly_violations,
        "calendar_violations": calendar_violations,
        "calendar_points_checked": calendar_pairs_checked,
    }


def clean_option_chain(
    raw_df: pd.DataFrame,
    yield_curve: YieldCurve,
    spot: float,
    snapshot_ts_et: pd.Timestamp,
    config: CleaningConfig = CleaningConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run the full cleaning funnel, extract parity forwards, invert IVs, and run arbitrage checks."""
    funnel: list[dict[str, object]] = []

    def record(step: str, frame: pd.DataFrame, prev_count: int) -> int:
        count = len(frame)
        funnel.append(
            {
                "step": step,
                "quotes_remaining": count,
                "quotes_dropped": prev_count - count,
            }
        )
        return count

    df = raw_df.copy()
    prev = len(df)
    funnel.append({"step": "Raw chain quotes", "quotes_remaining": prev, "quotes_dropped": 0})

    df["option_type"] = df["option_type"].str.lower().str.strip()
    df["bid"] = pd.to_numeric(df["bid"], errors="coerce")
    df["ask"] = pd.to_numeric(df["ask"], errors="coerce")
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["open_interest"] = pd.to_numeric(df.get("open_interest", 0), errors="coerce").fillna(0)
    df["volume"] = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0)
    df["maturity"] = compute_maturity_act365(df["expiry"], snapshot_ts_et)

    # 1. Valid positive bid, uncrossed ask > bid, finite strike.
    df = df[
        df["strike"].notna()
        & (df["strike"] > 0.0)
        & (df["bid"] >= config.min_bid)
        & (df["ask"] > df["bid"])
    ].copy()
    prev = record(f"Valid bid >= {config.min_bid:.2f} and uncrossed", df, prev)

    # 2. Maturity filter.
    min_t = config.min_maturity_days / 365.0
    max_t = config.max_maturity_days / 365.0
    df = df[(df["maturity"] >= min_t) & (df["maturity"] <= max_t)].copy()
    prev = record(f"Maturity in [{config.min_maturity_days:.0f}d, {config.max_maturity_days:.0f}d]", df, prev)

    # 3. Relative bid-ask spread filter.
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["rel_spread"] = (df["ask"] - df["bid"]) / df["mid"]
    df = df[df["rel_spread"] <= config.max_rel_spread].copy()
    prev = record(f"Relative bid-ask spread <= {config.max_rel_spread:.0%}", df, prev)

    # 4. Liquidity filter (open interest or volume).
    df = df[
        (df["open_interest"] >= config.min_open_interest)
        | (df["volume"] >= config.min_volume_if_low_oi)
    ].copy()
    prev = record(
        f"Open interest >= {config.min_open_interest} or volume >= {config.min_volume_if_low_oi}",
        df,
        prev,
    )

    # Extract put-call parity forwards across all liquid quotes before dropping ITM options.
    forwards_df = extract_forwards(df, yield_curve=yield_curve, spot=spot)
    df = df.merge(
        forwards_df[["expiry", "forward", "discount", "zero_rate", "implied_div_yield"]],
        on="expiry",
        how="inner",
    )

    # 5. Out-of-the-money selection only (puts K < F, calls K >= F).
    is_otm = ((df["option_type"] == "put") & (df["strike"] < df["forward"])) | (
        (df["option_type"] == "call") & (df["strike"] >= df["forward"])
    )
    df = df[is_otm].copy()
    prev = record("Out-of-the-money options only (K < F puts, K >= F calls)", df, prev)

    # 6. Log-moneyness range guard and above discounted intrinsic value.
    df["log_moneyness"] = np.log(df["strike"] / df["forward"])
    is_call = (df["option_type"] == "call").to_numpy()
    intrinsic = bs_intrinsic(
        df["forward"].to_numpy(),
        df["strike"].to_numpy(),
        df["discount"].to_numpy(),
        is_call,
    )
    df["intrinsic"] = intrinsic
    df = df[
        (df["log_moneyness"] >= config.min_log_moneyness)
        & (df["log_moneyness"] <= config.max_log_moneyness)
        & (df["mid"] > df["intrinsic"] + config.min_intrinsic_buffer)
    ].copy()
    prev = record("Above intrinsic & within moneyness bounds", df, prev)

    # 7. Vectorized implied volatility inversion of mid, bid and ask together in one solver pass.
    is_call = (df["option_type"] == "call").to_numpy()
    f_arr = df["forward"].to_numpy(dtype=np.float64)
    k_arr = df["strike"].to_numpy(dtype=np.float64)
    t_arr = df["maturity"].to_numpy(dtype=np.float64)
    d_arr = df["discount"].to_numpy(dtype=np.float64)

    prices = np.stack([df[col].to_numpy(dtype=np.float64) for col in ("mid", "bid", "ask")])
    ivs = implied_volatility(prices, f_arr, k_arr, t_arr, d_arr, is_call)  # broadcasts to (3, n)
    df["iv"], df["iv_bid"], df["iv_ask"] = ivs[0], ivs[1], ivs[2]

    df = df[
        df["iv"].notna()
        & (df["iv"] >= config.min_iv)
        & (df["iv"] <= config.max_iv)
    ].copy()
    prev = record("Valid finite implied volatility", df, prev)

    # 8. Filter out quotes violating strike monotonicity on parity-converted call prices.
    # Walking up the strikes of each expiry, keep a quote unless its call-equivalent price exceeds
    # the running minimum of the kept quotes by more than 1e-4. A dropped quote is above that
    # minimum, so it never lowers it: the running minimum over kept quotes equals the running
    # minimum over all earlier quotes, which a grouped cummin computes without a Python loop.
    g = df.sort_values(["expiry", "strike"])
    call_eq = pd.Series(
        np.where(
            g["option_type"].to_numpy() == "call",
            g["mid"].to_numpy(),
            g["mid"].to_numpy() + g["discount"].to_numpy() * (g["forward"].to_numpy() - g["strike"].to_numpy()),
        ),
        index=g.index,
    )
    by_expiry = g["expiry"]
    prev_min = call_eq.groupby(by_expiry).cummin().groupby(by_expiry).shift(1, fill_value=np.inf)
    df = g[call_eq <= prev_min + 1e-4].copy()
    prev = record("Strike monotonicity (no call-equivalent price jumps)", df, prev)

    # 9. Keep expiries with enough strikes to fit a smile.
    counts = df.groupby("expiry")["strike"].transform("count")
    df = df[counts >= config.min_quotes_per_expiry].copy()
    prev = record(f"Expiries with >= {config.min_quotes_per_expiry} quotes", df, prev)

    # Compute Black-Scholes vega and half-spread in vol space for calibration weighting.
    df["vega"] = bs_vega(
        df["forward"].to_numpy(),
        df["strike"].to_numpy(),
        df["maturity"].to_numpy(),
        df["discount"].to_numpy(),
        df["iv"].to_numpy(),
    )
    iv_spread = df["iv_ask"] - df["iv_bid"]
    # Fallback where deep OTM bid IV was below intrinsic: approximate via price spread / vega.
    fallback_iv_spread = (df["ask"] - df["bid"]) / np.maximum(df["vega"], 1e-4)
    df["iv_spread"] = np.where(np.isfinite(iv_spread) & (iv_spread > 1e-5), iv_spread, fallback_iv_spread)

    # Keep only forwards matching surviving expiries.
    forwards_df = forwards_df[forwards_df["expiry"].isin(df["expiry"].unique())].reset_index(drop=True)
    df = df.sort_values(["maturity", "strike"]).reset_index(drop=True)

    arb_report = check_static_arbitrage(df)
    funnel_df = pd.DataFrame(funnel)
    return df, forwards_df, funnel_df, arb_report
