"""Put-call parity forward extraction and discount-factor diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volsurf.data.rates import YieldCurve


def _trimmed_median(values: np.ndarray, trim_frac: float = 0.10) -> float:
    arr = np.sort(values)
    n = arr.size
    if n == 0:
        return float("nan")
    if n >= 5:
        k = int(np.floor(n * trim_frac))
        if 2 * k < n:
            arr = arr[k : n - k]
    return float(np.median(arr))


def extract_forwards(
    quotes_df: pd.DataFrame,
    yield_curve: YieldCurve,
    spot: float,
    max_rel_moneyness: float = 0.10,
    min_pairs: int = 3,
    max_pair_spread: float = 0.30,
) -> pd.DataFrame:
    """Infer per-expiry forwards F(T) from near-ATM put-call parity pairs.

    Expects quotes_df to contain columns: expiry, maturity, strike, option_type
    ('call'/'put'), bid, ask, mid, rel_spread.
    """
    records: list[dict[str, object]] = []

    for expiry, grp in quotes_df.groupby("expiry", sort=True):
        maturity = float(grp["maturity"].iloc[0])
        discount = float(yield_curve.discount_factor(maturity))
        zero_rate = float(yield_curve.zero_rate(maturity))

        liquid = grp[(grp["bid"] > 0.0) & (grp["ask"] > grp["bid"]) & (grp["rel_spread"] <= max_pair_spread)]
        calls = liquid[liquid["option_type"] == "call"][["strike", "mid", "rel_spread"]].rename(
            columns={"mid": "call_mid", "rel_spread": "call_spread"}
        )
        puts = liquid[liquid["option_type"] == "put"][["strike", "mid", "rel_spread"]].rename(
            columns={"mid": "put_mid", "rel_spread": "put_spread"}
        )
        pairs = calls.merge(puts, on="strike", how="inner")

        if not pairs.empty:
            # Center on the exact ATM forward strike minimizing |C - P| (CBOE VIX convention)
            # so long-dated forwards are not biased by centering around spot S0 or ITM early exercise.
            pairs = pairs.copy()
            pairs["abs_cp"] = (pairs["call_mid"] - pairs["put_mid"]).abs()
            near = pairs.nsmallest(max(min_pairs, 5), "abs_cp")
            atm_k = float(near["strike"].iloc[0])
            reg_pairs = pairs[np.abs(pairs["strike"].to_numpy() / atm_k - 1.0) <= max_rel_moneyness]
            if len(reg_pairs) < 4:
                reg_pairs = near
        else:
            near = pairs
            reg_pairs = pairs

        n_pairs = len(near)
        if n_pairs > 0:
            strikes = near["strike"].to_numpy(dtype=np.float64)
            c_minus_p = (near["call_mid"] - near["put_mid"]).to_numpy(dtype=np.float64)
            f_samples = strikes + c_minus_p / discount
            forward = _trimmed_median(f_samples)
            parity_residuals = c_minus_p - discount * (forward - strikes)
            median_abs_res = float(np.median(np.abs(parity_residuals)))
            forward_std = float(np.std(f_samples, ddof=1)) if n_pairs > 1 else 0.0
            forward_source = "put_call_parity"

            # Linear regression C - P = a + b * K around ATM gives parity-implied D_implied = -b.
            reg_k = reg_pairs["strike"].to_numpy(dtype=np.float64)
            reg_cp = (reg_pairs["call_mid"] - reg_pairs["put_mid"]).to_numpy(dtype=np.float64)
            if len(reg_pairs) >= 4 and np.ptp(reg_k) > 0.0:
                slope, _intercept = np.polyfit(reg_k, reg_cp, 1)
                d_implied = float(-slope)
                d_diff_bps = float((d_implied - discount) * 1e4)
            else:
                d_implied = float("nan")
                d_diff_bps = float("nan")
        else:
            forward = float(spot / discount)
            median_abs_res = float("nan")
            forward_std = float("nan")
            d_implied = float("nan")
            d_diff_bps = float("nan")
            forward_source = "fallback_spot"

        implied_div_yield = float(zero_rate - np.log(forward / spot) / maturity) if maturity > 0.0 else 0.0

        records.append(
            {
                "expiry": expiry,
                "maturity": maturity,
                "zero_rate": zero_rate,
                "discount": discount,
                "forward": forward,
                "implied_div_yield": implied_div_yield,
                "n_parity_pairs": int(n_pairs),
                "forward_std": forward_std,
                "parity_median_abs_res": median_abs_res,
                "discount_implied": d_implied,
                "discount_diff_bps": d_diff_bps,
                "forward_source": forward_source,
            }
        )

    return pd.DataFrame(records).sort_values("maturity").reset_index(drop=True)
