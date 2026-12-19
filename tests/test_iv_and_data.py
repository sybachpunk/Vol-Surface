"""Tests for Black-Scholes, vectorized IV inversion, QuantLib oracle, and offline snapshot cleaning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import QuantLib as ql
from hypothesis import given, settings
from hypothesis import strategies as st

from volsurf.bs import bs_price
from volsurf.data.clean import clean_option_chain
from volsurf.data.snapshot import list_snapshots, load_snapshot
from volsurf.iv import implied_volatility


@given(
    forward=st.floats(min_value=50.0, max_value=1000.0),
    moneyness=st.floats(min_value=0.75, max_value=1.25),
    maturity=st.floats(min_value=0.02, max_value=3.0),
    rate=st.floats(min_value=0.0, max_value=0.08),
    vol=st.floats(min_value=0.05, max_value=1.2),
    is_call=st.booleans(),
)
@settings(max_examples=80, deadline=None)
def test_iv_roundtrip_hypothesis(
    forward: float,
    moneyness: float,
    maturity: float,
    rate: float,
    vol: float,
    is_call: bool,
) -> None:
    strike = forward * moneyness
    discount = float(np.exp(-rate * maturity))
    price = float(bs_price(forward, strike, maturity, discount, vol, is_call))
    iv = float(implied_volatility(price, forward, strike, maturity, discount, is_call))
    if np.isfinite(iv):
        repriced = float(bs_price(forward, strike, maturity, discount, iv, is_call))
        assert abs(repriced - price) < 1e-10


def test_bs_put_call_parity_monotonicity_convexity() -> None:
    forward, maturity, discount, vol = 500.0, 0.75, 0.965, 0.22
    strikes = np.linspace(350.0, 650.0, 31)
    calls = bs_price(forward, strikes, maturity, discount, vol, True)
    puts = bs_price(forward, strikes, maturity, discount, vol, False)

    # Put-call parity: C - P = D * (F - K)
    np.testing.assert_allclose(calls - puts, discount * (forward - strikes), atol=1e-11)
    # Call monotonicity and convexity
    assert np.all(np.diff(calls) <= 1e-11)
    assert np.all(np.diff(calls, n=2) >= -1e-11)
    # Put monotonicity and convexity
    assert np.all(np.diff(puts) >= -1e-11)
    assert np.all(np.diff(puts, n=2) >= -1e-11)


def test_iv_matches_quantlib_oracle() -> None:
    today = ql.Date(14, 6, 2024)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    spot, r, q = 540.0, 0.05, 0.013
    r_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    q_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc))
    spot_h = ql.QuoteHandle(ql.SimpleQuote(spot))

    for days in (30, 180, 365):
        mat_date = today + days
        t = dc.yearFraction(today, mat_date)
        d = float(np.exp(-r * t))
        f = float(spot * np.exp((r - q) * t))
        for k in (460.0, 540.0, 620.0):
            for is_call in (True, False):
                true_vol = 0.24
                vol_ts = ql.BlackVolTermStructureHandle(
                    ql.BlackConstantVol(today, ql.NullCalendar(), true_vol, dc)
                )
                proc = ql.BlackScholesMertonProcess(spot_h, q_ts, r_ts, vol_ts)
                opt = ql.VanillaOption(
                    ql.PlainVanillaPayoff(ql.Option.Call if is_call else ql.Option.Put, k),
                    ql.EuropeanExercise(mat_date),
                )
                opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
                ql_price = opt.NPV()
                iv = float(implied_volatility(ql_price, f, k, t, d, is_call))
                assert abs(iv - true_vol) < 1e-9


def test_iv_rejects_below_intrinsic_and_above_upper_bound() -> None:
    f, k, t, d = 100.0, 90.0, 0.5, 0.98
    intrinsic_call = d * (f - k)
    bad_prices = np.array([-1.0, 0.0, intrinsic_call - 1e-3, intrinsic_call, d * f + 0.01])
    ivs = implied_volatility(bad_prices, f, k, t, d, True)
    assert np.all(np.isnan(ivs))


def test_offline_committed_snapshots_clean_and_roundtrip() -> None:
    snaps = list_snapshots(Path("data/snapshots"))
    assert len(snaps) >= 2, "Expected at least two committed offline snapshots."
    for snap in snaps:
        raw, curve, meta = load_snapshot(snap)
        clean, fwds, funnel, arb = clean_option_chain(
            raw, curve, float(meta["spot"]), pd.Timestamp(meta["snapshot_ts_et"])
        )
        assert len(clean) > 200
        assert len(fwds) >= 5
        assert funnel["quotes_remaining"].iloc[-1] == len(clean)
        assert arb["monotonicity_violations"] == 0

        is_call = (clean["option_type"] == "call").to_numpy()
        repriced = bs_price(
            clean["forward"].to_numpy(),
            clean["strike"].to_numpy(),
            clean["maturity"].to_numpy(),
            clean["discount"].to_numpy(),
            clean["iv"].to_numpy(),
            is_call,
        )
        assert float(np.max(np.abs(repriced - clean["mid"].to_numpy()))) < 1e-10
