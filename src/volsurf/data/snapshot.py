"""Option chain + spot + US Treasury curve snapshot capture and offline loading."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from volsurf.data.rates import YieldCurve, fetch_fred_curve

PUBLIC_HIST_BASE = (
    "https://github.com/anahatsingh-ui/options-dataset-hist/raw/main/{ticker_lower}"
)


def _normalize_chain_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize chain schema across yfinance and public historical Parquet sources."""
    col_map = {
        "expiration": "expiry",
        "type": "option_type",
        "openInterest": "open_interest",
        "lastPrice": "last",
        "contractSymbol": "contract_id",
        "impliedVolatility": "vendor_iv",
        "implied_volatility": "vendor_iv",
    }
    out = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}).copy()
    out["expiry"] = pd.to_datetime(out["expiry"]).dt.strftime("%Y-%m-%d")
    out["option_type"] = out["option_type"].str.lower().str.strip()
    keep_cols = [
        "contract_id",
        "expiry",
        "strike",
        "option_type",
        "bid",
        "ask",
        "last",
        "volume",
        "open_interest",
    ]
    if "vendor_iv" in out.columns:
        keep_cols.append("vendor_iv")
    for col in keep_cols:
        if col not in out.columns:
            out[col] = pd.NA
    return out[keep_cols].reset_index(drop=True)


def save_snapshot_bundle(
    output_dir: Path,
    chain_df: pd.DataFrame,
    yield_curve: YieldCurve,
    metadata: dict[str, Any],
) -> Path:
    """Persist a self-contained snapshot folder (chain.parquet, rates.parquet, metadata.json)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chain_df.to_parquet(output_dir / "chain.parquet", index=False)
    yield_curve.save_parquet(output_dir / "rates.parquet")
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)
    return output_dir


def load_snapshot(snapshot_dir: str | Path) -> tuple[pd.DataFrame, YieldCurve, dict[str, Any]]:
    """Load an offline committed snapshot bundle."""
    path = Path(snapshot_dir)
    chain_df = pd.read_parquet(path / "chain.parquet")
    yield_curve = YieldCurve.from_parquet(path / "rates.parquet")
    with (path / "metadata.json").open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    return chain_df, yield_curve, metadata


def list_snapshots(root_dir: str | Path = "data/snapshots") -> list[Path]:
    """Return sorted snapshot directories containing chain.parquet and metadata.json."""
    root = Path(root_dir)
    if not root.exists():
        return []
    return sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "chain.parquet").exists() and (p / "metadata.json").exists()
    )


def capture_yfinance_snapshot(
    ticker: str = "SPY",
    output_root: str | Path = "data/snapshots",
    allow_after_hours: bool = False,
) -> Path:
    """Capture a live option chain from yfinance alongside spot and Treasury curve."""
    now_utc = pd.Timestamp.now(tz="UTC")
    now_et = now_utc.tz_convert("America/New_York")
    tkr = yf.Ticker(ticker)
    hist = tkr.history(period="5d")
    if hist.empty:
        raise RuntimeError(f"Unable to retrieve spot price for {ticker} from yfinance.")
    spot = float(hist["Close"].iloc[-1])

    expiries = list(tkr.options)
    if not expiries:
        raise RuntimeError(f"No option expiries returned by yfinance for {ticker}.")

    frames: list[pd.DataFrame] = []
    for exp in expiries:
        oc = tkr.option_chain(exp)
        for opt_type, part in (("call", oc.calls), ("put", oc.puts)):
            sub = part.copy()
            sub["expiry"] = exp
            sub["option_type"] = opt_type
            frames.append(sub)

    raw = _normalize_chain_columns(pd.concat(frames, ignore_index=True))
    zero_frac = float(((raw["bid"].fillna(0.0) <= 0.0) & (raw["ask"].fillna(0.0) <= 0.0)).mean())
    if zero_frac > 0.90 and not allow_after_hours:
        raise RuntimeError(
            f"Aborting yfinance snapshot for {ticker}: {zero_frac:.1%} of quotes have zero bid/ask "
            "(capture during regular US market hours 09:30-16:00 ET)."
        )

    yield_curve = fetch_fred_curve(as_of_date=now_et.strftime("%Y-%m-%d"))
    stamp = now_et.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_root) / f"{ticker.upper()}_{stamp}"
    metadata = {
        "ticker": ticker.upper(),
        "spot": spot,
        "snapshot_date": now_et.strftime("%Y-%m-%d"),
        "snapshot_ts_utc": now_utc.isoformat(),
        "snapshot_ts_et": now_et.isoformat(),
        "source": "yfinance_live",
        "zero_bid_ask_fraction": zero_frac,
        "n_raw_quotes": int(len(raw)),
    }
    return save_snapshot_bundle(out_dir, raw, yield_curve, metadata)


def extract_historical_snapshots(
    ticker: str,
    dates: list[str],
    year: int,
    output_root: str | Path = "data/snapshots",
    timeout: float = 120.0,
) -> list[Path]:
    """Download public historical EOD option chains and extract matched daily snapshots."""
    base = PUBLIC_HIST_BASE.format(ticker_lower=ticker.lower())
    opt_url = f"{base}/options_{year}.parquet"
    und_url = f"{base}/underlying_prices.parquet"

    und_resp = requests.get(und_url, timeout=timeout)
    und_resp.raise_for_status()
    und_df = pd.read_parquet(io.BytesIO(und_resp.content))
    und_df["date_str"] = pd.to_datetime(und_df["date"]).dt.strftime("%Y-%m-%d")

    opt_resp = requests.get(opt_url, timeout=timeout)
    opt_resp.raise_for_status()
    opt_df = pd.read_parquet(io.BytesIO(opt_resp.content))
    opt_df["date_str"] = pd.to_datetime(opt_df["date"]).dt.strftime("%Y-%m-%d")

    saved: list[Path] = []
    for target_date in dates:
        day_df = opt_df[opt_df["date_str"] == target_date]
        if day_df.empty:
            available = sorted(opt_df["date_str"].unique())
            nearest = min(available, key=lambda d: abs((pd.Timestamp(d) - pd.Timestamp(target_date)).days))
            target_date = nearest
            day_df = opt_df[opt_df["date_str"] == target_date]

        und_row = und_df[und_df["date_str"] == target_date]
        if und_row.empty:
            raise RuntimeError(f"No underlying close price for {ticker} on {target_date}.")
        price_col = "close" if "close" in und_row.columns else "adjusted_close"
        spot = float(und_row[price_col].iloc[-1])

        chain = _normalize_chain_columns(day_df)
        yield_curve = fetch_fred_curve(as_of_date=target_date)

        snap_et = pd.Timestamp(f"{target_date} 16:00:00", tz="America/New_York")
        snap_utc = snap_et.tz_convert("UTC")
        stamp = snap_et.strftime("%Y%m%d_%H%M%S")
        out_dir = Path(output_root) / f"{ticker.upper()}_{stamp}"
        metadata = {
            "ticker": ticker.upper(),
            "spot": spot,
            "snapshot_date": target_date,
            "snapshot_ts_utc": snap_utc.isoformat(),
            "snapshot_ts_et": snap_et.isoformat(),
            "source": "public_options_dataset_hist_eod",
            "n_raw_quotes": int(len(chain)),
        }
        saved.append(save_snapshot_bundle(out_dir, chain, yield_curve, metadata))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture live or public historical option snapshots.")
    parser.add_argument("--mode", choices=["live", "historical"], default="live")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--dates", nargs="+", default=["2024-06-14", "2024-10-15"])
    parser.add_argument("--output", default="data/snapshots")
    args = parser.parse_args()

    if args.mode == "live":
        path = capture_yfinance_snapshot(ticker=args.ticker, output_root=args.output)
        print(f"Saved live snapshot to {path}")
    else:
        paths = extract_historical_snapshots(
            ticker=args.ticker, dates=args.dates, year=args.year, output_root=args.output
        )
        for p in paths:
            print(f"Saved historical snapshot to {p}")


if __name__ == "__main__":
    main()
