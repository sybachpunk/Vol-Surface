"""US Treasury yield curve download from FRED and zero-rate interpolation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import requests
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator

FRED_SERIES_TENORS: dict[str, float] = {
    "DGS1MO": 1.0 / 12.0,
    "DGS3MO": 0.25,
    "DGS6MO": 0.50,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS5": 5.0,
    "DGS10": 10.0,
}

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
TREASURY_CSV_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all"
    "?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv"
)
TREASURY_COL_MAP: dict[str, tuple[str, float]] = {
    "1 Mo": ("DGS1MO", 1.0 / 12.0),
    "3 Mo": ("DGS3MO", 0.25),
    "6 Mo": ("DGS6MO", 0.50),
    "1 Yr": ("DGS1", 1.0),
    "2 Yr": ("DGS2", 2.0),
    "5 Yr": ("DGS5", 5.0),
    "10 Yr": ("DGS10", 10.0),
}
_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def par_yield_to_continuous_zero(par_yield_pct: float, maturity: float) -> float:
    """Convert annualized Treasury par yield (in percent) to continuously compounded rate."""
    y = par_yield_pct / 100.0
    if maturity < 1.0:
        # Money-market / bill convention: simple annual compounding over T
        return float(np.log1p(y * maturity) / maturity)
    # Treasury notes/bonds pay semiannually
    return float(2.0 * np.log1p(0.5 * y))


class YieldCurve:
    """Monotone PCHIP-interpolated continuously compounded zero-rate curve."""

    def __init__(self, maturities: ArrayLike, zero_rates: ArrayLike, table: pd.DataFrame | None = None) -> None:
        mats = np.asarray(maturities, dtype=np.float64)
        rates = np.asarray(zero_rates, dtype=np.float64)
        if mats.ndim != 1 or rates.ndim != 1 or mats.size != rates.size or mats.size < 2:
            raise ValueError("YieldCurve requires 1D maturities and zero_rates of matching length >= 2.")
        order = np.argsort(mats)
        self.maturities = mats[order]
        self.zero_rates = rates[order]
        self._interp = PchipInterpolator(self.maturities, self.zero_rates, extrapolate=False)
        self.table = table

    def zero_rate(self, maturity: ArrayLike) -> NDArray[np.float64]:
        """Interpolate continuously compounded zero rate with flat wing extrapolation."""
        t = np.asarray(maturity, dtype=np.float64)
        t_clipped = np.clip(t, self.maturities[0], self.maturities[-1])
        return np.asarray(self._interp(t_clipped), dtype=np.float64)

    def discount_factor(self, maturity: ArrayLike) -> NDArray[np.float64]:
        """Compute discount factor D(T) = exp(-r(T) * T)."""
        t = np.asarray(maturity, dtype=np.float64)
        r = self.zero_rate(t)
        return np.exp(-r * t)

    def to_dataframe(self) -> pd.DataFrame:
        if self.table is not None:
            return self.table.copy()
        return pd.DataFrame(
            {
                "maturity_years": self.maturities,
                "zero_rate": self.zero_rates,
            }
        )

    def save_parquet(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_parquet(path, index=False)

    @classmethod
    def from_parquet(cls, path: str | Path) -> "YieldCurve":
        df = pd.read_parquet(path)
        return cls(df["maturity_years"].to_numpy(), df["zero_rate"].to_numpy(), table=df)


def fetch_treasury_gov_curve(
    as_of_date: str | None = None,
    timeout: float = 20.0,
) -> YieldCurve:
    """Download official US Treasury daily par yield curve CSV (same CMT series as FRED)."""
    target_dt = pd.Timestamp(as_of_date) if as_of_date is not None else pd.Timestamp.utcnow().tz_localize(None)
    years_to_try = [target_dt.year, target_dt.year - 1]
    frames: list[pd.DataFrame] = []
    for yr in years_to_try:
        url = TREASURY_CSV_URL.format(year=yr)
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
        if resp.ok and "Date" in resp.text[:200]:
            df_yr = pd.read_csv(io.StringIO(resp.text))
            frames.append(df_yr)
            if target_dt.month > 1:
                break

    if not frames:
        raise RuntimeError(f"Could not download US Treasury yield curve for {target_dt.date()}.")

    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    df = df[df["Date"] <= target_dt]
    if df.empty:
        raise RuntimeError(f"No US Treasury yield observations on or before {target_dt.date()}.")

    row = df.iloc[-1]
    obs_date = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d")
    rows: list[dict[str, object]] = []
    for col, (series, tenor) in TREASURY_COL_MAP.items():
        if col in row.index and pd.notna(row[col]):
            par_pct = float(row[col])
            rows.append(
                {
                    "series": series,
                    "maturity_years": float(tenor),
                    "par_yield_pct": par_pct,
                    "zero_rate": par_yield_to_continuous_zero(par_pct, float(tenor)),
                    "obs_date": obs_date,
                }
            )
    if len(rows) < 2:
        raise RuntimeError(f"Insufficient Treasury curve points on {obs_date}.")
    table = pd.DataFrame(rows).sort_values("maturity_years").reset_index(drop=True)
    return YieldCurve(table["maturity_years"].to_numpy(), table["zero_rate"].to_numpy(), table=table)


def fetch_fred_curve(
    as_of_date: str | None = None,
    series_tenors: Mapping[str, float] = FRED_SERIES_TENORS,
    timeout: float = 20.0,
) -> YieldCurve:
    """Download US Treasury constant-maturity yields from FRED, falling back to Treasury.gov CSV.

    Parameters
    ----------
    as_of_date : str, optional
        ISO date 'YYYY-MM-DD'. Selects the most recent non-missing observation on or
        before this date. If omitted, uses the latest available observation.
    """
    rows: list[dict[str, object]] = []
    target_dt = pd.Timestamp(as_of_date) if as_of_date is not None else None

    try:
        for series, tenor in series_tenors.items():
            url = FRED_CSV_URL.format(series=series)
            if target_dt is not None:
                start = (target_dt - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
                end = target_dt.strftime("%Y-%m-%d")
                url = f"{url}&cosd={start}&coed={end}"
            else:
                start = (pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
                url = f"{url}&cosd={start}"

            resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            date_col = df.columns[0]
            val_col = df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col])
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna(subset=[val_col])
            if target_dt is not None:
                df = df[df[date_col] <= target_dt]
            if df.empty:
                raise RuntimeError(f"No FRED observations found for {series} on or before {as_of_date}.")
            last = df.iloc[-1]
            par_pct = float(last[val_col])
            rows.append(
                {
                    "series": series,
                    "maturity_years": float(tenor),
                    "par_yield_pct": par_pct,
                    "zero_rate": par_yield_to_continuous_zero(par_pct, float(tenor)),
                    "obs_date": last[date_col].strftime("%Y-%m-%d"),
                }
            )
    except requests.RequestException:
        return fetch_treasury_gov_curve(as_of_date=as_of_date, timeout=timeout)

    table = pd.DataFrame(rows).sort_values("maturity_years").reset_index(drop=True)
    return YieldCurve(table["maturity_years"].to_numpy(), table["zero_rate"].to_numpy(), table=table)
