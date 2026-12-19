"""Global-then-local Heston surface calibration with analytic gradients and diagnostics."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares

from volsurf.bs import bs_vega
from volsurf.iv import implied_volatility
from volsurf.models.heston_cf import HestonParams
from volsurf.models.heston_cos import CosGrid, build_cos_grid, cos_truncation_bounds, heston_cos_price
from volsurf.models.heston_grad import heston_cos_iv_and_grad, heston_cos_price_and_grad

# A map-like callable (e.g. ProcessPoolExecutor.map) that differential_evolution can use as `workers`.
MapLike = Callable[[Callable[[Any], Any], Iterable[Any]], Iterator[Any]]

WeightScheme = Literal["iv", "vega_weighted", "inv_spread", "price"]

DEFAULT_LOWER_BOUNDS = np.array([0.05, 1e-4, 1e-3, -0.995, 1e-4], dtype=np.float64)
DEFAULT_UPPER_BOUNDS = np.array([20.0, 1.5, 5.0, 0.995, 1.5], dtype=np.float64)
PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")


@dataclass(frozen=True)
class ExpirySlice:
    """Pre-grouped expiry arrays for single-pass vectorized COS evaluation."""

    expiry: str
    maturity: float
    forward: float
    discount: float
    strikes: np.ndarray
    is_call: np.ndarray
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    iv: np.ndarray
    iv_bid: np.ndarray
    iv_ask: np.ndarray
    vega: np.ndarray
    idx: np.ndarray

    @property
    def log_fk(self) -> np.ndarray:
        """Log-moneyness ln(F / K) used by the COS expansion."""
        return np.log(self.forward / self.strikes)


@dataclass
class CalibrationResult:
    """Structured output of a Heston calibration with loud failure and bound-hit flags."""

    params: HestonParams
    scheme: WeightScheme
    enforce_feller: bool
    use_analytic_grad: bool
    converged: bool
    status_message: str
    bound_hits: list[str]
    feller_satisfied: bool
    feller_ratio: float
    runtime_s: float
    n_fev: int
    n_jev: int
    n_surface_evals: int
    n_quotes: int
    median_err_vol_pts: float
    p90_err_vol_pts: float
    rmse_vol_pts: float
    max_err_vol_pts: float
    in_spread_pct: float
    per_expiry_df: pd.DataFrame = field(repr=False)
    quote_errors_df: pd.DataFrame = field(repr=False)


def prepare_expiry_slices(clean_df: pd.DataFrame) -> list[ExpirySlice]:
    """Group cleaned option quotes into per-expiry vectorized slices."""
    slices: list[ExpirySlice] = []
    df = clean_df.reset_index(drop=True)
    for expiry, grp in df.groupby("expiry", sort=True):
        idx = grp.index.to_numpy(dtype=np.int64)
        f = float(grp["forward"].iloc[0])
        d = float(grp["discount"].iloc[0])
        t = float(grp["maturity"].iloc[0])
        k = grp["strike"].to_numpy(dtype=np.float64)
        is_call = (grp["option_type"] == "call").to_numpy()
        mid = grp["mid"].to_numpy(dtype=np.float64)
        bid = grp["bid"].to_numpy(dtype=np.float64) if "bid" in grp.columns else mid
        ask = grp["ask"].to_numpy(dtype=np.float64) if "ask" in grp.columns else mid
        iv = grp["iv"].to_numpy(dtype=np.float64)
        iv_bid = grp["iv_bid"].to_numpy(dtype=np.float64) if "iv_bid" in grp.columns else np.full_like(iv, np.nan)
        iv_ask = grp["iv_ask"].to_numpy(dtype=np.float64) if "iv_ask" in grp.columns else np.full_like(iv, np.nan)
        if "vega" in grp.columns:
            vega = grp["vega"].to_numpy(dtype=np.float64)
        else:
            vega = bs_vega(f, k, t, d, iv)
        slices.append(
            ExpirySlice(
                expiry=str(expiry),
                maturity=t,
                forward=f,
                discount=d,
                strikes=k,
                is_call=is_call,
                mid=mid,
                bid=bid,
                ask=ask,
                iv=iv,
                iv_bid=iv_bid,
                iv_ask=iv_ask,
                vega=vega,
                idx=idx,
            )
        )
    slices.sort(key=lambda s: s.maturity)
    return slices


def evaluate_surface(
    slices: list[ExpirySlice],
    params: HestonParams,
    n_terms: int = 256,
    truncation_l: float = 14.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Price every quote in slices and return (model_prices, model_ivs) aligned to row index."""
    n_total = sum(s.strikes.size for s in slices)
    prices_all = np.empty(n_total, dtype=np.float64)
    ivs_all = np.empty(n_total, dtype=np.float64)
    for s in slices:
        mp = heston_cos_price(
            s.forward,
            s.strikes,
            s.maturity,
            s.discount,
            params,
            s.is_call,
            n_terms=n_terms,
            truncation_l=truncation_l,
        )
        miv = implied_volatility(mp, s.forward, s.strikes, s.maturity, s.discount, s.is_call)
        prices_all[s.idx] = mp
        ivs_all[s.idx] = miv
    return prices_all, ivs_all


def _detect_bound_hits(
    x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    names: tuple[str, ...] = PARAM_NAMES,
    rel_tol: float = 1e-4,
) -> list[str]:
    hits: list[str] = []
    for name, val, lo, hi in zip(names, x, lb, ub):
        tol = rel_tol * max(1.0, abs(hi - lo))
        if val <= lo + tol:
            hits.append(f"{name}_lower")
        elif val >= hi - tol:
            hits.append(f"{name}_upper")
    return hits


def _build_residual_and_jac(
    slices: list[ExpirySlice],
    scheme: WeightScheme,
    n_terms: int = 256,
    truncation_l: float = 14.0,
    max_n_terms: int = 512,
    vega_floor: float = 1e-2,
    spread_floor: float = 0.02,
    always_jac: bool = False,
    reuse_cos_grid: bool = True,
    grid_margin: float = 0.10,
    grid_max_width_ratio: float = 1.5,
):
    """Build cached (fun, jac) pair sharing one COS pass per parameter vector x.

    always_jac : compute the analytic Jacobian on every fun call. Trust-region solvers call
        jac at the point fun just evaluated, so this replaces a second full pricing pass with
        the (much cheaper) gradient terms of the first.
    reuse_cos_grid : keep one COS grid (interval, terms, strike phases) per expiry across
        evaluations. A grid is rebuilt, padded by grid_margin of the required width on each
        side, only when the cumulant interval required by the current parameters leaves it or
        becomes narrower than 1 / grid_max_width_ratio of it, so accuracy matches a fresh grid
        while most evaluations skip the (M, N) phase matrix entirely.
    """
    n_total = sum(s.strikes.size for s in slices)
    cache: dict[str, object] = {"x": None, "res": None, "jac": None}
    counters = {"fev": 0, "jev": 0, "grid_builds": 0}
    log_fks = [s.log_fk for s in slices]
    grids: list[CosGrid | None] = [None] * len(slices)

    def _grid_for(i: int, s: ExpirySlice, params: HestonParams) -> CosGrid:
        a_req, b_req = cos_truncation_bounds(s.maturity, params, log_fks[i], truncation_l=truncation_l)
        width_req = b_req - a_req
        grid = grids[i]
        if (
            grid is None
            or not reuse_cos_grid
            or not grid.covers(a_req, b_req)
            or (grid.b - grid.a) > grid_max_width_ratio * width_req
        ):
            pad = grid_margin * width_req if reuse_cos_grid else 0.0
            grid = build_cos_grid(log_fks[i], a_req - pad, b_req + pad, n_terms, max_n_terms)
            grids[i] = grid
            counters["grid_builds"] += 1
        return grid

    def _compute(x: np.ndarray, need_jac: bool) -> tuple[np.ndarray, np.ndarray | None]:
        cached_x = cache["x"]
        if cached_x is not None and np.array_equal(x, cached_x):
            if not need_jac or cache["jac"] is not None:
                return cache["res"], cache["jac"]  # type: ignore[return-value]

        params = HestonParams.from_array(x)
        res = np.empty(n_total, dtype=np.float64)
        jac = np.empty((n_total, 5), dtype=np.float64) if need_jac else None

        for i, s in enumerate(slices):
            grid = _grid_for(i, s, params)
            if scheme == "iv":
                if need_jac:
                    _mp, miv, iv_g = heston_cos_iv_and_grad(
                        s.forward,
                        s.strikes,
                        s.maturity,
                        s.discount,
                        params,
                        s.is_call,
                        vega_floor=vega_floor,
                        grid=grid,
                    )
                    jac[s.idx, :] = iv_g  # type: ignore[index]
                else:
                    mp = heston_cos_price(
                        s.forward, s.strikes, s.maturity, s.discount, params, s.is_call, grid=grid
                    )
                    miv = implied_volatility(mp, s.forward, s.strikes, s.maturity, s.discount, s.is_call)
                # Penalty fallback if a trial point pushes a wing quote below intrinsic.
                res[s.idx] = np.where(np.isfinite(miv), miv - s.iv, 1.0)
            else:
                if need_jac:
                    mp, pg = heston_cos_price_and_grad(
                        s.forward, s.strikes, s.maturity, s.discount, params, s.is_call, grid=grid
                    )
                else:
                    mp = heston_cos_price(
                        s.forward, s.strikes, s.maturity, s.discount, params, s.is_call, grid=grid
                    )
                    pg = None

                if scheme == "vega_weighted":
                    scale = np.maximum(s.vega, vega_floor)
                elif scheme == "inv_spread":
                    scale = np.maximum(s.ask - s.bid, spread_floor)
                elif scheme == "price":
                    scale = np.ones_like(s.mid)
                else:
                    raise ValueError(f"Unknown weighting scheme: {scheme}")

                res[s.idx] = (mp - s.mid) / scale
                if need_jac and pg is not None:
                    jac[s.idx, :] = pg / scale[:, None]  # type: ignore[index]

        cache["x"] = x.copy()
        cache["res"] = res
        cache["jac"] = jac
        if need_jac:
            counters["jev"] += 1
        else:
            counters["fev"] += 1
        return res, jac

    def fun(x: np.ndarray) -> np.ndarray:
        r, _ = _compute(np.asarray(x, dtype=np.float64), need_jac=always_jac)
        return r

    def jac(x: np.ndarray) -> np.ndarray:
        _, j = _compute(np.asarray(x, dtype=np.float64), need_jac=True)
        assert j is not None
        return j

    return fun, jac, counters


class _ParamTransform:
    """Map between optimizer coordinates z and Heston parameters x = (kappa, theta, xi, rho, v0).

    With enforce_feller, z replaces xi by u_feller = xi / sqrt(2 * kappa * theta) in [0.02, 0.99]
    so 2 * kappa * theta > xi^2 holds strictly everywhere without penalty kinks. A plain class
    (not closures) so the global-search objective can be sent to worker processes.
    """

    def __init__(self, enforce_feller: bool, lb_opt: np.ndarray, ub_opt: np.ndarray) -> None:
        self.enforce_feller = enforce_feller
        self.lb_opt = lb_opt
        self.ub_opt = ub_opt

    def unpack(self, z: np.ndarray) -> np.ndarray:
        if not self.enforce_feller:
            return np.asarray(z, dtype=np.float64)
        kappa, theta, u_f, rho, v0 = z
        xi = u_f * np.sqrt(2.0 * kappa * theta)
        return np.array([kappa, theta, xi, rho, v0], dtype=np.float64)

    def pack(self, x: np.ndarray) -> np.ndarray:
        if not self.enforce_feller:
            return np.asarray(x, dtype=np.float64)
        kappa, theta, xi, rho, v0 = x
        u_f = np.clip(xi / np.sqrt(max(2.0 * kappa * theta, 1e-12)), self.lb_opt[2] + 1e-4, self.ub_opt[2] - 1e-4)
        return np.array([kappa, theta, u_f, rho, v0], dtype=np.float64)

    def unpack_jac(self, z: np.ndarray) -> np.ndarray:
        mat = np.eye(5, dtype=np.float64)
        if self.enforce_feller:
            kappa, theta, u_f, _rho, _v0 = z
            rt = np.sqrt(2.0 * kappa * theta)
            mat[2, 0] = u_f * theta / rt
            mat[2, 1] = u_f * kappa / rt
            mat[2, 2] = rt
        return mat


class _GlobalObjective:
    """Picklable sum-of-squares objective for differential evolution.

    The residual function (and its per-expiry COS grid cache) is built lazily and is not
    pickled, so each worker process builds its own on first use.
    """

    def __init__(
        self,
        slices: list[ExpirySlice],
        scheme: WeightScheme,
        n_terms: int,
        truncation_l: float,
        transform: _ParamTransform,
    ) -> None:
        self.slices = slices
        self.scheme = scheme
        self.n_terms = n_terms
        self.truncation_l = truncation_l
        self.transform = transform
        self._fun: Callable[[np.ndarray], np.ndarray] | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_fun"] = None
        return state

    def __call__(self, z: np.ndarray) -> float:
        if self._fun is None:
            self._fun, _, _ = _build_residual_and_jac(
                self.slices,
                scheme=self.scheme,
                n_terms=self.n_terms,
                truncation_l=self.truncation_l,
                max_n_terms=self.n_terms,
            )
        r = self._fun(self.transform.unpack(z))
        return float(np.dot(r, r))


def calibrate_heston(
    clean_df: pd.DataFrame,
    scheme: WeightScheme = "vega_weighted",
    use_global: bool = True,
    use_analytic_grad: bool = True,
    enforce_feller: bool = False,
    x0: np.ndarray | None = None,
    lower_bounds: np.ndarray = DEFAULT_LOWER_BOUNDS,
    upper_bounds: np.ndarray = DEFAULT_UPPER_BOUNDS,
    seed: int = 42,
    de_maxiter: int = 18,
    de_popsize: int = 6,
    local_max_nfev: int = 120,
    n_terms_global: int = 128,
    n_terms_local: int = 256,
    warn_on_issues: bool = True,
    de_workers: int | MapLike = 1,
) -> CalibrationResult:
    """Calibrate Heston parameters with optional global search and bounded TRF local polish.

    de_workers is passed to differential_evolution as `workers`: 1 evaluates the population
    serially with immediate updating; anything else (a process count, or a map-like such as
    ProcessPoolExecutor.map) evaluates each generation in parallel with deferred updating.
    """
    t_start = time.perf_counter()
    slices = prepare_expiry_slices(clean_df)
    df = clean_df.reset_index(drop=True)

    lb = np.asarray(lower_bounds, dtype=np.float64).copy()
    ub = np.asarray(upper_bounds, dtype=np.float64).copy()

    if enforce_feller:
        lb_opt = np.array([lb[0], lb[1], 0.02, lb[3], lb[4]], dtype=np.float64)
        ub_opt = np.array([ub[0], ub[1], 0.99, ub[3], ub[4]], dtype=np.float64)
    else:
        lb_opt, ub_opt = lb, ub
    transform = _ParamTransform(enforce_feller, lb_opt, ub_opt)
    unpack, pack, unpack_jac = transform.unpack, transform.pack, transform.unpack_jac

    # 1. Global search (differential evolution) on fast COS expansion over representative expiries.
    if use_global and x0 is None:
        if len(slices) > 8:
            rep_idx = np.linspace(0, len(slices) - 1, 8, dtype=int)
            rep_expiries = {slices[i].expiry for i in rep_idx}
            global_slices = prepare_expiry_slices(df[df["expiry"].isin(rep_expiries)])
        else:
            global_slices = slices

        scalar_obj = _GlobalObjective(
            global_slices,
            scheme="vega_weighted" if scheme == "iv" else scheme,
            n_terms=n_terms_global,
            truncation_l=12.0,
            transform=transform,
        )

        # Tighter global search box around realistic equity ranges (local polish uses full bounds).
        g_lb = np.maximum(lb_opt, np.array([0.2, 0.005, 0.05 if not enforce_feller else 0.10, -0.98, 0.005]))
        g_ub = np.minimum(ub_opt, np.array([10.0, 0.25, 2.5 if not enforce_feller else 0.98, -0.10, 0.25]))
        de_res = differential_evolution(
            scalar_obj,
            bounds=list(zip(g_lb, g_ub)),
            seed=seed,
            maxiter=de_maxiter,
            popsize=de_popsize,
            tol=1e-2,
            polish=False,
            workers=de_workers,
            updating="immediate" if de_workers == 1 else "deferred",
        )
        z0 = np.clip(de_res.x, lb_opt + 1e-5, ub_opt - 1e-5)
    elif x0 is not None:
        z0 = np.clip(pack(np.asarray(x0, dtype=np.float64)), lb_opt + 1e-5, ub_opt - 1e-5)
    else:
        atm_var = float(np.median(df["iv"].to_numpy() ** 2))
        default_x0 = np.array([2.0, atm_var, 0.70, -0.75, atm_var], dtype=np.float64)
        z0 = np.clip(pack(default_x0), lb_opt + 1e-5, ub_opt - 1e-5)

    # 2. Local Trust-Region Reflective polish on all quotes with analytic Jacobian (or 2-point FD).
    # For 2-point FD, widen grid_margin slightly so tiny 1.5e-8 step perturbations do not trigger
    # mid-difference grid rebuilds near the interval edge.
    local_fun, local_jac, counters = _build_residual_and_jac(
        slices,
        scheme=scheme,
        n_terms=n_terms_local,
        truncation_l=14.0,
        max_n_terms=max(512, n_terms_local),
        always_jac=use_analytic_grad,
        grid_margin=0.10 if use_analytic_grad else 0.20,
    )

    def fun_z(z: np.ndarray) -> np.ndarray:
        return local_fun(unpack(z))

    def jac_z(z: np.ndarray) -> np.ndarray:
        return local_jac(unpack(z)) @ unpack_jac(z)

    ls_res = least_squares(
        fun_z,
        z0,
        jac=jac_z if use_analytic_grad else "2-point",
        bounds=(lb_opt, ub_opt),
        method="trf",
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=local_max_nfev,
    )

    runtime_s = time.perf_counter() - t_start
    x_opt = unpack(ls_res.x)
    params = HestonParams.from_array(x_opt)

    opt_names = ("kappa", "theta", "feller_ratio_sqrt", "rho", "v0") if enforce_feller else PARAM_NAMES
    bound_hits = _detect_bound_hits(ls_res.x, lb_opt, ub_opt, names=opt_names)
    converged = bool(ls_res.success)

    if warn_on_issues:
        if not converged:
            warnings.warn(
                f"Heston calibration ({scheme}) did not converge: {ls_res.message}",
                RuntimeWarning,
                stacklevel=2,
            )
        if bound_hits:
            warnings.warn(
                f"Heston calibration ({scheme}) hit parameter bounds: {', '.join(bound_hits)}",
                RuntimeWarning,
                stacklevel=2,
            )

    # Evaluate final surface errors on full high-accuracy COS grid.
    model_prices, model_ivs = evaluate_surface(slices, params, n_terms=512, truncation_l=16.0)
    mkt_ivs = df["iv"].to_numpy(dtype=np.float64)
    iv_err_vp = (model_ivs - mkt_ivs) * 100.0
    abs_err_vp = np.abs(iv_err_vp)
    finite_mask = np.isfinite(abs_err_vp)

    bid = df["bid"].to_numpy(dtype=np.float64) if "bid" in df.columns else df["mid"].to_numpy()
    ask = df["ask"].to_numpy(dtype=np.float64) if "ask" in df.columns else df["mid"].to_numpy()
    in_spread = (model_prices >= bid) & (model_prices <= ask)
    in_spread_pct = float(100.0 * np.mean(in_spread))

    quote_errors_df = df[
        ["expiry", "maturity", "strike", "forward", "discount", "option_type", "log_moneyness", "mid", "iv"]
    ].copy()
    quote_errors_df["model_price"] = model_prices
    quote_errors_df["model_iv"] = model_ivs
    quote_errors_df["err_vol_pts"] = iv_err_vp
    quote_errors_df["abs_err_vol_pts"] = abs_err_vp
    quote_errors_df["in_spread"] = in_spread

    per_expiry_rows = []
    for expiry, grp in quote_errors_df.groupby("expiry", sort=True):
        ae = grp["abs_err_vol_pts"].dropna().to_numpy()
        per_expiry_rows.append(
            {
                "expiry": str(expiry),
                "maturity": float(grp["maturity"].iloc[0]),
                "n_quotes": int(len(grp)),
                "median_err_vol_pts": float(np.median(ae)) if ae.size else float("nan"),
                "p90_err_vol_pts": float(np.percentile(ae, 90)) if ae.size else float("nan"),
                "rmse_vol_pts": float(np.sqrt(np.mean(ae**2))) if ae.size else float("nan"),
                "in_spread_pct": float(100.0 * grp["in_spread"].mean()),
            }
        )
    per_expiry_df = pd.DataFrame(per_expiry_rows).sort_values("maturity").reset_index(drop=True)

    return CalibrationResult(
        params=params,
        scheme=scheme,
        enforce_feller=enforce_feller,
        use_analytic_grad=use_analytic_grad,
        converged=converged,
        status_message=str(ls_res.message),
        bound_hits=bound_hits,
        feller_satisfied=params.feller_satisfied,
        feller_ratio=params.feller_ratio,
        runtime_s=float(runtime_s),
        n_fev=int(ls_res.nfev),
        n_jev=int(ls_res.njev) if ls_res.njev is not None else 0,
        n_surface_evals=int(counters["fev"] + counters["jev"]),
        n_quotes=int(len(df)),
        median_err_vol_pts=float(np.median(abs_err_vp[finite_mask])),
        p90_err_vol_pts=float(np.percentile(abs_err_vp[finite_mask], 90)),
        rmse_vol_pts=float(np.sqrt(np.mean(abs_err_vp[finite_mask] ** 2))),
        max_err_vol_pts=float(np.max(abs_err_vp[finite_mask])),
        in_spread_pct=in_spread_pct,
        per_expiry_df=per_expiry_df,
        quote_errors_df=quote_errors_df,
    )


def _calibrate_job(kwargs: dict[str, Any]) -> CalibrationResult:
    return calibrate_heston(**kwargs)


def calibrate_many(
    jobs: Sequence[dict[str, Any]],
    executor: Executor | None = None,
) -> list[CalibrationResult]:
    """Run independent calibrate_heston(**job) calls, in order, optionally on an executor.

    Each job is a dict of calibrate_heston keyword arguments. With a ProcessPoolExecutor
    the calls run in parallel processes; with executor=None they run serially here.
    """
    if executor is None or len(jobs) <= 1:
        return [calibrate_heston(**job) for job in jobs]
    return list(executor.map(_calibrate_job, jobs))


def run_multistart_stability(
    clean_df: pd.DataFrame,
    n_starts: int = 10,
    scheme: WeightScheme = "vega_weighted",
    seed: int = 42,
    executor: Executor | None = None,
) -> tuple[list[CalibrationResult], pd.DataFrame]:
    """Run local TRF polish from n_starts diverse random starting points to test stability.

    Starts are independent, so passing a process pool as executor runs them in parallel.
    """
    rng = np.random.default_rng(seed)
    starts = np.column_stack(
        [
            rng.uniform(0.4, 8.0, size=n_starts),
            rng.uniform(0.015, 0.12, size=n_starts),
            rng.uniform(0.20, 1.80, size=n_starts),
            rng.uniform(-0.92, -0.25, size=n_starts),
            rng.uniform(0.015, 0.12, size=n_starts),
        ]
    )
    jobs = [
        {
            "clean_df": clean_df,
            "scheme": scheme,
            "use_global": False,
            "use_analytic_grad": True,
            "x0": x0,
            "warn_on_issues": False,
        }
        for x0 in starts
    ]
    results = calibrate_many(jobs, executor=executor)
    rows: list[dict[str, object]] = []
    for idx, res in enumerate(results):
        rows.append(
            {
                "start_id": idx,
                "kappa": res.params.kappa,
                "theta": res.params.theta,
                "xi": res.params.xi,
                "rho": res.params.rho,
                "v0": res.params.v0,
                "median_err_vol_pts": res.median_err_vol_pts,
                "p90_err_vol_pts": res.p90_err_vol_pts,
                "rmse_vol_pts": res.rmse_vol_pts,
                "runtime_s": res.runtime_s,
                "converged": res.converged,
                "bound_hits": ",".join(res.bound_hits),
            }
        )
    return results, pd.DataFrame(rows)
