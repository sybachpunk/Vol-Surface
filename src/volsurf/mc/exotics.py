"""Daily-monitored down-and-out call and arithmetic Asian pricing under Heston QE-M."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from volsurf.mc.control_variates import (
    apply_control_variate,
    discrete_geometric_asian_heston_price,
    estimate_control_variate_beta,
)
from volsurf.mc.heston_qe import simulate_heston_qe
from volsurf.mc.paths import sample_heston_base_normals
from volsurf.models.heston_cf import HestonParams
from volsurf.models.heston_cos import heston_cos_price

SamplingMode = Literal["plain", "sobol_bb", "sobol_bb_cv"]


@dataclass(frozen=True)
class ExoticSpecs:
    """Explicit daily-monitored exotic contract specifications."""

    maturity: float = 0.5           # 6 months
    n_steps: int = 126              # daily discrete monitoring (252 steps/year)
    strike_moneyness: float = 1.0   # K = strike_moneyness * F(T) (ATM forward)
    barrier_spot_ratio: float = 0.85  # B = 0.85 * S0 (down-and-out call barrier)


@dataclass(frozen=True)
class ExoticPriceResult:
    """Monte Carlo estimate with honest standard errors and COS vanilla check."""

    mode: SamplingMode
    n_paths_total: int
    n_replicates: int
    vanilla_cos: float
    vanilla_mc: float
    vanilla_se: float
    down_and_out_price: float
    down_and_out_se: float
    asian_price: float
    asian_se: float
    asian_geom_heston_mc: float
    cv_beta_barrier: float
    cv_beta_asian: float
    runtime_s: float


def _pilot_cv_betas(
    spot: float,
    forward: float,
    strike: float,
    barrier: float,
    maturity: float,
    discount: float,
    params: HestonParams,
    n_steps: int,
    pilot_paths: int = 4096,
    seed: int = 99991,
) -> tuple[float, float]:
    """Estimate optimal control-variate betas on an independent pilot run to prevent pilot bias."""
    z_v, z_s = sample_heston_base_normals(pilot_paths // 2, n_steps, method="plain", seed=seed)
    s_term, s_min, s_arith, s_geom = simulate_heston_qe(spot, forward, maturity, params, z_v, z_s, antithetic=True)
    vanilla_pay = discount * np.maximum(s_term - strike, 0.0)
    do_pay = np.where(s_min > barrier, vanilla_pay, 0.0)
    asian_pay = discount * np.maximum(s_arith - strike, 0.0)
    geom_pay = discount * np.maximum(s_geom - strike, 0.0)

    beta_do = estimate_control_variate_beta(do_pay, vanilla_pay)
    beta_asian = estimate_control_variate_beta(asian_pay, geom_pay)
    return float(beta_do), float(beta_asian)


def price_exotics_mc(
    spot: float,
    forward: float,
    discount: float,
    params: HestonParams,
    specs: ExoticSpecs = ExoticSpecs(),
    mode: SamplingMode = "sobol_bb_cv",
    n_paths_total: int = 32768,
    n_replicates: int = 8,
    seed: int = 42,
) -> ExoticPriceResult:
    """Price daily-monitored down-and-out call and arithmetic Asian under Heston QE-M.

    For QMC modes ('sobol_bb', 'sobol_bb_cv'), splits n_paths_total evenly across
    n_replicates independent scrambled Sobol draws (each a power of 2) so standard
    errors are unbiased replicate SEs.
    """
    t0 = time.perf_counter()
    strike = float(specs.strike_moneyness * forward)
    barrier = float(specs.barrier_spot_ratio * spot)
    maturity = float(specs.maturity)
    n_steps = int(specs.n_steps)

    vanilla_cos = float(heston_cos_price(forward, strike, maturity, discount, params, is_call=True))
    heston_geom_exact = discrete_geometric_asian_heston_price(
        spot=spot,
        forward=forward,
        strike=strike,
        maturity=maturity,
        discount=discount,
        n_steps=n_steps,
        params=params,
        is_call=True,
    )

    use_cv = mode == "sobol_bb_cv"
    path_method = "plain" if mode == "plain" else "sobol_bb"
    use_antithetic = mode != "plain"

    if use_cv:
        beta_do, beta_asian = _pilot_cv_betas(
            spot, forward, strike, barrier, maturity, discount, params, n_steps, seed=seed + 10000
        )
    else:
        beta_do, beta_asian = 0.0, 0.0

    if mode == "plain":
        # Plain pseudo-random MC: single sample with classical sample standard error.
        z_v, z_s = sample_heston_base_normals(n_paths_total, n_steps, method="plain", seed=seed)
        s_term, s_min, s_arith, s_geom = simulate_heston_qe(spot, forward, maturity, params, z_v, z_s)
        van_pay = discount * np.maximum(s_term - strike, 0.0)
        do_pay = np.where(s_min > barrier, van_pay, 0.0)
        as_pay = discount * np.maximum(s_arith - strike, 0.0)
        geom_pay = discount * np.maximum(s_geom - strike, 0.0)

        inv_sqrt_n = 1.0 / np.sqrt(float(n_paths_total))
        res = ExoticPriceResult(
            mode=mode,
            n_paths_total=int(n_paths_total),
            n_replicates=1,
            vanilla_cos=vanilla_cos,
            vanilla_mc=float(np.mean(van_pay)),
            vanilla_se=float(np.std(van_pay, ddof=1) * inv_sqrt_n),
            down_and_out_price=float(np.mean(do_pay)),
            down_and_out_se=float(np.std(do_pay, ddof=1) * inv_sqrt_n),
            asian_price=float(np.mean(as_pay)),
            asian_se=float(np.std(as_pay, ddof=1) * inv_sqrt_n),
            asian_geom_heston_mc=float(np.mean(geom_pay)),
            cv_beta_barrier=0.0,
            cv_beta_asian=0.0,
            runtime_s=float(time.perf_counter() - t0),
        )
        return res

    # Randomized QMC (scrambled Sobol + Brownian bridge + antithetics) across independent replicates.
    paths_per_rep = n_paths_total // n_replicates
    if paths_per_rep < 4 or (paths_per_rep & (paths_per_rep - 1)) != 0:
        raise ValueError(
            f"n_paths_total / n_replicates must be a power of 2 >= 4 (got {n_paths_total} / {n_replicates})."
        )

    rep_van = np.empty(n_replicates, dtype=np.float64)
    rep_do = np.empty(n_replicates, dtype=np.float64)
    rep_as = np.empty(n_replicates, dtype=np.float64)
    rep_geom = np.empty(n_replicates, dtype=np.float64)

    for r in range(n_replicates):
        n_base = paths_per_rep // 2 if use_antithetic else paths_per_rep
        z_v, z_s = sample_heston_base_normals(n_base, n_steps, method=path_method, seed=seed + r * 7919)
        s_term, s_min, s_arith, s_geom = simulate_heston_qe(
            spot, forward, maturity, params, z_v, z_s, antithetic=use_antithetic
        )
        van_pay = discount * np.maximum(s_term - strike, 0.0)
        do_pay = np.where(s_min > barrier, van_pay, 0.0)
        as_pay = discount * np.maximum(s_arith - strike, 0.0)
        geom_pay = discount * np.maximum(s_geom - strike, 0.0)

        if use_cv:
            do_pay = apply_control_variate(do_pay, van_pay, vanilla_cos, beta_do)
            as_pay = apply_control_variate(as_pay, geom_pay, heston_geom_exact, beta_asian)

        rep_van[r] = float(np.mean(van_pay))
        rep_do[r] = float(np.mean(do_pay))
        rep_as[r] = float(np.mean(as_pay))
        rep_geom[r] = float(np.mean(geom_pay))

    inv_sqrt_r = 1.0 / np.sqrt(float(n_replicates))
    return ExoticPriceResult(
        mode=mode,
        n_paths_total=int(paths_per_rep * n_replicates),
        n_replicates=int(n_replicates),
        vanilla_cos=vanilla_cos,
        vanilla_mc=float(np.mean(rep_van)),
        vanilla_se=float(np.std(rep_van, ddof=1) * inv_sqrt_r),
        down_and_out_price=float(np.mean(rep_do)),
        down_and_out_se=float(np.std(rep_do, ddof=1) * inv_sqrt_r),
        asian_price=float(np.mean(rep_as)),
        asian_se=float(np.std(rep_as, ddof=1) * inv_sqrt_r),
        asian_geom_heston_mc=float(np.mean(rep_geom)),
        cv_beta_barrier=beta_do,
        cv_beta_asian=beta_asian,
        runtime_s=float(time.perf_counter() - t0),
    )


def run_mc_convergence_study(
    spot: float,
    forward: float,
    discount: float,
    params: HestonParams,
    specs: ExoticSpecs = ExoticSpecs(),
    path_counts: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768),
    ref_paths: int = 262144,
    n_replicates: int = 8,
    seed: int = 42,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Benchmark plain MC vs scrambled Sobol+bridge vs scrambled Sobol+bridge+CV against high-N reference."""
    ref = price_exotics_mc(
        spot=spot,
        forward=forward,
        discount=discount,
        params=params,
        specs=specs,
        mode="sobol_bb_cv",
        n_paths_total=ref_paths,
        n_replicates=16,
        seed=seed + 50000,
    )
    ref_info = {
        "ref_paths": ref.n_paths_total,
        "vanilla_cos": ref.vanilla_cos,
        "vanilla_mc": ref.vanilla_mc,
        "vanilla_se": ref.vanilla_se,
        "down_and_out_price": ref.down_and_out_price,
        "down_and_out_se": ref.down_and_out_se,
        "asian_price": ref.asian_price,
        "asian_se": ref.asian_se,
    }

    rows: list[dict[str, object]] = []
    for n_paths in path_counts:
        for mode in ("plain", "sobol_bb", "sobol_bb_cv"):
            res = price_exotics_mc(
                spot=spot,
                forward=forward,
                discount=discount,
                params=params,
                specs=specs,
                mode=mode,  # type: ignore[arg-type]
                n_paths_total=n_paths,
                n_replicates=n_replicates,
                seed=seed,
            )
            rows.append(
                {
                    "n_paths": res.n_paths_total,
                    "mode": mode,
                    "vanilla_err": abs(res.vanilla_mc - ref.vanilla_cos),
                    "vanilla_se": res.vanilla_se,
                    "do_price": res.down_and_out_price,
                    "do_err": abs(res.down_and_out_price - ref.down_and_out_price),
                    "do_se": res.down_and_out_se,
                    "asian_price": res.asian_price,
                    "asian_err": abs(res.asian_price - ref.asian_price),
                    "asian_se": res.asian_se,
                    "runtime_s": res.runtime_s,
                }
            )
    return ref_info, rows
