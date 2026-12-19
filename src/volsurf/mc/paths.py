"""Pseudo-random and randomized Sobol path drivers with Brownian bridge and antithetics."""

from __future__ import annotations

from collections import OrderedDict

import numba as nb
import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri
from scipy.stats import qmc

# Draws depend only on (n_base, n_steps, method, seed), and the pipeline reprices with common
# random numbers many times (model-risk scenarios, convergence modes, benchmarks), so base draws
# are kept in a byte-bounded LRU cache. Cached arrays are read-only to keep them immutable.
_NORMALS_CACHE: OrderedDict[tuple[int, int, str, int], tuple[NDArray[np.float64], NDArray[np.float64]]] = OrderedDict()
_NORMALS_CACHE_MAX_BYTES = 256 * 1024 * 1024


def build_brownian_bridge_order(n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute dyadic Brownian bridge construction schedule for any step count M >= 1.

    Returns arrays of length M:
      target_idx : grid index filled at step m (1..M)
      left_idx   : left conditioning index (0..M-1)
      right_idx  : right conditioning index (-1 for terminal step, else 1..M)
      weight_l   : interpolation weight on W[left]
      weight_r   : interpolation weight on W[right]
      std_dev    : conditional standard deviation (in units of sqrt(dt))
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1.")

    target = np.empty(n_steps, dtype=np.int64)
    left = np.empty(n_steps, dtype=np.int64)
    right = np.empty(n_steps, dtype=np.int64)
    w_right = np.empty(n_steps, dtype=np.float64)
    cond_std = np.empty(n_steps, dtype=np.float64)

    # First draw constructs terminal point W[M] from W[0] = 0.
    target[0] = n_steps
    left[0] = 0
    right[0] = -1
    w_right[0] = 0.0
    cond_std[0] = np.sqrt(float(n_steps))

    # Breadth-first bisection of remaining open intervals (l, r) so low dimensions carry macro variance.
    queue: list[tuple[int, int]] = [(0, n_steps)]
    pos = 1
    while queue and pos < n_steps:
        lo, hi = queue.pop(0)
        if hi - lo <= 1:
            continue
        mid = (lo + hi) // 2
        target[pos] = mid
        left[pos] = lo
        right[pos] = hi
        w_r = float(mid - lo) / float(hi - lo)
        w_right[pos] = w_r
        cond_std[pos] = np.sqrt(float(mid - lo) * float(hi - mid) / float(hi - lo))
        pos += 1
        queue.append((lo, mid))
        queue.append((mid, hi))

    return target, left, right, w_right, cond_std


def brownian_bridge_standard_increments(z_std: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform standard normal draws z_std (n_paths, n_steps) into Brownian-bridge N(0,1) increments.

    Column 0 of z_std drives the terminal level W(T), column 1 drives W(T/2), etc.,
    concentrating path variance into the lowest Sobol dimensions.
    """
    _n_paths, n_steps = z_std.shape
    target, left, right, w_right, cond_std = build_brownian_bridge_order(n_steps)
    return _brownian_bridge_kernel(np.asarray(z_std, dtype=np.float64), target, left, right, w_right, cond_std)


@nb.njit(cache=True, parallel=True)
def _brownian_bridge_kernel(
    z_std: NDArray[np.float64],
    target: NDArray[np.int64],
    left: NDArray[np.int64],
    right: NDArray[np.int64],
    w_right: NDArray[np.float64],
    cond_std: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build each path's bridge in a private buffer (contiguous, no temporaries), in parallel."""
    n_paths, n_steps = z_std.shape
    out = np.empty((n_paths, n_steps), dtype=np.float64)
    for i in nb.prange(n_paths):
        w = np.zeros(n_steps + 1, dtype=np.float64)
        # Terminal point
        w[target[0]] = cond_std[0] * z_std[i, 0]
        for m in range(1, n_steps):
            wr = w_right[m]
            w[target[m]] = (1.0 - wr) * w[left[m]] + wr * w[right[m]] + cond_std[m] * z_std[i, m]
        # Unit-variance increments (W[t_k] - W[t_{k-1}]) / sqrt(1) since dt=1 in normalized coordinates.
        for j in range(n_steps):
            out[i, j] = w[j + 1] - w[j]
    return out


def clear_normals_cache() -> None:
    """Drop all cached base draws (see sample_heston_base_normals)."""
    _NORMALS_CACHE.clear()


def sample_heston_base_normals(
    n_base: int,
    n_steps: int,
    method: str = "sobol_bb",
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw (z_v, z_s) of shape (n_base, n_steps) without antithetic mirroring, cached.

    Returns read-only arrays shared between callers with the same arguments. Pass them to the
    simulators with antithetic=True to price 2 * n_base mirrored paths without materializing
    the negated half. 'sobol_bb' requires n_base to be a power of 2.
    """
    key = (int(n_base), int(n_steps), str(method), int(seed))
    hit = _NORMALS_CACHE.get(key)
    if hit is not None:
        _NORMALS_CACHE.move_to_end(key)
        return hit

    if method == "plain":
        rng = np.random.default_rng(seed)
        z_v = rng.standard_normal((n_base, n_steps))
        z_s = rng.standard_normal((n_base, n_steps))
    elif method == "sobol_bb":
        if n_base <= 0 or (n_base & (n_base - 1)) != 0:
            raise ValueError(
                f"Sobol base path count must be a power of 2 (got {n_base}; pass power-of-2 n_paths)."
            )
        dim = 2 * n_steps
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
        m_pow = int(np.log2(n_base))
        u = sampler.random_base2(m=m_pow)
        u = np.clip(u, 1e-12, 1.0 - 1e-12)
        z_all = ndtri(u)
        # Interleave lowest Sobol dimensions: even columns -> asset bridge, odd columns -> variance bridge.
        z_s = brownian_bridge_standard_increments(z_all[:, 0::2])
        z_v = brownian_bridge_standard_increments(z_all[:, 1::2])
    else:
        raise ValueError(f"Unknown sampling method: {method}")

    z_v = np.ascontiguousarray(z_v, dtype=np.float64)
    z_s = np.ascontiguousarray(z_s, dtype=np.float64)
    z_v.flags.writeable = False
    z_s.flags.writeable = False

    entry_bytes = z_v.nbytes + z_s.nbytes
    if entry_bytes <= _NORMALS_CACHE_MAX_BYTES:
        _NORMALS_CACHE[key] = (z_v, z_s)
        total = sum(a.nbytes + b.nbytes for a, b in _NORMALS_CACHE.values())
        while total > _NORMALS_CACHE_MAX_BYTES:
            _old_key, (old_v, old_s) = _NORMALS_CACHE.popitem(last=False)
            total -= old_v.nbytes + old_s.nbytes
    return z_v, z_s


def sample_heston_normals(
    n_paths: int,
    n_steps: int,
    method: str = "sobol_bb",
    antithetic: bool = True,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw independent standard normal increments (z_v, z_s) of shape (n_paths, n_steps).

    Parameters
    ----------
    n_paths : int
        Number of paths. Must be a power of 2 for Sobol methods (and even if antithetic=True).
    n_steps : int
        Number of time steps.
    method : {'plain', 'sobol_bb'}
        'plain' uses Mersenne/PCG64 pseudo-random draws; 'sobol_bb' uses scrambled Sobol
        sequences interleaved across (W_S, W_v) with a dyadic Brownian bridge.
    antithetic : bool
        When True, pairs draws with negated counterparts for symmetric variance reduction.
    seed : int
        Fixed seed for deterministic reproducibility.

    Returns new writable arrays. Pricing code should prefer sample_heston_base_normals with the
    simulators' antithetic=True, which shares cached draws and skips the mirrored copy.
    """
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True.")

    n_base = n_paths // 2 if antithetic else n_paths
    z_v_base, z_s_base = sample_heston_base_normals(n_base, n_steps, method=method, seed=seed)

    if antithetic:
        return np.concatenate((z_v_base, -z_v_base)), np.concatenate((z_s_base, -z_s_base))
    return z_v_base.copy(), z_s_base.copy()
