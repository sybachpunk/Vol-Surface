"""Process pool for running independent calibrations in parallel without thread oversubscription."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

# Thread-count variables read by BLAS/OpenMP runtimes when a worker process first imports numpy.
_SINGLE_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def _worker_ready(_: int) -> int:
    return os.getpid()


def make_process_pool(max_workers: int | None = None) -> ProcessPoolExecutor:
    """Start a process pool whose workers each run single-threaded numeric libraries.

    One calibration per core is the parallelism; letting every worker also spin up a full
    BLAS/OpenMP thread team would oversubscribe the CPU. Workers inherit the environment at
    start-up, so the single-thread settings are applied only while the workers are started
    eagerly here and are then restored, leaving the calling process (and its own numba
    parallel kernels) untouched. Use the returned executor as a context manager.
    """
    n_workers = max_workers or os.cpu_count() or 1
    saved = {name: os.environ.get(name) for name in _SINGLE_THREAD_ENV}
    os.environ.update({name: "1" for name in _SINGLE_THREAD_ENV})
    try:
        pool = ProcessPoolExecutor(max_workers=n_workers)
        # Each submit starts a new worker while none is idle, so n_workers submits start them all.
        list(pool.map(_worker_ready, range(n_workers)))
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return pool
