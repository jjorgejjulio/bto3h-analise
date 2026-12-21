import multiprocessing
import os
import types
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from . import datasets

_JOB = None


def n_cores():
    n = os.cpu_count() or 1
    return max(1, min(n, datasets.n_threads() or n))


def _run(i):
    fn, items = _JOB
    return fn(items[i])


def pmap(fn, items, workers=None):
    global _JOB
    items = list(items)
    n = min(len(items), workers or n_cores())
    if n < 2 or "fork" not in multiprocessing.get_all_start_methods():
        return [fn(x) for x in items]
    _JOB = (fn, items)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("fork")) as ex:
                return list(ex.map(_run, range(len(items))))
    finally:
        _JOB = None


def tmap(fn, items, workers=None):
    items = list(items)
    if len(items) < 2:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(min(len(items), workers or n_cores())) as ex:
        return list(ex.map(fn, items))


def read(files, cols, tree="DecayTree", threads=None):
    import uproot
    cols = list(dict.fromkeys(cols))
    with ThreadPoolExecutor(threads or n_cores()) as decomp:
        def one(path):
            with uproot.open(path) as f:
                return f[tree].arrays(cols, library="np", decompression_executor=decomp,
                                      interpretation_executor=decomp)
        parts = tmap(one, files, len(files))
    return {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in cols}


class MinuitSnapshot:
    def __init__(self, mi):
        names = list(mi.parameters)
        cov = None if mi.covariance is None else np.asarray(mi.covariance, float)
        self.parameters = tuple(names)
        self.covariance = {} if cov is None else {(a, b): float(cov[i, j]) for i, a in enumerate(names)
                                                  for j, b in enumerate(names)}
        self.nfit, self.fval, self.valid = int(mi.nfit), float(mi.fval), bool(mi.valid)
        self.fmin = types.SimpleNamespace(edm=float(mi.fmin.edm))
