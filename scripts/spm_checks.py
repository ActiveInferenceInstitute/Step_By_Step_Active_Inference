"""Tolerance bookkeeping and array helpers shared by the SPM reference comparators."""

from collections import defaultdict

import numpy as np
from scipy.sparse import issparse


class Checks:
    """Accumulate the largest error and the violations of each compared quantity in one case."""

    def __init__(self, case, trials, seed):
        self.case = case
        self.trials = trials
        self.seed = seed
        self.metrics = defaultdict(lambda: {"values": 0, "max_abs": 0.0, "violations": 0})

    def add(self, name, actual, expected, *, atol=1e-10, rtol=0):
        actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        if (
            actual.shape != expected.shape
            or actual.size == 0
            or not np.isfinite(actual).all()
            or not np.isfinite(expected).all()
        ):
            raise ValueError(
                f"{self.case} {name} has incompatible arrays {actual.shape} / {expected.shape}"
            )
        error = np.abs(actual - expected)
        observed = self.metrics[name]
        if observed["values"] and (observed["atol"], observed["rtol"]) != (atol, rtol):
            raise ValueError(f"Mixed tolerances for {self.case} {name}")
        observed["values"] += error.size
        observed["max_abs"] = max(observed["max_abs"], float(error.max()))
        observed["violations"] += int(np.count_nonzero(error > atol + rtol * np.abs(expected)))
        observed["atol"] = atol
        observed["rtol"] = rtol

    def result(self):
        if not self.metrics:
            raise ValueError(f"{self.case} compared no quantities")
        return {
            "id": self.case,
            "trials": self.trials,
            "seed": self.seed,
            "passed": all(not metric["violations"] for metric in self.metrics.values()),
            "metrics": dict(self.metrics),
        }


def dense(array):
    """Return a MATLAB array as a NumPy array, expanding a sparse one without changing its shape."""
    return array.toarray() if issparse(array) else np.asarray(array)


def records(items):
    """Return a MATLAB struct array as a list; loadmat hands back a bare dict for one element."""
    if isinstance(items, dict):
        return [items]
    return list(items)
