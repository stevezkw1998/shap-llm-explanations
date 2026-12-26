"""Measurement and output conventions shared by the optional CPU replays."""

import hashlib
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def bench(f):
    start = perf_counter_ns()
    answer = f()
    return answer, (perf_counter_ns() - start) / 1e6


def timed(methods, order_rng, repeats=3):
    answers = {}
    durations = {name: [] for name in methods}
    for _ in range(repeats):
        order = list(methods)
        order_rng.shuffle(order)
        for name in order:
            answers[name], elapsed = bench(methods[name])
            durations[name].append(elapsed)
    return answers, {k: statistics.median(v) for k, v in durations.items()}


def require(condition, why="replay invariant failed"):
    if not condition:
        raise ValueError(why)


def environment():
    threads = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    require(
        all(v == "1" for v in threads.values()),
        "Use the three single-thread settings in README.md",
    )
    if not __debug__:
        raise RuntimeError("Run without -O so replay assertions are active")
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    compiler = subprocess.check_output(["c++", "--version"], text=True).splitlines()[0]
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "cpu": cpu,
        "compiler": compiler,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "threads": threads,
    }


def save(name, summary, rows=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, payload in (("", summary), ("_queries", rows)):
        if payload is None:
            continue
        path = OUT / (name + suffix + ".json")
        path.write_text(
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        print(f"Wrote outputs/{path.name}", flush=True)


def checksum(records):
    return hashlib.sha256(
        json.dumps(
            records, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def paired(rows, candidate, control, seed=334, reps=2500):
    """Resample base rows and keep the entire feature block for each draw."""
    blocks = {}
    for row in rows:
        blocks.setdefault(row["case"], []).append(
            1 - row["ms"][candidate] / row["ms"][control]
        )
    values = np.asarray(list(blocks.values()), dtype=float)
    require(np.isfinite(values).all())
    picks = np.random.default_rng(seed).integers(0, len(values), (reps, len(values)))
    draws = np.median(values[picks], axis=(1, 2))
    return {
        "median_saving": float(np.median(values)),
        "wins": int((values > 0).sum()),
        "row_cluster_percentile_95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }
