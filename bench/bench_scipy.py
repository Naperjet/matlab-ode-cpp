#!/usr/bin/env python3
"""Benchmark SciPy.integrate.solve_ivp against the same problems as bench_cpp.

Prints one CSV line per timed run (same schema as bench_cpp):
    lang,library,method,problem,run_index,time_s,avg_rss_kb,peak_rss_kb

Memory is sampled from psutil in a background thread during the solve only.
"""

import sys
import threading
import time

import numpy as np
import psutil
from scipy.integrate import solve_ivp

PROCESS = psutil.Process()


class RssSampler:
    def __init__(self, interval=0.0002):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(PROCESS.memory_info().rss / 1024.0)
            except psutil.Error:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self.samples.clear()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def avg_kb(self):
        return sum(self.samples) / len(self.samples) if self.samples else 0.0

    @property
    def peak_kb(self):
        return max(self.samples) if self.samples else 0.0


def p1_decay():
    return dict(
        name="P1_decay",
        fun=lambda t, y: [-y[0]],
        y0=[1.0],
        t0=0.0, tf=10.0, rtol=1e-6, atol=1e-9,
        exact=lambda t: [np.exp(-t)],
    )


def p2_oscillator():
    return dict(
        name="P2_oscillator",
        fun=lambda t, y: [y[1], -y[0]],
        y0=[1.0, 0.0],
        t0=0.0, tf=100.0, rtol=1e-6, atol=1e-9,
        exact=lambda t: [np.cos(t), -np.sin(t)],
    )


def p3_predator_prey():
    return dict(
        name="P3_predator_prey",
        fun=lambda t, y: [1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]],
        y0=[10.0, 5.0],
        t0=0.0, tf=15.0, rtol=1e-6, atol=1e-9,
        exact=None,
    )


def p4_vanderpol_mu1000():
    mu = 1000.0

    def fun(t, y):
        return [y[1], mu * (1.0 - y[0] ** 2) * y[1] - y[0]]

    def jac(t, y):
        return [
            [0.0, 1.0],
            [-2.0 * mu * y[0] * y[1] - 1.0, mu * (1.0 - y[0] ** 2)],
        ]

    return dict(
        name="P4_vanderpol_mu1000",
        fun=fun, jac=jac,
        y0=[2.0, 0.0],
        t0=0.0, tf=3000.0, rtol=1e-3, atol=1e-6,
        exact=None,
    )


def p5_robertson():
    def fun(t, y):
        return [
            -0.04 * y[0] + 1e4 * y[1] * y[2],
            0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
            3e7 * y[1] ** 2,
        ]

    def jac(t, y):
        return [
            [-0.04, 1e4 * y[2], 1e4 * y[1]],
            [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]],
            [0.0, 6e7 * y[1], 0.0],
        ]

    return dict(
        name="P5_robertson",
        fun=fun, jac=jac,
        y0=[1.0, 0.0, 0.0],
        t0=0.0, tf=40.0, rtol=1e-6, atol=1e-8,
        exact=None,
    )


NONSTIFF_PROBLEMS = [p1_decay, p2_oscillator, p3_predator_prey]
STIFF_PROBLEMS = [p4_vanderpol_mu1000, p5_robertson]

NONSTIFF_METHODS = [
    ("RK23", "SciPy RK23 (Bogacki-Shampine 3(2))"),
    ("RK45", "SciPy RK45 (Dormand-Prince 5(4))"),
    ("DOP853", "SciPy DOP853 (Dormand-Prince 8(5-3))"),
    ("LSODA", "SciPy LSODA (Adams/BDF)"),
]

STIFF_METHODS = [
    ("Radau", "SciPy Radau (Radau IIA 5th order)"),
    ("BDF", "SciPy BDF"),
    ("LSODA", "SciPy LSODA (Adams/BDF)"),
]


def bench(problem_factory, methods, n_runs):
    p = problem_factory()
    kwargs = dict(
        fun=p["fun"],
        t_span=(p["t0"], p["tf"]),
        y0=np.array(p["y0"]),
        method=methods[0][0],
        rtol=p["rtol"],
        atol=p["atol"],
        dense_output=False,
    )
    if p.get("jac"):
        kwargs["jac"] = p["jac"]

    for method_id, method_label in methods:
        kwargs["method"] = method_id

        # warmup + sanity check
        try:
            sol = solve_ivp(**kwargs)
            if not sol.success:
                print(f"WARN: scipy {method_id} on {p['name']}: {sol.message}", file=sys.stderr)
            if p["exact"]:
                exact = np.array(p["exact"](p["tf"]))
                err = np.max(np.abs(sol.y[:, -1] - exact))
                if err > 1e-1:
                    print(f"WARN: scipy {method_id} on {p['name']}: err={err:.3g}", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: scipy {method_id} on {p['name']}: {e}", file=sys.stderr)
            continue

        for run in range(1, n_runs + 1):
            with RssSampler() as sampler:
                t_start = time.perf_counter()
                sol = solve_ivp(**kwargs)
                dt = time.perf_counter() - t_start
            if not sol.success:
                print(f"WARN: scipy {method_id} on {p['name']} run {run}: {sol.message}", file=sys.stderr)
            print(f"python,scipy,{method_label},{p['name']},{run},{dt:.6f},{sampler.avg_kb:.1f},{sampler.peak_kb:.1f}")
            sys.stdout.flush()


def main():
    print("lang,library,method,problem,run,time_s,avg_rss_kb,peak_rss_kb")
    for factory in NONSTIFF_PROBLEMS:
        bench(factory, NONSTIFF_METHODS, 5)
    for factory in STIFF_PROBLEMS:
        bench(factory, STIFF_METHODS, 3)


if __name__ == "__main__":
    main()
