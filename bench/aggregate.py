#!/usr/bin/env python3
"""Aggregate bench CSVs into markdown tables for RESULTS.md."""

import csv
import platform
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/8aa78817-c842-477d-b3a5-de701ea38520/GItHub/matlab-ode-cpp")
CPP_CSV = ROOT / "bench" / "data" / "results_cpp.csv"
PY_CSV = ROOT / "bench" / "data" / "results_scipy.csv"

rows = []
for path in (CPP_CSV, PY_CSV):
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(row)

# aggregate: (lang, library, method, problem) -> lists
agg = defaultdict(lambda: {"times": [], "avgs": [], "peaks": []})
for r in rows:
    key = (r["lang"], r["library"], r["method"], r["problem"])
    agg[key]["times"].append(float(r["time_s"]))
    agg[key]["avgs"].append(float(r["avg_rss_kb"]))
    agg[key]["peaks"].append(float(r["peak_rss_kb"]))


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n % 2:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


problems = ["P1_decay", "P2_oscillator", "P3_predator_prey", "P4_vanderpol_mu1000", "P5_robertson"]

# order methods per problem the way they should appear in the table
order = {
    "P1_decay": [
        ("cpp", "matlab-ode-cpp", "ode23"), ("python", "scipy", "SciPy RK23 (Bogacki-Shampine 3(2))"),
        ("cpp", "SUNDIALS", "ARKode Bogacki-Shampine 4-2-3"),
        ("cpp", "matlab-ode-cpp", "ode45"), ("python", "scipy", "SciPy RK45 (Dormand-Prince 5(4))"),
        ("cpp", "boost-odeint", "runge_kutta_dopri5"), ("cpp", "SUNDIALS", "ARKode Dormand-Prince 7-4-5"),
        ("cpp", "matlab-ode-cpp", "ode78"), ("python", "scipy", "SciPy DOP853 (Dormand-Prince 8(5-3))"),
        ("cpp", "boost-odeint", "runge_kutta_fehlberg78"), ("cpp", "SUNDIALS", "ARKode Fehlberg 13-7-8"),
        ("cpp", "matlab-ode-cpp", "ode113"), ("python", "scipy", "SciPy LSODA (Adams/BDF)"),
        ("cpp", "SUNDIALS", "CVODE Adams-Moulton"),
    ],
    "P2_oscillator": None,
    "P3_predator_prey": None,
    "P4_vanderpol_mu1000": [
        ("cpp", "matlab-ode-cpp", "ode15s"), ("python", "scipy", "SciPy BDF"), ("cpp", "SUNDIALS", "CVODE BDF"),
        ("cpp", "matlab-ode-cpp", "ode23s"), ("cpp", "boost-odeint", "rosenbrock4"), ("python", "scipy", "SciPy Radau (Radau IIA 5th order)"),
        ("cpp", "matlab-ode-cpp", "ode23t"), ("cpp", "matlab-ode-cpp", "ode23tb"),
        ("python", "scipy", "SciPy LSODA (Adams/BDF)"),
    ],
    "P5_robertson": None,
}

# fill non-specified orders from whatever exists
for prob in problems:
    if order.get(prob):
        continue
    seen = []
    for (lang, lib, method, problem) in agg:
        if problem == prob and (lang, lib, method) not in seen:
            seen.append((lang, lib, method))
    order[prob] = seen


def fmt_ms(t):
    if t < 1e-4:
        return f"{t * 1e6:.1f} us"
    if t < 0.1:
        return f"{t * 1e3:.2f} ms"
    return f"{t:.3f} s"


def fmt_mb(kb):
    return f"{kb / 1024.0:.2f}"


print("## Timing and memory by problem\n")
for prob in problems:
    print(f"### {prob}\n")
    print("| Library | Method | Median time | Avg RSS (MB) | Peak RSS (MB) | Runs |")
    print("|---|---|---|---|---|---|")
    for (lang, lib, method) in order[prob]:
        key = (lang, lib, method, prob)
        if key not in agg:
            continue
        d = agg[key]
        t = median(d["times"])
        pk = max(d["peaks"])
        a = median([x for x in d["avgs"] if x > 0]) if any(x > 0 for x in d["avgs"]) else pk
        lang_tag = {"cpp": "C++", "python": "Python"}[lang]
        print(f"| {lang_tag} | {lib} — {method} | {fmt_ms(t)} | {fmt_mb(a)} | {fmt_mb(pk)} | {len(d['times'])} |")
    print()

# baseline memory of the interpreters/runtimes (minimum non-zero sample observed)
print("## Runtime baseline RSS (minimum observed sample per language)\n")
min_by_lang = defaultdict(lambda: 1e18)
for r in rows:
    kb = float(r["avg_rss_kb"])
    if kb > 0:
        min_by_lang[r["lang"]] = min(min_by_lang[r["lang"]], kb)
for lang, kb in sorted(min_by_lang.items()):
    print(f"- {lang}: {kb / 1024.0:.2f} MB")
print()
