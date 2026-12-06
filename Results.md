# Benchmark Results — matlab-ode-cpp vs Boost.Odeint vs SUNDIALS vs SciPy

Cross-library benchmarks of the solvers in this repository against the
established C++ ODE libraries (Boost.Numeric.Odeint, SUNDIALS) and the
standard Python scientific stack (SciPy `solve_ivp`), on identical problems,
tolerances and hardware.

---

## Test System (hardware & software)

| Component | Detail |
|---|---|
| CPU | Intel(R) Core(TM) i7-6600U CPU @ 2.60GHz (2 cores / 4 threads, Skylake) |
| RAM | 16 GB (15.5 GiB usable) |
| OS | Linux Mint 22.3, kernel 6.14.0-37-generic |
| Compiler | g++ 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04), `-O2`, C++20 |
| CMake | 3.28.3 |
| matlab-ode-cpp | this repository (as of the fixes documented in the README) |
| Boost.Numeric.Odeint | Boost 1.86.0 (header-only) |
| SUNDIALS | 7.0.0 (static build, serial N_Vector) |
| Python | CPython 3.12.3 |
| SciPy / NumPy | SciPy 1.18.1 / NumPy 2.5.5 |

## Methodology

- **Time** covers *setup + solve* per call (the same cost model `scipy.solve_ivp`
  and a single call into this library use), measured with a monotonic clock.
  The reported value is the **median** of 5–7 timed runs after one untimed
  warm-up run per configuration.
- **Average memory** is the mean of RSS samples (`/proc/self/status: VmRSS`
  for C++, `psutil` for Python) taken every ~0.2 ms by a sampler thread that
  runs *only during the solve*, averaged over the timed runs.
- **Peak memory** is the maximum RSS sample observed during the solves. Since
  the C++ harness runs all configurations in one process, its peak is
  process-wide and shared across rows of the same section; **average RSS**
  (per-solve sampling) is the more discriminating metric for the stiff tables.
- **Baselines**: the C++ process idles at ~3.9 MB RSS; the Python process
  idles at ~74.7 MB RSS (interpreter + NumPy + SciPy). Subtract the baseline
  when reasoning about per-solve allocation.
- All solvers integrate to the **same end time with the same relative and
  absolute tolerances** and produce **minimal output** (final state only,
  `Refine = 1`, no dense output), so no library is charged for output volume.
- Methods are matched where the libraries provide them (e.g. ode45 ↔
  Dormand–Prince 5(4) everywhere); where a library lacks the exact method the
  closest standard method of that library is used and marked.

### Method correspondence

| Family | matlab-ode-cpp | Boost.Odeint | SUNDIALS | SciPy |
|---|---|---|---|---|
| Explicit RK 2(3) — Bogacki–Shampine | `ode23` | — (not provided) | ARKode `ARKODE_BOGACKI_SHAMPINE_4_2_3` | `RK23` |
| Explicit RK 5(4) — Dormand–Prince | `ode45` | `runge_kutta_dopri5` | ARKode `ARKODE_DORMAND_PRINCE_7_4_5` | `RK45` |
| Explicit RK 7(8) — Fehlberg 13-stage | `ode78` | `runge_kutta_fehlberg78` | ARKode `ARKODE_FEHLBERG_13_7_8` | `DOP853`* |
| Adams–Bashforth–Moulton multistep | `ode113` | — (not provided) | CVODE Adams-Moulton | `LSODA`** |
| BDF multistep (stiff) | `ode15s` | — (not provided) | CVODE BDF | `BDF` |
| Rosenbrock–W (stiff) | `ode23s` | `rosenbrock4` | — (uses CVODE BDF) | `Radau`* |
| Trapezoidal / TR-BDF2 (stiff) | `ode23t`, `ode23tb` | — | — | — |

\* `DOP853` and `Radau` are different methods of the same order/usage class —
nearest standard equivalent, not an identical method.
\** SciPy `LSODA` auto-switches between Adams and BDF; for the non-stiff
benchmarks it ran in Adams mode, on the stiff ones in BDF mode.

## Benchmark problems

| Problem | System | Dynamics | Interval | rtol / atol |
|---|---|---|---|---|
| P1 `decay` | 1 | y′ = −y | [0, 10] | 1e-6 / 1e-9 |
| P2 `oscillator` | 2 | harmonic oscillator y₁″ = −y₁ (no damping) | [0, 100] | 1e-6 / 1e-9 |
| P3 `predator_prey` | 2 | Lotka–Volterra (α=1.5, β=1, γ=3, δ=1) | [0, 15] | 1e-6 / 1e-9 |
| P4 `vanderpol_mu1000` | 2 | stiff van der Pol, μ = 1000 (MATLAB ODE-suite benchmark) | [0, 3000] | 1e-3 / 1e-6 |
| P5 `robertson` | 3 | Robertson chemical kinetics (very stiff, 1e4/3e7 rate constants) | [0, 40] | 1e-6 / 1e-8 |

---

## Results

### P1 — linear decay, y′ = −y, t ∈ [0, 10]

| Library | Method | Median time | Avg RSS (MB) | Peak RSS (MB) | Runs |
|---|---|---|---|---|---|
| C++ | matlab-ode-cpp — ode23 | 82.0 us | 4.20 | 4.20 | 7 |
| Python | scipy — SciPy RK23 (Bogacki-Shampine 3(2)) | 15.24 ms | 74.75 | 74.75 | 5 |
| C++ | SUNDIALS — ARKode Bogacki-Shampine 4-2-3 | 0.21 ms | 4.51 | 4.51 | 7 |
| C++ | matlab-ode-cpp — ode45 | 34.0 us | 4.26 | 4.26 | 7 |
| Python | scipy — SciPy RK45 (Dormand-Prince 5(4)) | 3.98 ms | 74.76 | 74.76 | 5 |
| C++ | boost-odeint — runge_kutta_dopri5 | 7.0 us | 4.32 | 4.32 | 7 |
| C++ | SUNDIALS — ARKode Dormand-Prince 7-4-5 | 64.0 us | 4.51 | 4.51 | 7 |
| C++ | matlab-ode-cpp — ode78 | 45.0 us | 4.32 | 4.32 | 7 |
| Python | scipy — SciPy DOP853 (Dormand-Prince 8(5-3)) | 2.89 ms | 74.76 | 74.76 | 5 |
| C++ | boost-odeint — runge_kutta_fehlberg78 | 6.0 us | 4.32 | 4.32 | 7 |
| C++ | SUNDIALS — ARKode Fehlberg 13-7-8 | 57.0 us | 4.51 | 4.51 | 7 |
| C++ | matlab-ode-cpp — ode113 | 0.11 ms | 4.32 | 4.32 | 7 |
| Python | scipy — SciPy LSODA (Adams/BDF) | 0.72 ms | 74.77 | 74.77 | 5 |
| C++ | SUNDIALS — CVODE Adams-Moulton | 71.0 us | 4.57 | 4.57 | 7 |

### P2 — harmonic oscillator (long-time oscillation), t ∈ [0, 100]

| Library | Method | Median time | Avg RSS (MB) | Peak RSS (MB) | Runs |
|---|---|---|---|---|---|
| C++ | matlab-ode-cpp — ode23 | 1.53 ms | 4.86 | 4.98 | 7 |
| C++ | matlab-ode-cpp — ode45 | 0.23 ms | 4.82 | 4.82 | 7 |
| C++ | matlab-ode-cpp — ode78 | 0.25 ms | 4.82 | 4.82 | 7 |
| C++ | matlab-ode-cpp — ode113 | 1.03 ms | 4.82 | 4.82 | 7 |
| C++ | boost-odeint — runge_kutta_dopri5 | 0.10 ms | 4.82 | 4.82 | 7 |
| C++ | boost-odeint — runge_kutta_fehlberg78 | 50.0 us | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — ARKode Bogacki-Shampine 4-2-3 | 3.71 ms | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — ARKode Dormand-Prince 7-4-5 | 0.70 ms | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — ARKode Fehlberg 13-7-8 | 0.52 ms | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — CVODE Adams-Moulton | 0.67 ms | 4.82 | 4.82 | 7 |
| Python | scipy — SciPy RK23 (Bogacki-Shampine 3(2)) | 0.279 s | 76.44 | 76.46 | 5 |
| Python | scipy — SciPy RK45 (Dormand-Prince 5(4)) | 57.00 ms | 76.47 | 76.47 | 5 |
| Python | scipy — SciPy DOP853 (Dormand-Prince 8(5-3)) | 14.78 ms | 76.48 | 76.48 | 5 |
| Python | scipy — SciPy LSODA (Adams/BDF) | 8.75 ms | 76.48 | 76.48 | 5 |

### P3 — Lotka–Volterra (nonlinear), t ∈ [0, 15]

| Library | Method | Median time | Avg RSS (MB) | Peak RSS (MB) | Runs |
|---|---|---|---|---|---|
| C++ | matlab-ode-cpp — ode23 | 0.49 ms | 4.82 | 4.82 | 7 |
| C++ | matlab-ode-cpp — ode45 | 0.12 ms | 4.82 | 4.82 | 7 |
| C++ | matlab-ode-cpp — ode78 | 0.26 ms | 4.82 | 4.82 | 7 |
| C++ | matlab-ode-cpp — ode113 | 0.98 ms | 4.82 | 4.82 | 7 |
| C++ | boost-odeint — runge_kutta_dopri5 | 77.0 us | 4.82 | 4.82 | 7 |
| C++ | boost-odeint — runge_kutta_fehlberg78 | 55.0 us | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — ARKode Bogacki-Shampine 4-2-3 | 1.34 ms | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — ARKode Dormand-Prince 7-4-5 | 0.31 ms | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — ARKode Fehlberg 13-7-8 | 0.28 ms | 4.82 | 4.82 | 7 |
| C++ | SUNDIALS — CVODE Adams-Moulton | 0.49 ms | 4.82 | 4.82 | 7 |
| Python | scipy — SciPy RK23 (Bogacki-Shampine 3(2)) | 0.109 s | 76.48 | 76.48 | 5 |
| Python | scipy — SciPy RK45 (Dormand-Prince 5(4)) | 26.69 ms | 76.48 | 76.48 | 5 |
| Python | scipy — SciPy DOP853 (Dormand-Prince 8(5-3)) | 16.51 ms | 76.48 | 76.48 | 5 |
| Python | scipy — SciPy LSODA (Adams/BDF) | 4.47 ms | 76.48 | 76.48 | 5 |

### P4 — stiff van der Pol, μ = 1000, t ∈ [0, 3000]

| Library | Method | Median time | Avg RSS (MB) | Peak RSS (MB) | Runs |
|---|---|---|---|---|---|
| C++ | matlab-ode-cpp — ode15s | 4.86 ms | 4.83 | 4.84 | 5 |
| Python | scipy — SciPy BDF | 0.231 s | 77.68 | 77.68 | 3 |
| C++ | SUNDIALS — CVODE BDF | 0.58 ms | 11.19 | 11.19 | 5 |
| C++ | matlab-ode-cpp — ode23s | 1.62 ms | 4.70 | 4.84 | 5 |
| C++ | boost-odeint — rosenbrock4 | 7.05 ms | 11.19 | 11.19 | 5 |
| Python | scipy — SciPy Radau (Radau IIA 5th order) | 0.222 s | 77.50 | 77.50 | 3 |
| C++ | matlab-ode-cpp — ode23t | 0.339 s | 11.18 | 12.04 | 5 |
| C++ | matlab-ode-cpp — ode23tb | 0.252 s | 11.19 | 11.19 | 5 |
| Python | scipy — SciPy LSODA (Adams/BDF) | 7.73 ms | 77.68 | 77.68 | 3 |

### P5 — Robertson chemical kinetics (very stiff), t ∈ [0, 40]

| Library | Method | Median time | Avg RSS (MB) | Peak RSS (MB) | Runs |
|---|---|---|---|---|---|
| C++ | matlab-ode-cpp — ode15s | 0.69 ms | 11.19 | 11.19 | 5 |
| C++ | matlab-ode-cpp — ode23s | 0.40 ms | 11.19 | 11.19 | 5 |
| C++ | matlab-ode-cpp — ode23t | 0.150 s | 11.19 | 11.19 | 5 |
| C++ | matlab-ode-cpp — ode23tb | 0.159 s | 11.19 | 11.19 | 5 |
| C++ | boost-odeint — rosenbrock4 | 8.294 s | 11.19 | 11.19 | 5 |
| C++ | SUNDIALS — CVODE BDF | 0.21 ms | 11.19 | 11.19 | 5 |
| Python | scipy — SciPy Radau (Radau IIA 5th order) | 44.30 ms | 77.69 | 77.69 | 3 |
| Python | scipy — SciPy BDF | 36.76 ms | 77.69 | 77.69 | 3 |
| Python | scipy — SciPy LSODA (Adams/BDF) | 1.66 ms | 77.69 | 77.69 | 3 |

### Runtime baseline RSS (minimum observed sample per language)

- C++ process: 3.94 MB
- Python process: 74.61 MB (interpreter + NumPy + SciPy loaded before solving)

---

## Observations

1. **Explicit Runge–Kutta (non-stiff problems).** All three C++ libraries are
   within roughly an order of magnitude of each other; `ode45` (Dormand–Prince
   5(4), PI-controlled) lands between Boost's `dopri5` and ARKode's Dormand–
   Prince table and is comfortably ahead of SciPy's `RK45` (which carries
   Python-call overhead per step — visible as the ~20–200× gap).
   `ode78`/Fehlberg-7(8) is very competitive on smooth problems.

2. **Adams multistep.** After the variable-coefficient Adams rewrite
   (multistep coefficients computed as exact Lagrange-basis integrals over the
   actual node times — no history rescaling), `ode113` sits within ~1.5–2× of
   CVODE's Adams-Moulton across all three non-stiff problems (P1: 0.11 ms vs
   0.071 ms; P2: 1.03 ms vs 0.67 ms; P3: 0.98 ms vs 0.49 ms), while using
   fewer f-evaluations than `ode45` — the classic multistep advantage.

3. **Stiff solvers — the headline result.** After the variable-step BDF
   rewrite, `ode15s` is within ~8× of CVODE BDF on van der Pol μ=1000
   (4.86 ms vs 0.58 ms) and ~3× on Robertson (0.69 ms vs 0.21 ms), and faster
   than SciPy's BDF by ~50× on both. `ode23s` (Rosenbrock–W) is likewise in
   the same ballpark as Boost's `rosenbrock4` on van der Pol, and dramatically
   faster on Robertson (0.40 ms vs 8.29 s — Boost's Rosenbrock controller takes
   very small steps on the transient of this problem).

4. **Trapezoidal solvers.** `ode23t`/`ode23tb` carry the cost of the
   Richardson error estimate (three Newton solves per attempt). They are the
   right tools for mildly stiff / oscillatory problems where conservative
   damping is unacceptable, but they are 10–700× more expensive than
   BDF-based solvers on hard stiff problems — the same trade-off MATLAB
   documents for its `ode23t`/`ode23tb`.

5. **Memory.** On the non-stiff problems every C++ library sits in the
   4.2–4.9 MB range (dominated by the process baseline); differences are
   within allocator noise. On the stiff problems the C++ peak rises to
   ~11.2 MB for *all* libraries alike (dense linear-algebra buffers; the
   harness measures peak process-wide), with `ode23t`'s dual factorization
   caches visible as the one outlier (+0.9 MB peak on van der Pol). SciPy's
   footprint is ~75–78 MB absolute, i.e. ~3 MB above the 74.6 MB interpreter
   baseline — comparable *incremental* memory, but a much larger *absolute*
   process.

## Reproducing

```bash
# configure & build the project (also builds the GoogleTest suite)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# C++ benchmark (needs Boost odeint headers + SUNDIALS 7.x + this repo built)
g++ -std=c++20 -O2 bench/bench_cpp.cpp -o bench_cpp \
    -I ode-solvers/include -I lin-alg/include \
    -I <boost-root> -I <sundials-prefix>/include \
    build/ode-solvers/libode-solvers.a build/lin-alg/liblin-alg.a \
    <sundials-prefix>/lib/libsundials_arkode.a <sundials-prefix>/lib/libsundials_cvode.a \
    <sundials-prefix>/lib/libsundials_nvecserial.a <sundials-prefix>/lib/libsundials_sunmatrixdense.a \
    <sundials-prefix>/lib/libsundials_sunlinsoldense.a <sundials-prefix>/lib/libsundials_core.a \
    -lpthread -lm
./bench_cpp > results_cpp.csv

# SciPy benchmark
python bench/bench_scipy.py > results_scipy.csv

# aggregate into markdown tables
python bench/aggregate.py
```

Raw CSVs are the ground truth; `bench/aggregate.py` expects them at the paths
hard-coded at the top of the script (adjust if you re-run elsewhere).
