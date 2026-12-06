# ode-solvers — MATLAB's ODE suite, in C++

![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![Solvers](https://img.shields.io/badge/solvers-10-8A2BE2)
![API](https://img.shields.io/badge/API-ode--suite.hpp-blue)
![Tests](https://img.shields.io/badge/tests-52%20passing-brightgreen?logo=googletest&logoColor=white)

A C++ port of MATLAB's ODE solver suite, built for control-systems research
and embedded deployments. One header, ten solvers, one call signature.

---

## Why this exists

MATLAB's ODE solvers — `ode45` above all — are the default choice for
simulating continuous-time dynamics during controller design. But when that
controller moves from simulation to a C++ Software-In-Loop (SIL) or embedded
target, the integration scheme often changes too — typically to a fixed-step
Euler integrator for simplicity.

The substitution is rarely benign:

```mermaid
flowchart LR
    A["MATLAB simulation<br/>ode45 · adaptive · order 5"] --> B["controller design<br/>validated trajectories"]
    B --> C["C++ SIL / HIL target<br/>fixed-step Euler"]
    C --> D{"same system,<br/>same inputs"}
    D -- "different step size,<br/>no error control,<br/>different order" --> E["different trajectories<br/>→ validation silently invalidated"]

    style A fill:#e8f0fe,stroke:#4285f4
    style C fill:#fce8e6,stroke:#ea4335
    style E fill:#fce8e6,stroke:#ea4335
```

Differences in step size, error control, and integration order can produce
meaningfully different trajectories for the same system — particularly for
fast or marginally stable dynamics. This library provides C++ implementations
of the same methods MATLAB's suite uses, with the same options, so **the same
integration scheme — not a silent substitute — carries through from MATLAB
simulation to C++ deployment**.

---

## The lineup — 10 solvers, all implemented

| Solver | Method | Order | Stiff | Internal precision | Status |
|---|---|---|---|---|---|
| `ode23` | Bogacki–Shampine pair | 3(2) | no | `double` | ✅ |
| `ode45` | Dormand–Prince pair | 5(4) | no | `double` | ✅ |
| `ode78` | Fehlberg, 13 stages | 8(7) | no | `long double` | ✅ |
| `ode89` | Runge–Kutta pair | 9(8) | no | `long double` | ✅ |
| `ode113` | Adams–Bashforth–Moulton PECE, variable coefficient | up to 7 | no | `double` | ✅ |
| `ode113_long` | Adams–Bashforth–Moulton PECE | up to 13 | no | `long double` | ✅ |
| `ode15s` | Backward Differentiation Formulas, variable-step | 1–5 | **yes** | `double` | ✅ |
| `ode23s` | Modified Rosenbrock method | 2(3) | **yes** | `double` | ✅ |
| `ode23t` | Trapezoidal rule with free interpolant | 2 | **yes** | `double` | ✅ |
| `ode23tb` | Trapezoidal + BDF2 (TR-BDF2) | 2 | **yes** | `double` | ✅ |

Every solver shares one call shape:

```cpp
ODE_Res odeXX(const ODE_Func& F,            // f(t, y) -> dy/dt
              const std::vector<double>& tspan,
              const std::vector<double>& y0,
              const ODE_Set& options = {});
```

with `options` covering tolerances, initial/max step, events, non-negativity
constraints, output refinement and statistics — and `ODE_Res` returning the
solution history, detected events (`Te`/`Ye`/`Ie`) and per-run statistics.

---

## Choosing a solver

```mermaid
flowchart TD
    S(["start"]) --> Q1{"stiff dynamics?<br/>(mixed time scales)"}
    Q1 -- yes --> Q2{"how stiff?"}
    Q2 -- "very stiff, crude tolerance" --> T1["ode23tb"]
    Q2 -- "moderately stiff, cheap Jacobian" --> T2["ode23s"]
    Q2 -- "mildly stiff, no numerical damping" --> T3["ode23t"]
    Q2 -- "default" --> T4["ode15s"]
    Q1 -- no --> Q3{"accuracy needs?"}
    Q3 -- "rough / fastest" --> N1["ode23"]
    Q3 -- "general purpose" --> N2["ode45"]
    Q3 -- "high accuracy, smooth" --> N3["ode78"]
    Q3 -- "extreme precision" --> N4["ode89 / ode113_long"]
    Q3 -- "expensive f(t,y)" --> N5["ode113"]

    style T4 fill:#fce8e6,stroke:#ea4335
    style N2 fill:#e6f4ea,stroke:#34a853
```

---

## What's under the hood

```mermaid
flowchart TB
    subgraph EXPL["explicit — no linear algebra, f-evals only"]
        RK["ode23 · ode45 · ode78 · ode89<br/>embedded error estimate + adaptive h"]
    end
    subgraph MULTI["multistep — history carries the accuracy"]
        ABM["ode113 · ode113_long<br/>coefficients = exact Lagrange integrals<br/>over the actual step sequence"]
    end
    subgraph IMP["implicit — Newton iteration per step"]
        NEWTON["ode15s · ode23s · ode23t · ode23tb<br/>factor I − γhJ once, reuse"]
    end
    NEWTON --> LA["lin-alg: Jacob_make · lu_factor · lu_solve"]
    EXPL & MULTI & IMP --> OUT["ODE_Res: history · events · stats"]

    style EXPL fill:#e8f0fe,stroke:#4285f4
    style MULTI fill:#fef7e0,stroke:#f9ab00
    style IMP fill:#e6f4ea,stroke:#34a853
```

The full story — architecture diagrams, per-solver reference, one code
example — lives in the **[root README](../README.md)**.

---

## How it performs

Head-to-head against Boost.Odeint, SUNDIALS and SciPy on five standard
problems — timing, peak and average memory — in
**[RESULTS.md](../RESULTS.md)**. Median solve time, stiff benchmark
(van der Pol μ = 1000), log-scaled bars — shorter is better:

| Library · method | P4 median | (log scale) |
|---|---|---|
| SUNDIALS · CVODE BDF | 0.58 ms | █ |
| `ode23s` · Rosenbrock–W | 1.62 ms | ███ |
| `ode15s` · variable-step BDF | 4.86 ms | ███████ |
| Boost · rosenbrock4 | 7.05 ms | ████████ |
| SciPy · LSODA | 7.73 ms | ████████ |
| `ode23tb` · TR-BDF2 | 252 ms | ███████████████████ |
| SciPy · BDF | 231 ms | ███████████████████ |

Highlights against the rest of the field:

| Family | vs SUNDIALS (best C++) | vs SciPy |
|---|---|---|
| explicit RK | same league (Boost/ARKode) | 60–340× faster |
| `ode113` Adams | 1.5–2× behind CVODE Adams | 6–190× faster |
| `ode15s` BDF | ~3–8× behind CVODE BDF | ~50× faster than `BDF` |
| `ode23s` Rosenbrock | parity class | faster than `Radau`/`BDF` |

---

## Declaration

This project is an independent open-source implementation of MATLAB-style ODE
solver interfaces in C++. MATLAB is a registered trademark of MathWorks. This
project is not affiliated with or endorsed by MathWorks.

## License

MIT — free to use with attribution (see [`../LICENSE`](../LICENSE)).
