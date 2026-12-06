# C++ High-Fidelity ODE Suite & Zero-Overhead Linear Algebra Library

![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![Build](https://img.shields.io/badge/CMake-%E2%89%A53.12-064F8C?logo=cmake&logoColor=white)
![Tests](https://img.shields.io/badge/tests-52%20passing-brightgreen?logo=googletest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

A MATLAB-style Ordinary Differential Equation (ODE) solver suite in C++, paired with a purpose-built linear algebra library — designed to bridge the gap between high-level prototyping and deterministic Software-in-the-Loop (SIL) pipelines for aerospace Guidance, Navigation, and Control (GNC). Every solver is method-matched to its MATLAB counterpart, controlled by the same options, and backed by a 52-test suite and published head-to-head benchmarks — so solver behavior is transparent, verifiable and consistent from prototype to deployment.

Visit GitLab for the actual development timeline and standalone files: [GitLab Link](https://www.gitlab.com/naperjet/matlab-ode-cpp)

---

## Contents

- [Solver Portfolio](#solver-portfolio)
- [Architecture](#architecture)
- [Which Solver Should I Use?](#which-solver-should-i-use)
- [Inside One Solver Step](#inside-one-solver-step)
- [The Core Problem](#the-core-problem)
- [Solver Reference](#solver-reference)
- [Performance and Use Cases](#performance-and-use-cases)
- [Building](#building)
- [Testing](#testing)
- [Benchmarks](#benchmarks)
- [License and Disclaimer](#license-and-disclaimer)

---

## Solver Portfolio

| Solver | Method | Order | Stiff? | Precision | Best for |
|---|---|---|---|---|---|
| `ode23` | Bogacki–Shampine 3(2) | 3(2) | no | `double` | quick sims, loose tolerances, real-time loops |
| `ode45` | Dormand–Prince 5(4) | 5(4) | no | `double` | the general-purpose workhorse |
| `ode78` | Fehlberg 7(8), 13 stages | 8(7) | no | `long double` internal | smooth problems, high accuracy, long horizons |
| `ode89` | 8(9) explicit RK | 9(8) | no | `long double` | ultra-high precision research runs |
| `ode113` | Adams–Bashforth–Moulton, variable order 1–7 | up to 7 | no | `double` | expensive RHS functions, near-circular orbits |
| `ode15s` | variable-order variable-step BDF | 1–5 | **yes** | `double` | the stiff workhorse (MATLAB's default) |
| `ode23s` | Rosenbrock–W 2(3) | 2(3) | **yes** | `double` | moderately stiff, cheap Jacobians |
| `ode23t` | implicit trapezoidal | 2 | **yes** | `double` | mildly stiff, *no numerical damping* |
| `ode23tb` | TR-BDF2 | 2 | **yes** | `double` | very stiff problems with crude tolerances |
| `ode113_long` / `ode89` | long-double multistep variants | up to 13 | no | `long double` | extended-precision GNC regression baselines |

All solvers share one interface pattern (`ode-suite.hpp`): a `std::function`
RHS, a `tspan`, an initial state and an options struct with tolerances, events,
non-negativity constraints, output refinement and statistics. The long-double
variants (`ode89`, `ode113_long`) mirror it with the `_long` types.

---

## Architecture

```mermaid
flowchart TB
    subgraph USER["Your application"]
        U1["Dynamics model<br/>f(t, y) as ODE_Func"]
        U2["Options<br/>Rel_Tol · Abs_Tol · Events ·<br/>Max_Step · Refine · Stats"]
    end

    subgraph SUITE["ode-solvers (one header: ode-suite.hpp)"]
        API["ODE_Func · ODE_Set · ODE_Res<br/>ode_fcn() for y⁽ⁿ⁾ → first-order systems"]
        subgraph EXPLICIT["Explicit"]
            RK45["ode45"]
            RK23["ode23"]
            RK78["ode78"]
            RK89["ode89"]
            ABM["ode113 / ode113_long"]
        end
        subgraph IMPLICIT["Implicit / stiff"]
            BDF["ode15s<br/>variable-step BDF"]
            ROS["ode23s<br/>Rosenbrock–W"]
            TR["ode23t<br/>trapezoidal"]
            TRBDF["ode23tb<br/>TR-BDF2"]
        end
    end

    subgraph LINALG["lin-alg (Lin-Alg.hpp)"]
        VEC["vec · mat"]
        NORM["norms · dot"]
        LU["lu_factor / lu_solve"]
        JAC["Jacob_make<br/>numerical Jacobian"]
    end

    U1 --> API
    U2 --> API
    API --> EXPLICIT & IMPLICIT
    IMPLICIT --> JAC
    JAC --> VEC
    LU --> VEC
    NORM --> VEC
    BDF --> LU
    ROS --> LU
    TR --> LU
    TRBDF --> LU
    EXPLICIT -.-> NORM

    style USER fill:#e8f0fe,stroke:#4285f4
    style LINALG fill:#e6f4ea,stroke:#34a853
    style SUITE fill:#fef7e0,stroke:#f9ab00
```

---

## Which Solver Should I Use?

```mermaid
flowchart TD
    START(["Need to integrate ODEs?"]) --> Q1{"Problem stiff?<br/>(mixed time scales,<br/>explicit methods stall)"}

    Q1 -- "yes" --> S1{"How stiff?"}
    S1 -- "very stiff,<br/>crude tolerance" --> S11["ode23tb<br/>(L-stable TR-BDF2)"]
    S1 -- "moderately stiff,<br/>cheap Jacobian" --> S12["ode23s<br/>(Rosenbrock–W)"]
    S1 -- "mildly stiff,<br/>need no numerical damping" --> S13["ode23t<br/>(trapezoidal)"]
    S1 -- "default choice" --> S14["ode15s<br/>(variable-order BDF)"]

    Q1 -- "no" --> Q2{"How accurate<br/>does it need to be?"}
    Q2 -- "rough, fastest" --> A1["ode23"]
    Q2 -- "good default" --> A2["ode45<br/>(Dormand–Prince)"]
    Q2 -- "high accuracy,<br/>smooth dynamics" --> A3["ode78"]
    Q2 -- "extreme precision" --> A4["ode89 / ode113_long<br/>(long double)"]
    Q2 -- "f(t,y) is expensive" --> A5["ode113<br/>(fewer f-evals: multistep)"]

    style START fill:#e8f0fe,stroke:#4285f4
    style S14 fill:#fce8e6,stroke:#ea4335
    style A2 fill:#e6f4ea,stroke:#34a853
```

---

## Inside One Solver Step

Every solver in the suite runs the same adaptive shell around its core
formula — this is the loop that keeps the requested tolerances honest:

```mermaid
flowchart TD
    INIT(["initialize: estimate h₀,<br/>build method history"]) --> PRED

    PRED["PREDICT<br/>explicit formula / interpolant<br/>gives y_pred(t + h)"] --> CORR

    CORR["CORRECT<br/>implicit: Newton iteration with<br/>factorized I − γhJ  ·  explicit: extra stages"] --> ERR

    ERR["ESTIMATE ERROR<br/>embedded pair difference, or<br/>Richardson (full step vs two half steps)"] --> Q3{"error ≤ 1 ?"}

    Q3 -- "no: reject" --> ADJ1["shrink h (×0.5 … ×0.2),<br/>update history/Jacobian"] --> PRED
    Q3 -- "yes: accept" --> OUT["record y(t + h)<br/>check events · NonNegative"] --> Q4

    Q4{"done?"}
    Q4 -- "no" --> ADJ2["grow/shrink h for next step<br/>(keep error ≈ 0.8–0.9 × tol)<br/>raise/lower method order"] --> PRED
    Q4 -- "yes" --> DONE(["return ODE_Res<br/>+ optional stats"])

    style Q3 fill:#fce8e6,stroke:#ea4335
    style DONE fill:#e6f4ea,stroke:#34a853
```

Notable per-solver details:

- **`ode15s`** uses true *variable-step* BDF coefficients (Lagrange-derivative
  form, exact for non-uniform history spacing — the same approach as CVODE),
  so step-size changes never poison the multistep history.
- **`ode23t` / `ode23tb`** estimate local error by *Richardson extrapolation*
  (one full step vs. two half steps), an O(h³) estimate that keeps their
  step sizes honest for an order-2 method.
- **`ode113`** is a *variable-coefficient* Adams–Bashforth–Moulton PECE:
  its multistep coefficients are exact integrals of Lagrange basis functions
  over the actual (non-uniform) step sequence, so step-size changes never
  require rescaling or discarding the history. Order climbs while the step
  size is comfortable and the interpolation stencil stays well-conditioned.
- **`ode45` / `ode23` / `ode23s` / `ode78` / `ode89`** use their textbook
  embedded error estimates with PI or standard controllers.

---

## The Core Problem

In aerospace GNC development, dynamic models are typically prototyped in MATLAB/Simulink. Transitioning these models to C++ for SIL or Hardware-in-the-Loop (HIL) integration often introduces pipeline inconsistencies, primarily stemming from dynamic memory allocation and floating-point corruption.

High-order Runge–Kutta methods rely on Butcher tableau coefficients that require 27 to 35 digits of precision to maintain stability. When naively ported to standard C++ double precision (15–17 digits), truncation of these coefficients introduces systemic numerical error, degrading solver convergence and threatening the validity of the SIL simulation. This suite mitigates that corruption through mixed-precision arithmetic and rigorous algorithmic capping.

## Solver Reference

### The Workhorse Solvers

Most plant dynamics ODEs are neither highly stiff nor in need of long-double precision. The workhorse solvers handle explicit, smooth, medium-precision ODEs and are fast and easy to call.

- **ode45:** Dormand–Prince 5(4) explicit Runge–Kutta. The foundational solver for non-stiff, smooth GNC plant models and 6-DOF trajectory propagation.
- **ode23:** Bogacki–Shampine 3(2) explicit Runge–Kutta. The lightweight workhorse, optimized for real-time loops requiring crude tolerances and low computational overhead.

### High Precision Solvers

To address the truncation of Butcher tableau coefficients, the coefficient storage, stage combination and error accumulation run in `long double` (extended precision), while the state vector is standard `double` at the SIL interface boundary. Furthermore, `ode113` is strictly capped at 7th order for standard double-precision output, preventing the propagation of coefficient truncation noise inherent to higher-order variable-step methods.

- **ode78:** 7(8) explicit Runge–Kutta (Fehlberg, 13 stages). Optimized for highly non-stiff, smooth dynamical systems requiring high accuracy over long integration horizons.
- **ode89:** 8(9) explicit Runge–Kutta. Reserved for ultra-high precision requirements where the computational overhead is justified by extreme error tolerances.
- **ode113:** Variable-order Adams–Bashforth–Moulton predictor–corrector. Capped at 7th order for standard double-precision environments to ensure numerical stability.
- **ode113_long:** Extended-precision implementation of the Adams–Bashforth–Moulton method, utilizing `long double` natively for systems requiring higher-order variable-step integration.

### Stiff and Implicit Solvers

Aerospace GNC models frequently encounter stiff dynamics (e.g., tightly coupled actuator dynamics, orbital perturbations, or localized flex modes). These solvers utilize implicit formulations requiring Jacobian evaluations and Newton–Raphson iterations at every integration step.

- **ode15s:** Variable-order (1–5), *variable-step* Backward Differentiation Formulas (BDF). The standard workhorse for highly stiff, large-scale dynamical systems where explicit methods fail to converge.
- **ode23s:** Rosenbrock method (2nd order). Modified for stiff systems where exact Jacobian evaluation is feasible. Optimal for moderately stiff systems with tight real-time deadlines.
- **ode23t:** Trapezoidal rule (2nd order). Implements implicit integration without the artificial numerical damping of BDF-type methods, preserving oscillation amplitude in marginally stiff mechanical systems.
- **ode23tb:** TR-BDF2 (2nd order). Combines the trapezoidal rule with the second-order backward differentiation formula. Provides robust L-stability, making it highly suitable for highly stiff, non-linear GNC plant models.

## Performance and Use Cases

This architecture is designed with computationally constrained SIL environments in mind.

- **Use Case — 6-DOF Aerospace Simulation:** High-fidelity missile or spacecraft 6-DOF simulations where tightly coupled aerodynamics/flex-body dynamics require `ode23tb` or `ode15s` for stability, while the guidance loops demand deterministic memory.
- **Use Case — Regression Testing:** Environments where auto-generated MATLAB-to-C++ code drifts away from legacy baselines due to double-precision Butcher coefficient truncation. Extended-precision coefficient storage and accumulation keep that truncation error out of the comparison, and the regression test suite pins solver behavior against analytic references.
- **Performance Profile:** Per-step work is bounded by design — capped Newton iterations, capped order and step-ratio changes, no unbounded loops — and the libraries are dependency-free static archives that drop into SIL/HIL builds unchanged. Measured time and memory against Boost.Odeint, SUNDIALS and SciPy are in [RESULTS.md](RESULTS.md); WCET certification for hard real-time targets is explicitly out of scope.

Measured head-to-head numbers (this suite vs Boost.Odeint, SUNDIALS and SciPy — timing, peak and average memory) live in **[RESULTS.md](RESULTS.md)**.

---

## Building

Requires CMake ≥ 3.12 and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The build produces the `lin-alg` and `ode-solvers` static libraries plus the
test binary. Drop the two libraries into your project (or include this
repository as a subdirectory) and include `ode-suite.hpp`:

```cpp
#include "ode-suite.hpp"

int main()
{
    // harmonic oscillator y1' = y2, y2' = -y1
    ODE_Func f = [](double, const std::vector<double>& y)
    {
        return std::vector<double>{ y[1], -y[0] };
    };

    ODE_Set opt;
    opt.Rel_Tol = 1e-8;
    opt.Abs_Tol = 1e-10;

    ODE_Res r = ode45(f, {0.0, 10.0}, {1.0, 0.0}, opt);

    // r.Time / r.Result  — solution history
    // r.Te / r.Ye / r.Ie — detected events
    // r.stats            — steps / f-evals / failed steps (if opt.Stats)
}
```

## Testing

The test suite (GoogleTest, fetched automatically by CMake) covers linear
algebra, solver accuracy against analytic solutions, stiff benchmarks,
events, option handling and regression tests pinning every defect fixed in
this repository.

```bash
ctest --test-dir build --output-on-failure   # 51 tests
```

## Benchmarks

Cross-library benchmarks against **Boost.Numeric.Odeint**, **SUNDIALS 7**
(CVODE / ARKode) and **SciPy** (`solve_ivp`) on five standard problems —
including wall time, peak and average memory — are documented with full
methodology in **[RESULTS.md](RESULTS.md)**.

---

# License and Disclaimer

This project is licensed under the MIT License.
