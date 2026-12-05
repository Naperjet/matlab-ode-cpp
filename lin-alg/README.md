# Lin-Alg — the linear algebra layer of matlab-ode-cpp

![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Interface](https://img.shields.io/badge/header-Lin--Alg.hpp-blue)
![Tests](https://img.shields.io/badge/covered%20by-10%20unit%20tests-brightgreen)

A small, dependency-free linear algebra sub-library built specifically to power
the **stiff/implicit solvers** of the parent suite — and perfectly usable solo.

> Kindly read through the README of the parent library for the big picture:
> [`../README.md`](../README.md).

---

## Where it sits

Every implicit solver in the suite (`ode15s` / `ode23s` / `ode23t` / `ode23tb`)
runs a Newton iteration each step — this library is what that iteration stands
on:

```mermaid
flowchart LR
    subgraph SOLVERS["ode-solvers (implicit family)"]
        BDF["ode15s<br/>BDF"]
        ROS["ode23s<br/>Rosenbrock"]
        TR["ode23t<br/>trapezoidal"]
        TRBDF["ode23tb<br/>TR-BDF2"]
    end

    subgraph LINALG["lin-alg"]
        J["Jacob_make<br/>numerical Jacobian"]
        FAC["lu_factor<br/>partial-pivot LU"]
        SOLV["lu_solve"]
        VM["vec · mat"]
        NORM["dot · norm_inf · norm_wts"]
    end

    BDF & ROS & TR & TRBDF --> J
    J --> VM
    BDF & ROS & TR & TRBDF --> FAC
    FAC --> VM
    FAC --> SOLV
    SOLV --> VM
    NORM --> VM

    style SOLVERS fill:#fef7e0,stroke:#f9ab00
    style LINALG fill:#e6f4ea,stroke:#34a853
```

---

## One Newton step, end to end

The entire reason this library exists is the loop below — factor **once** per
step size, solve **many** times per Newton iteration:

```mermaid
sequenceDiagram
    participant S as solver step
    participant J as Jacob_make
    participant F as lu_factor
    participant L as lu_solve

    S->>J: f, t, y
    J-->>S: J (finite differences)
    S->>S: W = I − γh·J
    S->>F: W
    F-->>S: LU + pivots (throws on singular pivot)
    loop until Newton converges
        S->>L: G(yₖ) = yₖ − history − γh·f(yₖ)
        L-->>S: Δ = W⁻¹·G
        S->>S: yₖ₊₁ = yₖ − Δ
    end
    Note over F,L: W stays factorized while h and J are unchanged
```

In terms of the primitives:

```
W = I − γh·J          ← identity() + operator-=(mat) on a Jacob from Jacob_make
factor W once         ← lu_factor(W, pivots)          (reused across iterations)
Δ = W⁻¹ · G(y)        ← lu_solve(W, pivots, G)
y ← y − Δ             ← operator-=(vec)
```

---

## Component map

| Component | Entry points | Notes |
|---|---|---|
| **Vector** | `vec(size, fill)`, `vec(std::vector)`, `operator[]`, `+ - * += -= *=` | Thin wrapper over `std::vector<double>`. |
| **Matrix** | `mat(r, c, fill)`, `operator()(r, c)`, `+ - *`, `+= -= *=` | Column-major storage, cache-friendly for LU column sweeps. |
| **LU** | `lu_factor(A, pivots)`, `lu_solve(LU, pivots, b)` | Partial pivoting; throws `std::runtime_error` on (near-)singular pivot. |
| **Norms** | `dot`, `norm_inf`, `norm_wts(v, w)` | `norm_wts` is the weighted RMS used by every solver's error test. |
| **Jacobian** | `Jacob_make(f, t, y, f_val)` | Finite-difference Jacobian; overloaded for `std::vector` and `vec` RHS. |

---

## Quick use (solo)

```cpp
#include "Lin-Alg.hpp"

mat A(2, 2, 0.0);
A(0, 0) = 2.0;  A(0, 1) = 1.0;
A(1, 0) = 1.0;  A(1, 1) = 3.0;

std::vector<size_t> pivots;
lu_factor(A, pivots);                 // A now holds L and U

vec b(std::vector<double>{4.0, 7.0});
vec x = lu_solve(A, pivots, b);       // x = [1, 2]
```

---

## Design principles

- **Zero external dependencies** — pure C++ Standard Template; drops into any
  build (CMake, Makefile, embedded toolchain) without fetching anything.
- **C++20, but conservative** — no template gymnastics, no exceptions in the
  hot path (only the singular-pivot guard throws).
- **Deterministic memory** — fixed-shape containers sized once per solve;
  no mid-integration reallocation, suited to SIL/HIL targets.
- **Solver-shaped, not general-purpose** — just enough linear algebra for
  dense Newton corrections; not a BLAS replacement.

---

## License

MIT — free to use with attribution (see [`../LICENSE`](../LICENSE)).

This project and the parent library are independent open-source work and are
not affiliated with or endorsed by MathWorks. MATLAB is a registered trademark
of MathWorks.
