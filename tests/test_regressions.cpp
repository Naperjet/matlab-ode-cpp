#include <gtest/gtest.h>
#include "ode-suite.hpp"
#include "Lin-Alg.hpp"

#include <cmath>
#include <vector>

/*
Regression tests for bugs found and fixed in this repository. Each test pins
behavior that was previously broken; if one of these fails again, the
corresponding defect has been reintroduced.
*/

namespace
{
	ODE_Func decay_func()
	{
		return [](double, const std::vector<double>& y) {
			return std::vector<double>{ -y[0] };
		};
	}

	ODE_Set precise()
	{
		ODE_Set opt;
		opt.Rel_Tol = 1e-8;
		opt.Abs_Tol = 1e-10;
		opt.Refine = 1;
		opt.Stats = true;
		return opt;
	}
}

/*
Regression: ode113 validated tspan in a loop starting at i=0 and read
tspan[-1] (out of bounds), which could spuriously reject valid tspan values.
*/

TEST(Regressions, Ode113AcceptsTwoPointTspan)
{
	ODE_Res r = ode113(decay_func(), {0.0, 1.0}, {1.0}, precise());
	EXPECT_NEAR(r.Result.back()[0], std::exp(-1.0), 1e-6);
}

/*
Regression: ode113 originally discarded (zeroed) its difference history
whenever the step size changed, corrupting the error estimate (~9000 steps
for y' = -y on [0, 1] at rtol = 1e-8), and later used an approximate
difference-table rescaling that pinned the order at 2 (~300 steps). The
variable-coefficient Adams rewrite takes ~25 steps here; a regression to
even the old fixed state would exceed 100.
*/

TEST(Regressions, Ode113StepCountBounded)
{
	ODE_Res r = ode113(decay_func(), {0.0, 1.0}, {1.0}, precise());
	EXPECT_LT(r.stats.nsteps, 100) << "ode113 regressed to pathological step counts: " << r.stats.nsteps;
	EXPECT_LT(r.stats.nfevals, 250) << "ode113 regressed to pathological rejection cascades: " << r.stats.nfevals;
	EXPECT_NEAR(r.Result.back()[0], std::exp(-1.0), 1e-8);
}

TEST(Regressions, Ode113LongStepCountBounded)
{
	ODE_Func_Long f = [](long double, const std::vector<long double>& y) {
		return std::vector<long double>{ -y[0] };
	};

	ODE_Set_Long opt;
	opt.Rel_Tol = 1e-9L;
	opt.Abs_Tol = 1e-12L;
	opt.Refine = 1;
	opt.Stats = true;

	ODE_Res_Long r = ode113_long(f, {0.0L, 1.0L}, {1.0L}, opt);
	EXPECT_LT(r.stats.nsteps, 100) << "ode113_long regressed to pathological step counts: " << r.stats.nsteps;
	EXPECT_NEAR(static_cast<double>(r.Result.back()[0]), std::exp(-1.0), 1e-9);
}

/*
The multistep coefficients are exact integrals of Lagrange bases over the
actual node times; on a polynomial RHS the uniform-grid coefficients must
reproduce the classical Adams-Moulton values (order 2: gamma = 5/12).
Pin this indirectly: a quadratic-exact problem integrates to machine
precision at order >= 2.
*/

TEST(Regressions, Ode113PolynomialExactness)
{
	// y' = 3t^2 -> y(t) = t^3
	ODE_Func poly = [](double t, const std::vector<double>&) {
		return std::vector<double>{ 3.0 * t * t };
	};

	ODE_Set opt;
	opt.Rel_Tol = 1e-10;
	opt.Abs_Tol = 1e-12;
	opt.Refine = 1;
	opt.Stats = true;

	ODE_Res r = ode113(poly, {0.0, 2.0}, {0.0}, opt);
	EXPECT_NEAR(r.Result.back()[0], 8.0, 1e-9) << "Adams coefficients lost polynomial exactness";
}

/*
Regression: ode23t and ode23tb used a forward-Euler predictor difference
(O(h^2)) as the error estimate for an O(h^3) method, so the step size froze
at ~sqrt(tol) (~7600 constant-size steps for y' = -y on [0,1] at rtol 1e-8).
With Richardson extrapolation estimates they should stay under 500 steps.
*/

TEST(Regressions, Ode23tStepCountBounded)
{
	ODE_Res r = ode23t(decay_func(), {0.0, 1.0}, {1.0}, precise());
	EXPECT_LT(r.stats.nsteps, 500) << "ode23t regressed to pathological step counts: " << r.stats.nsteps;
	EXPECT_NEAR(r.Result.back()[0], std::exp(-1.0), 1e-6);
}

TEST(Regressions, Ode23tbStepCountBounded)
{
	ODE_Res r = ode23tb(decay_func(), {0.0, 1.0}, {1.0}, precise());
	EXPECT_LT(r.stats.nsteps, 500) << "ode23tb regressed to pathological step counts: " << r.stats.nsteps;
	EXPECT_NEAR(r.Result.back()[0], std::exp(-1.0), 1e-6);
}

/*
Regression: ode15s applied fixed-coefficient BDF formulas to a variable-step
history. Any step-size change poisoned the history spacing and the error
estimate, causing ~5.6 million steps for y' = -y on [0,1] at rtol 1e-8.
With variable-step (Lagrange-derivative) coefficients it stays under 1000.
*/

TEST(Regressions, Ode15sStepCountBounded)
{
	ODE_Res r = ode15s(decay_func(), {0.0, 1.0}, {1.0}, precise());
	EXPECT_LT(r.stats.nsteps, 1000) << "ode15s regressed to pathological step counts: " << r.stats.nsteps;
	EXPECT_NEAR(r.Result.back()[0], std::exp(-1.0), 1e-6);
}

// Regression: ode15s ignored Options.Stats entirely (all counters stayed 0).
TEST(Regressions, Ode15sStatsPopulated)
{
	ODE_Set opt = precise();
	opt.Stats = true;

	ODE_Res r = ode15s(decay_func(), {0.0, 1.0}, {1.0}, opt);
	EXPECT_GE(r.stats.nsteps, 1);
	EXPECT_GE(r.stats.nfevals, 1);
}

/*
Regression: ode23tb used a local constant named `gamma`, which collided with
std::gamma on some standard libraries and failed to compile. This only pins
that the solver builds and runs (compile-time regression, runtime canary).
*/

TEST(Regressions, Ode23tbRuns)
{
	ODE_Res r = ode23tb(decay_func(), {0.0, 1.0}, {1.0}, precise());
	EXPECT_NEAR(r.Result.back()[0], std::exp(-1.0), 1e-6);
}

/*
Regression: the lin-alg header is named "Lin-Alg.hpp" and all sources include
it with exact case; on case-sensitive filesystems a rename breaks the build.
This include (via ode-suite.hpp consumers) is compile-time verified already;
here we pin that the lin-alg objects behave as the solvers expect.
*/

TEST(Regressions, VecIndexingMatchesHeaderSignature)
{
	vec v(3, 2.0);
	v[1] = 5.0;
	const vec& cv = v;
	EXPECT_DOUBLE_EQ(cv[1], 5.0);
}

/*
Regression guard for the error-estimate quality introduced by the fixes:
accepted steps must actually respect the requested tolerance on a
moderately nontrivial problem (harmonic oscillator).
*/

TEST(Regressions, ToleranceActuallyRespected)
{
	ODE_Func osc = [](double, const std::vector<double>& y) {
		return std::vector<double>{ y[1], -y[0] };
	};

	ODE_Set opt;
	opt.Rel_Tol = 1e-6;
	opt.Abs_Tol = 1e-9;
	opt.Refine = 1;

	ODE_Res r = ode45(osc, {0.0, 2.0 * M_PI}, {1.0, 0.0}, opt);
	EXPECT_NEAR(r.Result.back()[0], 1.0, 1e-5);
	EXPECT_NEAR(r.Result.back()[1], 0.0, 1e-5);
}
