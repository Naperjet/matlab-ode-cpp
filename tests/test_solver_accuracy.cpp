#include <gtest/gtest.h>
#include "ode-suite.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace
{
	// y' = -y, y(0) = 1  ->  y(t) = exp(-t)
	ODE_Func decay_func()
	{
		return [](double, const std::vector<double>& y) {
			return std::vector<double>{ -y[0] };
		};
	}

	// Harmonic oscillator: y1' = y2, y2' = -y1; y(t) = [cos t, -sin t]
	ODE_Func oscillator_func()
	{
		return [](double, const std::vector<double>& y) {
			return std::vector<double>{ y[1], -y[0] };
		};
	}

	// Stiff diagonal decay: y1' = -y1, y2' = -1000 * y2
	ODE_Func stiff_pair_func()
	{
		return [](double, const std::vector<double>& y) {
			return std::vector<double>{ -y[0], -1000.0 * y[1] };
		};
	}

	// van der Pol oscillator
	ODE_Func vdp_func(double mu)
	{
		return [mu](double, const std::vector<double>& y) {
			return std::vector<double>{ y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0] };
		};
	}

	ODE_Set tight_options()
	{
		ODE_Set opt;
		opt.Rel_Tol = 1e-8;
		opt.Abs_Tol = 1e-10;
		opt.Refine = 1;
		return opt;
	}

	using Solver_Fn = ODE_Res (*)(const ODE_Func&, const std::vector<double>&, const std::vector<double>&, const ODE_Set&);
}

// --- first-order decay against exp(-1) ---

TEST(SolverAccuracy, DecayExplicitSolvers)
{
	struct Case { const char* name; Solver_Fn solver; };
	Case cases[] = {
		{"ode23",  ode23},
		{"ode45",  ode45},
		{"ode78",  ode78},
		{"ode113", ode113},
	};

	for (const Case& c : cases)
	{
		ODE_Res r = c.solver(decay_func(), {0.0, 1.0}, {1.0}, tight_options());
		ASSERT_FALSE(r.Result.empty()) << c.name;
		double err = std::abs(r.Result.back()[0] - std::exp(-1.0));
		EXPECT_LT(err, 1e-6) << c.name << " err=" << err;
	}
}

TEST(SolverAccuracy, DecayImplicitSolvers)
{
	struct Case { const char* name; Solver_Fn solver; };
	Case cases[] = {
		{"ode15s", ode15s},
		{"ode23s", ode23s},
		{"ode23t", ode23t},
		{"ode23tb", ode23tb},
	};

	for (const Case& c : cases)
	{
		ODE_Res r = c.solver(decay_func(), {0.0, 1.0}, {1.0}, tight_options());
		ASSERT_FALSE(r.Result.empty()) << c.name;
		double err = std::abs(r.Result.back()[0] - std::exp(-1.0));
		EXPECT_LT(err, 1e-6) << c.name << " err=" << err;
	}
}

TEST(SolverAccuracy, DecayLongDoubleSolvers)
{
	ODE_Func_Long f = [](long double, const std::vector<long double>& y) {
		return std::vector<long double>{ -y[0] };
	};

	ODE_Set_Long opt;
	opt.Rel_Tol = 1e-12L;
	opt.Abs_Tol = 1e-14L;

	ODE_Res_Long r89 = ode89(f, {0.0L, 1.0L}, {1.0L}, opt);
	ASSERT_FALSE(r89.Result.empty());
	long double err89 = std::abs(r89.Result.back()[0] - static_cast<long double>(std::exp(-1.0L)));
	EXPECT_LT(err89, 1e-9L) << "ode89 err=" << static_cast<double>(err89);

	ODE_Res_Long r113 = ode113_long(f, {0.0L, 1.0L}, {1.0L}, opt);
	ASSERT_FALSE(r113.Result.empty());
	long double err113 = std::abs(r113.Result.back()[0] - static_cast<long double>(std::exp(-1.0L)));
	EXPECT_LT(err113, 1e-9L) << "ode113_long err=" << static_cast<double>(err113);
}

// --- tolerance proportionality: tighter tolerance -> smaller error ---

TEST(SolverAccuracy, ToleranceProportionality)
{
	for (Solver_Fn solver : {ode23, ode45, ode113})
	{
		ODE_Set loose;
		loose.Rel_Tol = 1e-3;
		loose.Abs_Tol = 1e-6;
		loose.Refine = 1;

		ODE_Res r_loose = solver(decay_func(), {0.0, 1.0}, {1.0}, loose);
		ODE_Res r_tight = solver(decay_func(), {0.0, 1.0}, {1.0}, tight_options());

		double err_loose = std::abs(r_loose.Result.back()[0] - std::exp(-1.0));
		double err_tight = std::abs(r_tight.Result.back()[0] - std::exp(-1.0));
		EXPECT_LT(err_tight, err_loose) << "tighter tolerance must give smaller error";
	}
}

// --- harmonic oscillator over one full period ---

TEST(SolverAccuracy, OscillatorFullPeriod)
{
	for (Solver_Fn solver : {ode45, ode78, ode113, ode15s})
	{
		ODE_Res r = solver(oscillator_func(), {0.0, 2.0 * M_PI}, {1.0, 0.0}, tight_options());
		ASSERT_FALSE(r.Result.empty());
		EXPECT_NEAR(r.Result.back()[0], 1.0, 1e-5) << "y1(2*pi) should return to 1";
		EXPECT_NEAR(r.Result.back()[1], 0.0, 1e-5) << "y2(2*pi) should return to 0";
	}
}

// --- backwards integration ---

TEST(SolverAccuracy, BackwardIntegration)
{
	// integrate decay backwards from t=1 to t=0 and recover the initial value
	for (Solver_Fn solver : {ode45, ode113, ode15s})
	{
		ODE_Res r = solver(decay_func(), {1.0, 0.0}, {std::exp(-1.0)}, tight_options());
		ASSERT_FALSE(r.Result.empty());
		EXPECT_NEAR(r.Result.back()[0], 1.0, 1e-6) << "backward integration should recover y(0)=1";
	}
}

// --- stiff problems ---

TEST(SolverStiffness, StiffDiagonalPair)
{
	// y2 decays 1000x faster; implicit solvers must follow both scales accurately
	for (Solver_Fn solver : {ode15s, ode23s, ode23t, ode23tb})
	{
		ODE_Res r = solver(stiff_pair_func(), {0.0, 5.0}, {1.0, 1.0}, tight_options());
		ASSERT_FALSE(r.Result.empty()) << "solver failed";
		EXPECT_NEAR(r.Result.back()[0], std::exp(-5.0), 1e-7);
		EXPECT_NEAR(r.Result.back()[1], std::exp(-5000.0), 1e-10);
	}
}

TEST(SolverStiffness, VanDerPolMu1000)
{
	/*
  MATLAB ODE suite stiff benchmark. After one-and-a-half relaxation periods
	(t = 3000, mu = 1000) every correct implicit solver sits on the slow branch
	of the limit cycle at y1 ~ -1.51, y2 ~ 0.0012. Endpoint phase drifts with
	tolerance on this problem, so we assert the physical invariant rather than
	a point value.
	*/
  ODE_Set opt;
	opt.Rel_Tol = 1e-6;
	opt.Abs_Tol = 1e-9;
	opt.Refine = 1;

	for (Solver_Fn solver : {ode15s, ode23s, ode23t, ode23tb})
	{
		ODE_Res r = solver(vdp_func(1000.0), {0.0, 3000.0}, {2.0, 0.0}, opt);
		ASSERT_FALSE(r.Result.empty()) << "solver failed";
		ASSERT_TRUE(std::isfinite(r.Result.back()[0]) && std::isfinite(r.Result.back()[1]));

		EXPECT_LT(r.Result.back()[0], -1.42) << "y1 below slow-branch lower bound";
		EXPECT_GT(r.Result.back()[0], -1.60) << "y1 above slow-branch upper bound";
		EXPECT_GT(r.Result.back()[1], 0.0) << "y2 sign";
		EXPECT_LT(r.Result.back()[1], 0.01) << "y2 magnitude";
	}
}

// --- second-order ODE via ode_fcn ---

TEST(SolverAccuracy, OdeFcnSecondOrderToSystem)
{
	// y'' + y = 0, y(0) = 1, y'(0) = 0 -> y(t) = cos(t)
	User_Math eq = [](double, const std::vector<double>& y) {
		return -y[0];
	};

	ODE_Func f = ode_fcn(eq);
	std::vector<double> y0 = {1.0, 0.0};

	ODE_Res r = ode45(f, {0.0, 2.0 * M_PI}, y0, tight_options());
	ASSERT_EQ(r.Result.back().size(), 2u);
	EXPECT_NEAR(r.Result.back()[0], std::cos(2.0 * M_PI), 1e-5);
	EXPECT_NEAR(r.Result.back()[1], -std::sin(2.0 * M_PI), 1e-5);
}

TEST(SolverAccuracy, OdeFcnLongSecondOrderToSystem)
{
	User_Math_Long eq = [](long double, const std::vector<long double>& y) {
		return -y[0];
	};

	ODE_Func_Long f = ode_fcn_long(eq);
	std::vector<long double> y0 = {1.0L, 0.0L};

	ODE_Res_Long r = ode89(f, {0.0L, 2.0L * 3.14159265358979323846L}, y0, ODE_Set_Long{});
	ASSERT_EQ(r.Result.back().size(), 2u);
	EXPECT_NEAR(static_cast<double>(r.Result.back()[0]), std::cos(2.0 * M_PI), 1e-7);
}
