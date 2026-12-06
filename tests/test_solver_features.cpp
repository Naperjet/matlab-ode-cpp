#include <gtest/gtest.h>
#include "ode-suite.hpp"

#include <cmath>
#include <vector>

namespace
{
	ODE_Func decay_func()
	{
		return [](double, const std::vector<double>& y) {
			return std::vector<double>{ -y[0] };
		};
	}

	ODE_Func linear_decay_rate(double rate)
	{
		return [rate](double, const std::vector<double>& y) {
			return std::vector<double>{ -rate };
		};
	}

	using Solver_Fn = ODE_Res (*)(const ODE_Func&, const std::vector<double>&, const std::vector<double>&, const ODE_Set&);
}

// --- input validation ---

TEST(SolverValidation, RejectsShortTspan)
{
	ODE_Func f = decay_func();
	std::vector<double> y0 = {1.0};

	EXPECT_THROW(ode45(f, {1.0}, y0), std::invalid_argument);
	EXPECT_THROW(ode23(f, {1.0}, y0), std::invalid_argument);
	EXPECT_THROW(ode113(f, {1.0}, y0), std::invalid_argument);
	EXPECT_THROW(ode15s(f, {1.0}, y0), std::invalid_argument);
	EXPECT_THROW(ode23s(f, {1.0}, y0), std::invalid_argument);
	EXPECT_THROW(ode23t(f, {1.0}, y0), std::invalid_argument);
	EXPECT_THROW(ode23tb(f, {1.0}, y0), std::invalid_argument);
	EXPECT_THROW(ode78(f, {1.0}, y0), std::invalid_argument);
}

TEST(SolverValidation, RejectsNonMonotonicTspan)
{
	ODE_Func f = decay_func();
	std::vector<double> y0 = {1.0};
	std::vector<double> bad = {0.0, 0.5, 0.25, 1.0};

	EXPECT_THROW(ode45(f, bad, y0), std::invalid_argument);
	EXPECT_THROW(ode113(f, bad, y0), std::invalid_argument);
	EXPECT_THROW(ode15s(f, bad, y0), std::invalid_argument);
	EXPECT_THROW(ode23s(f, bad, y0), std::invalid_argument);
}

TEST(SolverValidation, RejectsEmptyInitialState)
{
	ODE_Func f = decay_func();

	EXPECT_THROW(ode45(f, {0.0, 1.0}, {}), std::invalid_argument);
	EXPECT_THROW(ode15s(f, {0.0, 1.0}, {}), std::invalid_argument);
	EXPECT_THROW(ode23t(f, {0.0, 1.0}, {}), std::invalid_argument);
}

// --- events ---

TEST(SolverEvents, TerminalEventDetected)
{
	// y(t) = 1 - t crosses zero at t = 1
	ODE_Func f = linear_decay_rate(1.0);

	ODE_Set opt;
	opt.Refine = 1;
	opt.Events = Event_Func{
		[](double, const std::vector<double>& y) {
			Event_Result ev;
			ev.value = { y[0] };
			ev.isterminal = { true };
			ev.direction = { -1 };
			return ev;
		}
	};

	ODE_Res r = ode45(f, {0.0, 2.0}, {1.0}, opt);
	ASSERT_EQ(r.Te.size(), 1u);
	EXPECT_NEAR(r.Te[0], 1.0, 1e-6);
	ASSERT_EQ(r.Ie.size(), 1u);
	EXPECT_EQ(r.Ie[0], 1);
	EXPECT_NEAR(r.Ye[0][0], 0.0, 1e-6);
	EXPECT_LT(r.Time.back(), 2.0) << "terminal event should stop integration early";
}

TEST(SolverEvents, NonTerminalEventContinues)
{
	ODE_Func f = linear_decay_rate(1.0);

	ODE_Set opt;
	opt.Refine = 1;
	opt.Events = Event_Func{
		[](double, const std::vector<double>& y) {
			Event_Result ev;
			ev.value = { y[0] };
			ev.isterminal = { false };
			ev.direction = { -1 };
			return ev;
		}
	};

	ODE_Res r = ode45(f, {0.0, 2.0}, {1.0}, opt);
	ASSERT_EQ(r.Te.size(), 1u);
	EXPECT_NEAR(r.Te[0], 1.0, 1e-6);
	EXPECT_NEAR(r.Time.back(), 2.0, 1e-12) << "non-terminal event must not stop integration";
}

TEST(SolverEvents, DirectionFilter)
{
	// event function y[0] crosses zero only downward
	ODE_Func f = linear_decay_rate(1.0);

	ODE_Set opt;
	opt.Refine = 1;
	opt.Events = Event_Func{
		[](double, const std::vector<double>& y) {
			Event_Result ev;
			ev.value = { y[0] };
			ev.isterminal = { true };
			ev.direction = { +1 }; // only upward crossings requested
			return ev;
		}
	};

	ODE_Res r = ode45(f, {0.0, 2.0}, {1.0}, opt);
	EXPECT_EQ(r.Te.size(), 0u) << "downward crossing must be filtered out by direction=+1";
}

TEST(SolverEvents, EventOnImplicitSolver)
{
	ODE_Func f = linear_decay_rate(1.0);

	ODE_Set opt;
	opt.Refine = 1;
	opt.Events = Event_Func{
		[](double, const std::vector<double>& y) {
			Event_Result ev;
			ev.value = { y[0] };
			ev.isterminal = { true };
			ev.direction = { -1 };
			return ev;
		}
	};

	ODE_Res r = ode15s(f, {0.0, 2.0}, {1.0}, opt);
	ASSERT_EQ(r.Te.size(), 1u);
	EXPECT_NEAR(r.Te[0], 1.0, 1e-5);
}

// --- NonNegative ---

TEST(SolverNonNegative, ClampsStateToZero)
{
	// y(t) = 0.5 - t would go negative after t = 0.5; NonNegative clamps it
	ODE_Func f = linear_decay_rate(1.0);

	ODE_Set opt;
	opt.Refine = 1;
	opt.NonNegative = {0};

	ODE_Res r = ode45(f, {0.0, 2.0}, {0.5}, opt);
	ASSERT_FALSE(r.Result.empty());
	EXPECT_GE(r.Result.back()[0], 0.0);
	EXPECT_NEAR(r.Result.back()[0], 0.0, 1e-6);

	for (const auto& y : r.Result)
	{
		EXPECT_GE(y[0], -1e-12);
	}
}

// --- tspan handling ---

TEST(SolverTspan, IntermediateOutputPoints)
{
	ODE_Func f = decay_func();
	std::vector<double> tspan = {0.0, 0.5, 1.0};

	ODE_Set opt;
	opt.Refine = 1;

	ODE_Res r = ode45(f, tspan, {1.0}, opt);
	ASSERT_EQ(r.Time.size(), 3u);
	EXPECT_DOUBLE_EQ(r.Time[0], 0.0);
	EXPECT_DOUBLE_EQ(r.Time[1], 0.5);
	EXPECT_DOUBLE_EQ(r.Time[2], 1.0);
	EXPECT_NEAR(r.Result[1][0], std::exp(-0.5), 1e-6);
	EXPECT_NEAR(r.Result[2][0], std::exp(-1.0), 1e-6);
}

TEST(SolverTspan, RefineControlsOutputDensity)
{
	ODE_Func f = decay_func();

	ODE_Set opt1;
	opt1.Refine = 1;
	ODE_Res r1 = ode45(f, {0.0, 1.0}, {1.0}, opt1);

	ODE_Set opt4;
	opt4.Refine = 4;
	ODE_Res r4 = ode45(f, {0.0, 1.0}, {1.0}, opt4);

	EXPECT_GT(r4.Time.size(), r1.Time.size()) << "Refine > 1 must produce more output points";
	EXPECT_NEAR(r4.Result.back()[0], std::exp(-1.0), 1e-6);
}

TEST(SolverTspan, RefineOnOde15s)
{
	ODE_Func f = decay_func();

	ODE_Set opt;
	opt.Rel_Tol = 1e-6;
	opt.Abs_Tol = 1e-9;
	opt.Refine = 4;
	ODE_Res r = ode15s(f, {0.0, 1.0}, {1.0}, opt);

	EXPECT_GT(r.Time.size(), 2u) << "ode15s must honor Refine";
	EXPECT_NEAR(r.Result.back()[0], std::exp(-1.0), 1e-6);
}

// --- stats ---

TEST(SolverStats, CountersArePopulated)
{
	for (Solver_Fn solver : {ode23, ode45, ode113, ode15s, ode23s, ode23t, ode23tb, ode78})
	{
		ODE_Set opt;
		opt.Refine = 1;
		opt.Stats = true;

		ODE_Res r = solver(decay_func(), {0.0, 1.0}, {1.0}, opt);
		EXPECT_GE(r.stats.nsteps, 1) << "nsteps must be counted";
		EXPECT_GE(r.stats.nfevals, r.stats.nsteps) << "nfevals must be counted";
		EXPECT_GE(r.stats.nfailed, 0);
	}
}

TEST(SolverStats, DisabledWhenNotRequested)
{
	ODE_Set opt;
	opt.Refine = 1;
	opt.Stats = false;

	ODE_Res r = ode45(decay_func(), {0.0, 1.0}, {1.0}, opt);
	EXPECT_EQ(r.stats.nsteps, 0);
	EXPECT_EQ(r.stats.nfevals, 0);
}

// --- max step / init step options ---

TEST(SolverOptions, MaxStepRespected)
{
	ODE_Func f = decay_func();

	ODE_Set opt;
	opt.Refine = 1;
	opt.Max_Step = 0.05;

	ODE_Res r = ode45(f, {0.0, 1.0}, {1.0}, opt);
	ASSERT_GE(r.Time.size(), 2u);
	for (size_t i = 1; i < r.Time.size(); ++i)
	{
		EXPECT_LE(r.Time[i] - r.Time[i - 1], 0.05 + 1e-12);
	}
}

TEST(SolverOptions, InitStepRespected)
{
	ODE_Func f = decay_func();

	ODE_Set opt;
	opt.Refine = 1;
	opt.Init_Step = 0.25;

	ODE_Res r = ode45(f, {0.0, 1.0}, {1.0}, opt);
	ASSERT_GE(r.Time.size(), 2u);
	EXPECT_NEAR(r.Time[1] - r.Time[0], 0.25, 1e-9);
}
