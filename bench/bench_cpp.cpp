// Benchmark harness: matlab-ode-cpp vs Boost.Numeric.Odeint vs SUNDIALS.
//
// Prints one CSV line per timed run:
//   lang,library,method,problem,run_index,time_s,avg_rss_kb,peak_rss_kb
//
// Timing covers setup + solve (matching how solve_ivp and this library charge
// costs). Memory is sampled from /proc/self/status (VmRSS) in a sampler thread
// during the solve only.

#include "ode-suite.hpp"

#include <boost/numeric/odeint.hpp>

#include <arkode/arkode.h>
#include <arkode/arkode_erkstep.h>
#include <cvode/cvode.h>
#include <cvode/cvode_ls.h>
#include <nvector/nvector_serial.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sundials/sundials_context.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using State = std::vector<double>;
using clk = std::chrono::steady_clock;

// ---------------------------------------------------------------- RSS sampler

class Rss_Sampler
{
public:
	void start()
	{
		sum_kb_ = 0.0;
		count_ = 0;
		peak_kb_ = 0.0;
		running_ = true;
		thread_ = std::thread([this]()
		{
			while (running_)
			{
				double kb = read_vm_rss_kb();
				if (kb > 0.0)
				{
					sum_kb_ += kb;
					count_++;
					if (kb > peak_kb_)
					{
						peak_kb_ = kb;
					}
				}
				std::this_thread::sleep_for(std::chrono::microseconds(200));
			}
		});
	}

	void stop()
	{
		running_ = false;
		if (thread_.joinable())
		{
			thread_.join();
		}
	}

	double avg_kb() const { return count_ > 0 ? sum_kb_ / count_ : 0.0; }
	double peak_kb() const { return peak_kb_; }

private:
	static double read_vm_rss_kb()
	{
		std::ifstream f("/proc/self/status");
		std::string line;
		while (std::getline(f, line))
		{
			if (line.rfind("VmRSS:", 0) == 0)
			{
				return std::atof(line.c_str() + 6);
			}
		}
		return -1.0;
	}

	std::thread thread_;
	std::atomic<bool> running_{false};
	double sum_kb_ = 0.0;
	double peak_kb_ = 0.0;
	long count_ = 0;
};

// ------------------------------------------------------------------- problems

struct Problem
{
	const char* name;
	size_t n;

	// matlab-ode-cpp / SUNDIALS style: (t, y) -> dy/dt
	std::function<State(double, const State&)> f;

	// boost odeint style: (y, dydt, t)
	std::function<void(const State&, State&, double)> f_boost;

	// boost rosenbrock style: (t, y, J) filling the n x n Jacobian row-major
	std::function<void(double, const State&, std::vector<double>&)> jac;

	State y0;
	double t0, tf;
	double rtol, atol;

	// exact solution at tf for sanity checks (may be null)
	std::function<State(double)> exact;
};

static Problem P1_decay()
{
	Problem p;
	p.name = "P1_decay";
	p.n = 1;
	p.f = [](double, const State& y) { return State{ -y[0] }; };
	p.f_boost = [](const State& y, State& dydt, double) { dydt[0] = -y[0]; };
	p.jac = nullptr;
	p.y0 = {1.0};
	p.t0 = 0.0;
	p.tf = 10.0;
	p.rtol = 1e-6;
	p.atol = 1e-9;
	p.exact = [](double t) { return State{ std::exp(-t) }; };
	return p;
}

static Problem P2_oscillator()
{
	Problem p;
	p.name = "P2_oscillator";
	p.n = 2;
	p.f = [](double, const State& y) { return State{ y[1], -y[0] }; };
	p.f_boost = [](const State& y, State& dydt, double) { dydt[0] = y[1]; dydt[1] = -y[0]; };
	p.jac = nullptr;
	p.y0 = {1.0, 0.0};
	p.t0 = 0.0;
	p.tf = 100.0;
	p.rtol = 1e-6;
	p.atol = 1e-9;
	p.exact = [](double t) { return State{ std::cos(t), -std::sin(t) }; };
	return p;
}

static Problem P3_predator_prey()
{
	Problem p;
	p.name = "P3_predator_prey";
	p.n = 2;
	p.f = [](double, const State& y) {
		return State{ 1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1] };
	};
	p.f_boost = [](const State& y, State& dydt, double) {
		dydt[0] = 1.5 * y[0] - y[0] * y[1];
		dydt[1] = -3.0 * y[1] + y[0] * y[1];
	};
	p.jac = nullptr;
	p.y0 = {10.0, 5.0};
	p.t0 = 0.0;
	p.tf = 15.0;
	p.rtol = 1e-6;
	p.atol = 1e-9;
	p.exact = nullptr;
	return p;
}

static Problem P4_vdp1000()
{
	const double mu = 1000.0;
	Problem p;
	p.name = "P4_vanderpol_mu1000";
	p.n = 2;
	p.f = [mu](double, const State& y) {
		return State{ y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0] };
	};
	p.f_boost = [mu](const State& y, State& dydt, double) {
		dydt[0] = y[1];
		dydt[1] = mu * (1.0 - y[0] * y[0]) * y[1] - y[0];
	};
	p.jac = [mu](double, const State& y, std::vector<double>& J) {
		J.assign(4, 0.0);
		J[1] = 1.0;
		J[2] = -2.0 * mu * y[0] * y[1] - 1.0;
		J[3] = mu * (1.0 - y[0] * y[0]);
	};
	p.y0 = {2.0, 0.0};
	p.t0 = 0.0;
	p.tf = 3000.0;
	p.rtol = 1e-3;
	p.atol = 1e-6;
	p.exact = nullptr;
	return p;
}

static Problem P5_robertson()
{
	Problem p;
	p.name = "P5_robertson";
	p.n = 3;
	p.f = [](double, const State& y) {
		return State{
			-0.04 * y[0] + 1e4 * y[1] * y[2],
			0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1],
			3e7 * y[1] * y[1]
		};
	};
	p.f_boost = [](const State& y, State& dydt, double) {
		dydt[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
		dydt[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
		dydt[2] = 3e7 * y[1] * y[1];
	};
	p.jac = [](double, const State& y, std::vector<double>& J) {
		J.assign(9, 0.0);
		J[0] = -0.04;
		J[1] = 1e4 * y[2];
		J[2] = 1e4 * y[1];
		J[3] = 0.04;
		J[4] = -1e4 * y[2] - 6e7 * y[1];
		J[5] = -1e4 * y[1];
		J[8] = 6e7 * y[1];
	};
	p.y0 = {1.0, 0.0, 0.0};
	p.t0 = 0.0;
	p.tf = 40.0;
	p.rtol = 1e-6;
	p.atol = 1e-8;
	p.exact = nullptr;
	return p;
}

// ------------------------------------------------------------- csv + run loop

static void csv_line(const char* lang, const char* lib, const char* method,
                     const char* problem, int run, double t_s, double avg_kb, double peak_kb)
{
	std::printf("%s,%s,%s,%s,%d,%.6f,%.1f,%.1f\n", lang, lib, method, problem, run, t_s, avg_kb, peak_kb);
	std::fflush(stdout);
}

static void sanity_check(const Problem& p, const State& y_end)
{
	if (!p.exact)
	{
		return;
	}
	State e = p.exact(p.tf);
	for (size_t i = 0; i < p.n; ++i)
	{
		double err = std::abs(y_end[i] - e[i]);
		double scale = std::max(std::abs(e[i]), 1.0);
		if (err / scale > 1e-1)
		{
			std::fprintf(stderr, "WARNING: %s final y[%zu]=%g vs exact %g (rel err %.3g)\n",
			             p.name, i, y_end[i], e[i], err / scale);
		}
	}
}

// run a solve functor with warmup + repeats; prints CSV rows
template <typename Solve_Fn>
static void run_bench(const char* lang, const char* lib, const char* method,
                      const Problem& p, int n_runs, Solve_Fn solve)
{
	try
	{
		State y_end = solve(); // warmup (untimed)
		sanity_check(p, y_end);
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "ERROR: %s/%s on %s: %s\n", lib, method, p.name, e.what());
		return;
	}

	for (int run = 1; run <= n_runs; ++run)
	{
		Rss_Sampler sampler;
		sampler.start();
		auto t0 = clk::now();
		State y_end;
		try
		{
			y_end = solve();
		}
		catch (const std::exception& e)
		{
			sampler.stop();
			std::fprintf(stderr, "ERROR: %s/%s on %s: %s\n", lib, method, p.name, e.what());
			return;
		}
		double dt = std::chrono::duration<double>(clk::now() - t0).count();
		sampler.stop();
		sanity_check(p, y_end);
		csv_line(lang, lib, method, p.name, run, dt, sampler.avg_kb(), sampler.peak_kb());
	}
}

// -------------------------------------------------------------- matlab-ode-cpp

using Our_Solver = ODE_Res (*)(const ODE_Func&, const std::vector<double>&,
                               const std::vector<double>&, const ODE_Set&);

static void bench_ours(const Problem& p, const std::vector<const char*>& methods, int n_runs)
{
	ODE_Set opt;
	opt.Rel_Tol = p.rtol;
	opt.Abs_Tol = p.atol;
	opt.Refine = 1;

	for (const char* m : methods)
	{
		Our_Solver solver = nullptr;
		if (std::strcmp(m, "ode45") == 0) solver = ode45;
		else if (std::strcmp(m, "ode23") == 0) solver = ode23;
		else if (std::strcmp(m, "ode78") == 0) solver = ode78;
		else if (std::strcmp(m, "ode113") == 0) solver = ode113;
		else if (std::strcmp(m, "ode15s") == 0) solver = ode15s;
		else if (std::strcmp(m, "ode23s") == 0) solver = ode23s;
		else if (std::strcmp(m, "ode23t") == 0) solver = ode23t;
		else if (std::strcmp(m, "ode23tb") == 0) solver = ode23tb;
		if (!solver) continue;

		run_bench("cpp", "matlab-ode-cpp", m, p, n_runs, [&]()
		{
			ODE_Res r = solver(p.f, {p.t0, p.tf}, p.y0, opt);
			return r.Result.back();
		});
	}
}

// ---------------------------------------------------------------- boost odeint

namespace bno = boost::numeric::odeint;

static void bench_boost_explicit(const Problem& p, const char* method, int n_runs)
{
	run_bench("cpp", "boost-odeint", method, p, n_runs, [&]()
	{
		State y = p.y0;

		if (std::strcmp(method, "runge_kutta_dopri5") == 0)
		{
			auto st = bno::make_controlled(p.atol, p.rtol, bno::runge_kutta_dopri5<State>());
			bno::integrate_adaptive(st, p.f_boost, y, p.t0, p.tf, (p.tf - p.t0) * 1e-3);
		}
		else if (std::strcmp(method, "runge_kutta_fehlberg78") == 0)
		{
			auto st = bno::make_controlled(p.atol, p.rtol, bno::runge_kutta_fehlberg78<State>());
			bno::integrate_adaptive(st, p.f_boost, y, p.t0, p.tf, (p.tf - p.t0) * 1e-3);
		}
		else
		{
			throw std::runtime_error("unknown boost method");
		}
		return y;
	});
}

static void bench_boost_rosenbrock(const Problem& p, int n_runs)
{
	if (!p.jac)
	{
		return;
	}

	run_bench("cpp", "boost-odeint", "rosenbrock4", p, n_runs, [&]()
	{
		// rosenbrock4 requires ublas vector/matrix state types
		typedef boost::numeric::ublas::vector<double> uvec;
		typedef boost::numeric::ublas::matrix<double> umat;

		uvec y(p.n);
		for (size_t i = 0; i < p.n; ++i)
		{
			y(i) = p.y0[i];
		}

		auto rhs = [&p](const uvec& y, uvec& dydt, double t)
		{
			State ys(p.n);
			for (size_t i = 0; i < p.n; ++i)
			{
				ys[i] = y(i);
			}
			State d = p.f(t, ys);
			for (size_t i = 0; i < p.n; ++i)
			{
				dydt(i) = d[i];
			}
		};

		auto jac = [&p](const uvec& y, umat& J, double t, uvec&)
		{
			State ys(p.n);
			for (size_t i = 0; i < p.n; ++i)
			{
				ys[i] = y(i);
			}
			std::vector<double> Jflat;
			p.jac(t, ys, Jflat);
			for (size_t r = 0; r < p.n; ++r)
			{
				for (size_t c = 0; c < p.n; ++c)
				{
					J(r, c) = Jflat[r * p.n + c];
				}
			}
		};

		bno::rosenbrock4_controller<bno::rosenbrock4<double>> stepper(p.atol, p.rtol);
		bno::integrate_adaptive(stepper, std::make_pair(rhs, jac), y, p.t0, p.tf, (p.tf - p.t0) * 1e-6);

		State y_end(p.n);
		for (size_t i = 0; i < p.n; ++i)
		{
			y_end[i] = y(i);
		}
		return y_end;
	});
}

// ------------------------------------------------------------------- sundials

static int sundials_rhs(sunrealtype t, N_Vector yy, N_Vector dyydt, void* user_data)
{
	const Problem* p = static_cast<const Problem*>(user_data);
	State y(p->n);
	for (size_t i = 0; i < p->n; ++i)
	{
		y[i] = NV_Ith_S(yy, i);
	}
	State dydt = p->f(t, y);
	for (size_t i = 0; i < p->n; ++i)
	{
		NV_Ith_S(dyydt, i) = dydt[i];
	}
	return 0;
}

// method >= 0: ARKODE ERK table id; -1: CVODE Adams; -2: CVODE BDF
static State sundials_run(const Problem& p, int method)
{
	SUNContext ctx = nullptr;
	if (SUNContext_Create(SUN_COMM_NULL, &ctx) != 0)
	{
		throw std::runtime_error("SUNContext_Create failed");
	}

	N_Vector y = nullptr;
	SUNMatrix A = nullptr;
	SUNLinearSolver LS = nullptr;
	void* mem = nullptr;

	try
	{
		y = N_VNew_Serial(static_cast<sunindextype>(p.n), ctx);
		for (size_t i = 0; i < p.n; ++i)
		{
			NV_Ith_S(y, i) = p.y0[i];
		}

		if (method >= 0)
		{
			mem = ERKStepCreate(sundials_rhs, p.t0, y, ctx);
			if (ERKStepSetUserData(mem, const_cast<Problem*>(&p)) != ARK_SUCCESS ||
			    ERKStepSetTableNum(mem, static_cast<ARKODE_ERKTableID>(method)) != ARK_SUCCESS ||
			    ERKStepSStolerances(mem, p.rtol, p.atol) != ARK_SUCCESS)
			{
				throw std::runtime_error("ERKStep setup failed");
			}
			ERKStepSetMaxNumSteps(mem, 5000000);
			ERKStepSetStopTime(mem, p.tf);
		}
		else
		{
			mem = CVodeCreate(method == -1 ? CV_ADAMS : CV_BDF, ctx);
			if (CVodeInit(mem, sundials_rhs, p.t0, y) != CV_SUCCESS ||
			    CVodeSetUserData(mem, const_cast<Problem*>(&p)) != CV_SUCCESS ||
			    CVodeSStolerances(mem, p.rtol, p.atol) != CV_SUCCESS)
			{
				throw std::runtime_error("CVode setup failed");
			}
			CVodeSetMaxNumSteps(mem, 5000000);

			A = SUNDenseMatrix(static_cast<sunindextype>(p.n), static_cast<sunindextype>(p.n), ctx);
			LS = SUNLinSol_Dense(y, A, ctx);
			if (CVodeSetLinearSolver(mem, LS, A) != CV_SUCCESS)
			{
				throw std::runtime_error("CVodeSetLinearSolver failed");
			}
			CVodeSetStopTime(mem, p.tf);
		}

		double tret = p.t0;
		int flag = (method >= 0)
			? ERKStepEvolve(mem, p.tf, y, &tret, ARK_NORMAL)
			: CVode(mem, p.tf, y, &tret, CV_NORMAL);

		if (flag < 0)
		{
			throw std::runtime_error("integration failed, flag=" + std::to_string(flag));
		}

		State y_end(p.n);
		for (size_t i = 0; i < p.n; ++i)
		{
			y_end[i] = NV_Ith_S(y, i);
		}

		if (LS) SUNLinSolFree(LS);
		if (A) SUNMatDestroy(A);
		if (mem) { method >= 0 ? ERKStepFree(&mem) : CVodeFree(&mem); }
		N_VDestroy(y);
		SUNContext_Free(&ctx);
		return y_end;
	}
	catch (...)
	{
		if (LS) SUNLinSolFree(LS);
		if (A) SUNMatDestroy(A);
		if (mem) { method >= 0 ? ERKStepFree(&mem) : CVodeFree(&mem); }
		if (y) N_VDestroy(y);
		SUNContext_Free(&ctx);
		throw;
	}
}

static void bench_sundials(const Problem& p, const std::vector<std::pair<const char*, int>>& configs, int n_runs)
{
	for (const auto& [name, id] : configs)
	{
		try
		{
			sundials_run(p, id); // warmup
		}
		catch (const std::exception& e)
		{
			std::fprintf(stderr, "ERROR: sundials/%s on %s: %s\n", name, p.name, e.what());
			continue;
		}

		for (int run = 1; run <= n_runs; ++run)
		{
			Rss_Sampler sampler;
			sampler.start();
			auto t0 = clk::now();
			State y_end;
			try
			{
				y_end = sundials_run(p, id);
			}
			catch (const std::exception& e)
			{
				sampler.stop();
				std::fprintf(stderr, "ERROR: sundials/%s on %s: %s\n", name, p.name, e.what());
				break;
			}
			double dt = std::chrono::duration<double>(clk::now() - t0).count();
			sampler.stop();
			sanity_check(p, y_end);
			csv_line("cpp", "SUNDIALS", name, p.name, run, dt, sampler.avg_kb(), sampler.peak_kb());
		}
	}
}

// ----------------------------------------------------------------------- main

int main()
{
	std::printf("lang,library,method,problem,run,time_s,avg_rss_kb,peak_rss_kb\n");

	Problem p1 = P1_decay();
	Problem p2 = P2_oscillator();
	Problem p3 = P3_predator_prey();
	Problem p4 = P4_vdp1000();
	Problem p5 = P5_robertson();

	// Nonstiff problems: explicit RK families + Adams multistep
	for (const Problem* p : {&p1, &p2, &p3})
	{
		bench_ours(*p, {"ode23", "ode45", "ode78", "ode113"}, 7);
		bench_boost_explicit(*p, "runge_kutta_dopri5", 7);
		bench_boost_explicit(*p, "runge_kutta_fehlberg78", 7);
		bench_sundials(*p, {
			{"ARKode Bogacki-Shampine 4-2-3", ARKODE_BOGACKI_SHAMPINE_4_2_3},
			{"ARKode Dormand-Prince 7-4-5", ARKODE_DORMAND_PRINCE_7_4_5},
			{"ARKode Fehlberg 13-7-8", ARKODE_FEHLBERG_13_7_8},
			{"CVODE Adams-Moulton", -1},
		}, 7);
	}

	// Stiff problems: BDF / Rosenbrock / trapezoid families
	for (const Problem* p : {&p4, &p5})
	{
		bench_ours(*p, {"ode15s", "ode23s", "ode23t", "ode23tb"}, 5);
		bench_boost_rosenbrock(*p, 5);
		bench_sundials(*p, {{"CVODE BDF", -2}}, 5);
	}

	return 0;
}
