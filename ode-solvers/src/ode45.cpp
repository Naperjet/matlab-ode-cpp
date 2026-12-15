#include "ode-suite.hpp"
#include "ode_internal.hpp"
#include <string>

namespace
{
	std::vector<double> dopri5_dense(double theta, double h, const std::vector<double>& y, const std::vector<std::vector<double>>& k)
	{

		static const double P[7][4] =
		{
			{  1.0,                     -8048581381.0 / 2820520608.0,   8663915743.0 / 2820520608.0,  -12715105075.0 / 11282082432.0 },
			{  0.0,                      0.0,                          0.0,                          0.0                       },
			{  0.0,                    131558114200.0 / 32700410799.0, -68118460800.0 / 10900136933.0,  87487479700.0 / 32700410799.0 },
			{  0.0,                     -1754552775.0 / 470086768.0,    14199869525.0 / 1410260304.0,   -10690763975.0 / 1880347072.0 },
			{  0.0,                    127303824393.0 / 49829197408.0, -318862633887.0 / 49829197408.0, 701980252875.0 / 199316789632.0 },
			{  0.0,                     -282668133.0 / 205662961.0,      2019193451.0 / 616988883.0,    -1453857185.0 / 822651844.0   },
			{  0.0,                     40617522.0 / 29380423.0,        -110615467.0 / 29380423.0,       69997945.0 / 29380423.0      }
		};

		const double th2 = theta * theta;
		const double th3 = th2 * theta;
		const double th4 = th3 * theta;

		double coeff[7];
		for (int s = 0; s < 7; ++s)
		{
			coeff[s] = P[s][0] * theta + P[s][1] * th2 + P[s][2] * th3 + P[s][3] * th4;
		}

		size_t n = y.size();
		std::vector<double> interp(n);
		for (size_t i = 0; i < n; ++i)
		{
			double acc = 0.0;
			for (int s = 0; s < 7; ++s)
			{
				acc += coeff[s] * k[s][i];
			}
			interp[i] = y[i] + h * acc;
		}

		return interp;
	}

	double estimate_initial_step(double t0, double tf, const std::vector<double>& y0, const std::vector<double>& f0, double reltol, double abstol)
	{
		size_t n = y0.size();
		double norm_y = 0.0;
		double norm_f = 0.0;

		for (size_t i = 0; i < n; ++i)
		{
			double sc = std::max(abstol, reltol * std::abs(y0[i]));
			norm_y = std::max(norm_y, std::abs(y0[i]) / sc);
			norm_f = std::max(norm_f, std::abs(f0[i]) / sc);
		}

		double h0 = (norm_y < 1e-5 || norm_f < 1e-5) ? 1e-6 : 0.01 * (norm_y / norm_f);

		return std::min(h0, std::abs(tf - t0));
	}
}

ODE_Res ode45(const ODE_Func& F, const std::vector<double>& tspan, const std::vector<double>& Init_Value, const ODE_Set& Options)
{
	ode_detail::validate_inputs(tspan, Init_Value, Options, "ode45");

	ODE_Res res;
	const bool return_specific_points = (tspan.size() > 2);
	const double t0 = tspan.front();
	const double tf = tspan.back();

	double t = t0;
	std::vector<double> y = Init_Value;
	const size_t n = y.size();

	res.Time.push_back(t);
	res.Result.push_back(y);

	double direction = (tf >= t0) ? 1.0 : -1.0;

	std::vector<std::vector<double>> k(7, std::vector<double>(n));
	std::vector<double> y_next(n);

	k[0] = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode45");

	double h_max = (Options.Max_Step > 0.0) ? Options.Max_Step : std::abs(tf - t0) / 10.0;
	h_max = std::abs(h_max);

	double h;
	if (Options.Init_Step > 0.0)
	{
		h = Options.Init_Step;
	}
	else
	{
		h = estimate_initial_step(t0, tf, y, k[0], Options.Rel_Tol, Options.Abs_Tol);
	}

	h = direction * std::min(std::abs(h), h_max > 0.0 ? h_max : std::abs(h));

	const double eps = std::numeric_limits<double>::epsilon();
	const size_t max_iter = 1'000'000;

	size_t tspan_idx = 1;
	size_t iter = 0;
	double err_old = 1e-4;

	while ((direction > 0.0 && t < tf) || (direction < 0.0 && t > tf))
	{
		if (++iter > max_iter)
		{
			throw std::runtime_error("ode45: Consider stiff solvers. Maximum iteration count exceeded");
		}

		if ((direction > 0.0 && t + h > tf) || (direction < 0.0 && t + h < tf))
		{
			h = tf - t;
		}

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * (1.0 / 5.0) * k[0][i];
		}
		k[1] = ode_detail::eval_rhs(F, t + h * (1.0 / 5.0), y_next, n, res.stats, Options.Stats, "ode45");

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * ((3.0 / 40.0) * k[0][i] + (9.0 / 40.0) * k[1][i]);
		}
		k[2] = ode_detail::eval_rhs(F, t + h * (3.0 / 10.0), y_next, n, res.stats, Options.Stats, "ode45");

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * ((44.0 / 45.0) * k[0][i] - (56.0 / 15.0) * k[1][i] + (32.0 / 9.0) * k[2][i]);
		}
		k[3] = ode_detail::eval_rhs(F, t + h * (4.0 / 5.0), y_next, n, res.stats, Options.Stats, "ode45");

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * ((19372.0 / 6561.0) * k[0][i] - (25360.0 / 2187.0) * k[1][i] + (64448.0 / 6561.0) * k[2][i] - (212.0 / 729.0) * k[3][i]);
		}
		k[4] = ode_detail::eval_rhs(F, t + h * (8.0 / 9.0), y_next, n, res.stats, Options.Stats, "ode45");

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * ((9017.0 / 3168.0) * k[0][i] - (355.0 / 33.0) * k[1][i] + (46732.0 / 5247.0) * k[2][i] + (49.0 / 176.0) * k[3][i] - (5103.0 / 18656.0) * k[4][i]);
		}
		k[5] = ode_detail::eval_rhs(F, t + h, y_next, n, res.stats, Options.Stats, "ode45");

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * ((35.0 / 384.0) * k[0][i] + (500.0 / 1113.0) * k[2][i] + (125.0 / 192.0) * k[3][i] - (2187.0 / 6784.0) * k[4][i] + (11.0 / 84.0) * k[5][i]);
		}
		k[6] = ode_detail::eval_rhs(F, t + h, y_next, n, res.stats, Options.Stats, "ode45");

		double max_err_ratio = 0.0;
		for (size_t i = 0; i < n; i++)
		{
			if (!std::isfinite(y_next[i]))
			{
				throw std::runtime_error("ode45: solution became non-finite at t = " + std::to_string(t + h));
			}

			double error = h * ((35.0 / 384.0 - 5179.0 / 57600.0) * k[0][i] + (500.0 / 1113.0 - 7571.0 / 16695.0) * k[2][i] + (125.0 / 192.0 - 393.0 / 640.0) * k[3][i] - (2187.0 / 6784.0 - 92097.0 / 339200.0) * k[4][i] + (11.0 / 84.0 - 187.0 / 2100.0) * k[5][i] - (1.0 / 40.0) * k[6][i]);

			double tol = std::max(Options.Abs_Tol, Options.Rel_Tol * std::max(std::abs(y[i]), std::abs(y_next[i])));

			double ratio = std::abs(error) / tol;
			if (!std::isfinite(ratio))
			{
				throw std::runtime_error("ode45: non-finite error estimate at t = " + std::to_string(t + h));
			}
			max_err_ratio = std::max(max_err_ratio, ratio);
		}

		bool stop_early = false;

		if (max_err_ratio <= 1.0)
		{
			if (Options.Stats)
			{
				res.stats.nsteps++;
			}

			if (!Options.NonNegative.empty() && ode_detail::apply_nonneg(Options.NonNegative, y_next))
			{
				k[6] = ode_detail::eval_rhs(F, t + h, y_next, n, res.stats, Options.Stats, "ode45");
			}

			auto dense_fn = [&](double theta) {
				return dopri5_dense(theta, h, y, k);
			};

			std::optional<ode_detail::TerminalHit<double>> terminal;
			if (Options.Events)
			{
				terminal = ode_detail::process_events(*Options.Events, t, y, t + h, y_next, dense_fn, Options.NonNegative, res, 30, "ode45");
			}

			ode_detail::emit_step_output(t, t + h, y_next, direction, return_specific_points, tspan, tspan_idx, Options.Refine, Options.NonNegative, dense_fn, terminal, res);

			if (terminal)
			{
				return res;
			}

			t += h;
			y = y_next;
			k[0] = k[6];

			err_old = std::max(max_err_ratio, 1e-10);

			if (return_specific_points && tspan_idx >= tspan.size())
			{
				stop_early = true;
			}
		}
		else
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}
		}

		double h_scale;
		if (max_err_ratio < 1e-15)
		{
			h_scale = 5.0;
		}
		else
		{
			h_scale = 0.8 * std::pow(1.0 / std::max(max_err_ratio, 1e-10), 0.2) * std::pow(err_old / std::max(max_err_ratio, 1e-10), 0.08);
		}

		h_scale = std::clamp(h_scale, 0.1, 5.0);
		const double h_min = 16.0 * eps * std::max({ std::abs(t), std::abs(t0), std::abs(tf), 1.0 });
		double h_next = std::abs(h * h_scale);

		if (max_err_ratio > 1.0 && h_next < h_min)
		{
			throw std::runtime_error("ode45: step size below minimum. Consider a stiff solver.");
		}

		h = direction * std::min(std::max(h_next, h_min), h_max);

		if (stop_early)
		{
			break;
		}
	}

	return res;
}
