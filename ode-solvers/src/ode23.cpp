#include "ode-suite.hpp"
#include "ode_internal.hpp"
#include <string>

namespace
{
	std::vector<double> bs23_hermite(double s, double h, const std::vector<double>& y, const std::vector<double>& y_next, const std::vector<double>& k0, const std::vector<double>& k3)
	{
		double s2 = s * s;
		double h00 = (1.0 - s) * (1.0 - s) * (1.0 + 2.0 * s);
		double h10 = s * (1.0 - s) * (1.0 - s);
		double h01 = s2 * (3.0 - 2.0 * s);
		double h11 = s2 * (s - 1.0);

		size_t n = y.size();
		std::vector<double> interp(n);
		for (size_t i = 0; i < n; ++i)
		{
			interp[i] = h00 * y[i] + h01 * y_next[i] + h * (h10 * k0[i] + h11 * k3[i]);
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

ODE_Res ode23(const ODE_Func& F, const std::vector<double>& tspan, const std::vector<double>& Init_Value, const ODE_Set& Options)
{
	ode_detail::validate_inputs(tspan, Init_Value, Options, "ode23");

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

	std::vector<std::vector<double>> k(4, std::vector<double>(n));
	std::vector<double> y_next(n);

	k[0] = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode23");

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

	while ((direction > 0.0 && t < tf) || (direction<0.0 && t>tf))
	{
		if (++iter > max_iter)
		{
			throw std::runtime_error("ode23: Consider stiff solvers. Maximum iteration count exceeded.");
		}

		if ((direction > 0.0 && t + h > tf) || (direction < 0.0 && t + h < tf))
		{
			h = tf - t;
		}

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * (1.0 / 2.0) * k[0][i];
		}
		k[1] = ode_detail::eval_rhs(F, t + h * (1.0 / 2.0), y_next, n, res.stats, Options.Stats, "ode23");

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * (3.0 / 4.0) * k[1][i];
		}
		k[2] = ode_detail::eval_rhs(F, t + h * (3.0 / 4.0), y_next, n, res.stats, Options.Stats, "ode23");

		for (size_t i = 0; i < n; ++i)
		{
			y_next[i] = y[i] + h * ((2.0 / 9.0) * k[0][i] + (1.0 / 3.0) * k[1][i] + (4.0 / 9.0) * k[2][i]);
		}
		k[3] = ode_detail::eval_rhs(F, t + h, y_next, n, res.stats, Options.Stats, "ode23");

		double max_err_ratio = 0.0;
		for (size_t i = 0; i < n; ++i)
		{
			double error = h * ((-5.0 / 72.0) * k[0][i] + (1.0 / 12.0) * k[1][i] + (1.0 / 9.0) * k[2][i] - (1.0 / 8.0) * k[3][i]);
			double tol = std::max(Options.Abs_Tol, Options.Rel_Tol * std::max(std::abs(y[i]), std::abs(y_next[i])));

			max_err_ratio = std::max(max_err_ratio, std::abs(error) / tol);

			if (!std::isfinite(y_next[i]))
			{
				throw std::runtime_error(
					"ode23: solution became non-finite at t = " + std::to_string(t + h));
			}
		}

		if (max_err_ratio <= 1.0)
		{
			if (Options.Stats)
			{
				res.stats.nsteps++;
			}

			if (!Options.NonNegative.empty() && ode_detail::apply_nonneg(Options.NonNegative, y_next))
			{
				k[3] = ode_detail::eval_rhs(F, t + h, y_next, n, res.stats, Options.Stats, "ode23");
			}

			auto dense_fn = [&](double s) {
				return bs23_hermite(s, h, y, y_next, k[0], k[3]);
			};

			std::optional<ode_detail::TerminalHit<double>> terminal;
			if (Options.Events)
			{
				terminal = ode_detail::process_events(*Options.Events, t, y, t + h, y_next, dense_fn, Options.NonNegative, res, 30, "ode23");
			}

			ode_detail::emit_step_output(t, t + h, y_next, direction, return_specific_points, tspan, tspan_idx, Options.Refine, Options.NonNegative, dense_fn, terminal, res);

			if (terminal)
			{
				return res;
			}

			t += h;
			y = y_next;
			k[0] = k[3];

			if (return_specific_points && tspan_idx >= tspan.size())
			{
				break;
			}
		}

		else
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}
		}

		double h_scale = 0.9 * std::pow(1.0 / std::max(max_err_ratio, 1e-10), 1.0 / 3.0);
		h_scale = std::clamp(h_scale, 0.1, 5.0);

		const double h_min = 16.0 * eps * std::max({ std::abs(t), std::abs(t0), std::abs(tf), 1.0 });
		double h_next = std::abs(h * h_scale);
		if (max_err_ratio > 1.0 && h_next < h_min)
		{
			throw std::runtime_error("ode23: Step Size below minimum. Consider a stiff solver");
		}

		h = direction * std::min(std::max(h_next, h_min), h_max);
	}

	return res;
}
