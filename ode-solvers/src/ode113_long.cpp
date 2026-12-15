#include "ode-suite.hpp"
#include "ode_internal.hpp"
#include <string>
#include <deque>

namespace
{
	std::vector<long double> hermite_interp(long double s, long double h, const std::vector<long double>& y, const std::vector<long double>& f, const std::vector<long double>& y_next, const std::vector<long double>& f_next)
	{
		const long double s2 = s * s;
		const long double s3 = s2 * s;
		const long double h00 = 2.0L * s3 - 3.0L * s2 + 1.0L;
		const long double h10 = s3 - 2.0L * s2 + s;
		const long double h01 = -2.0L * s3 + 3.0L * s2;
		const long double h11 = s3 - s2;

		size_t n = y.size();
		std::vector<long double> interp(n);
		for (size_t i = 0; i < n; ++i)
		{
			interp[i] = h00 * y[i] + h01 * y_next[i] + h * (h10 * f[i] + h11 * f_next[i]);
		}

		return interp;
	}

	constexpr long double GL_X[7] =
	{
		0.025446043828620738L,
		0.129234407200302781L,
		0.297077424311301417L,
		0.500000000000000000L,
		0.702922575688698583L,
		0.870765592799697219L,
		0.974553956171379262L
	};

	constexpr long double GL_W[7] =
	{
		0.064742483084434847L,
		0.139852695744638333L,
		0.190915025252559462L,
		0.208979591836734694L,
		0.190915025252559462L,
		0.139852695744638333L,
		0.064742483084434847L
	};

	void lagrange_basis_integrals(const std::vector<long double>& nodes, std::vector<long double>& out)
	{
		size_t k = nodes.size();
		out.assign(k, 0.0L);

		for (int q = 0; q < 7; ++q)
		{
			long double s = GL_X[q];
			for (size_t j = 0; j < k; ++j)
			{
				long double L = 1.0L;
				for (size_t i = 0; i < k; ++i)
				{
					if (i != j)
					{
						L *= (s - nodes[i]) / (nodes[j] - nodes[i]);
					}
				}
				out[j] += GL_W[q] * L;
			}
		}
	}

	void lagrange_basis_at_one(const std::vector<long double>& nodes, std::vector<long double>& out)
	{
		size_t k = nodes.size();
		out.assign(k, 0.0L);

		for (size_t j = 0; j < k; ++j)
		{
			long double L = 1.0L;
			for (size_t i = 0; i < k; ++i)
			{
				if (i != j)
				{
					L *= (1.0L - nodes[i]) / (nodes[j] - nodes[i]);
				}
			}
			out[j] = L;
		}
	}

	long double wrms_norm(const std::vector<long double>& v, const std::vector<long double>& y_a, const std::vector<long double>& y_b, long double abstol, long double reltol)
	{
		size_t n = v.size();
		long double sum = 0.0L;

		for (size_t i = 0; i < n; ++i)
		{
			long double sc = abstol + reltol * std::max(std::abs(y_a[i]), std::abs(y_b[i]));
			long double vi = v[i] / sc;
			sum += vi * vi;
		}

		return std::sqrt(sum / n);
	}
}

ODE_Res_Long ode113_long(const ODE_Func_Long& F, const std::vector<long double>& tspan, const std::vector<long double>& Init_Value, const ODE_Set_Long& Options)
{
	ode_detail::validate_inputs(tspan, Init_Value, Options, "ode113(long ver)");

	ODE_Res_Long res;
	const bool return_specific_points = (tspan.size() > 2);
	const long double t0 = tspan.front();
	const long double tf = tspan.back();

	long double t = t0;
	std::vector<long double> y = Init_Value;
	const size_t n = y.size();

	res.Time.push_back(t);
	res.Result.push_back(y);

	if (t0 == tf)
	{
		return res;
	}

	long double dir = (tf >= t0) ? 1.0L : -1.0L;

	long double h_max = (Options.Max_Step > 0.0L) ? Options.Max_Step : std::abs(tf - t0) / 10.0L;
	h_max = std::abs(h_max);

	long double h;
	std::vector<long double> f0 = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode113(long ver)");
	if (Options.Init_Step > 0.0L)
	{
		h = Options.Init_Step;
	}
	else
	{
		long double d0 = 0.0L, d1 = 0.0L;
		for (size_t i = 0; i < n; ++i)
		{
			long double sc = std::max(Options.Abs_Tol, Options.Rel_Tol * std::abs(y[i]));
			d0 = std::max(d0, std::abs(y[i]) / sc);
			d1 = std::max(d1, std::abs(f0[i]) / sc);
		}

		long double h0 = (d0 < 1e-5L || d1 < 1e-5L) ? 1e-6L : 0.01L * d0 / d1;
		h0 = std::min(h0, std::abs(tf - t0));

		std::vector<long double> y1(n);
		for (size_t i = 0; i < n; ++i)
		{
			y1[i] = y[i] + dir * h0 * f0[i];
		}
		auto f1 = ode_detail::eval_rhs(F, t + dir * h0, y1, n, res.stats, Options.Stats, "ode113(long ver)");

		long double d2 = 0.0L;
		for (size_t i = 0; i < n; ++i)
		{
			long double sc = std::max(Options.Abs_Tol, Options.Rel_Tol * std::abs(y[i]));
			d2 = std::max(d2, std::abs(f1[i] - f0[i]) / (sc * h0));
		}

		long double h1;
		if (d1 <= 1e-15L && d2 <= 1e-15L)
		{
			h1 = std::max(1e-6L, h0 * 1e-3L);
		}
		else
		{
			h1 = std::pow(0.01L / std::max(d1, d2), 1.0L / 2.0L);
		}

		h = std::min({ 100.0L * h0, h1, std::abs(tf - t0) });
	}

	h = dir * std::min(std::abs(h), h_max > 0.0L ? h_max : std::abs(h));

	const long double eps = std::numeric_limits<long double>::epsilon();
	const long double h_min = 16.0L * eps * std::max({ std::abs(t0), std::abs(tf), 1.0L });
	const size_t max_iter = 1'000'000;
	const int max_order = 13;
	const int max_corrector_iters = 3;

	std::deque<std::vector<long double>> f_hist;
	std::deque<long double> t_hist;
	f_hist.push_front(f0);
	t_hist.push_front(t);

	int order = 1;
	size_t tspan_idx = 1;
	size_t iter = 0;

	std::vector<long double> y_ab(n), y_base(n), y_work(n), y_prev_work(n), e_vec(n), diff(n);

	while ((dir > 0.0L && t < tf) || (dir < 0.0L && t > tf))
	{
		if (++iter > max_iter)
		{
			throw std::runtime_error("ode113(long ver): maximum iterations reached");
		}

		if ((dir > 0.0L && t + h > tf) || (dir < 0.0L && t + h < tf))
		{
			h = tf - t;
		}

		if (std::abs(h) < h_min)
		{
			throw std::runtime_error("ode113(long ver): step size below minimum.");
		}

		std::vector<long double> ab_nodes(order);
		for (int j = 0; j < order; ++j)
		{
			ab_nodes[j] = (t_hist[j] - t) / h;
		}

		std::vector<long double> am_nodes(order + 1);
		am_nodes[0] = 1.0L;
		for (int j = 0; j < order; ++j)
		{
			am_nodes[j + 1] = (t_hist[j] - t) / h;
		}

		std::vector<long double> ab_int, am_int, ab_extrap;
		lagrange_basis_integrals(ab_nodes, ab_int);
		lagrange_basis_integrals(am_nodes, am_int);
		lagrange_basis_at_one(ab_nodes, ab_extrap);

		for (size_t i = 0; i < n; ++i)
		{
			y_ab[i] = y[i];
			y_base[i] = y[i];
		}
		for (int j = 0; j < order; ++j)
		{
			long double a_j = h * ab_int[j];
			long double c_j = h * am_int[j + 1];
			for (size_t i = 0; i < n; ++i)
			{
				y_ab[i] += a_j * f_hist[j][i];
				y_base[i] += c_j * f_hist[j][i];
			}
		}

		if (!Options.NonNegative.empty())
		{
			for (int idx : Options.NonNegative)
			{
				if (idx >= 0 && idx < static_cast<int>(n))
				{
					y_ab[idx] = std::max(y_ab[idx], 0.0L);
				}
			}
		}

		long double gamma_h = h * am_int[0];

		for (size_t i = 0; i < n; ++i)
		{
			long double f_ext_i = 0.0L;
			for (int j = 0; j < order; ++j)
			{
				f_ext_i += ab_extrap[j] * f_hist[j][i];
			}
			y_work[i] = y_base[i] + gamma_h * f_ext_i;
		}

		bool converged = false;
		long double correction_wrms = 0.0L;

		for (int it = 0; it < max_corrector_iters; ++it)
		{
			std::vector<long double> f_m = ode_detail::eval_rhs(F, t + h, y_work, n, res.stats, Options.Stats, "ode113(long ver)");

			y_prev_work = y_work;
			for (size_t i = 0; i < n; ++i)
			{
				y_work[i] = y_base[i] + gamma_h * f_m[i];

				if (!std::isfinite(y_work[i]))
				{
					throw std::runtime_error("ode113(long ver): non-finite solution at t = " + std::to_string(static_cast<double>(t + h)));
				}

				diff[i] = y_work[i] - y_prev_work[i];
			}

			correction_wrms = wrms_norm(diff, y_work, y_work, Options.Abs_Tol, Options.Rel_Tol);
			if (correction_wrms < 0.1L)
			{
				converged = true;
				break;
			}
		}

		if (!converged)
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}
			h *= 0.5L;
			order = std::max(1, order - 1);
			continue;
		}

		for (size_t i = 0; i < n; ++i)
		{
			e_vec[i] = y_work[i] - y_ab[i];
		}
		long double err = wrms_norm(e_vec, y, y_work, Options.Abs_Tol, Options.Rel_Tol);

		if (err <= 1.0L)
		{
			if (Options.Stats)
			{
				res.stats.nsteps++;
			}

			std::vector<long double> y_prev = y;
			std::vector<long double> f_prev = f_hist[0];
			long double t_prev = t;

			t += h;
			y = y_work;
			std::vector<long double> f_now = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode113(long ver)");

			if (!Options.NonNegative.empty() && ode_detail::apply_nonneg(Options.NonNegative, y))
			{
				f_now = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode113(long ver)");
			}

			f_hist.push_front(f_now);
			t_hist.push_front(t);
			if (f_hist.size() > static_cast<size_t>(max_order) + 1)
			{
				f_hist.pop_back();
				t_hist.pop_back();
			}

			auto dense_fn = [&](long double s) {
				return hermite_interp(s, h, y_prev, f_prev, y, f_now);
			};

			std::optional<ode_detail::TerminalHit<long double>> terminal;
			if (Options.Events)
			{
				terminal = ode_detail::process_events(*Options.Events, t_prev, y_prev, t, y, dense_fn, Options.NonNegative, res, 50, "ode113(long ver)");
			}

			ode_detail::emit_step_output(t_prev, t, y, dir, return_specific_points, tspan, tspan_idx, Options.Refine, Options.NonNegative, dense_fn, terminal, res);

			if (terminal)
			{
				return res;
			}

			if (return_specific_points && tspan_idx >= tspan.size())
			{
				break;
			}

			if (order < max_order && f_hist.size() >= static_cast<size_t>(order + 1) && err < 0.9L)
			{
				long double min_gap = std::abs(t_hist[0] - t_hist[1]);
				for (int j = 1; j < order; ++j)
				{
					min_gap = std::min(min_gap, std::abs(t_hist[j] - t_hist[j + 1]));
				}

				if (min_gap >= 0.01L * std::abs(h))
				{
					order++;
				}
			}

			long double eta = 0.9L * std::pow(1.0L / std::max(err, 1e-18L), 1.0L / (order + 1));
			eta = std::clamp(eta, 0.2L, 2.0L);

			long double h_new = std::min(std::abs(h * eta), h_max);
			h_new = std::max(h_new, 16.0L * eps * std::abs(t));
			h = dir * h_new;
		}

		else
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}

			long double eta = 0.9L * std::pow(1.0L / std::max(err, 1e-18L), 1.0L / (order + 1));
			eta = std::clamp(eta, 0.1L, 1.0L);
			h *= eta;
		}
	}

	return res;
}
