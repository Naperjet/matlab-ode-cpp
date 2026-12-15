#include "ode-suite.hpp"
#include "ode_internal.hpp"
#include "Lin-Alg.hpp"

namespace
{
	std::vector<double> hermite_dense(double theta, double h, const std::vector<double>& y, const std::vector<double>& y_next, const std::vector<double>& f, const std::vector<double>& f_next)
	{
		double th2 = theta * theta;
		double th3 = th2 * theta;

		double h0 = 2.0 * th3 - 3.0 * th2 + 1.0;
		double h1 = -2.0 * th3 + 3.0 * th2;
		double h2 = th3 - 2.0 * th2 + theta;
		double h3 = th3 - th2;

		size_t n = y.size();
		std::vector<double> interp(n);

		for (size_t i = 0; i < n; ++i)
		{
			interp[i] = h0 * y[i] + h1 * y_next[i] + h2 * h * f[i] + h3 * h * f_next[i];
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

	double wrms_norm(const std::vector<double>& v, const std::vector<double>& y, const std::vector<double>& y_next, double abstol, double reltol)
	{
		size_t n = v.size();
		double sum = 0.0;

		for (size_t i = 0; i < n; ++i)
		{
			double sc = abstol + reltol * std::max(std::abs(y[i]), std::abs(y_next[i]));
			double vi = v[i] / sc;
			sum += vi * vi;
		}

		return std::sqrt(sum / n);
	}
}

ODE_Res ode23t(const ODE_Func& F, const std::vector<double>& tspan, const std::vector<double>& Init_Value, const ODE_Set& Options)
{
	ode_detail::validate_inputs(tspan, Init_Value, Options, "ode23t");

	const bool return_specific_points = (tspan.size() > 2);
	const double t0 = tspan.front();
	const double tf = tspan.back();
	double direction = (tf >= t0) ? 1.0 : -1.0;

	const size_t n = Init_Value.size();

	ODE_Res res;
	res.Time.push_back(t0);
	res.Result.push_back(Init_Value);

	double t = t0;
	std::vector<double> y = Init_Value;

	std::vector<double> f_current = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode23t");

	double h_max = (Options.Max_Step > 0.0) ? Options.Max_Step : std::abs(tf - t0) / 10.0;
	h_max = std::abs(h_max);

	double h;
	if (Options.Init_Step > 0.0)
	{
		h = Options.Init_Step;
	}
	else
	{
		h = estimate_initial_step(t0, tf, y, f_current, Options.Rel_Tol, Options.Abs_Tol);
	}

	h = direction * std::min(std::abs(h), h_max > 0.0 ? h_max : std::abs(h));

	const double eps = std::numeric_limits<double>::epsilon();
	const double h_min = 16.0 * eps * std::max({ std::abs(t0), std::abs(tf), 1.0 });

	const size_t max_iter = 1'000'000;
	const int max_newton_iter = 7;

	int n_int = static_cast<int>(n);
	mat J(n_int, n_int);

	std::vector<double> y_pred(n);
	std::vector<double> delta(n);
	std::vector<double> rhs(n);

	RHS_Fcn f_wrap = [&](double t_in, const vec& y_in) -> vec
		{
			return vec(ode_detail::eval_rhs(F, t_in, y_in.data, n, res.stats, Options.Stats, "ode23t"));
		};

	struct Fac_Cache
	{
		mat W;
		std::vector<size_t> pivots;
		bool valid = false;
		double h_used = 0.0;
	};

	Fac_Cache cache_full;
	Fac_Cache cache_half;

	bool needs_jac = true;

	size_t tspan_idx = 1;
	size_t iter = 0;

	auto trapezoid_step = [&](double t_a, const std::vector<double>& y_a, const std::vector<double>& f_a,
		double h_s, Fac_Cache& cache, std::vector<double>& y_out) -> int
	{
		if (!cache.valid || cache.h_used != h_s)
		{
			cache.W = identity(n_int);
			for (size_t c = 0; c < n; ++c)
			{
				for (size_t r = 0; r < n; ++r)
				{
					cache.W(static_cast<int>(r), static_cast<int>(c)) -= 0.5 * h_s * J(static_cast<int>(r), static_cast<int>(c));
				}
			}

			try
			{
				lu_factor(cache.W, cache.pivots);
			}
			catch (...)
			{
				cache.valid = false;
				return -1;
			}

			cache.valid = true;
			cache.h_used = h_s;
		}

		for (size_t i = 0; i < n; ++i)
		{
			y_pred[i] = y_a[i] + h_s * f_a[i];
		}

		y_out = y_pred;
		bool converged = false;

		for (int newt = 0; newt < max_newton_iter; ++newt)
		{
			std::vector<double> f_next = ode_detail::eval_rhs(F, t_a + h_s, y_out, n, res.stats, Options.Stats, "ode23t");

			for (size_t i = 0; i < n; ++i)
			{
				rhs[i] = y_a[i] + 0.5 * h_s * (f_a[i] + f_next[i]) - y_out[i];
			}

			vec rhs_vec(rhs);
			vec delta_vec = lu_solve(cache.W, cache.pivots, rhs_vec);
			for (size_t i = 0; i < n; ++i)
			{
				delta[i] = delta_vec[i];
				y_out[i] += delta[i];

				if (!std::isfinite(y_out[i]))
				{
					return 1;
				}
			}

			double delta_wrms = wrms_norm(delta, y_a, y_out, Options.Abs_Tol, Options.Rel_Tol);

			if (delta_wrms < 0.1)
			{
				converged = true;
				break;
			}
		}

		return converged ? 0 : 1;
	};

	auto sync_caches = [&](double h_new)
	{
		if (cache_full.valid && cache_full.h_used == h_new)
		{}
		else if (cache_half.valid && cache_half.h_used == h_new)
		{
			cache_full = std::move(cache_half);
			cache_half = Fac_Cache{};
		}
		else
		{
			cache_full.valid = false;
		}
		cache_half.valid = false;
	};

	while ((direction > 0.0 && t < tf) || (direction < 0.0 && t > tf))
	{
		if (++iter > max_iter)
		{
			throw std::runtime_error("ode23t: Maximum iterations exceeded.");
		}

		if ((direction > 0.0 && t + h > tf) || (direction < 0.0 && t + h < tf))
		{
			h = tf - t;
			sync_caches(h);
		}

		if (std::abs(h) < h_min)
		{
			throw std::runtime_error("ode23t: step size too small; failed to converge to acceptable tolerances");
		}

		if (needs_jac)
		{
			vec y_vec(y);
			vec f_vec(f_current);
			J = Jacob_make(f_wrap, t, y_vec, f_vec);
			needs_jac = false;
			cache_full.valid = false;
			cache_half.valid = false;
		}

		std::vector<double> y_full(n);
		std::vector<double> y_half_a(n);
		std::vector<double> y_half_b(n);

		int status = trapezoid_step(t, y, f_current, h, cache_full, y_full);

		if (status == 0)
		{
			status = trapezoid_step(t, y, f_current, 0.5 * h, cache_half, y_half_a);

			if (status == 0)
			{
				std::vector<double> f_mid = ode_detail::eval_rhs(F, t + 0.5 * h, y_half_a, n, res.stats, Options.Stats, "ode23t");

				status = trapezoid_step(t + 0.5 * h, y_half_a, f_mid, 0.5 * h, cache_half, y_half_b);
			}
		}

		if (status != 0)
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}

			if (status == -1)
			{
				needs_jac = true;
				h *= 0.2;
			}
			else
			{
				h *= 0.5;
			}

			sync_caches(h);
			continue;
		}

		std::vector<double> err_vec(n);
		for (size_t i = 0; i < n; ++i)
		{
			err_vec[i] = (y_full[i] - y_half_b[i]) / 3.0;
		}

		double error_norm = wrms_norm(err_vec, y, y_half_b, Options.Abs_Tol, Options.Rel_Tol);

		if (!std::isfinite(error_norm))
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}
			h *= 0.5;
			sync_caches(h);
			continue;
		}

		if (error_norm <= 1.0)
		{
			if (Options.Stats)
			{
				res.stats.nsteps++;
			}

			double t_prev = t;
			std::vector<double> y_prev = y;
			std::vector<double> f_prev = f_current;

			t += h;
			y = std::move(y_half_b);
			if (!Options.NonNegative.empty())
			{
				ode_detail::apply_nonneg(Options.NonNegative, y);
			}
			f_current = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode23t");

			auto dense_fn = [&](double theta) {
				return hermite_dense(theta, h, y_prev, y, f_prev, f_current);
			};

			std::optional<ode_detail::TerminalHit<double>> terminal;
			if (Options.Events)
			{
				terminal = ode_detail::process_events(*Options.Events, t_prev, y_prev, t, y, dense_fn, Options.NonNegative, res, 30, "ode23t");
			}

			ode_detail::emit_step_output(t_prev, t, y, direction, return_specific_points, tspan, tspan_idx, Options.Refine, Options.NonNegative, dense_fn, terminal, res);

			if (terminal)
			{
				return res;
			}

			if (return_specific_points && tspan_idx >= tspan.size())
			{
				break;
			}

			double scale = 0.9 * std::pow(1.0 / std::max(error_norm, 1e-10), 1.0 / 3.0);
			scale = std::clamp(scale, 0.2, 5.0);

			double h_new = std::min(std::abs(h * scale), h_max);
			h_new = std::max(h_new, 16.0 * eps * std::abs(t));
			if (h_new != std::abs(h))
			{
				h = direction * h_new;
				sync_caches(h);
			}
		}

		else
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}

			double scale = 0.9 * std::pow(1.0 / std::max(error_norm, 1e-10), 1.0 / 3.0);
			scale = std::max(scale, 0.1);
			h *= scale;
			sync_caches(h);
		}
	}

	return res;
}
