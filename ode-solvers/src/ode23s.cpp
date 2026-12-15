#include "ode-suite.hpp"
#include "ode_internal.hpp"
#include "Lin-Alg.hpp"

namespace
{
	const double d = (1.0 / (2.0 + std::sqrt(2.0)));
    const double ee_f2 = 2.0 / 3.0 - std::sqrt(2.0) / 3.0;
    const double ee_f1 = -3.0 + 4.0 * std::sqrt(2.0) / 3.0;
    const double ee_f0 = 4.0 / 3.0 - 7.0 * std::sqrt(2.0) / 6.0;
    const double ee_k1 = std::sqrt(2.0) / 6.0 + 1.0;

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

ODE_Res ode23s(const ODE_Func& F, const std::vector<double>& tspan, const std::vector<double>& Init_Value, const ODE_Set& Options)
{
	ode_detail::validate_inputs(tspan, Init_Value, Options, "ode23s");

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

	std::vector<double> f_current = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode23s");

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

	int n_int = static_cast<int>(n);
	mat J(n_int, n_int);
	mat W(n_int, n_int);
	std::vector<size_t> pivots;

	bool needs_jac = true;

	bool needs_fac = true;

	std::vector<double> f1(n);
	std::vector<double> f2(n);

	std::vector<double> k1(n);
	std::vector<double> k2(n);
	std::vector<double> k3(n);

	std::vector<double> G2(n);
	std::vector<double> G3(n);

	std::vector<double> y_tmp(n);
	std::vector<double> y_next(n);
	std::vector<double> delta(n);

	RHS_Fcn f_wrap = [&](double t_in, const vec& y_in) -> vec
		{
			return vec(ode_detail::eval_rhs(F, t_in, y_in.data, n, res.stats, Options.Stats, "ode23s"));
		};

    size_t tspan_idx = 1;
    size_t iter = 0;
    size_t steps_since_jac = 0;        
    const size_t max_steps_per_jac = 5; 
    double h_at_last_jac = std::abs(h); 

    while ((direction > 0.0 && t < tf) || (direction < 0.0 && t > tf))
    {
        if (++iter > max_iter)
        {
            throw std::runtime_error("ode23s: Maximum iteration exceeded");
        }

        if ((direction > 0.0 && t + h > tf) || (direction < 0.0 && t + h < tf))
        {
            h = tf - t;
        }

        bool step_accepted = false;

        while (!step_accepted)
        {
            if (std::abs(h) < h_min)
            {
                throw std::runtime_error("ode23s: step size too small; failed to converge to acceptable tolerances");
            }

            bool h_changed_drastically = (std::abs(h) > 2.0 * h_at_last_jac) ||
                (std::abs(h) < 0.5 * h_at_last_jac);

            if (needs_jac || steps_since_jac >= max_steps_per_jac || h_changed_drastically)
            {
                vec y_vec(y);
                vec f0_vec(f_current);
                J = Jacob_make(f_wrap, t, y_vec, f0_vec);
                needs_jac = false;
                needs_fac = true;
                steps_since_jac = 0;
                h_at_last_jac = std::abs(h);
            }

            if (needs_fac)
            {
                W = identity(n_int);
                double hd = h * d;

                for (size_t c = 0; c < n; ++c)
                {
                    for (size_t r = 0; r < n; ++r)
                    {
                        W(static_cast<int>(r), static_cast<int>(c)) -= hd * J(static_cast<int>(r), static_cast<int>(c));
                    }
                }

                try
                {
                    lu_factor(W, pivots);
                }
                catch (...)
                {
                    h *= 0.2;
                    if (Options.Stats)
                    {
                        res.stats.nfailed++;
                    }
                    needs_fac = true;
                    needs_jac = true;
                    continue;
                }

                needs_fac = false;
            }

            vec f0_vec = f_current;
            vec k1_vec = lu_solve(W, pivots, f0_vec);

            for (size_t i = 0; i < n; ++i)
            {
                k1[i] = k1_vec[i];
            }

            double h05 = 0.5 * h;
            for (size_t i = 0; i < n; ++i)
            {
                y_tmp[i] = y[i] + h05 * k1[i];
            }

            f1 = ode_detail::eval_rhs(F, t + h05, y_tmp, n, res.stats, Options.Stats, "ode23s");

            for (size_t i = 0; i < n; ++i)
            {
                G2[i] = f1[i] - k1[i] + f_current[i];
            }

            vec G2_vec(G2);
            vec k2_vec = lu_solve(W, pivots, G2_vec);

            for (size_t i = 0; i < n; ++i)
            {
                k2[i] = k2_vec[i];
            }

            for (size_t i = 0; i < n; ++i)
            {
                y_next[i] = y[i] + h * k2[i];
            }

            f2 = ode_detail::eval_rhs(F, t + h, y_next, n, res.stats, Options.Stats, "ode23s");

            for (size_t i = 0; i < n; ++i)
            {
                G3[i] = ee_f2 * f2[i] + ee_f1 * f1[i] + ee_f0 * f_current[i] + ee_k1 * k1[i];
            }

            vec G3_vec(G3);
            vec k3_vec = lu_solve(W, pivots, G3_vec);

            for (size_t i = 0; i < n; ++i)
            {
                k3[i] = k3_vec[i];
            }

            for (size_t i = 0; i < n; ++i)
            {
                delta[i] = h * k3[i];
            }

            double error_norm = wrms_norm(delta, y, y_next, Options.Abs_Tol, Options.Rel_Tol);
            bool finite_ok = std::isfinite(error_norm);
            for (size_t i = 0; i < n && finite_ok; ++i)
            {
                if (!std::isfinite(y_next[i]))
                {
                    finite_ok = false;
                }
            }

            if (!finite_ok)
            {
                if (Options.Stats)
                {
                    res.stats.nfailed++;
                }
                h *= 0.5;
                needs_fac = true;
                needs_jac = true;
                continue;
            }

            if (error_norm <= 1.0)
            {
                if (Options.Stats)
                {
                    res.stats.nsteps++;
                }

                steps_since_jac++;

                double t_prev = t;
                std::vector<double> y_prev = y;
                std::vector<double> f_prev = f_current;

                t += h;
                y = y_next;
                f_current = f2;

                if (!Options.NonNegative.empty() && ode_detail::apply_nonneg(Options.NonNegative, y))
                {
                    f_current = ode_detail::eval_rhs(F, t, y, n, res.stats, Options.Stats, "ode23s");
                }

                auto dense_fn = [&](double theta) {
                    return hermite_dense(theta, h, y_prev, y, f_prev, f_current);
                };

                std::optional<ode_detail::TerminalHit<double>> terminal;
                if (Options.Events)
                {
                    terminal = ode_detail::process_events(*Options.Events, t_prev, y_prev, t, y, dense_fn, Options.NonNegative, res, 30, "ode23s");
                }

                ode_detail::emit_step_output(t_prev, t, y, direction, return_specific_points, tspan, tspan_idx, Options.Refine, Options.NonNegative, dense_fn, terminal, res);

                if (terminal)
                {
                    return res;
                }

                double scale = 0.9 * std::pow(1.0 / std::max(error_norm, 1e-10), 1.0 / 3.0);
                scale = std::clamp(scale, 0.2, 2.0);

                double h_new = std::min(std::abs(h * scale), h_max);
                if (std::abs(h_new - std::abs(h)) > 0.1 * std::abs(h))
                {
                    h = direction * h_new;
                    needs_fac = true;
                }

                step_accepted = true;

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

                double scale = 0.9 * std::pow(1.0 / error_norm, 1.0 / 3.0);
                scale = std::max(scale, 0.1);
                h *= scale;
                needs_fac = true;

                if (scale < 0.3)
                {
                    needs_jac = true;
                }
            }
        }
    }

    return res;
}
