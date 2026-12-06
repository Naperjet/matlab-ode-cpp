#include "ode-suite.hpp"
#include <string>
#include <deque>

namespace
{
	std::vector<double> hermite_interp(double s, double h, const std::vector<double>& y, const std::vector<double>& f, const std::vector<double>& y_next, const std::vector<double>& f_next)
	{
		const double s2 = s * s;
		const double s3 = s2 * s;
		const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
		const double h10 = s3 - 2.0 * s2 + s;
		const double h01 = -2.0 * s3 + 3.0 * s2;
		const double h11 = s3 - s2;

		size_t n = y.size();
		std::vector<double> interp(n);
		for (size_t i = 0; i < n; ++i)
		{
			interp[i] = h00 * y[i] + h01 * y_next[i] + h * (h10 * f[i] + h11 * f_next[i]);
		}

		return interp;
	}

	constexpr double GL_X[4] =
	{
		0.069431844202973719,
		0.330009478207571867,
		0.669990521792428133,
		0.930568155797026281
	};

	constexpr double GL_W[4] =
	{
		0.173927422568726924,
		0.326072577431273046,
		0.326072577431273046,
		0.173927422568726924
	};

	void lagrange_basis_integrals(const std::vector<double>& nodes, std::vector<double>& out)
	{
		size_t k = nodes.size();
		out.assign(k, 0.0);

		for (int q = 0; q < 4; ++q)
		{
			double s = GL_X[q];
			for (size_t j = 0; j < k; ++j)
			{
				double L = 1.0;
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

	void lagrange_basis_at_one(const std::vector<double>& nodes, std::vector<double>& out)
	{
		size_t k = nodes.size();
		out.assign(k, 0.0);

		for (size_t j = 0; j < k; ++j)
		{
			double L = 1.0;
			for (size_t i = 0; i < k; ++i)
			{
				if (i != j)
				{
					L *= (1.0 - nodes[i]) / (nodes[j] - nodes[i]);
				}
			}
			out[j] = L;
		}
	}

	double wrms_norm(const std::vector<double>& v, const std::vector<double>& y_a, const std::vector<double>& y_b, double abstol, double reltol)
	{
		size_t n = v.size();
		double sum = 0.0;

		for (size_t i = 0; i < n; ++i)
		{
			double sc = abstol + reltol * std::max(std::abs(y_a[i]), std::abs(y_b[i]));
			double vi = v[i] / sc;
			sum += vi * vi;
		}

		return std::sqrt(sum / n);
	}
}

ODE_Res ode113(const ODE_Func& F, const std::vector<double>& tspan, const std::vector<double>& Init_Value, const ODE_Set& Options)
{
	if (tspan.size() < 2)
	{
		throw std::invalid_argument("ode113: tspan must contain at least two points");
	}

	bool increasing = (tspan[1] > tspan[0]);
	for (size_t i = 1; i < tspan.size(); ++i)
	{
		if (increasing && tspan[i] < tspan[i - 1])
		{
			throw std::invalid_argument("ode113: tspan must be strictly increasing.");
		}

		if (!increasing && tspan[i] > tspan[i - 1])
		{
			throw std::invalid_argument("ode113: tspan must be strictly decreasing.");
		}
	}

	ODE_Res res;
	const bool return_specific_points = (tspan.size() > 2);
	const double t0 = tspan.front();
	const double tf = tspan.back();

	double t = t0;
	std::vector<double> y = Init_Value;
	const size_t n = y.size();

	if (n == 0)
	{
		throw std::invalid_argument("ode113: initial state cannot be empty");
	}

	res.Time.push_back(t);
	res.Result.push_back(y);

	double dir = (tf > t0) ? 1.0 : -1.0;

	double h;
	std::vector<double> f0;
	if (Options.Init_Step > 0.0)
	{
		h = Options.Init_Step;
		f0 = F(t, y);
		if (Options.Stats)
		{
			res.stats.nfevals++;
		}
	}
	else
	{
		f0 = F(t, y);
		if (Options.Stats)
		{
			res.stats.nfevals++;
		}

		double d0 = 0.0, d1 = 0.0;
		for (size_t i = 0; i < n; ++i)
		{
			double sc = std::max(Options.Abs_Tol, Options.Rel_Tol * std::abs(y[i]));
			d0 = std::max(d0, std::abs(y[i]) / sc);
			d1 = std::max(d1, std::abs(f0[i]) / sc);
		}

		double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
		h0 = std::min(h0, std::abs(tf - t0));

		std::vector<double> y1(n);
		for (size_t i = 0; i < n; ++i)
		{
			y1[i] = y[i] + h0 * f0[i];
		}
		auto f1 = F(t + h0, y1);
		if (Options.Stats)
		{
			res.stats.nfevals++;
		}

		double d2 = 0.0;
		for (size_t i = 0; i < n; ++i)
		{
			double sc = std::max(Options.Abs_Tol, Options.Rel_Tol * std::abs(y[i]));
			d2 = std::max(d2, std::abs(f1[i] - f0[i]) / (sc * h0));
		}

		double h1;
		if (d1 <= 1e-15 && d2 <= 1e-15)
		{
			h1 = std::max(1e-6, h0 * 1e-3);
		}
		else
		{
			h1 = std::pow(0.01 / std::max(d1, d2), 1.0 / 2.0);
		}

		h = std::min({ 100.0 * h0, h1, std::abs(tf - t0) });
	}

	h = dir * std::abs(h);

	double h_max = (Options.Max_Step > 0.0) ? Options.Max_Step : std::abs(tf - t0) / 10;
	h_max = std::abs(h_max);

	const double eps = std::numeric_limits<double>::epsilon();
	const double h_min = 16.0 * eps * std::max({ std::abs(t0), std::abs(tf), 1.0 });
	const size_t max_iter = 1'000'000;
	const int max_order = 7;
	const int max_corrector_iters = 3;
	
	std::deque<std::vector<double>> f_hist;
	std::deque<double> t_hist;
	f_hist.push_front(f0);
	t_hist.push_front(t);

	int order = 1;
	size_t tspan_idx = 1;
	size_t iter = 0;
	bool done = false;

	std::vector<double> y_ab(n), y_base(n), y_work(n), y_prev_work(n), e_vec(n);

	while (!done)
	{
		if (++iter > max_iter)
		{
			throw std::runtime_error("ode113: maximum iterations exceeded.");
		}

		if ((dir > 0.0 && t + h > tf) || (dir < 0.0 && t + h < tf))
		{
			h = tf - t;
			done = true;
		}

		if (std::abs(h) < h_min)
		{
			throw std::runtime_error("ode113: step size below minimum.");
		}

		std::vector<double> ab_nodes(order);
		for (int j = 0; j < order; ++j)
		{
			ab_nodes[j] = (t_hist[j] - t) / h;
		}

		std::vector<double> am_nodes(order + 1);
		am_nodes[0] = 1.0;
		for (int j = 0; j < order; ++j)
		{
			am_nodes[j + 1] = (t_hist[j] - t) / h;
		}

		std::vector<double> ab_int, am_int, ab_extrap;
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
			double a_j = h * ab_int[j];
			double c_j = h * am_int[j + 1];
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
					y_ab[idx] = std::max(y_ab[idx], 0.0);
				}
			}
		}

		double gamma_h = h * am_int[0];

		for (size_t i = 0; i < n; ++i)
		{
			double f_ext_i = 0.0;
			for (int j = 0; j < order; ++j)
			{
				f_ext_i += ab_extrap[j] * f_hist[j][i];
			}
			y_work[i] = y_base[i] + gamma_h * f_ext_i;
		}

		bool converged = false;
		double correction_wrms = 0.0;
		std::vector<double> diff(n);

		for (int it = 0; it < max_corrector_iters; ++it)
		{
			std::vector<double> f_m = F(t + h, y_work);
			if (Options.Stats)
			{
				res.stats.nfevals++;
			}

			y_prev_work = y_work;
			for (size_t i = 0; i < n; ++i)
			{
				y_work[i] = y_base[i] + gamma_h * f_m[i];

				if (!std::isfinite(y_work[i]))
				{
					throw std::runtime_error("ode113: non-finite solution at t = " + std::to_string(t + h));
				}

				diff[i] = y_work[i] - y_prev_work[i];
			}

			correction_wrms = wrms_norm(diff, y_work, y_work, Options.Abs_Tol, Options.Rel_Tol);
			if (correction_wrms < 0.1)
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
			h *= 0.5;
			order = std::max(1, order - 1);
			continue;
		}
		
		for (size_t i = 0; i < n; ++i)
		{
			e_vec[i] = y_work[i] - y_ab[i];
		}
		double err = wrms_norm(e_vec, y, y_work, Options.Abs_Tol, Options.Rel_Tol);

		if (err <= 1.0)
		{
			if (Options.Stats)
			{
				res.stats.nsteps++;
			}

			std::vector<double> y_prev = y;
			std::vector<double> f_prev = f_hist[0];

			t += h;
			y = y_work;
			std::vector<double> f_now = F(t, y);
			if (Options.Stats)
			{
				res.stats.nfevals++;
			}

			if (!Options.NonNegative.empty())
			{
				std::vector<double> y_before_clamp = y;
				for (int idx : Options.NonNegative)
				{
					if (idx >= 0 && idx < static_cast<int>(n) && y[idx] < 0.0)
					{
						y[idx] = 0.0;
					}
				}
				if (y != y_before_clamp)
				{
					f_now = F(t, y);
					if (Options.Stats)
					{
						res.stats.nfevals++;
					}
				}
			}

			f_hist.push_front(f_now);
			t_hist.push_front(t);
			if (f_hist.size() > static_cast<size_t>(max_order) + 1)
			{
				f_hist.pop_back();
				t_hist.pop_back();
			}

			if (return_specific_points)
			{
				while (tspan_idx < tspan.size() && ((dir > 0.0 && tspan[tspan_idx] <= t) || (dir < 0.0 && tspan[tspan_idx] >= t)))
				{
					double s = (tspan[tspan_idx] - (t - h)) / h;
					s = std::clamp(s, 0.0, 1.0);
					res.Time.push_back(tspan[tspan_idx]);
					res.Result.push_back(hermite_interp(s, h, y_prev, f_prev, y, f_now));
					++tspan_idx;
				}
			}
			else
			{
				if (Options.Refine > 1)
				{
					for (int j = 1; j < Options.Refine; ++j)
					{
						double s = static_cast<double>(j) / static_cast<double>(Options.Refine);
						res.Time.push_back(t - h + s * h);
						res.Result.push_back(hermite_interp(s, h, y_prev, f_prev, y, f_now));
					}
				}

				res.Time.push_back(t);
				res.Result.push_back(y);
			}

			if (Options.Events)
			{
				auto ev_prev = (*Options.Events)(t - h, y_prev);
				auto ev_next = (*Options.Events)(t, y);

				for (size_t ev_idx = 0; ev_idx < ev_prev.value.size(); ++ev_idx)
				{
					double v0 = ev_prev.value[ev_idx];
					double v1 = ev_next.value[ev_idx];

					bool crossed = false;
					if (v0 * v1 < 0.0)
					{
						int direction = (ev_idx < ev_prev.direction.size()) ? ev_prev.direction[ev_idx] : 0;
						if (direction == 0)
						{
							crossed = true;
						}
						else if (direction > 0 && v1 > v0)
						{
							crossed = true;
						}
						else if (direction < 0 && v1 < v0)
						{
							crossed = true;
						}
					}

					if (crossed)
					{
						double s_lo = 0.0, s_hi = 1.0;
						double v_lo = v0, v_hi = v1;

						for (int b = 0; b < 30; ++b)
						{
							double s_mid = 0.5 * (s_lo + s_hi);
							auto y_mid = hermite_interp(s_mid, h, y_prev, f_prev, y, f_now);
							auto ev_mid = (*Options.Events)(t - h + s_mid * h, y_mid);
							double v_mid = ev_mid.value[ev_idx];

							if (v_lo * v_mid <= 0.0)
							{
								s_hi = s_mid;
								v_hi = v_mid;
							}
							else
							{
								s_lo = s_mid;
								v_lo = v_mid;
							}
						}

						double s_ev = 0.5 * (s_lo + s_hi);
						auto y_ev = hermite_interp(s_ev, h, y_prev, f_prev, y, f_now);
						double t_ev = t - h + s_ev * h;

						res.Te.push_back(t_ev);
						res.Ye.push_back(y_ev);
						res.Ie.push_back(static_cast<int>(ev_idx) + 1);

						bool terminal = (ev_idx < ev_prev.isterminal.size()) ? ev_prev.isterminal[ev_idx] : false;
						if (terminal)
						{
							return res;
						}
					}
				}
			}

			if (return_specific_points && tspan_idx >= tspan.size())
			{
				break;
			}

			if (order < max_order && f_hist.size() >= static_cast<size_t>(order + 1) && err < 0.9)
			{
				double min_gap = std::abs(t_hist[0] - t_hist[1]);
				for (int j = 1; j < order; ++j)
				{
					min_gap = std::min(min_gap, std::abs(t_hist[j] - t_hist[j + 1]));
				}

				if (min_gap >= 0.01 * std::abs(h))
				{
					order++;
				}
			}

			double eta = 0.9 * std::pow(1.0 / std::max(err, 1e-10), 1.0 / (order + 1));
			eta = std::clamp(eta, 0.2, 2.0);

			double h_new = std::min(std::abs(h * eta), h_max);
			h_new = std::max(h_new, 16.0 * eps * std::abs(t));
			h = dir * h_new;
		}

		else
		{
			if (Options.Stats)
			{
				res.stats.nfailed++;
			}

			double eta = 0.9 * std::pow(1.0 / std::max(err, 1e-10), 1.0 / (order + 1));
			eta = std::clamp(eta, 0.1, 1.0);
			h *= eta;
		}
	}

	return res;
}
