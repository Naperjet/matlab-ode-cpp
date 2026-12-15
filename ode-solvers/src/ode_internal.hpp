#pragma once

#include "ode-suite.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ode_detail
{
	template <typename T, typename OptionsT>
	void validate_inputs(const std::vector<T>& tspan, const std::vector<T>& init_value, const OptionsT& options, const char* solver_name)
	{
		if (tspan.size() < 2)
		{
			throw std::invalid_argument(std::string(solver_name) + ": tspan must contain at least two elements");
		}

		for (T tp : tspan)
		{
			if (!std::isfinite(tp))
			{
				throw std::invalid_argument(std::string(solver_name) + ": tspan must contain finite values");
			}
		}

		const T t0 = tspan.front();
		const T tf = tspan.back();
		if (tf > t0)
		{
			for (size_t i = 1; i < tspan.size(); ++i)
			{
				if (tspan[i] < tspan[i - 1])
				{
					throw std::invalid_argument(std::string(solver_name) + ": tspan must be non-decreasing");
				}
			}
		}
		else if (tf < t0)
		{
			for (size_t i = 1; i < tspan.size(); ++i)
			{
				if (tspan[i] > tspan[i - 1])
				{
					throw std::invalid_argument(std::string(solver_name) + ": tspan must be non-increasing");
				}
			}
		}
		else
		{
			for (size_t i = 1; i < tspan.size(); ++i)
			{
				if (tspan[i] != t0)
				{
					throw std::invalid_argument(std::string(solver_name) + ": tspan must be monotonic");
				}
			}
		}

		if (init_value.empty())
		{
			throw std::invalid_argument(std::string(solver_name) + ": initial state cannot be empty");
		}

		if (!std::isfinite(options.Rel_Tol) || options.Rel_Tol <= T(0))
		{
			throw std::invalid_argument(std::string(solver_name) + ": Rel_Tol must be finite and positive");
		}

		if (!std::isfinite(options.Abs_Tol) || options.Abs_Tol <= T(0))
		{
			throw std::invalid_argument(std::string(solver_name) + ": Abs_Tol must be finite and positive");
		}
	}

	template <typename FuncT, typename T, typename StatsT>
	std::vector<T> eval_rhs(const FuncT& F, T t, const std::vector<T>& y, size_t expected_n, StatsT& stats, bool track_stats, const char* solver_name)
	{
		auto f_val = F(t, y);
		if (track_stats)
		{
			stats.nfevals++;
		}
		if (f_val.size() != expected_n)
		{
			throw std::runtime_error(std::string(solver_name) + ": RHS function returned wrong vector size");
		}
		return f_val;
	}

	template <typename T>
	bool apply_nonneg(const std::vector<int>& nonneg_idx, std::vector<T>& y)
	{
		bool changed = false;
		const size_t n = y.size();
		for (int idx : nonneg_idx)
		{
			if (idx >= 0 && static_cast<size_t>(idx) < n && y[static_cast<size_t>(idx)] < T(0))
			{
				y[static_cast<size_t>(idx)] = T(0);
				changed = true;
			}
		}
		return changed;
	}

	template <typename T>
	struct TerminalHit
	{
		T t_ev;
		std::vector<T> y_ev;
		T s_ev;
	};

	template <typename T, typename EventFuncT, typename DenseFn, typename ResT>
	std::optional<TerminalHit<T>> process_events(
		const EventFuncT& events,
		T t_prev,
		const std::vector<T>& y_prev,
		T t_curr,
		const std::vector<T>& y_curr,
		DenseFn&& dense_fn,
		const std::vector<int>& nonneg_idx,
		ResT& res,
		int bisection_iters,
		const char* solver_name)
	{
		auto ev_prev = events(t_prev, y_prev);
		auto ev_next = events(t_curr, y_curr);

		if (ev_next.value.size() != ev_prev.value.size())
		{
			throw std::runtime_error(std::string(solver_name) + ": Event function returned inconsistent value vector size");
		}

		struct Candidate
		{
			T s_ev;
			T t_ev;
			std::vector<T> y_ev;
			int ie;
			bool terminal;
		};

		std::vector<Candidate> hits;
		const T h = t_curr - t_prev;

		for (size_t ev_idx = 0; ev_idx < ev_prev.value.size(); ++ev_idx)
		{
			T v0 = ev_prev.value[ev_idx];
			T v1 = ev_next.value[ev_idx];

			bool sign_change = (v0 * v1 < T(0)) || (v0 != T(0) && v1 == T(0));
			if (!sign_change)
			{
				continue;
			}

			int dir = (ev_idx < ev_prev.direction.size()) ? ev_prev.direction[ev_idx] : 0;
			bool dir_ok = (dir == 0) || (dir > 0 && v1 > v0) || (dir < 0 && v1 < v0);
			if (!dir_ok)
			{
				continue;
			}

			T s_ev;
			std::vector<T> y_ev;
			if (v1 == T(0))
			{
				s_ev = T(1);
				y_ev = y_curr;
			}
			else
			{
				T s_lo = T(0);
				T s_hi = T(1);
				T v_lo = v0;

				for (int b = 0; b < bisection_iters; ++b)
				{
					T s_mid = T(0.5) * (s_lo + s_hi);
					auto y_mid = dense_fn(s_mid);
					if (!nonneg_idx.empty())
					{
						apply_nonneg(nonneg_idx, y_mid);
					}
					auto ev_mid = events(t_prev + s_mid * h, y_mid);
					if (ev_idx >= ev_mid.value.size())
					{
						throw std::runtime_error(std::string(solver_name) + ": Event function returned inconsistent value vector size");
					}
					T v_mid = ev_mid.value[ev_idx];

					if (v_lo * v_mid <= T(0))
					{
						s_hi = s_mid;
					}
					else
					{
						s_lo = s_mid;
						v_lo = v_mid;
					}
				}

				s_ev = T(0.5) * (s_lo + s_hi);
				y_ev = dense_fn(s_ev);
			}

			if (!nonneg_idx.empty())
			{
				apply_nonneg(nonneg_idx, y_ev);
			}

			T t_ev = t_prev + s_ev * h;
			bool terminal = (ev_idx < ev_prev.isterminal.size()) ? ev_prev.isterminal[ev_idx] : false;
			hits.push_back(Candidate{ s_ev, t_ev, std::move(y_ev), static_cast<int>(ev_idx) + 1, terminal });
		}

		if (hits.empty())
		{
			return std::nullopt;
		}

		std::stable_sort(hits.begin(), hits.end(), [](const Candidate& a, const Candidate& b) {
			return a.s_ev < b.s_ev;
		});

		for (auto& hit : hits)
		{
			res.Te.push_back(hit.t_ev);
			res.Ye.push_back(hit.y_ev);
			res.Ie.push_back(hit.ie);
			if (hit.terminal)
			{
				return TerminalHit<T>{ hit.t_ev, std::move(hit.y_ev), hit.s_ev };
			}
		}

		return std::nullopt;
	}

	template <typename T, typename DenseFn, typename ResT>
	void emit_step_output(
		T t_prev,
		T t_curr,
		const std::vector<T>& y_curr,
		T direction,
		bool return_specific_points,
		const std::vector<T>& tspan,
		size_t& tspan_idx,
		int refine,
		const std::vector<int>& nonneg_idx,
		DenseFn&& dense_fn,
		const std::optional<TerminalHit<T>>& terminal,
		ResT& res)
	{
		const T h = t_curr - t_prev;
		const T t_limit = terminal ? terminal->t_ev : t_curr;
		const T s_limit = terminal ? terminal->s_ev : T(1);

		if (return_specific_points)
		{
			while (tspan_idx < tspan.size() && ((direction > T(0) && tspan[tspan_idx] <= t_limit) || (direction < T(0) && tspan[tspan_idx] >= t_limit)))
			{
				T s = (h != T(0)) ? ((tspan[tspan_idx] - t_prev) / h) : T(0);
				s = std::clamp(s, T(0), T(1));
				auto y_interp = dense_fn(s);
				if (!nonneg_idx.empty())
				{
					apply_nonneg(nonneg_idx, y_interp);
				}
				res.Time.push_back(tspan[tspan_idx]);
				res.Result.push_back(std::move(y_interp));
				++tspan_idx;
			}
		}
		else
		{
			if (refine > 1)
			{
				for (int j = 1; j < refine; ++j)
				{
					T s = static_cast<T>(j) / static_cast<T>(refine);
					if (terminal && s >= s_limit)
					{
						break;
					}
					auto y_interp = dense_fn(s);
					if (!nonneg_idx.empty())
					{
						apply_nonneg(nonneg_idx, y_interp);
					}
					res.Time.push_back(t_prev + s * h);
					res.Result.push_back(std::move(y_interp));
				}
			}

			if (terminal)
			{
				res.Time.push_back(terminal->t_ev);
				res.Result.push_back(terminal->y_ev);
			}
			else
			{
				res.Time.push_back(t_curr);
				res.Result.push_back(y_curr);
			}
		}
	}
}
