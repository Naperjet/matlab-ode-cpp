#include "Lin-Alg.hpp"

mat::mat(int r, int c, double initial_val)
	: data((r >= 0 && c >= 0) ? static_cast<size_t>(r) * static_cast<size_t>(c) : throw std::invalid_argument("mat: dimensions must be non-negative"), initial_val),
	  rows(r),
	  cols(c)
{}

double& mat::operator()(int r, int c)
{
	if (r < 0 || r >= rows || c < 0 || c >= cols)
	{
		throw std::out_of_range("mat: index out of bounds");
	}

	return data[static_cast<size_t>(c) * rows + r];
}

const double& mat::operator()(int r, int c) const
{
	if (r < 0 || r >= rows || c < 0 || c >= cols)
	{
		throw std::out_of_range("mat: index out of bounds");
	}

	return data[static_cast<size_t>(c) * rows + r];
}