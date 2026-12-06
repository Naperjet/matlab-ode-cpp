#include <gtest/gtest.h>
#include "Lin-Alg.hpp"

namespace
{
	vec make_vec(std::initializer_list<double> vals)
	{
		return vec(std::vector<double>(vals));
	}
}

// --- vec construction and indexing ---

TEST(LinAlgVec, ConstructWithSizeAndFill)
{
	vec v(4, 1.5);
	ASSERT_EQ(v.size(), 4u);
	for (size_t i = 0; i < v.size(); ++i)
	{
		EXPECT_DOUBLE_EQ(v[i], 1.5);
	}
}

TEST(LinAlgVec, ConstructFromStdVector)
{
	vec v(std::vector<double>{1.0, 2.0, 3.0});
	ASSERT_EQ(v.size(), 3u);
	EXPECT_DOUBLE_EQ(v[0], 1.0);
	EXPECT_DOUBLE_EQ(v[2], 3.0);
}

TEST(LinAlgVec, IndexingReadWrite)
{
	vec v(3, 0.0);
	v[1] = 7.25;
	EXPECT_DOUBLE_EQ(v[1], 7.25);

	const vec& cv = v;
	EXPECT_DOUBLE_EQ(cv[1], 7.25);
}

// --- vec operators ---

TEST(LinAlgVec, ScalarMultiply)
{
	vec v = make_vec({1.0, -2.0, 4.0});
	vec w = v * 2.5;
	ASSERT_EQ(w.size(), 3u);
	EXPECT_DOUBLE_EQ(w[0], 2.5);
	EXPECT_DOUBLE_EQ(w[1], -5.0);
	EXPECT_DOUBLE_EQ(w[2], 10.0);
}

TEST(LinAlgVec, CompoundAddAndSubtract)
{
	vec a = make_vec({1.0, 2.0, 3.0});
	vec b = make_vec({0.5, -1.0, 4.0});

	vec c = a;
	c += b;
	EXPECT_DOUBLE_EQ(c[0], 1.5);
	EXPECT_DOUBLE_EQ(c[1], 1.0);
	EXPECT_DOUBLE_EQ(c[2], 7.0);

	vec d = a;
	d -= b;
	EXPECT_DOUBLE_EQ(d[0], 0.5);
	EXPECT_DOUBLE_EQ(d[1], 3.0);
	EXPECT_DOUBLE_EQ(d[2], -1.0);
}

TEST(LinAlgVec, VectorDifference)
{
	vec a = make_vec({5.0, 3.0});
	vec b = make_vec({2.0, 0.5});
	vec c = a - b;
	EXPECT_DOUBLE_EQ(c[0], 3.0);
	EXPECT_DOUBLE_EQ(c[1], 2.5);
}

// --- norms and products ---

TEST(LinAlgNorms, Dot)
{
	vec a = make_vec({1.0, 2.0, 3.0});
	vec b = make_vec({4.0, -5.0, 6.0});
	EXPECT_DOUBLE_EQ(dot(a, b), 4.0 - 10.0 + 18.0);
}

TEST(LinAlgNorms, NormInf)
{
	vec v = make_vec({1.0, -7.5, 2.0});
	EXPECT_DOUBLE_EQ(norm_inf(v), 7.5);
}

TEST(LinAlgNorms, WeightedNorm)
{
	vec v = make_vec({3.0, 4.0});
	vec w = make_vec({1.0, 1.0});
	EXPECT_DOUBLE_EQ(norm_wts(v, w), 5.0 / std::sqrt(2.0));
}

TEST(LinAlgMatVec, Multiply)
{
	mat m(2, 3, 0.0);
	m(0, 0) = 1.0;
	m(0, 1) = 2.0;
	m(0, 2) = 3.0;
	m(1, 0) = 0.0;
	m(1, 1) = -1.0;
	m(1, 2) = 1.0;

	vec v(std::vector<double>{2.0, 3.0, 4.0});
	vec out = mat_vec_multiply(m, v);

	ASSERT_EQ(out.size(), 2u);
	EXPECT_DOUBLE_EQ(out[0], 2.0 + 6.0 + 12.0);
	EXPECT_DOUBLE_EQ(out[1], 0.0 - 3.0 + 4.0);
}

// --- mat ---

TEST(LinAlgMat, ConstructAndIndex)
{
	mat m(2, 3, 0.0);
	m(0, 0) = 1.0;
	m(1, 2) = 4.0;
	EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
	EXPECT_DOUBLE_EQ(m(1, 2), 4.0);
}

TEST(LinAlgMat, Identity)
{
	mat I = identity(3);
	for (int r = 0; r < 3; ++r)
	{
		for (int c = 0; c < 3; ++c)
		{
			EXPECT_DOUBLE_EQ(I(r, c), (r == c) ? 1.0 : 0.0);
		}
	}
}

// --- LU factorization and solve ---

TEST(LinAlgSolvers, LuFactorSolveSmallSystem)
{
	// A * x = b for A = [[2,1],[1,3]], x = [1,2] -> b = [4,7]
	mat A(2, 2, 0.0);
	A(0, 0) = 2.0;
	A(0, 1) = 1.0;
	A(1, 0) = 1.0;
	A(1, 1) = 3.0;

	std::vector<size_t> pivots;
	lu_factor(A, pivots);

	vec b(std::vector<double>{4.0, 7.0});
	vec x = lu_solve(A, pivots, b);

	EXPECT_NEAR(x[0], 1.0, 1e-12);
	EXPECT_NEAR(x[1], 2.0, 1e-12);
}

TEST(LinAlgSolvers, LuFactorSolveLargerSystem)
{
	// 3x3 system with a known solution
	mat A(3, 3, 0.0);
	A(0, 0) = 4.0;
	A(0, 1) = -1.0;
	A(0, 2) = 0.0;
	A(1, 0) = -1.0;
	A(1, 1) = 4.0;
	A(1, 2) = -1.0;
	A(2, 0) = 0.0;
	A(2, 1) = -1.0;
	A(2, 2) = 4.0;

	vec x_true(std::vector<double>{1.0, -2.0, 3.0});
	vec b = mat_vec_multiply(A, x_true);

	std::vector<size_t> pivots;
	lu_factor(A, pivots);
	vec x = lu_solve(A, pivots, b);

	EXPECT_NEAR(x[0], 1.0, 1e-12);
	EXPECT_NEAR(x[1], -2.0, 1e-12);
	EXPECT_NEAR(x[2], 3.0, 1e-12);
}

TEST(LinAlgSolvers, LuFactorThrowsOnSingular)
{
	mat A(2, 2, 0.0); // all zeros -> singular
	std::vector<size_t> pivots;
	EXPECT_THROW(lu_factor(A, pivots), std::runtime_error);
}

// --- numerical Jacobian ---

TEST(LinAlgJacobian, JacobianOfLinearFunction)
{
	// f(t, y) = A y with A = [[0, 1], [-2, -3]]
	RHS_Fcn f = [](double, const vec& y) {
		vec out(2, 0.0);
		out[0] = y[1];
		out[1] = -2.0 * y[0] - 3.0 * y[1];
		return out;
	};

	vec y(std::vector<double>{0.7, -1.2});
	vec fy = f(0.0, y);
	mat J = Jacob_make(f, 0.0, y, fy);

	EXPECT_NEAR(J(0, 0), 0.0, 1e-6);
	EXPECT_NEAR(J(0, 1), 1.0, 1e-6);
	EXPECT_NEAR(J(1, 0), -2.0, 1e-6);
	EXPECT_NEAR(J(1, 1), -3.0, 1e-6);
}
