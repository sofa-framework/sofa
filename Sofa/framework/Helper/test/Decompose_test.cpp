/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it     *
* under the terms of the GNU Lesser General Public License as published by    *
* the Free Software Foundation; either version 2.1 of the License, or (at     *
* your option) any later version.                                             *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT *
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License *
* for more details.                                                           *
*                                                                             *
* You should have received a copy of the GNU Lesser General Public License    *
* along with this program. If not, see <http://www.gnu.org/licenses/>.        *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/
#include <sofa/helper/decompose.h>
#include <gtest/gtest.h>

#include <cmath>
#include <string>

namespace sofa
{

using Mat2 = type::Mat<2, 2, double>;
using Vec2 = type::Vec<2, double>;
using Decompose = helper::Decompose<double>;

namespace
{

void expectRotation(const Mat2& R)
{
    const Mat2 RtR = R.multTranspose(R);
    EXPECT_NEAR(RtR(0, 0), 1., 1e-10);
    EXPECT_NEAR(RtR(1, 1), 1., 1e-10);
    EXPECT_NEAR(RtR(0, 1), 0., 1e-10);
    EXPECT_NEAR(type::determinant(R), 1., 1e-10);
}

/// Check that U and V are rotations, and that F = U * S * V^T
void checkStableSVD(const Mat2& F, const bool expectedStabilization)
{
    Mat2 U, V;
    Vec2 S;
    EXPECT_EQ(Decompose::SVD_stable(F, U, S, V), expectedStabilization);

    expectRotation(U);
    expectRotation(V);

    const Mat2 USVt = U.multDiagonal(S).multTransposed(V);
    for (sofa::Size i = 0; i < 2; ++i)
    {
        for (sofa::Size j = 0; j < 2; ++j)
        {
            EXPECT_NEAR(USVt(i, j), F(i, j), 1e-10) << "i = " << i << ", j = " << j;
        }
    }

    Mat2 Q;
    Decompose::polarDecomposition_stable(F, Q);
    expectRotation(Q);
}

/// Rank 1 matrix a * b^T, where a and b are unit vectors defined by their angle
Mat2 rankOne(const double angleA, const double angleB)
{
    const Vec2 a { std::cos(angleA), std::sin(angleA) };
    const Vec2 b { std::cos(angleB), std::sin(angleB) };
    return Mat2 { Vec2 { a[0] * b[0], a[0] * b[1] }, Vec2 { a[1] * b[0], a[1] * b[1] } };
}

}

TEST(Decompose_test, SVD_stable_2x2_regular)
{
    checkStableSVD(Mat2 { Vec2 { 2., 0.5 }, Vec2 { -0.3, 1. } }, false);
}

TEST(Decompose_test, SVD_stable_2x2_inverted)
{
    checkStableSVD(Mat2 { Vec2 { 0.5, 2. }, Vec2 { 1., -0.3 } }, true);
}

/// One null singular value, e.g. an edge in 2D
TEST(Decompose_test, SVD_stable_2x2_collapsedToAnEdge)
{
    constexpr int nbAngles = 12;
    for (int i = 0; i < nbAngles; ++i)
    {
        for (int j = 0; j < nbAngles; ++j)
        {
            SCOPED_TRACE("i = " + std::to_string(i) + ", j = " + std::to_string(j));
            checkStableSVD(rankOne(2. * M_PI * i / nbAngles, 2. * M_PI * j / nbAngles), true);
        }
    }
}

TEST(Decompose_test, SVD_stable_2x2_collapsedToAPoint)
{
    checkStableSVD(Mat2 { Vec2 { 0., 0. }, Vec2 { 0., 0. } }, true);
}

}
