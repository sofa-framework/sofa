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
#include <sofa/linearalgebra/RotationMatrix.h>
#include <sofa/linearalgebra/SparseMatrix.h>

#include <sofa/linearalgebra/FullVector.h>

#include <gtest/gtest.h>

namespace sofa
{
TEST(RotationMatrix, rotateMatrix)
{
    linearalgebra::RotationMatrix<double> rot;
    rot.resize(9, 9);

    //x-axis rotation of pi/2 -> Rx
    static constexpr sofa::type::Mat3x3d Rx
    { type::Mat3x3d::Line{1, 0, 0}, type::Mat3x3d::Line{0, 0, -1}, type::Mat3x3d::Line{0, 1, 0}};
    rot.add(0, 0, Rx);

    //y-axis rotation of pi/2 -> Ry
    static constexpr sofa::type::Mat3x3d Ry
    { type::Mat3x3d::Line{0, 0, 1}, type::Mat3x3d::Line{0, 1, 0}, type::Mat3x3d::Line{-1, 0, 0}};
    rot.add(3, 3, Ry);

    //z-axis rotation of pi/2 -> Rz
    static constexpr sofa::type::Mat3x3d Rz
    { type::Mat3x3d::Line{0, -1, 0}, type::Mat3x3d::Line{1, 0, 0}, type::Mat3x3d::Line{0, 0, -1}};
    rot.add(6, 6, Rz);

    static constexpr sofa::type::fixed_array<sofa::type::Mat3x3d, 3> R { Rx, Ry, Rz};

    constexpr sofa::type::Mat M =
        []()
        {
            double entry {};
            sofa::type::MatNoInit<9, 9, double> M;
            for (sofa::Size i = 0; i < 9; ++i)
            {
                for (sofa::Size j = 0; j < 9; ++j)
                {
                    M(i, j) = entry++;
                }
            }
            return M;
        }();

    sofa::type::fixed_array<
        sofa::type::fixed_array<type::Mat3x3d, 3>, 3> Mij;
    for (sofa::Size i = 0; i < 3; ++i)
    {
        for (sofa::Size j = 0; j < 3; ++j)
        {
            M.getsub(i * 3, j * 3, Mij[i][j]);
        }
    }

    linearalgebra::SparseMatrix<double> mat;
    mat.resize(9, 9);

    for (sofa::SignedIndex i = 0; i < 9; ++i)
    {
        for (sofa::SignedIndex j = 0; j < 9; ++j)
        {
            mat.add(i, j, M[i][j]);
        }
    }

    // mat = [ A | B | C ]
    //       [ D | E | F ]
    //       [ G | H | I ]
    // where each letter is a 3x3 matrix

    linearalgebra::SparseMatrix<double> result;

    // result is = [ A * Rx | B * Ry | C * Rz ]
    //             [ D * Rx | E * Ry | F * Rz ]
    //             [ G * Rx | H * Ry | I * Rz ]

    rot.rotateMatrix(&result, &mat);

    sofa::type::MatNoInit<9, 9, double> expectedResult;
    for (sofa::Size i = 0; i < 3; ++i)
    {
        for (sofa::Size j = 0; j < 3; ++j)
        {
            expectedResult.setsub(i * 3, j * 3, Mij[i][j] * R[j]);
        }
    }

    for (sofa::SignedIndex i = 0; i < 9; ++i)
    {
        for (sofa::SignedIndex j = 0; j < 9; ++j)
        {
            EXPECT_DOUBLE_EQ(result.element(i, j), expectedResult(i, j));
        }
    }
}

namespace
{
using Rotations = linearalgebra::RotationMatrix<double>;

/// Fill the blocks of the matrix with different values. The last block may be incomplete.
Rotations makeMatrix(const sofa::SignedIndex n, const double seed)
{
    Rotations m;
    m.resize(n, n);
    for (sofa::SignedIndex i = 0; i < n; ++i)
    {
        for (sofa::SignedIndex j = (i / 3) * 3; j < std::min<sofa::SignedIndex>(n, (i / 3) * 3 + 3); ++j)
        {
            m.set(i, j, std::sin(seed + 3. * i + 7. * j));
        }
    }
    return m;
}
}

class RotationMatrixSize_test : public ::testing::TestWithParam<sofa::SignedIndex> {};

TEST_P(RotationMatrixSize_test, setIdentity)
{
    const auto n = GetParam();
    auto m = makeMatrix(n, 1);
    m.setIdentity();
    for (sofa::SignedIndex i = 0; i < n; ++i)
    {
        for (sofa::SignedIndex j = 0; j < n; ++j)
        {
            EXPECT_EQ(m.element(i, j), i == j ? 1. : 0.) << i << " " << j;
        }
    }
}

TEST_P(RotationMatrixSize_test, clear)
{
    const auto n = GetParam();
    auto m = makeMatrix(n, 1);
    m.clear();
    ASSERT_EQ(m.rowSize(), n);
    for (sofa::SignedIndex i = 0; i < n; ++i)
    {
        for (sofa::SignedIndex j = 0; j < n; ++j)
        {
            EXPECT_EQ(m.element(i, j), 0.);
        }
    }
}

TEST_P(RotationMatrixSize_test, productWithVector)
{
    const auto n = GetParam();
    const auto m = makeMatrix(n, 1);
    linearalgebra::FullVector<double> v(n), mv(n), mtv(n);
    for (sofa::SignedIndex i = 0; i < n; ++i)
    {
        v[i] = i + 1;
    }
    m.opMulV(&mv, &v);
    m.opMulTV(&mtv, &v);
    for (sofa::SignedIndex i = 0; i < n; ++i)
    {
        double expected = 0, expectedTransposed = 0;
        for (sofa::SignedIndex j = 0; j < n; ++j)
        {
            expected += m.element(i, j) * v[j];
            expectedTransposed += m.element(j, i) * v[j];
        }
        EXPECT_NEAR(mv[i], expected, 1e-12);
        EXPECT_NEAR(mtv[i], expectedTransposed, 1e-12);
    }
}

TEST_P(RotationMatrixSize_test, productWithRotationMatrix)
{
    const auto n = GetParam();
    auto a = makeMatrix(n, 1);
    auto b = makeMatrix(n, 2);
    Rotations atb, abt;
    a.opMulTM(&atb, &b);
    a.opMulMT(abt, b);

    // the result can be one of the operands
    auto inPlace = a;
    inPlace.opMulMT(inPlace, b);

    for (sofa::SignedIndex i = 0; i < n; ++i)
    {
        for (sofa::SignedIndex j = 0; j < n; ++j)
        {
            double expectedATB = 0, expectedABT = 0;
            for (sofa::SignedIndex k = 0; k < n; ++k)
            {
                expectedATB += a.element(k, i) * b.element(k, j);
                expectedABT += a.element(i, k) * b.element(j, k);
            }
            EXPECT_NEAR(atb.element(i, j), expectedATB, 1e-12) << i << " " << j;
            EXPECT_NEAR(abt.element(i, j), expectedABT, 1e-12) << i << " " << j;
            EXPECT_NEAR(inPlace.element(i, j), expectedABT, 1e-12) << i << " " << j;
        }
    }
}

/// The entries of the sparse matrix are not necessarily grouped by 3
TEST_P(RotationMatrixSize_test, rotateSparseMatrixWithMissingEntries)
{
    const auto n = GetParam();
    auto rotation = makeMatrix(n, 1);
    linearalgebra::SparseMatrix<double> J;
    J.resize(3, n);
    J.set(0, 0, 1.);
    J.set(0, n - 1, 2.);
    J.set(2, 1, 3.);
    J.set(2, n / 2, 4.);

    linearalgebra::SparseMatrix<double> result;
    rotation.rotateMatrix(&result, &J);

    auto inPlace = J;
    rotation.rotateMatrix(&inPlace, &inPlace);

    for (sofa::SignedIndex i = 0; i < 3; ++i)
    {
        for (sofa::SignedIndex j = 0; j < n; ++j)
        {
            double expected = 0;
            for (sofa::SignedIndex k = 0; k < n; ++k)
            {
                expected += J.element(i, k) * rotation.element(k, j);
            }
            EXPECT_NEAR(result.element(i, j), expected, 1e-12) << i << " " << j;
            EXPECT_NEAR(inPlace.element(i, j), expected, 1e-12) << i << " " << j;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(RotationMatrix, RotationMatrixSize_test, ::testing::Values(3, 9, 30, 4, 11));

}
