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
#include <sofa/linearalgebra/BTDMatrix.inl>
#include <gtest/gtest.h>

namespace sofa
{

TEST(BTDMatrix, name)
{
    const std::string BTDMatrix6f{sofa::linearalgebra::BTDMatrix<6, float>::Name()};
    EXPECT_EQ(BTDMatrix6f, "BTDMatrix6f");

    const std::string BTDMatrix6d{sofa::linearalgebra::BTDMatrix<6, double>::Name()};
    EXPECT_EQ(BTDMatrix6d, "BTDMatrix6d");

    const std::string BTDMatrix3d{sofa::linearalgebra::BTDMatrix<3, double>::Name()};
    EXPECT_EQ(BTDMatrix3d, "BTDMatrix3d");
}

/// Add a 6x6 contribution at any location through the BaseMatrix interface, and compare all the
/// entries of the matrix with the expected ones: what is outside the tridiagonal band is ignored.
template<std::size_t N, class Real, class ContributionReal>
void testAdd6x6()
{
    constexpr int size = 24;

    sofa::type::Mat<6, 6, ContributionReal> contribution;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            contribution(i, j) = static_cast<ContributionReal>(1 + i * 6 + j);

    for (int row = 0; row <= size - 6; ++row)
    {
        for (int col = 0; col <= size - 6; ++col)
        {
            sofa::linearalgebra::BTDMatrix<N, Real> matrix;
            matrix.resize(size, size);

            sofa::linearalgebra::BaseMatrix& base = matrix;
            base.add(row, col, contribution);
            base.add(row, col, contribution);

            for (int i = 0; i < size; ++i)
            {
                for (int j = 0; j < size; ++j)
                {
                    const bool isInContribution = i >= row && i < row + 6 && j >= col && j < col + 6;
                    const bool isInBand = std::abs(i / int(N) - j / int(N)) <= 1;
                    const SReal expected = isInContribution && isInBand
                        ? static_cast<SReal>(2 * contribution(i - row, j - col)) : 0;
                    ASSERT_EQ(matrix.element(i, j), expected)
                        << "row " << row << ", col " << col << ", i " << i << ", j " << j;
                }
            }
        }
    }
}

/// Accessing an entry outside the tridiagonal band must not modify the entries inside the band
TEST(BTDMatrix, outOfBandAccess)
{
    constexpr int N = 6;
    constexpr int size = 24;

    sofa::linearalgebra::BTDMatrix<N, SReal> matrix;
    matrix.resize(size, size);

    const auto isInBand = [](int i, int j) { return std::abs(i / N - j / N) <= 1; };
    const auto value = [](int i, int j) { return static_cast<SReal>(1 + i * size + j); };

    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j)
            matrix.set(i, j, value(i, j));

    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j)
            if (!isInBand(i, j))
                matrix.clear(i, j);

    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j)
            EXPECT_EQ(matrix.element(i, j), isInBand(i, j) ? value(i, j) : 0) << "i " << i << ", j " << j;

    const auto& constMatrix = matrix;
    for (int bi = 0; bi < size / N; ++bi)
    {
        for (int bj = 0; bj < size / N; ++bj)
        {
            const SReal expected = std::abs(bi - bj) <= 1 ? value(bi * N, bj * N) : 0;
            EXPECT_EQ(constMatrix.asub(bi, bj, N, N)(0, 0), expected) << "bi " << bi << ", bj " << bj;
            EXPECT_EQ(matrix.asub(bi, bj, N, N)(0, 0), expected) << "bi " << bi << ", bj " << bj;
        }
    }
}

TEST(BTDMatrix, add6x6)
{
    testAdd6x6<6, SReal, double>();
    testAdd6x6<6, SReal, float>();
}

TEST(BTDMatrix, add6x6InOtherBlockSize)
{
    testAdd6x6<3, SReal, double>();
    testAdd6x6<3, SReal, float>();
}

}
