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
#include <gtest/gtest.h>
#include <sofa/linearalgebra/ConstraintJacobianMatrix.h>
#include <sofa/linearalgebra/FullMatrix.h>

#include <tuple>
#include <vector>

namespace
{

using sofa::linearalgebra::ConstraintJacobianMatrix;
using Entry = std::tuple<int, int, double>;

template<class TMatrix>
std::vector<Entry> entriesOf(const TMatrix& J)
{
    std::vector<Entry> entries;
    sofa::linearalgebra::forEachEntry(J, [&](const auto row, const auto col, const auto value)
    {
        entries.emplace_back(static_cast<int>(row), static_cast<int>(col), value);
    });
    return entries;
}

template<class TMatrix>
std::vector<int> rowsOf(const TMatrix& J)
{
    std::vector<int> rows;
    sofa::linearalgebra::forEachRow(J, [&](const auto row, const auto& /*cols*/)
    {
        rows.push_back(static_cast<int>(row));
    });
    return rows;
}

}

/// Entries added in increasing order are directly stored in the compressed arrays
TEST(ConstraintJacobianMatrix, orderedInsertion)
{
    ConstraintJacobianMatrix<double> J;
    J.resize(4, 9);
    J.add(0, 3, 1.);
    J.add(0, 4, 2.);
    J.add(2, 0, 3.);
    J.add(2, 8, 4.);
    EXPECT_TRUE(J.btemp.empty());

    EXPECT_EQ(J.rowSize(), 4);
    EXPECT_EQ(J.colSize(), 9);
    EXPECT_EQ(entriesOf(J), (std::vector<Entry>{{0, 3, 1.}, {0, 4, 2.}, {2, 0, 3.}, {2, 8, 4.}}));
    EXPECT_EQ(rowsOf(J), (std::vector<int>{0, 2}));
}

/// Two mechanical states: the rows of the second one are interleaved with the rows of the first one
TEST(ConstraintJacobianMatrix, twoMechanicalStates)
{
    ConstraintJacobianMatrix<double> J;
    J.resize(4, 6);
    J.add(0, 0, 1.);
    J.add(1, 1, 2.);
    J.add(3, 2, 3.);

    J.add(0, 3, 4.);
    J.add(2, 4, 5.);
    J.add(3, 5, 6.);

    EXPECT_EQ(entriesOf(J), (std::vector<Entry>{
        {0, 0, 1.}, {0, 3, 4.}, {1, 1, 2.}, {2, 4, 5.}, {3, 2, 3.}, {3, 5, 6.}}));
}

/// Entries added several times are accumulated, whatever the order
TEST(ConstraintJacobianMatrix, accumulation)
{
    ConstraintJacobianMatrix<double> J;
    J.resize(3, 3);
    J.add(1, 1, 1.);
    J.add(1, 1, 2.);
    J.add(0, 2, 3.);
    J.add(1, 1, 4.);
    J.add(0, 2, 5.);

    EXPECT_EQ(entriesOf(J), (std::vector<Entry>{{0, 2, 8.}, {1, 1, 7.}}));
}

/// The previous entries must be removed, not set to zero, even if the size does not change
TEST(ConstraintJacobianMatrix, resizeRemovesEntries)
{
    ConstraintJacobianMatrix<double> J;
    J.resize(3, 3);
    J.add(0, 0, 1.);
    J.add(2, 2, 1.);

    J.resize(3, 3);
    EXPECT_TRUE(rowsOf(J).empty());
    EXPECT_EQ(J.rowSize(), 3);
    EXPECT_EQ(J.colSize(), 3);

    J.add(1, 2, 4.);
    EXPECT_EQ(entriesOf(J), (std::vector<Entry>{{1, 2, 4.}}));

    J.clear();
    J.resize(3, 3);
    EXPECT_TRUE(rowsOf(J).empty());
    J.add(0, 1, 5.);
    EXPECT_EQ(entriesOf(J), (std::vector<Entry>{{0, 1, 5.}}));
}

TEST(ConstraintJacobianMatrix, visitConstraintJacobian)
{
    const auto check = [](sofa::linearalgebra::BaseMatrix& J)
    {
        J.resize(2, 3);
        J.add(0, 1, 2.);
        J.add(1, 0, 3.);

        std::vector<Entry> entries;
        const bool visited = sofa::linearalgebra::visitConstraintJacobian(&J,
            [&entries](const auto& j) { entries = entriesOf(j); });
        EXPECT_TRUE(visited);
        EXPECT_EQ(entries, (std::vector<Entry>{{0, 1, 2.}, {1, 0, 3.}}));
    };

    ConstraintJacobianMatrix<double> crsd;
    ConstraintJacobianMatrix<float> crsf;
    sofa::linearalgebra::SparseMatrix<double> mapd;
    sofa::linearalgebra::SparseMatrix<float> mapf;
    check(crsd);
    check(crsf);
    check(mapd);
    check(mapf);

    const sofa::linearalgebra::FullMatrix<double> full(2, 3);
    EXPECT_FALSE(sofa::linearalgebra::visitConstraintJacobian(&full, [](const auto&) { FAIL(); }));
}
