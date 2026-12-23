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
#include <sofa/linearalgebra/SparseMatrixIteration.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrixConstraint.h>
#include <sofa/type/Vec.h>

#include <gtest/gtest.h>

#include <iterator>
#include <tuple>
#include <type_traits>
#include <vector>

namespace
{

using sofa::linearalgebra::forEachEntry;
using sofa::linearalgebra::forEachEntryInRow;
using sofa::linearalgebra::forEachRow;

using Entry = std::tuple<int, int, double>;

/// Entries inserted in an arbitrary order, with an empty row (1) and a missing row (3)
const std::vector<Entry> s_inputEntries {
    {4, 2, 7.},
    {0, 3, 2.},
    {2, 0, -1.},
    {0, 0, 1.},
    {4, 0, 5.},
    {2, 4, 3.},
};

/// The same entries, sorted by row then column
const std::vector<Entry> s_sortedEntries {
    {0, 0, 1.},
    {0, 3, 2.},
    {2, 0, -1.},
    {2, 4, 3.},
    {4, 0, 5.},
    {4, 2, 7.},
};

template<class Matrix>
void fill(Matrix& m)
{
    m.resize(5, 5);
    for (const auto& [r, c, v] : s_inputEntries)
    {
        m.add(r, c, v);
    }
}

template<class Matrix>
std::vector<Entry> collectWithForEachRow(const Matrix& m)
{
    std::vector<Entry> entries;
    forEachRow(m, [&entries](const auto row, const auto& cols)
    {
        std::size_t nb = 0;
        forEachEntryInRow(cols, [&](const auto col, const auto& value)
        {
            entries.emplace_back(static_cast<int>(row), static_cast<int>(col), static_cast<double>(value));
            ++nb;
        });
        EXPECT_EQ(nb, cols.size());
    });
    return entries;
}

template<class Matrix>
std::vector<Entry> collectWithForEachEntry(const Matrix& m)
{
    std::vector<Entry> entries;
    forEachEntry(m, [&entries](const auto row, const auto col, const auto& value)
    {
        entries.emplace_back(static_cast<int>(row), static_cast<int>(col), static_cast<double>(value));
    });
    return entries;
}

template<class Matrix>
std::vector<Entry> collectRow(const Matrix& m, int row)
{
    std::vector<Entry> entries;
    forEachEntryInRow(m, row, [&](const auto col, const auto& value)
    {
        entries.emplace_back(row, static_cast<int>(col), static_cast<double>(value));
    });
    return entries;
}

template<class Matrix>
void checkScalarMatrix(const Matrix& m)
{
    EXPECT_EQ(collectWithForEachRow(m), s_sortedEntries);
    EXPECT_EQ(collectWithForEachEntry(m), s_sortedEntries);

    EXPECT_EQ(collectRow(m, 0), (std::vector<Entry>{{0, 0, 1.}, {0, 3, 2.}}));
    EXPECT_EQ(collectRow(m, 2), (std::vector<Entry>{{2, 0, -1.}, {2, 4, 3.}}));
    EXPECT_EQ(collectRow(m, 4), (std::vector<Entry>{{4, 0, 5.}, {4, 2, 7.}}));
    EXPECT_TRUE(collectRow(m, 1).empty());
    EXPECT_TRUE(collectRow(m, 3).empty());
}

TEST(SparseMatrixIteration, SparseMatrix)
{
    sofa::linearalgebra::SparseMatrix<double> m;
    fill(m);
    checkScalarMatrix(m);

    // looking up a missing row must not insert it
    EXPECT_TRUE(collectRow(m, 1).empty());
    EXPECT_EQ(std::distance(m.begin(), m.end()), 3);
}

TEST(SparseMatrixIteration, SparseMatrixFloat)
{
    sofa::linearalgebra::SparseMatrix<float> m;
    fill(m);
    checkScalarMatrix(m);
}

TEST(SparseMatrixIteration, CompressedRowSparseMatrix)
{
    sofa::linearalgebra::CompressedRowSparseMatrix<double> m;
    fill(m);
    // not compressed on purpose: traversal must see the pending entries
    checkScalarMatrix(m);
}

TEST(SparseMatrixIteration, CompressedRowSparseMatrixCompressed)
{
    sofa::linearalgebra::CompressedRowSparseMatrix<double> m;
    fill(m);
    m.compress();
    checkScalarMatrix(m);
}

TEST(SparseMatrixIteration, EmptyMatrices)
{
    const auto failIfCalled = [](auto&&...) { FAIL(); };

    sofa::linearalgebra::SparseMatrix<double> s;
    forEachRow(s, failIfCalled);
    forEachEntry(s, failIfCalled);
    forEachEntryInRow(s, 0, failIfCalled);

    sofa::linearalgebra::CompressedRowSparseMatrix<double> c;
    forEachRow(c, failIfCalled);
    forEachEntry(c, failIfCalled);
    forEachEntryInRow(c, 0, failIfCalled);
}

TEST(SparseMatrixIteration, CompressedRowSparseMatrixConstraint)
{
    using Deriv = sofa::type::Vec3d;
    sofa::linearalgebra::CompressedRowSparseMatrixConstraint<Deriv> m;

    m.writeLine(5).addCol(2, Deriv(1, 2, 3));
    m.writeLine(1).addCol(7, Deriv(4, 5, 6));
    m.writeLine(1).addCol(0, Deriv(-1, 0, 1));

    // compare with the iterators of CompressedRowSparseMatrixConstraint
    std::vector<std::tuple<int, int, Deriv>> expected;
    for (auto rowIt = m.begin(); rowIt != m.end(); ++rowIt)
    {
        for (auto colIt = rowIt.begin(); colIt != rowIt.end(); ++colIt)
        {
            expected.emplace_back(rowIt.index(), colIt.index(), colIt.val());
        }
    }
    ASSERT_EQ(expected.size(), 3);

    std::vector<std::tuple<int, int, Deriv>> actual;
    forEachRow(m, [&](const auto row, const auto& cols)
    {
        forEachEntryInRow(cols, [&](const auto dof, const Deriv& value)
        {
            actual.emplace_back(row, dof, value);
        });
    });
    EXPECT_EQ(actual, expected);

    actual.clear();
    forEachEntry(m, [&](const auto row, const auto dof, const Deriv& value)
    {
        actual.emplace_back(row, dof, value);
    });
    EXPECT_EQ(actual, expected);

    std::vector<std::tuple<int, Deriv>> row1;
    forEachEntryInRow(m, 1, [&](const auto dof, const Deriv& value) { row1.emplace_back(dof, value); });
    EXPECT_EQ(row1, (std::vector<std::tuple<int, Deriv>>{{0, Deriv(-1, 0, 1)}, {7, Deriv(4, 5, 6)}}));

    std::size_t nbInMissingRow = 0;
    forEachEntryInRow(m, 3, [&](auto&&...) { ++nbInMissingRow; });
    EXPECT_EQ(nbInMissingRow, 0);
}

template<class Matrix>
void checkFindRowAndCommonEntries(Matrix& m)
{
    m.resize(4, 8);
    // row 0: cols 1 3 4 6 ; row 2: cols 0 3 5 6 7 ; row 3: col 2
    for (const int c : {1, 3, 4, 6}) m.add(0, c, 1. + c);
    for (const int c : {0, 3, 5, 6, 7}) m.add(2, c, 10. + c);
    m.add(3, 2, 1.);

    const auto row0 = findRow(m, 0);
    const auto row2 = findRow(m, 2);
    const auto row3 = findRow(m, 3);
    ASSERT_TRUE(row0.has_value());
    ASSERT_TRUE(row2.has_value());
    ASSERT_TRUE(row3.has_value());
    EXPECT_FALSE(findRow(m, 1).has_value());
    EXPECT_EQ(row0->size(), 4);
    EXPECT_EQ(row2->size(), 5);

    // the type alias is the type of the views
    static_assert(std::is_same_v<std::remove_cv_t<typename decltype(row0)::value_type>,
                                 sofa::linearalgebra::RowViewOf<Matrix>>);

    std::vector<std::tuple<int, double, double>> common;
    forEachCommonEntry(*row0, *row2, [&](const auto col, const auto& v1, const auto& v2)
    {
        common.emplace_back(static_cast<int>(col), static_cast<double>(v1), static_cast<double>(v2));
    });
    EXPECT_EQ(common, (std::vector<std::tuple<int, double, double>>{{3, 4., 13.}, {6, 7., 16.}}));

    // symmetric
    common.clear();
    forEachCommonEntry(*row2, *row0, [&](const auto col, const auto& v1, const auto& v2)
    {
        common.emplace_back(static_cast<int>(col), static_cast<double>(v1), static_cast<double>(v2));
    });
    EXPECT_EQ(common, (std::vector<std::tuple<int, double, double>>{{3, 13., 4.}, {6, 16., 7.}}));

    // disjoint rows
    std::size_t nb = 0;
    forEachCommonEntry(*row0, *row3, [&](auto&&...) { ++nb; });
    EXPECT_EQ(nb, 0);
}

TEST(SparseMatrixIteration, FindRowAndCommonEntriesSparseMatrix)
{
    sofa::linearalgebra::SparseMatrix<double> m;
    checkFindRowAndCommonEntries(m);
}

TEST(SparseMatrixIteration, FindRowAndCommonEntriesCompressedRowSparseMatrix)
{
    sofa::linearalgebra::CompressedRowSparseMatrix<double> m;
    checkFindRowAndCommonEntries(m);
}

TEST(SparseMatrixIteration, CommonEntriesConstraintMatrix)
{
    using Deriv = sofa::type::Vec3d;
    sofa::linearalgebra::CompressedRowSparseMatrixConstraint<Deriv> m;
    m.writeLine(0).addCol(1, Deriv(1, 0, 0));
    m.writeLine(0).addCol(4, Deriv(0, 1, 0));
    m.writeLine(7).addCol(4, Deriv(0, 2, 0));
    m.writeLine(7).addCol(9, Deriv(0, 0, 3));

    const auto row0 = findRow(m, 0);
    const auto row7 = findRow(m, 7);
    ASSERT_TRUE(row0 && row7);
    EXPECT_FALSE(findRow(m, 3).has_value());

    double dot = 0;
    forEachCommonEntry(*row0, *row7, [&](const auto dof, const Deriv& n1, const Deriv& n2)
    {
        EXPECT_EQ(dof, 4);
        dot += n1 * n2;
    });
    EXPECT_DOUBLE_EQ(dot, 2.);
}

}
