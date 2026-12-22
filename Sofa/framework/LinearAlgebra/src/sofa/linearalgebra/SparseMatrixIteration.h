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
#pragma once

#include <sofa/linearalgebra/SparseMatrix.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrixGeneric.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>

/**
 * Uniform, read-only traversal of the non-zero entries of row-major sparse matrices.
 *
 * Supported storages:
 *  - SparseMatrix<T> (map of maps)
 *  - any CompressedRowSparseMatrixGeneric<TBlock, TPolicy> and its derived classes, among
 *    which CompressedRowSparseMatrix<Real> (CompressedRowSparseMatrixMechanical) and
 *    CompressedRowSparseMatrixConstraint<Deriv> (the MatrixDeriv of the mechanical states).
 *
 * Only stored rows and entries are visited, in increasing row index, then in increasing
 * column index. For block matrices, indices are block indices and values are blocks
 * (e.g. a dof index and a Deriv for a constraint matrix).
 *
 * Usage:
 * \code
 * forEachRow(J, [&](Index row, const auto& cols)
 * {
 *     forEachEntryInRow(cols, [&](Index col, const auto& value) { ... });
 * });
 * forEachEntryInRow(J, row, [&](Index col, const auto& value) { ... }); // a single row, by index
 * forEachEntry(J, [&](Index row, Index col, const auto& value) { ... });
 *
 * if (const auto cols = findRow(J, row)) { ... *cols ... } // row view, if the row is stored
 * forEachCommonEntry(cols1, cols2, [&](Index col, const auto& v1, const auto& v2) { ... }); // e.g. dot product of two rows
 * \endcode
 *
 * Row views point into the matrix storage: they are invalidated if entries are inserted into
 * or removed from the matrix. Overwriting the value of a stored entry does not invalidate them.
 *
 * \warning As the const iterators of CompressedRowSparseMatrixConstraint, the compressed
 * row matrices are compressed before traversal if their policy has AutoCompress, even
 * though they are taken by const reference.
 */
namespace sofa::linearalgebra
{

/// Read-only view on the stored entries of one row of a SparseMatrix
template<class Line>
class SparseMatrixRowView
{
public:
    explicit SparseMatrixRowView(const Line& line) : m_line(&line) {}

    [[nodiscard]] std::size_t size() const { return m_line->size(); }
    [[nodiscard]] bool empty() const { return m_line->empty(); }
    [[nodiscard]] const Line& line() const { return *m_line; }

private:
    const Line* m_line;
};

/// Read-only view on the stored blocks of one row of a compressed row sparse matrix
template<class Index, class Block>
class CRSRowView
{
public:
    CRSRowView(const Index* cols, const Block* values, std::size_t size)
        : m_cols(cols), m_values(values), m_size(size) {}

    [[nodiscard]] std::size_t size() const { return m_size; }
    [[nodiscard]] bool empty() const { return m_size == 0; }
    [[nodiscard]] const Index* cols() const { return m_cols; }
    [[nodiscard]] const Block* values() const { return m_values; }

private:
    const Index* m_cols;
    const Block* m_values;
    std::size_t m_size;
};

namespace detail
{
template<class TBlock, class TPolicy>
const CompressedRowSparseMatrixGeneric<TBlock, TPolicy>& compressedForReading(
    const CompressedRowSparseMatrixGeneric<TBlock, TPolicy>& m)
{
    if constexpr (TPolicy::AutoCompress)
    {
        // same const violation as CompressedRowSparseMatrixConstraint::begin()
        const_cast<CompressedRowSparseMatrixGeneric<TBlock, TPolicy>&>(m).compress();
    }
    return m;
}

template<class TBlock, class TPolicy>
auto makeCRSRowView(const CompressedRowSparseMatrixGeneric<TBlock, TPolicy>& m, std::size_t rowId)
{
    using ColIndex = typename CompressedRowSparseMatrixGeneric<TBlock, TPolicy>::Index;
    const auto& rowBegin = m.getRowBegin();
    const auto begin = static_cast<std::size_t>(rowBegin[rowId]);
    const auto end = static_cast<std::size_t>(rowBegin[rowId + 1]);
    return CRSRowView<ColIndex, TBlock>(m.getColsIndex().data() + begin, m.getColsValue().data() + begin, end - begin);
}
} // namespace detail

////////////////////////////////////////////////////////////////////////////////
// Entries of a row view
////////////////////////////////////////////////////////////////////////////////

/// Calls f(col, value) for each stored entry of the row
template<class Line, class F>
void forEachEntryInRow(const SparseMatrixRowView<Line>& row, F&& f)
{
    for (const auto& [col, value] : row.line())
    {
        f(col, value);
    }
}

/// Calls f(blockCol, block) for each stored block of the row
template<class Index, class Block, class F>
void forEachEntryInRow(const CRSRowView<Index, Block>& row, F&& f)
{
    const Index* cols = row.cols();
    const Block* values = row.values();
    for (std::size_t i = 0, n = row.size(); i < n; ++i)
    {
        f(cols[i], values[i]);
    }
}

/// Calls f(col, value1, value2) for each column stored in both rows, in increasing column order.
/// Linear in the number of entries of both rows.
template<class Line, class F>
void forEachCommonEntry(const SparseMatrixRowView<Line>& row1, const SparseMatrixRowView<Line>& row2, F&& f)
{
    auto it1 = row1.line().begin();
    auto it2 = row2.line().begin();
    const auto end1 = row1.line().end();
    const auto end2 = row2.line().end();
    while (it1 != end1 && it2 != end2)
    {
        if (it1->first < it2->first)
        {
            ++it1;
        }
        else if (it2->first < it1->first)
        {
            ++it2;
        }
        else
        {
            f(it1->first, it1->second, it2->second);
            ++it1;
            ++it2;
        }
    }
}

/// Calls f(blockCol, block1, block2) for each column of blocks stored in both rows, in increasing column order.
/// Linear in the number of blocks of both rows.
template<class Index, class Block, class F>
void forEachCommonEntry(const CRSRowView<Index, Block>& row1, const CRSRowView<Index, Block>& row2, F&& f)
{
    std::size_t i1 = 0, i2 = 0;
    const std::size_t n1 = row1.size(), n2 = row2.size();
    while (i1 < n1 && i2 < n2)
    {
        const Index c1 = row1.cols()[i1];
        const Index c2 = row2.cols()[i2];
        if (c1 < c2)
        {
            ++i1;
        }
        else if (c2 < c1)
        {
            ++i2;
        }
        else
        {
            f(c1, row1.values()[i1], row2.values()[i2]);
            ++i1;
            ++i2;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// SparseMatrix<T>
////////////////////////////////////////////////////////////////////////////////

/// Calls f(row, rowView) for each stored row. rowView is usable with forEachEntryInRow.
template<class T, class F>
void forEachRow(const SparseMatrix<T>& m, F&& f)
{
    using Line = typename SparseMatrix<T>::Line;
    for (const auto& [row, line] : m)
    {
        f(row, SparseMatrixRowView<Line>(line));
    }
}

/// Returns a view on the given row, or std::nullopt if the row has no stored entry
template<class T>
std::optional<SparseMatrixRowView<typename SparseMatrix<T>::Line>> findRow(
    const SparseMatrix<T>& m, typename SparseMatrix<T>::Index row)
{
    using Line = typename SparseMatrix<T>::Line;
    const Line& line = m[row]; // const access: does not insert the row
    if (line.empty())
    {
        return std::nullopt;
    }
    return SparseMatrixRowView<Line>(line);
}

/// Calls f(col, value) for each stored entry of the given row. Does nothing if the row is not stored.
template<class T, class F>
void forEachEntryInRow(const SparseMatrix<T>& m, typename SparseMatrix<T>::Index row, F&& f)
{
    using Line = typename SparseMatrix<T>::Line;
    forEachEntryInRow(SparseMatrixRowView<Line>(m[row]), std::forward<F>(f));
}

/// Calls f(row, col, value) for each stored entry
template<class T, class F>
void forEachEntry(const SparseMatrix<T>& m, F&& f)
{
    for (const auto& [row, line] : m)
    {
        for (const auto& [col, value] : line)
        {
            f(row, col, value);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// CompressedRowSparseMatrixGeneric<TBlock, TPolicy> and derived classes
////////////////////////////////////////////////////////////////////////////////

/// Calls f(blockRow, rowView) for each stored row of blocks. rowView is usable with forEachEntryInRow.
template<class TBlock, class TPolicy, class F>
void forEachRow(const CompressedRowSparseMatrixGeneric<TBlock, TPolicy>& matrix, F&& f)
{
    const auto& m = detail::compressedForReading(matrix);
    const auto& rowIndex = m.getRowIndex();
    for (std::size_t i = 0, n = rowIndex.size(); i < n; ++i)
    {
        f(rowIndex[i], detail::makeCRSRowView(m, i));
    }
}

/// Returns a view on the given row of blocks, or std::nullopt if the row is not stored
template<class TBlock, class TPolicy>
auto findRow(const CompressedRowSparseMatrixGeneric<TBlock, TPolicy>& matrix,
             typename CompressedRowSparseMatrixGeneric<TBlock, TPolicy>::Index row)
    -> std::optional<decltype(detail::makeCRSRowView(matrix, 0))>
{
    const auto& m = detail::compressedForReading(matrix);
    const auto& rowIndex = m.getRowIndex();
    const auto it = std::lower_bound(rowIndex.begin(), rowIndex.end(), row);
    if (it == rowIndex.end() || *it != row)
    {
        return std::nullopt;
    }
    return detail::makeCRSRowView(m, static_cast<std::size_t>(it - rowIndex.begin()));
}

/// Calls f(blockCol, block) for each stored block of the given row of blocks. Does nothing if the row is not stored.
template<class TBlock, class TPolicy, class F>
void forEachEntryInRow(const CompressedRowSparseMatrixGeneric<TBlock, TPolicy>& matrix,
                       typename CompressedRowSparseMatrixGeneric<TBlock, TPolicy>::Index row, F&& f)
{
    if (const auto cols = findRow(matrix, row))
    {
        forEachEntryInRow(*cols, std::forward<F>(f));
    }
}

/// Calls f(blockRow, blockCol, block) for each stored block
template<class TBlock, class TPolicy, class F>
void forEachEntry(const CompressedRowSparseMatrixGeneric<TBlock, TPolicy>& matrix, F&& f)
{
    // plain loops rather than nested calls to forEachRow and forEachEntryInRow: nested lambdas are
    // not always fully inlined by compilers, which is measurable when f is a small operation
    const auto& m = detail::compressedForReading(matrix);
    const auto& rowIndex = m.getRowIndex();
    for (std::size_t i = 0, n = rowIndex.size(); i < n; ++i)
    {
        const auto row = rowIndex[i];
        const auto view = detail::makeCRSRowView(m, i);
        const auto* cols = view.cols();
        const auto* values = view.values();
        for (std::size_t j = 0, size = view.size(); j < size; ++j)
        {
            f(row, cols[j], values[j]);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////

/// Type of the row views of a matrix, e.g. to store them
template<class Matrix>
using RowViewOf = typename decltype(findRow(std::declval<const Matrix&>(), 0))::value_type;

} // namespace sofa::linearalgebra
