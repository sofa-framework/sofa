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
#include <sofa/component/linearsystem/config.h>
#include <sofa/linearalgebra/BaseMatrix.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sofa/type/Mat.h>
#include <sofa/type/Vec.h>
#include <sofa/type/vector.h>
#include <Eigen/Sparse>
#include <limits>
#include <numeric>

namespace sofa::component::linearsystem
{

/**
 * Define how a matrix type is used to store and project the contributions of mapped components.
 *
 * The mapping Jacobian matrices are always stored in the scalar CRS format, whatever the type of the
 * matrix to project.
 *
 * This default implementation is compatible with any matrix deriving from BaseMatrix: the matrix is
 * converted into a scalar CRS matrix before its projection. It must be specialized for the other
 * types. It can also be specialized to provide a more efficient projection.
 *
 * The members are:
 * - Real: the scalar type
 * - Storage: the type receiving the contributions. It must derive from BaseMatrix. It is TMatrix
 *   itself if TMatrix derives from BaseMatrix. Otherwise, it is an adapter.
 * - BlockSize: the size of the DoFs of the mechanical states must be a multiple of this value
 * - resetValues, finalize, isStructurallyEmpty: see @MappedMatrix
 * - visitRows, visitColumns: call a function on the scalar index of (at least) the first row
 *   (resp. column) of each non-empty block of rows (resp. columns)
 * - visitEntries (optional): call a function on the scalar row, the scalar column and the value of
 *   all the entries. It is required to benefit from @addDenseProjection if the Jacobians are full.
 * - addProjection: compute globalMatrix += J0^T * K * J1, where a null Jacobian is the identity. The
 *   result is added at the provided position in the global matrix. The Jacobians have an entry for
 *   each row (see CompressedRowSparseMatrix::fullRows).
 */
template<class TMatrix>
struct MappedMatrixTraits
{
    static_assert(std::is_base_of_v<linearalgebra::BaseMatrix, TMatrix>,
        "MappedMatrixTraits must be specialized for types which do not derive from BaseMatrix");

    using Real = typename TMatrix::Real;
    using Storage = TMatrix;
    using JacobianMatrix = linearalgebra::CompressedRowSparseMatrix<Real>;

    static constexpr sofa::Size BlockSize = 1;

    static void resetValues(Storage& matrix) { matrix.clear(); }
    static void finalize(Storage& matrix) { matrix.compress(); }

    /// Return true if there is no entry in the structure of the matrix. For the dense matrices, it
    /// is not possible to know if a contribution has been added.
    static bool isStructurallyEmpty(const Storage& matrix)
    {
        if (matrix.rowSize() == 0 || matrix.colSize() == 0)
        {
            return true;
        }
        for (auto [rowIt, rowEnd] = matrix.bRowsRange(); rowIt != rowEnd; ++rowIt)
        {
            if (const auto [colIt, colEnd] = rowIt.range(); colIt != colEnd)
            {
                return false;
            }
        }
        return true;
    }

    template<class Visitor>
    static void visitRows(const Storage& matrix, const Visitor& visitor)
    {
        visitEntries(matrix, [&visitor](const auto row, const auto, const auto) { visitor(row); });
    }

    template<class Visitor>
    static void visitColumns(const Storage& matrix, const Visitor& visitor)
    {
        visitEntries(matrix, [&visitor](const auto, const auto col, const auto) { visitor(col); });
    }

    static void addProjection(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix)
    {
        JacobianMatrix crs;
        crs.resize(K.rowSize(), K.colSize());
        visitEntries(K, [&crs](const auto row, const auto col, const auto value) { crs.add(row, col, value); });
        crs.compress();

        MappedMatrixTraits<JacobianMatrix>::addProjection(crs, J0, J1, globalMatrix, positionInGlobalMatrix);
    }

    /// Call a function on all the entries present in the structure of the matrix
    template<class Visitor>
    static void visitEntries(const linearalgebra::BaseMatrix& matrix, const Visitor& visitor)
    {
        const auto nbRowsInBlock = matrix.getBlockRows();
        const auto nbColsInBlock = matrix.getBlockCols();
        for (auto [rowIt, rowEnd] = matrix.bRowsRange(); rowIt != rowEnd; ++rowIt)
        {
            for (auto [colIt, colEnd] = rowIt.range(); colIt != colEnd; ++colIt)
            {
                const auto& block = colIt.bloc();
                for (sofa::SignedIndex i = 0; i < nbRowsInBlock; ++i)
                {
                    for (sofa::SignedIndex j = 0; j < nbColsInBlock; ++j)
                    {
                        visitor(block.getRow() * nbRowsInBlock + i, block.getCol() * nbColsInBlock + j, block.element(i, j));
                    }
                }
            }
        }
    }
};

/// Map a CRS matrix as an Eigen matrix. All the rows must have an entry in the CRS matrix.
template<class Real>
Eigen::Map<Eigen::SparseMatrix<Real, Eigen::RowMajor> > makeEigenMap(
    const linearalgebra::CompressedRowSparseMatrix<Real>& matrix)
{
    static_assert(std::is_floating_point_v<Real>, "Only scalar matrices are compatible with Eigen");
    using EigenMap = Eigen::Map<Eigen::SparseMatrix<Real, Eigen::RowMajor> >;
    return EigenMap(
            static_cast<typename EigenMap::Index>(matrix.rows()),
            static_cast<typename EigenMap::Index>(matrix.cols()),
            static_cast<typename EigenMap::Index>(matrix.getColsValue().size()),
            (typename EigenMap::StorageIndex*)matrix.rowBegin.data(),
            (typename EigenMap::StorageIndex*)matrix.colsIndex.data(),
            (typename EigenMap::Scalar*)matrix.colsValue.data());
}

/// Add an Eigen matrix into the global matrix, at the provided position
template<class Real>
void addToGlobalMatrix(linearalgebra::BaseMatrix& globalMatrix,
    const Eigen::SparseMatrix<Real, Eigen::RowMajor>& matrix, const type::Vec2u& positionInGlobalMatrix)
{
    for (int k = 0; k < matrix.outerSize(); ++k)
    {
        for (typename Eigen::SparseMatrix<Real, Eigen::RowMajor>::InnerIterator it(matrix, k); it; ++it)
        {
            globalMatrix.add(it.row() + positionInGlobalMatrix[0], it.col() + positionInGlobalMatrix[1], it.value());
        }
    }
}

/// Operations common to all the types of blocks in a CRS matrix
template<class TBlock>
struct CompressedMappedMatrixTraits
{
    using Storage = linearalgebra::CompressedRowSparseMatrix<TBlock>;
    using Real = typename Storage::Real;
    using JacobianMatrix = linearalgebra::CompressedRowSparseMatrix<Real>;

    static_assert(Storage::NL == Storage::NC, "Only square blocks are supported");
    static constexpr sofa::Size BlockSize = Storage::NL;

    static void resetValues(Storage& matrix)
    {
        for (auto& block : matrix.colsValue)
        {
            Storage::traits::clear(block);
        }
    }

    static void finalize(Storage& matrix) { matrix.compress(); }

    static bool isStructurallyEmpty(const Storage& matrix)
    {
        return matrix.colsValue.empty() && matrix.btemp.empty();
    }

    // After compression, rowIndex and colsIndex list every non-empty row and column. But rowIndex
    // also lists the empty rows once the matrix has been projected (see
    // CompressedRowSparseMatrix::fullRows). They are skipped: the visited rows must depend only on the
    // contributions.

    template<class Visitor>
    static void visitRows(const Storage& matrix, const Visitor& visitor)
    {
        for (std::size_t rowId = 0; rowId < matrix.rowIndex.size(); ++rowId)
        {
            if (matrix.rowBegin[rowId] != matrix.rowBegin[rowId + 1])
            {
                visitor(matrix.rowIndex[rowId] * static_cast<sofa::SignedIndex>(BlockSize));
            }
        }
    }

    template<class Visitor>
    static void visitColumns(const Storage& matrix, const Visitor& visitor)
    {
        for (const auto col : matrix.colsIndex)
        {
            visitor(col * static_cast<sofa::SignedIndex>(BlockSize));
        }
    }

    template<class Visitor>
    static void visitEntries(const Storage& matrix, const Visitor& visitor)
    {
        constexpr auto N = static_cast<sofa::SignedIndex>(BlockSize);
        for (std::size_t rowId = 0; rowId < matrix.rowIndex.size(); ++rowId)
        {
            const sofa::SignedIndex row = matrix.rowIndex[rowId] * N;
            for (auto id = matrix.rowBegin[rowId]; id < matrix.rowBegin[rowId + 1]; ++id)
            {
                const sofa::SignedIndex col = matrix.colsIndex[id] * N;
                for (sofa::SignedIndex i = 0; i < N; ++i)
                {
                    for (sofa::SignedIndex j = 0; j < N; ++j)
                    {
                        visitor(row + i, col + j, Storage::traits::v(matrix.colsValue[id], i, j));
                    }
                }
            }
        }
    }
};

/// Scalar CRS matrix. The product is computed by Eigen.
template<class TReal> requires std::is_floating_point_v<TReal>
struct MappedMatrixTraits<linearalgebra::CompressedRowSparseMatrix<TReal> >
    : CompressedMappedMatrixTraits<TReal>
{
    using Base = CompressedMappedMatrixTraits<TReal>;
    using typename Base::Storage;
    using typename Base::JacobianMatrix;

    /**
     * @remark Eigen manages the matrix operations better than CompressedRowSparseMatrix. In terms of performances, it is
     * preferable to go with Eigen.
     */
    static void addProjection(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix)
    {
        K.fullRows();
        const auto KMap = makeEigenMap(K);

        Eigen::SparseMatrix<TReal, Eigen::RowMajor> JT_K_J;
        if (J0 && J1)
        {
            const auto JMap0 = makeEigenMap(*J0);
            const auto JMap1 = makeEigenMap(*J1);
            JT_K_J = JMap0.transpose() * (KMap * JMap1);
        }
        else if (J0)
        {
            const auto JMap0 = makeEigenMap(*J0);
            JT_K_J = JMap0.transpose() * KMap;
        }
        else if (J1)
        {
            const auto JMap1 = makeEigenMap(*J1);
            JT_K_J = KMap * JMap1;
        }
        else
        {
            JT_K_J = KMap;
        }

        addToGlobalMatrix(globalMatrix, JT_K_J, positionInGlobalMatrix);
    }
};

/**
 * CRS matrix with square blocks.
 *
 * The Jacobian matrices are scalar: the product benefits from the zeros in their blocks (they are
 * often diagonal), and the size of the DoFs of the parent states does not need to be a multiple of
 * the size of the blocks.
 */
template<sofa::Size N, class TReal>
struct MappedMatrixTraits<linearalgebra::CompressedRowSparseMatrix<type::Mat<N, N, TReal> > >
    : CompressedMappedMatrixTraits<type::Mat<N, N, TReal> >
{
    using Base = CompressedMappedMatrixTraits<type::Mat<N, N, TReal> >;
    using typename Base::Storage;
    using typename Base::JacobianMatrix;
    using Index = sofa::SignedIndex;

    static void addProjection(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix)
    {
        const std::size_t nbBlockRows = K.rowIndex.size();
        const Index nbCols = J1 ? J1->colSize() : K.colSize();

        // KJ = K * J1. A row of KJ gathers N scalar rows, but the columns are scalar.
        // The rows are the ones listed in K.rowIndex.
        sofa::type::vector<std::size_t> rowBegin;
        sofa::type::vector<Index> cols;
        sofa::type::vector<type::Vec<N, TReal> > values;
        rowBegin.reserve(nbBlockRows + 1);

        // For each column, location of its last insertion
        constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
        sofa::type::vector<std::size_t> location;
        location.resize(nbCols, none);

        const auto addToRow = [&](const Index col, const type::Vec<N, TReal>& value)
        {
            auto& id = location[col];
            if (id == none || id < rowBegin.back())
            {
                id = cols.size();
                cols.push_back(col);
                values.push_back(value);
            }
            else
            {
                values[id] += value;
            }
        };

        for (std::size_t rowId = 0; rowId < nbBlockRows; ++rowId)
        {
            rowBegin.push_back(cols.size());
            for (Index blockId = K.rowBegin[rowId]; blockId < Index(K.rowBegin[rowId + 1]); ++blockId)
            {
                const auto& block = K.colsValue[blockId];
                for (sofa::Size c = 0; c < N; ++c)
                {
                    const Index scalarCol = K.colsIndex[blockId] * Index(N) + Index(c);
                    const type::Vec<N, TReal> blockCol = block.col(c);
                    if (J1)
                    {
                        for (Index e = J1->rowBegin[scalarCol]; e < Index(J1->rowBegin[scalarCol + 1]); ++e)
                        {
                            addToRow(J1->colsIndex[e], blockCol * J1->colsValue[e]);
                        }
                    }
                    else
                    {
                        addToRow(scalarCol, blockCol);
                    }
                }
            }
        }
        rowBegin.push_back(cols.size());

        if (!J0)
        {
            for (std::size_t rowId = 0; rowId < nbBlockRows; ++rowId)
            {
                const Index row = K.rowIndex[rowId] * Index(N) + positionInGlobalMatrix[0];
                for (sofa::Size r = 0; r < N; ++r)
                {
                    for (std::size_t e = rowBegin[rowId]; e < rowBegin[rowId + 1]; ++e)
                    {
                        globalMatrix.add(row + r, cols[e] + positionInGlobalMatrix[1], values[e][r]);
                    }
                }
            }
            return;
        }

        // Transpose J0, restricted to the non-empty rows of K
        struct TransposedEntry { std::size_t rowId; sofa::Size r; TReal value; };
        sofa::type::vector<std::size_t> transposedBegin;
        transposedBegin.resize(J0->colSize() + 1, 0);
        const auto visitJ0 = [&](const auto& visitor)
        {
            for (std::size_t rowId = 0; rowId < nbBlockRows; ++rowId)
            {
                for (sofa::Size r = 0; r < N; ++r)
                {
                    const Index row = K.rowIndex[rowId] * Index(N) + Index(r);
                    for (Index e = J0->rowBegin[row]; e < Index(J0->rowBegin[row + 1]); ++e)
                    {
                        visitor(J0->colsIndex[e], TransposedEntry{rowId, r, J0->colsValue[e]});
                    }
                }
            }
        };
        visitJ0([&](const Index col, const TransposedEntry&) { ++transposedBegin[col + 1]; });
        std::partial_sum(transposedBegin.begin(), transposedBegin.end(), transposedBegin.begin());
        std::vector<TransposedEntry> transposed(transposedBegin.back());
        auto insertion = transposedBegin;
        visitJ0([&](const Index col, const TransposedEntry& entry) { transposed[insertion[col]++] = entry; });

        // J0^T * KJ, row by row
        std::fill(location.begin(), location.end(), none);
        sofa::type::vector<Index> resultCols;
        sofa::type::vector<TReal> resultValues;
        std::size_t firstId = 0; // unique id of the first entry of the current row
        for (Index row = 0; row < Index(J0->colSize()); ++row)
        {
            resultCols.clear();
            resultValues.clear();
            for (std::size_t t = transposedBegin[row]; t < transposedBegin[row + 1]; ++t)
            {
                const auto& entry = transposed[t];
                for (std::size_t e = rowBegin[entry.rowId]; e < rowBegin[entry.rowId + 1]; ++e)
                {
                    const TReal value = entry.value * values[e][entry.r];
                    auto& id = location[cols[e]];
                    if (id == none || id < firstId)
                    {
                        id = firstId + resultCols.size();
                        resultCols.push_back(cols[e]);
                        resultValues.push_back(value);
                    }
                    else
                    {
                        resultValues[id - firstId] += value;
                    }
                }
            }
            for (std::size_t e = 0; e < resultCols.size(); ++e)
            {
                globalMatrix.add(row + positionInGlobalMatrix[0], resultCols[e] + positionInGlobalMatrix[1], resultValues[e]);
            }
            firstId += resultCols.size();
        }
    }
};

}
