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
#include <sofa/type/Vec.h>
#include <Eigen/Sparse>

namespace sofa::component::linearsystem
{

/**
 * Define how a matrix type is used to store and project the contributions of mapped components.
 *
 * The mapping Jacobian matrices are always stored in the scalar CRS format, whatever the type of the
 * matrix to project.
 *
 * It must be specialized for each supported type of matrix, with the following members:
 * - Real: the scalar type
 * - Storage: the type receiving the contributions. It must derive from BaseMatrix. It is TMatrix
 *   itself if TMatrix derives from BaseMatrix. Otherwise, it is an adapter.
 * - BlockSize: the size of the DoFs of the mechanical states must be a multiple of this value
 * - resetValues, finalize, isStructurallyEmpty: see @MappedMatrix
 * - visitRows, visitColumns: call a function on the scalar index of (at least) the first row
 *   (resp. column) of each non-empty block of rows (resp. columns)
 * - addProjection: compute globalMatrix += J0^T * K * J1, where a null Jacobian is the identity. The
 *   result is added at the provided position in the global matrix. The Jacobians have an entry for
 *   each row (see CompressedRowSparseMatrix::fullRows).
 */
template<class TMatrix>
struct MappedMatrixTraits;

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

    // after compression, rowIndex and colsIndex list every non-empty row and column

    template<class Visitor>
    static void visitRows(const Storage& matrix, const Visitor& visitor)
    {
        for (const auto row : matrix.rowIndex)
        {
            visitor(row * static_cast<sofa::SignedIndex>(BlockSize));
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

}
