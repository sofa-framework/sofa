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
#include <sofa/component/linearsystem/MappedMatrixTraits.h>
#include <sofa/type/vector.h>
#include <Eigen/Dense>

namespace sofa::component::linearsystem
{

/**
 * Return true if most of the coefficients of the non-empty rows are present in the matrix.
 *
 * A Jacobian matrix is usually sparse, but it can be full. For example, it is the case in model
 * order reduction, where each mapped DoF depends on all the modes.
 */
template<class Real>
bool isMostlyDense(const linearalgebra::CompressedRowSparseMatrix<Real>& J)
{
    std::size_t nbNonEmptyRows = 0;
    for (std::size_t i = 0; i + 1 < J.rowBegin.size(); ++i)
    {
        nbNonEmptyRows += J.rowBegin[i + 1] > J.rowBegin[i];
    }
    return 2 * J.colsValue.size() > nbNonEmptyRows * static_cast<std::size_t>(J.colSize());
}

/**
 * Dense copy of the non-empty rows of a Jacobian matrix.
 *
 * The non-empty rows are the DoFs involved in the matrix to project. In a hyper-reduction, they are
 * the nodes of the selected elements.
 */
template<class Real>
struct CompactJacobian
{
    using DenseMatrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    /// For each row of the Jacobian matrix: its row in values, or -1 if it is empty
    sofa::type::vector<Eigen::Index> compactRow;
    DenseMatrix values;

    explicit CompactJacobian(const linearalgebra::CompressedRowSparseMatrix<Real>& J)
    {
        compactRow.resize(J.rowSize(), -1);
        Eigen::Index nbRows = 0;
        for (std::size_t i = 0; i < J.rowIndex.size(); ++i)
        {
            if (J.rowBegin[i + 1] > J.rowBegin[i])
            {
                compactRow[J.rowIndex[i]] = nbRows++;
            }
        }

        values.setZero(nbRows, J.colSize());
        for (std::size_t i = 0; i < J.rowIndex.size(); ++i)
        {
            for (auto e = J.rowBegin[i]; e < J.rowBegin[i + 1]; ++e)
            {
                values(compactRow[J.rowIndex[i]], J.colsIndex[e]) = J.colsValue[e];
            }
        }
    }
};

/**
 * Compute globalMatrix += J0^T * K * J1, where J0 and J1 are mostly dense.
 *
 * It is compatible with all the types of matrix for which @MappedMatrixTraits provides visitEntries.
 */
template<class Traits>
void addDenseProjection(const typename Traits::Storage& K,
    const CompactJacobian<typename Traits::Real>& J0, const CompactJacobian<typename Traits::Real>& J1,
    linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix)
{
    using Real = typename Traits::Real;
    using DenseMatrix = typename CompactJacobian<Real>::DenseMatrix;

    DenseMatrix KJ;
    KJ.setZero(J0.values.rows(), J1.values.cols());
    Traits::visitEntries(K, [&](const auto row, const auto col, const auto value)
    {
        const auto compactRow = J0.compactRow[row];
        const auto compactCol = J1.compactRow[col];
        if (compactRow >= 0 && compactCol >= 0)
        {
            KJ.row(compactRow).noalias() += static_cast<Real>(value) * J1.values.row(compactCol);
        }
    });

    const DenseMatrix JT_K_J = J0.values.transpose() * KJ;

    for (Eigen::Index i = 0; i < JT_K_J.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < JT_K_J.cols(); ++j)
        {
            globalMatrix.add(i + positionInGlobalMatrix[0], j + positionInGlobalMatrix[1], JT_K_J(i, j));
        }
    }
}

}
