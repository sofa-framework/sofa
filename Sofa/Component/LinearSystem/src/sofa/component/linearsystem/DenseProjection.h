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
 * Compute globalMatrix += J0^T * K * J1, where J0 and J1 are mostly dense.
 *
 * Whatever the type of K, the products are computed on dense matrices restricted to the rows and
 * columns present in K. It is compatible with all the types of matrix for which
 * @MappedMatrixTraits provides visitEntries.
 */
template<class Traits>
void addDenseProjection(const typename Traits::Storage& K,
    const typename Traits::JacobianMatrix& J0, const typename Traits::JacobianMatrix& J1,
    linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix)
{
    using Real = typename Traits::Real;
    using JacobianMatrix = typename Traits::JacobianMatrix;
    using DenseMatrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    // Rows of a Jacobian matrix involved in the product, stored contiguously
    struct CompactJacobian
    {
        sofa::type::vector<Eigen::Index> compactRow;
        DenseMatrix values;

        explicit CompactJacobian(const std::size_t nbRows) { compactRow.resize(nbRows, -1); }

        void gather(const JacobianMatrix& J)
        {
            Eigen::Index nbRows = 0;
            for (auto& row : compactRow)
            {
                if (row >= 0)
                {
                    row = nbRows++;
                }
            }
            values.setZero(nbRows, J.colSize());
            for (std::size_t row = 0; row < compactRow.size(); ++row)
            {
                if (compactRow[row] >= 0)
                {
                    for (auto e = J.rowBegin[row]; e < J.rowBegin[row + 1]; ++e)
                    {
                        values(compactRow[row], J.colsIndex[e]) = J.colsValue[e];
                    }
                }
            }
        }
    };

    CompactJacobian compact0(K.rowSize());
    CompactJacobian compact1(K.colSize());
    Traits::visitEntries(K, [&](const auto row, const auto col, const auto)
    {
        compact0.compactRow[row] = 0;
        compact1.compactRow[col] = 0;
    });
    compact0.gather(J0);
    compact1.gather(J1);

    DenseMatrix KJ;
    KJ.setZero(compact0.values.rows(), compact1.values.cols());
    Traits::visitEntries(K, [&](const auto row, const auto col, const auto value)
    {
        KJ.row(compact0.compactRow[row]).noalias() += static_cast<Real>(value) * compact1.values.row(compact1.compactRow[col]);
    });

    const DenseMatrix JT_K_J = compact0.values.transpose() * KJ;

    for (Eigen::Index i = 0; i < JT_K_J.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < JT_K_J.cols(); ++j)
        {
            globalMatrix.add(i + positionInGlobalMatrix[0], j + positionInGlobalMatrix[1], JT_K_J(i, j));
        }
    }
}

}
