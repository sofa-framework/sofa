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
#include <sofa/linearalgebra/config.h>

#include <sofa/linearalgebra/CompressedRowSparseMatrixMechanical.h>
#include <sofa/linearalgebra/SparseMatrix.h>
#include <sofa/linearalgebra/SparseMatrixIteration.h>

#include <type_traits>

namespace sofa::linearalgebra
{

/**
 * Policy for a constraint Jacobian matrix J, assembled in the global system.
 *
 * Compared to CRSMechanicalPolicy:
 *  - J is rectangular
 *  - J is filled row by row, in increasing column order: entries are directly appended to the
 *    compressed storage. The entries added in another order (e.g. from the second mechanical
 *    state) are still supported: they are merged when the matrix is compressed.
 *  - The sparsity pattern changes at each time step (contacts): clearing the matrix removes the
 *    entries instead of setting them to zero. The allocated memory is reused.
 *  - A row is stored only if an entry has been added in it. It allows to identify the
 *    constraints which do not apply on the system.
 */
class CRSConstraintJacobianPolicy : public CRSDefaultPolicy
{
public:
    static constexpr bool IsAlwaysSquare = false;
    static constexpr bool IsAlwaysSymmetric = false;
    static constexpr bool AutoSize = false;
    static constexpr bool AutoCompress = true;
    static constexpr bool CompressZeros = false;
    static constexpr bool ClearByZeros = false;
    static constexpr bool OrderedInsertion = true;

    static constexpr int matrixType = 3;
};

/// Scalar CSR matrix, compatible with the BaseMatrix API, storing a constraint Jacobian
template<class TReal>
using ConstraintJacobianMatrix = CompressedRowSparseMatrixMechanical<TReal, CRSConstraintJacobianPolicy>;

/**
 * Calls f(j) where j is J in its concrete type, if this type is one of the sparse matrices used to
 * store a constraint Jacobian: ConstraintJacobianMatrix or SparseMatrix, in simple or double
 * precision. The functions from SparseMatrixIteration.h can be used on j.
 *
 * @return false if J is of another type. In that case, f is not called.
 */
template<class F>
bool visitConstraintJacobian(const BaseMatrix* J, F&& f)
{
    const auto tryType = [J, &f]<class TMatrix>(std::type_identity<TMatrix>)
    {
        if (const auto* j = dynamic_cast<const TMatrix*>(J))
        {
            f(*j);
            return true;
        }
        return false;
    };

    return tryType(std::type_identity<ConstraintJacobianMatrix<double>>{})
        || tryType(std::type_identity<ConstraintJacobianMatrix<float>>{})
        || tryType(std::type_identity<SparseMatrix<double>>{})
        || tryType(std::type_identity<SparseMatrix<float>>{});
}

#if !defined(SOFA_LINEARALGEBRA_CONSTRAINTJACOBIANMATRIX_CPP)
extern template class SOFA_LINEARALGEBRA_API CompressedRowSparseMatrixMechanical<float, CRSConstraintJacobianPolicy>;
extern template class SOFA_LINEARALGEBRA_API CompressedRowSparseMatrixMechanical<double, CRSConstraintJacobianPolicy>;
#endif

} // namespace sofa::linearalgebra
