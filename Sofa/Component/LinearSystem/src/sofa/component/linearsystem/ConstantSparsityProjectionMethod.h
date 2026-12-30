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
#include <sofa/component/linearsystem/MatrixProjectionMethod.h>
#include <sofa/simulation/ParallelSparseMatrixProduct.h>
#include <array>

namespace sofa::component::linearsystem
{

/**
 * Matrix projection method computing the matrix projection taking advantage of the constant sparsity pattern
 *
 * The first projection records the positions of the values to multiply together. The next ones reuse them as long as the
 * sparsity patterns of the matrix to project and of the Jacobian matrices do not change. Otherwise, they are recorded
 * again, which is slower than a regular matrix product. @MatrixProjectionMethod is therefore more appropriate if the
 * sparsity patterns change often, or if the mapped state has several top most parents: the matrix is projected on each
 * pair of parents, and the sparsity patterns of their Jacobian matrices are different.
 */
template<class TMatrix>
class ConstantSparsityProjectionMethod : public MatrixProjectionMethod<TMatrix>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(ConstantSparsityProjectionMethod, TMatrix), SOFA_TEMPLATE(MatrixProjectionMethod, TMatrix));
    using PairMechanicalStates = typename Inherit1::PairMechanicalStates;
    using Storage = typename Inherit1::Storage;
    using JacobianMatrix = typename Inherit1::JacobianMatrix;
    using Block = typename TMatrix::Block;

    static_assert(std::is_floating_point_v<Block>, "The product with a constant sparsity pattern only supports scalar matrices");

    ConstantSparsityProjectionMethod();
    ~ConstantSparsityProjectionMethod() override;

    Data<bool> d_parallelProduct; ///< Compute the matrix product in parallel

    void init() override;
    void reinit() override;

protected:
    void addProjection(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix) override;

    using K_Type = Eigen::Map<Eigen::SparseMatrix<Block, Eigen::RowMajor> >;
    using J_Type = Eigen::Map<Eigen::SparseMatrix<Block, Eigen::RowMajor> >;
    using KJ_Type = Eigen::SparseMatrix<Block, Eigen::ColMajor>;
    using JT_Type = const Eigen::Transpose<const Eigen::Map<Eigen::SparseMatrix<Block, Eigen::RowMajor> > >;
    using JTKJ_Type = Eigen::SparseMatrix<Block, Eigen::RowMajor>;

    std::unique_ptr<linearalgebra::SparseMatrixProduct< K_Type, J_Type, KJ_Type> > m_matrixProductKJ;
    std::unique_ptr<linearalgebra::SparseMatrixProduct< JT_Type, KJ_Type, JTKJ_Type> > m_matrixProductJTKJ;

    /// Invalidate the products if they have been recorded for other sparsity patterns
    void invalidateProductsIfPatternChanged(const Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1);

    struct SparsityPattern
    {
        typename JacobianMatrix::VecIndex rowBegin;
        typename JacobianMatrix::VecIndex colsIndex;
    };

    /// Sparsity patterns of K, J0 and J1 for which the products have been recorded
    std::array<SparsityPattern, 3> m_sparsityPatterns;
};

#if !defined(SOFA_COMPONENT_LINEARSYSTEM_CONSTANTSPARSITYPROJECTIONMETHOD_CPP)
extern template class SOFA_COMPONENT_LINEARSYSTEM_API ConstantSparsityProjectionMethod<sofa::linearalgebra::CompressedRowSparseMatrix<SReal> >;
#endif

}

