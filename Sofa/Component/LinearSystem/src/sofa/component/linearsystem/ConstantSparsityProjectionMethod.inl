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
#include <sofa/component/linearsystem/ConstantSparsityProjectionMethod.h>
#include <sofa/component/linearsystem/MatrixProjectionMethod.inl>

#include <Eigen/Sparse>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/simulation/task/MainTaskSchedulerFactory.h>
#include <sofa/simulation/ParallelSparseMatrixProduct.h>

namespace sofa::component::linearsystem
{

template <class TMatrix>
ConstantSparsityProjectionMethod<TMatrix>::ConstantSparsityProjectionMethod()
    : d_parallelProduct(initData(&d_parallelProduct, true, "parallelProduct", "Compute the matrix product in parallel"))
{}

template <class TMatrix>
ConstantSparsityProjectionMethod<TMatrix>::
~ConstantSparsityProjectionMethod() = default;

template <class TMatrix>
void ConstantSparsityProjectionMethod<TMatrix>::init()
{
    Inherit1::init();

    if (d_parallelProduct.getValue())
    {
        auto* taskScheduler = simulation::MainTaskSchedulerFactory::createInRegistry();
        taskScheduler->init();

        auto* matrixPrductKJ = new sofa::simulation::ParallelSparseMatrixProduct<
            K_Type, J_Type, KJ_Type>();

        m_matrixProductKJ = std::unique_ptr<sofa::simulation::ParallelSparseMatrixProduct<
            K_Type, J_Type, KJ_Type>>(matrixPrductKJ);

        matrixPrductKJ->taskScheduler = taskScheduler;


        auto* matrixPrductJTKJ = new sofa::simulation::ParallelSparseMatrixProduct<
            JT_Type, KJ_Type, JTKJ_Type>();

        m_matrixProductJTKJ = std::unique_ptr<sofa::simulation::ParallelSparseMatrixProduct<
            JT_Type, KJ_Type, JTKJ_Type>>(matrixPrductJTKJ);

        matrixPrductJTKJ->taskScheduler = taskScheduler;
    }
    else
    {
        m_matrixProductKJ = std::make_unique<sofa::linearalgebra::SparseMatrixProduct<
            K_Type, J_Type, KJ_Type>>();

        m_matrixProductJTKJ = std::make_unique<sofa::linearalgebra::SparseMatrixProduct<
            JT_Type, KJ_Type, JTKJ_Type>>();
    }
}

template <class TMatrix>
void ConstantSparsityProjectionMethod<TMatrix>::reinit()
{
    Inherit1::reinit();

    //cached products are invalidated
    m_matrixProductKJ->invalidateIntersection();
    m_matrixProductJTKJ->invalidateIntersection();
    m_sparsityPatterns = {};
}

template <class TMatrix>
void ConstantSparsityProjectionMethod<TMatrix>::invalidateProductsIfPatternChanged(
    const Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1)
{
    const bool isFirstProjection = m_sparsityPatterns[0].rowBegin.empty();
    bool hasPatternChanged = false;

    const std::array<const JacobianMatrix*, 3> matrices { &K, J0, J1 };
    for (std::size_t i = 0; i < matrices.size(); ++i)
    {
        const auto* matrix = matrices[i];
        auto& pattern = m_sparsityPatterns[i];
        if (matrix && (matrix->rowBegin != pattern.rowBegin || matrix->colsIndex != pattern.colsIndex))
        {
            pattern.rowBegin = matrix->rowBegin;
            pattern.colsIndex = matrix->colsIndex;
            hasPatternChanged = true;
        }
    }

    if (hasPatternChanged)
    {
        msg_info_when(!isFirstProjection) << "The sparsity pattern of the matrix to project or of a Jacobian "
            "matrix changed: the matrix products are recorded again";

        m_matrixProductKJ->invalidateIntersection();
        m_matrixProductJTKJ->invalidateIntersection();
    }
}

template <class TMatrix>
void ConstantSparsityProjectionMethod<TMatrix>::addProjection(Storage& K,
    const JacobianMatrix* J0, const JacobianMatrix* J1, linearalgebra::BaseMatrix& globalMatrix,
    const type::Vec2u& positionInGlobalMatrix)
{
    if (this->addProjectionIfDense(K, J0, J1, globalMatrix, positionInGlobalMatrix))
    {
        return;
    }

    K.fullRows();
    const K_Type KMap = makeEigenMap(K);

    invalidateProductsIfPatternChanged(K, J0, J1);

    JTKJ_Type JT_K_J;
    if (J0 && J1)
    {
        const auto JMap0 = makeEigenMap(*J0);
        const auto JMap1 = makeEigenMap(*J1);

        m_matrixProductKJ->m_lhs = &KMap;
        m_matrixProductKJ->m_rhs = &JMap1;
        m_matrixProductKJ->computeProduct();

        const JT_Type JMap0T = JMap0.transpose();
        m_matrixProductJTKJ->m_lhs = &JMap0T;
        m_matrixProductJTKJ->m_rhs = &m_matrixProductKJ->getProductResult();
        m_matrixProductJTKJ->computeProduct();

        JT_K_J = m_matrixProductJTKJ->getProductResult();
    }
    else if (J0 && !J1)
    {
        const auto JMap0 = makeEigenMap(*J0);
        JT_K_J = JMap0.transpose() * KMap;
    }
    else if (!J0 && J1)
    {
        const auto JMap1 = makeEigenMap(*J1);

        m_matrixProductKJ->m_lhs = &KMap;
        m_matrixProductKJ->m_rhs = &JMap1;

        m_matrixProductKJ->computeProduct();

        JT_K_J = m_matrixProductKJ->getProductResult();
    }
    else
    {
        JT_K_J = KMap;
    }

    addToGlobalMatrix(globalMatrix, JT_K_J, positionInGlobalMatrix);
}


}
