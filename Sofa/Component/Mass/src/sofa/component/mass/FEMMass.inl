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
#include <sofa/component/mass/FEMMass.h>
#include <sofa/core/behavior/BaseLocalMassMatrix.h>
#include <sofa/helper/IotaView.h>
#include <sofa/helper/ScopedAdvancedTimer.h>

namespace sofa::component::mass
{

template <class TDataTypes, class TElementType>
FEMMass<TDataTypes, TElementType>::FEMMass()
    : d_lumping(initData(&d_lumping, "lumping","If true, the mass matrix is lumped, meaning the mass matrix is approximated to a diagonal matrix. For linear elements, all the mass values of a line are summed on the diagonal. For quadratic elements, the diagonal is scaled to preserve the total mass"))
    , l_nodalMassDensity(initLink("nodalMassDensity", "Link to nodal mass density"))
{
    this->addUpdateCallback("recomputeMass", {&this->d_lumping},
    [this](const sofa::core::DataTracker& )
    {
        elementFEMMass_init();
        return this->getComponentState();
    }, {});
}


template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::init()
{
    TopologyAccessor::init();

    if (!this->isComponentStateInvalid())
    {
        core::behavior::Mass<TDataTypes>::init();
    }

    if (!this->isComponentStateInvalid())
    {
        validateNodalMassDensity();
    }

    if (!this->isComponentStateInvalid())
    {
        elementFEMMass_init();
    }
}

template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::validateNodalMassDensity()
{
    if (l_nodalMassDensity.empty())
    {
        msg_info() << "Link to a nodal mass density should be set to ensure right behavior. First "
                      "component found in current context will be used.";
        l_nodalMassDensity.set(this->getContext()->template get<NodalMassDensity>());
    }

    if (l_nodalMassDensity == nullptr)
    {
        msg_error() << "No nodal mass density component found at path: " << this->l_nodalMassDensity.getLinkedPath()
                    << ", nor in current context: " << this->getContext()->name << ".";
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    }
}


template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::elementFEMMass_init()
{
    if (!this->l_topology)
        return;

    const auto& elements = FiniteElement::getElementSequence(*this->l_topology);
    sofa::type::vector<ElementMassMatrix> elementMassMatrices;

    //1. compute element mass matrix
    calculateElementMassMatrix(elements, elementMassMatrices);

    // 2. convert element matrices to dof matrices and store them for later use
    initializeGlobalMassMatrix(elements, elementMassMatrices);
}

template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::calculateElementMassMatrix(
    const auto& elements, sofa::type::vector<ElementMassMatrix> &elementMassMatrices)
{
    const auto nbElements = elements.size();
    elementMassMatrices.resize(nbElements);

    sofa::helper::ReadAccessor nodalMassDensityAccessor { l_nodalMassDensity->d_property };
    auto restPositionAccessor = this->mstate->readRestPositions();

    const bool lumping = d_lumping.getValue();

    static constexpr auto quadraturePoints = FiniteElement::template quadraturePoints<QuadratureDegree>();

    SCOPED_TIMER("elementMassMatrix");
    helper::IotaView indices{static_cast<decltype(nbElements)>(0ul), nbElements};
    std::for_each(
        indices.begin(), indices.end(),
        [&](const auto elementId)
        {
            const auto& element = elements[elementId];
            auto& elementMassMatrix = elementMassMatrices[elementId];

            std::array<Real_t<DataTypes>, NumberOfNodesInElement> nodeDensityInElement;
            for (sofa::Size i = 0; i < NumberOfNodesInElement; ++i)
            {
                nodeDensityInElement[i] =
                    l_nodalMassDensity->getNodeProperty(element[i], nodalMassDensityAccessor);
            }

            std::array<Coord_t<DataTypes>, NumberOfNodesInElement> nodeCoordinatesInElement;
            for (sofa::Size i = 0; i < NumberOfNodesInElement; ++i)
            {
                nodeCoordinatesInElement[i] = restPositionAccessor[element[i]];
            }

            for (const auto& [quadraturePoint, weight] : quadraturePoints)
            {
                // gradient of shape functions in the reference element evaluated at the quadrature
                // point
                const sofa::type::Mat<NumberOfNodesInElement, TopologicalDimension, Real_t<DataTypes>>
                    dN_dq_ref = FiniteElement::gradientShapeFunctions(quadraturePoint);

                // jacobian of the mapping from the reference space to the physical space, evaluated
                // at the quadrature point
                sofa::type::Mat<spatial_dimensions, TopologicalDimension, Real_t<DataTypes>>
                    jacobian = FiniteElement::Helper::jacobianFromReferenceToPhysical(
                        nodeCoordinatesInElement, dN_dq_ref);

                const auto detJ = sofa::type::absGeneralizedDeterminant(jacobian);

                // shape functions in the reference element evaluated at the quadrature point
                const auto N = FiniteElement::shapeFunctions(quadraturePoint);

                const auto density =
                    FiniteElement::Helper::evaluateValueInElement(nodeDensityInElement, N);

                const auto NT_N = sofa::type::dyad(N, N);

                elementMassMatrix += (weight * density * detJ) * NT_N;
            }

            if (lumping)
            {
                elementMassMatrix = lumpElementMassMatrix(elementMassMatrix);
            }
        });
}

template <class TDataTypes, class TElementType>
auto FEMMass<TDataTypes, TElementType>::lumpElementMassMatrix(
    const ElementMassMatrix& elementMassMatrix) -> ElementMassMatrix
{
    ElementMassMatrix lumped{};

    if constexpr (FiniteElement::InterpolationOrder == 1)
    {
        for (sofa::Size i = 0; i < NumberOfNodesInElement; ++i)
        {
            for (sofa::Size j = 0; j < NumberOfNodesInElement; ++j)
            {
                lumped(i, i) += elementMassMatrix(i, j);
            }
        }
    }
    else
    {
        Real_t<DataTypes> total = 0;
        Real_t<DataTypes> trace = 0;
        for (sofa::Size i = 0; i < NumberOfNodesInElement; ++i)
        {
            trace += elementMassMatrix(i, i);
            for (sofa::Size j = 0; j < NumberOfNodesInElement; ++j)
            {
                total += elementMassMatrix(i, j);
            }
        }

        // the trace is zero if the element is degenerate, or if the density is zero
        if (trace != 0)
        {
            for (sofa::Size i = 0; i < NumberOfNodesInElement; ++i)
            {
                lumped(i, i) = elementMassMatrix(i, i) * (total / trace);
            }
        }
    }

    return lumped;
}

template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::initializeGlobalMassMatrix(
    const auto& elements, const sofa::type::vector<ElementMassMatrix>& elementMassMatrices)
{
    SCOPED_TIMER("elementMassMatrix");

    const auto nbElements = elements.size();

    m_globalMassMatrix.clear();

    const auto matrixSize = this->mstate->getSize();
    m_globalMassMatrix.resize(matrixSize, matrixSize);

    helper::IotaView indices{static_cast<decltype(nbElements)>(0ul), nbElements};
    std::for_each(indices.begin(), indices.end(),
                  [&](const auto elementId)
                  {
                      const auto& element = elements[elementId];
                      const auto& elementMassMatrix = elementMassMatrices[elementId];

                      for (sofa::Size i = 0; i < NumberOfNodesInElement; ++i)
                      {
                          const auto node_i = element[i];
                          for (sofa::Size j = 0; j < NumberOfNodesInElement; ++j)
                          {
                              const auto node_j = element[j];

                              const auto& value = elementMassMatrix(i, j);
                              constexpr Real_t<DataTypes> tolerance { 1e-12 };
                              if (std::abs(value) > tolerance)
                              {
                                  m_globalMassMatrix.add(node_i, node_j, value);
                              }
                          }
                      }
                  });

    m_globalMassMatrix.compress();
}

template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::addForce(const core::MechanicalParams* mparams,
                                                        sofa::DataVecDeriv_t<DataTypes>& f,
                                                        const sofa::DataVecCoord_t<DataTypes>& x,
                                                        const sofa::DataVecDeriv_t<DataTypes>& v)
{
    SOFA_UNUSED(mparams);
    SOFA_UNUSED(x);
    SOFA_UNUSED(v);

    if (this->isComponentStateInvalid())
        return;

    auto forceAccessor = sofa::helper::getWriteAccessor(f);

    const auto g = getContext()->getGravity();
    Deriv_t<DataTypes> theGravity;
    DataTypes::set( theGravity, g[0], g[1], g[2] );

    for (std::size_t xi = 0; xi < m_globalMassMatrix.rowIndex.size(); ++xi)
    {
        const auto rowId = m_globalMassMatrix.rowIndex[xi];
        typename GlobalMassMatrixType::Range rowRange(m_globalMassMatrix.rowBegin[xi], m_globalMassMatrix.rowBegin[xi + 1]);
        for (typename GlobalMassMatrixType::Index xj = rowRange.begin(); xj < rowRange.end(); ++xj)
        {
            const auto& value = m_globalMassMatrix.colsValue[xj];

            const auto force = value * theGravity;
            forceAccessor[rowId] += force;
        }
    }
}

template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::buildMassMatrix(
    sofa::core::behavior::MassMatrixAccumulator* matrices)
{
    if (this->isComponentStateInvalid())
        return;

    for (std::size_t xi = 0; xi < m_globalMassMatrix.rowIndex.size(); ++xi)
    {
        const auto rowId = m_globalMassMatrix.rowIndex[xi];
        typename GlobalMassMatrixType::Range rowRange(m_globalMassMatrix.rowBegin[xi], m_globalMassMatrix.rowBegin[xi + 1]);
        for (typename GlobalMassMatrixType::Index xj = rowRange.begin(); xj < rowRange.end(); ++xj)
        {
            const auto columnId = m_globalMassMatrix.colsIndex[xj];
            const auto& value = m_globalMassMatrix.colsValue[xj];

            for (typename GlobalMassMatrixType::Index d = 0; d < static_cast<typename GlobalMassMatrixType::Index>(spatial_dimensions); ++d)
            {
                matrices->add(rowId * spatial_dimensions + d, columnId * spatial_dimensions + d, value);
            }
        }
    }
}

template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::addMDx(const core::MechanicalParams* mparams,
                                                      DataVecDeriv_t<DataTypes>& f,
                                                      const DataVecDeriv_t<DataTypes>& dx,
                                                      SReal factor)
{
    SOFA_UNUSED(mparams);

    if (this->isComponentStateInvalid())
        return;

    auto result = sofa::helper::getWriteAccessor(f);
    const auto dxAccessor = sofa::helper::getReadAccessor(dx);

    for (std::size_t xi = 0; xi < m_globalMassMatrix.rowIndex.size(); ++xi)
    {
        const auto rowId = m_globalMassMatrix.rowIndex[xi];
        typename GlobalMassMatrixType::Range rowRange(m_globalMassMatrix.rowBegin[xi], m_globalMassMatrix.rowBegin[xi + 1]);
        for (typename GlobalMassMatrixType::Index xj = rowRange.begin(); xj < rowRange.end(); ++xj)
        {
            const auto columnId = m_globalMassMatrix.colsIndex[xj];
            const auto& value = m_globalMassMatrix.colsValue[xj];

            result[rowId] += (factor * value) * dxAccessor[columnId];
        }
    }
}

template <class TDataTypes, class TElementType>
void FEMMass<TDataTypes, TElementType>::doSolveLinearSystem(const core::MechanicalParams* mparams,
                                                        DataVecDeriv_t<DataTypes>& a,
                                                        const DataVecDeriv_t<DataTypes>& f)
{
    SOFA_UNUSED(mparams);

    if (this->isComponentStateInvalid())
        return;

    if (!d_lumping.getValue())
    {
        msg_error() << "the method 'solveLinearSystem' can't be used with this component as this "
                        "SPARSE mass matrix can't be inversed easily. Enable 'lumping' instead.";
        return;
    }

    auto accAccessor = sofa::helper::getWriteAccessor(a);
    const auto fAccessor = sofa::helper::getReadAccessor(f);

    for (std::size_t xi = 0; xi < m_globalMassMatrix.rowIndex.size(); ++xi)
    {
        const auto rowId = m_globalMassMatrix.rowIndex[xi];
        typename GlobalMassMatrixType::Range rowRange(
            m_globalMassMatrix.rowBegin[xi], m_globalMassMatrix.rowBegin[xi + 1]);

        for (typename GlobalMassMatrixType::Index xj = rowRange.begin(); xj < rowRange.end(); ++xj)
        {
            const auto columnId = m_globalMassMatrix.colsIndex[xj];
            if (columnId == rowId) // diagonal is guaranteed to exist when lumped
            {
                const auto& value = m_globalMassMatrix.colsValue[xj];
                accAccessor[rowId] = fAccessor[rowId] / value;
            }
        }
    }
}

template <class TDataTypes, class TElementType>
SReal FEMMass<TDataTypes, TElementType>::getKineticEnergy(
    const core::MechanicalParams* mparams,
    const DataVecDeriv_t<DataTypes>& v) const
{
    SOFA_UNUSED(mparams);

    if (this->isComponentStateInvalid())
        return 0_sreal;

    SReal kineticEnergy = 0.0;
    auto vAccessor = sofa::helper::getReadAccessor(v);

    for (std::size_t xi = 0; xi < m_globalMassMatrix.rowIndex.size(); ++xi)
    {
        const auto rowId = m_globalMassMatrix.rowIndex[xi];
        typename GlobalMassMatrixType::Range rowRange(m_globalMassMatrix.rowBegin[xi], m_globalMassMatrix.rowBegin[xi + 1]);
        for (typename GlobalMassMatrixType::Index xj = rowRange.begin(); xj < rowRange.end(); ++xj)
        {
            const auto columnId = m_globalMassMatrix.colsIndex[xj];
            const auto& value = m_globalMassMatrix.colsValue[xj];

            kineticEnergy += sofa::type::dot(vAccessor[rowId], vAccessor[columnId] * value);
        }
    }

    return kineticEnergy / 2_sreal;
}

template <class TDataTypes, class TElementType>
SReal FEMMass<TDataTypes, TElementType>::getPotentialEnergy(
    const core::MechanicalParams* mparams,
    const DataVecCoord_t<DataTypes>& x) const
{
    SOFA_UNUSED(mparams);

    if (this->isComponentStateInvalid())
        return 0_sreal;

    SReal potentialEnergy = 0.0;
    auto xAccessor = sofa::helper::getReadAccessor(x);

    const auto g = getContext()->getGravity();
    Deriv_t<DataTypes> theGravity;
    DataTypes::set( theGravity, g[0], g[1], g[2] );

    for (std::size_t xi = 0; xi < m_globalMassMatrix.rowIndex.size(); ++xi)
    {
        const auto rowId = m_globalMassMatrix.rowIndex[xi];
        typename GlobalMassMatrixType::Range rowRange(m_globalMassMatrix.rowBegin[xi], m_globalMassMatrix.rowBegin[xi + 1]);
        for (typename GlobalMassMatrixType::Index xj = rowRange.begin(); xj < rowRange.end(); ++xj)
        {
            const auto& value = m_globalMassMatrix.colsValue[xj];

            potentialEnergy -= sofa::type::dot(xAccessor[rowId], theGravity * value);
        }
    }

    return potentialEnergy;
}

}  // namespace sofa::component::mass
