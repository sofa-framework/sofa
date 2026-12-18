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
#include <sofa/component/solidmechanics/fem/elastic/LinearSmallStrainFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/BaseElementLinearFEMForceField.inl>
#include <sofa/component/solidmechanics/fem/elastic/FEMForceField.inl>

namespace sofa::component::solidmechanics::fem::elastic
{

template <class DataTypes, class ElementType>
void LinearSmallStrainFEMForceField<DataTypes, ElementType>::init()
{
    BaseElementLinearFEMForceField<DataTypes, ElementType>::init();
    FEMForceField<DataTypes, DataTypes, ElementType>::init();

    if (!this->isComponentStateInvalid())
    {
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
    }
}


template <class DataTypes, class ElementType>
void LinearSmallStrainFEMForceField<DataTypes, ElementType>::computeElementsForces(
    const sofa::simulation::Range<std::size_t>& range,
    const sofa::core::MechanicalParams* mparams,
    sofa::type::vector<ElementGradient>& elementForces,
    const sofa::VecCoord_t<DataTypes>& nodePositions)
{
    SOFA_UNUSED(mparams);
    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    auto restPositionAccessor = this->mstate->readRestPositions();
    auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);

    for (std::size_t elementId = range.start; elementId < range.end; ++elementId)
    {
        const auto& stiffnessMatrix = elementStiffness[elementId];

        const auto displacement = this->computeElementDisplacement(
            elements[elementId], nodePositions, restPositionAccessor.ref());

        elementForces[elementId] = stiffnessMatrix * displacement;
    }
}

template <class DataTypes, class ElementType>
void LinearSmallStrainFEMForceField<DataTypes, ElementType>::computeElementsForcesDeriv(
    const sofa::simulation::Range<std::size_t>& range,
    const sofa::core::MechanicalParams* mparams,
    sofa::type::vector<ElementGradient>& elementForcesDeriv,
    const sofa::VecDeriv_t<DataTypes>& nodeDx)
{
    SOFA_UNUSED(mparams);
    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);

    for (std::size_t elementId = range.start; elementId < range.end; ++elementId)
    {
        const auto& element = elements[elementId];
        const auto& stiffnessMatrix = elementStiffness[elementId];

        const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement> elementNodesDx =
            extractNodesVectorFromGlobalVector(element, nodeDx);

        sofa::type::Vec<trait::NumberOfDofsInElement, sofa::Real_t<DataTypes>> element_dx(sofa::type::NOINIT);
        for (sofa::Size nodeId = 0; nodeId < trait::NumberOfNodesInElement; ++nodeId)
        {
            const auto& dx = elementNodesDx[nodeId];
            for (sofa::Size dim = 0; dim < trait::spatial_dimensions; ++dim)
            {
                element_dx[nodeId * trait::spatial_dimensions + dim] = dx[dim];
            }
        }

        elementForcesDeriv[elementId] = stiffnessMatrix * element_dx;
    }
}

template <class DataTypes, class ElementType>
void LinearSmallStrainFEMForceField<DataTypes, ElementType>::buildStiffnessMatrix(
    sofa::core::behavior::StiffnessMatrix* matrix)
{
    if (this->isComponentStateInvalid())
        return;

    auto dfdx = matrix->getForceDerivativeIn(this->mstate)
        .withRespectToPositionsIn(this->mstate);

    sofa::type::Mat<trait::spatial_dimensions, trait::spatial_dimensions, sofa::Real_t<DataTypes>> localMatrix(sofa::type::NOINIT);

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);

    const auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);

    if (elementStiffness.size() < elements.size())
    {
        return;
    }

    this->forEachContributingElement(elements.size(), [&](const std::size_t elementId, const auto weight)
    {
        const auto& element = elements[elementId];
        const auto& stiffnessMatrix = elementStiffness[elementId];

        for (sofa::Index n1 = 0; n1 < trait::NumberOfNodesInElement; ++n1)
        {
            for (sofa::Index n2 = 0; n2 < trait::NumberOfNodesInElement; ++n2)
            {
                stiffnessMatrix.getsub(trait::spatial_dimensions * n1, trait::spatial_dimensions * n2, localMatrix); //extract the submatrix corresponding to the coupling of nodes n1 and n2
                dfdx(element[n1] * trait::spatial_dimensions, element[n2] * trait::spatial_dimensions) += -weight * localMatrix;
            }
        }
    });
}

template <class DataTypes, class ElementType>
SReal LinearSmallStrainFEMForceField<DataTypes, ElementType>::getPotentialEnergy(
    const sofa::core::MechanicalParams*,
    const sofa::DataVecCoord_t<DataTypes>& x) const
{
    if (this->isComponentStateInvalid())
        return 0;

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    const auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);

    const auto positionAccessor = sofa::helper::getReadAccessor(x);
    const auto restPositionAccessor = this->mstate->readRestPositions();

    sofa::Real_t<DataTypes> energy {};

    this->forEachContributingElement(elements.size(), [&](const std::size_t elementId, const auto weight)
    {
        const auto displacement = this->computeElementDisplacement(
            elements[elementId], positionAccessor.ref(), restPositionAccessor.ref());

        // the element stiffness matrix is the quadratic form of the strain energy: 1/2 d^T K d
        energy += weight * displacement * (elementStiffness[elementId] * displacement);
    });

    return static_cast<SReal>(0.5 * energy);
}

template <class DataTypes, class ElementType>
void LinearSmallStrainFEMForceField<DataTypes, ElementType>::addKToMatrix(
    sofa::linearalgebra::BaseMatrix* matrix, SReal kFact, unsigned& offset)
{
    if (this->isComponentStateInvalid())
        return;

    using LocalMatType = sofa::type::Mat<trait::spatial_dimensions, trait::spatial_dimensions, sofa::Real_t<DataTypes>>;
    LocalMatType localMatrix{sofa::type::NOINIT};

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);
    this->forEachContributingElement(elements.size(), [&](const std::size_t elementId, const auto weight)
    {
        const auto& element = elements[elementId];
        const auto& stiffnessMatrix = elementStiffness[elementId];

        for (sofa::Index n1 = 0; n1 < trait::NumberOfNodesInElement; ++n1)
        {
            for (sofa::Index n2 = 0; n2 < trait::NumberOfNodesInElement; ++n2)
            {
                stiffnessMatrix.getsub(trait::spatial_dimensions * n1, trait::spatial_dimensions * n2, localMatrix); //extract the submatrix corresponding to the coupling of nodes n1 and n2

                const auto value = (-static_cast<sofa::Real_t<DataTypes>>(kFact) * weight) * static_cast<sofa::type::ScalarOrMatrix<LocalMatType>>(localMatrix);
                matrix->add(
                   offset + element[n1] * trait::spatial_dimensions,
                   offset + element[n2] * trait::spatial_dimensions, value);
            }
        }
    });
}

template <class DataTypes, class ElementType>
auto LinearSmallStrainFEMForceField<DataTypes, ElementType>::computeStress(
    const DeformationGradient& F, sofa::Size elementId) -> StressVoigtVector
{
    const auto strainTensor = static_cast<Real_t<DataTypes>>(1)/2 * (F + F.transposed())  - DeformationGradient::Identity();

    sofa::type::Vec<type::NumberOfIndependentElements<trait::spatial_dimensions>, Real_t<DataTypes> > strainVoigt;
    for (sofa::Size i = 0; i < type::NumberOfIndependentElements<trait::spatial_dimensions>; ++i)
    {
        const auto [p, q] = type::toTensorIndices<trait::spatial_dimensions>(i);
        strainVoigt[i] = (p == q) ? strainTensor(p, q) : strainTensor(p, q) + strainTensor(q, p);
    }

    const auto youngModulus = this->getYoungModulusInElement(elementId);
    const auto poissonRatio = this->getPoissonRatioInElement(elementId);

    LameLambda<Real_t<DataTypes>> lambda { 0 };
    LameMu<Real_t<DataTypes>> mu { 0 };

    sofa::component::solidmechanics::fem::elastic::toLameParameters<DataTypes::spatial_dimensions, Real_t<DataTypes>>(
        YoungModulus<Real_t<DataTypes>>(youngModulus), PoissonRatio<Real_t<DataTypes>>(poissonRatio),
        lambda, mu);

    const auto elasticityTensor = makeIsotropicElasticityTensor<DataTypes::spatial_dimensions, Real_t<DataTypes>>(mu, lambda);

    return elasticityTensor.toVoigtMatSym().toMat() * strainVoigt;
}

}  // namespace sofa::component::solidmechanics::fem::elastic
