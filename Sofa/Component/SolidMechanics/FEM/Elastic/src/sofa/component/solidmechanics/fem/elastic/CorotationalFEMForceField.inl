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
#include <sofa/component/solidmechanics/fem/elastic/CorotationalFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/impl/VectorTools.h>
#include <sofa/component/solidmechanics/fem/elastic/impl/rotations/WriteNodeRotations.h>
#include <sofa/core/behavior/BaseLocalForceFieldMatrix.h>
#include <sofa/helper/decompose.h>

#include <sofa/component/solidmechanics/fem/elastic/BaseElementLinearFEMForceField.inl>
#include <sofa/component/solidmechanics/fem/elastic/FEMForceField.inl>

namespace sofa::component::solidmechanics::fem::elastic
{

template <class DataTypes, class ElementType>
CorotationalFEMForceField<DataTypes, ElementType>::CorotationalFEMForceField()
    : d_consistentTangent(initData(&d_consistentTangent, true, "consistentTangent", "Include the change of the element rotations in the force derivatives"))
    , d_symmetrizeTangent(initData(&d_symmetrizeTangent, true, "symmetrizeTangent", "Use the symmetric part of the consistent tangent"))
    , m_rotationMethods(this)
{
    this->addUpdateCallback("selectRotationMethod", {&this->m_rotationMethods.d_rotationMethod},
        [this](const sofa::core::DataTracker&)
        {
            m_rotationMethods.selectRotationMethod();
            computeInitialRotations();
            return this->getComponentState();
        },
        {});

    m_rotationMethods.selectRotationMethod();
}

template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::init()
{
    BaseElementLinearFEMForceField<DataTypes, ElementType>::init();
    FEMForceField<DataTypes, DataTypes, ElementType>::init();

    if (!this->isComponentStateInvalid())
    {
        m_rotationMethods.selectRotationMethod();
        computeInitialRotations();
    }

    if (!this->isComponentStateInvalid())
    {
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
    }
}

template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::beforeElementForce(
    const sofa::core::MechanicalParams* mparams, sofa::type::vector<ElementGradient>& f,
    const sofa::VecCoord_t<DataTypes>& x)
{
    SOFA_UNUSED(f);
    SOFA_UNUSED(mparams);
    SOFA_UNUSED(x);
    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    m_rotations.resize(elements.size(), RotationMatrix::Identity());
    m_tangents.resize(d_consistentTangent.getValue() ? elements.size() : 0);
}

template <class DataTypes, class ElementType>
auto CorotationalFEMForceField<DataTypes, ElementType>::computeElementLocalDisplacement(
    const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& nodes,
    const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& restNodes,
    const RotationMatrix& rotation) const -> ElementDisplacement
{
    const auto t = translation(nodes);
    const auto t0 = translation(restNodes);

    ElementDisplacement displacement{ sofa::type::NOINIT };

    for (sofa::Size j = 0; j < trait::NumberOfNodesInElement; ++j)
    {
        displacement.setsub(j * trait::spatial_dimensions,
            rotation.multTranspose(nodes[j] - t) - (restNodes[j] - t0));
    }

    return displacement;
}

template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::computeElementsForces(
    const sofa::simulation::Range<std::size_t>& range, const sofa::core::MechanicalParams* mparams,
    sofa::type::vector<ElementGradient>& elementForces, const sofa::VecCoord_t<DataTypes>& nodePositions)
{
    SOFA_UNUSED(mparams);
    static constexpr auto DIM = trait::spatial_dimensions;
    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    auto restPositionAccessor = this->mstate->readRestPositions();
    auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);

    for (std::size_t elementId = range.start; elementId < range.end; ++elementId)
    {
        const auto& element = elements[elementId];

        const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement> elementNodesCoordinates =
            extractNodesVectorFromGlobalVector(element, nodePositions);
        const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement> restElementNodesCoordinates =
            extractNodesVectorFromGlobalVector(element, restPositionAccessor.ref());

        auto& elementInitialRotationTransposed = this->m_initialRotationsTransposed[elementId];
        auto& elementRotation = this->m_rotations[elementId];

        m_rotationMethods.computeRotation(elementRotation, elementInitialRotationTransposed, elementNodesCoordinates, restElementNodesCoordinates);

        const auto displacement = computeElementLocalDisplacement(
            elementNodesCoordinates, restElementNodesCoordinates, elementRotation);

        const auto& stiffnessMatrix = elementStiffness[elementId];

        auto& elementForce = elementForces[elementId];
        elementForce = stiffnessMatrix * displacement;

        if (!m_tangents.empty())
        {
            typename RotationMethods<DataTypes, ElementType>::RotationJacobian jacobian;
            if (!m_rotationMethods.computeRotationJacobian(jacobian, elementRotation, elementNodesCoordinates, restElementNodesCoordinates))
            {
                msg_warning_once() << "The rotation jacobian of an element could not be computed. Its tangent ignores the change of rotation.";
            }

            const auto t0 = translation(restElementNodesCoordinates);
            std::array<decltype(sofa::type::crossProductMatrix(sofa::Coord_t<DataTypes>()).transposed()), trait::NumberOfNodesInElement> localPositions;
            sofa::Coord_t<DataTypes> nodeValue { sofa::type::NOINIT };
            for (sofa::Size c = 0; c < trait::NumberOfNodesInElement; ++c)
            {
                displacement.getsub(c * DIM, nodeValue);
                localPositions[c] = sofa::type::crossProductMatrix(nodeValue + restElementNodesCoordinates[c] - t0).transposed();
            }

            auto& tangent = m_tangents[elementId];
            tangent = stiffnessMatrix;
            RotationMatrix block { sofa::type::NOINIT };
            for (sofa::Size a = 0; a < trait::NumberOfNodesInElement; ++a)
            {
                elementForce.getsub(a * DIM, nodeValue);
                auto W = sofa::type::crossProductMatrix(nodeValue).transposed();
                for (sofa::Size c = 0; c < trait::NumberOfNodesInElement; ++c)
                {
                    stiffnessMatrix.getsub(a * DIM, c * DIM, block);
                    W -= block * localPositions[c];
                }
                for (sofa::Size b = 0; b < trait::NumberOfNodesInElement; ++b)
                {
                    tangent.getsub(a * DIM, b * DIM, block);
                    tangent.setsub(a * DIM, b * DIM, block + W * jacobian[b]);
                }
            }

            if (d_symmetrizeTangent.getValue())
            {
                tangent = (tangent + tangent.transposed()) / 2;
            }
        }

        sofa::type::Vec<DIM, sofa::Real_t<DataTypes>> nodeForce { sofa::type::NOINIT };
        for (sofa::Size n = 0; n < trait::NumberOfNodesInElement; ++n)
        {
            elementForce.getsub(n * DIM, nodeForce);
            elementForce.setsub(n * DIM, elementRotation * nodeForce);
        }
    }
}


template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::computeElementsForcesDeriv(
    const sofa::simulation::Range<std::size_t>& range,
    const sofa::core::MechanicalParams* mparams,
    sofa::type::vector<ElementGradient>& elementForcesDeriv,
    const sofa::VecDeriv_t<DataTypes>& nodeDx)
{
    SOFA_UNUSED(mparams);
    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);
    const auto& elementTangentStiffness = m_tangents.empty() ? elementStiffness.ref() : m_tangents;

    for (std::size_t elementId = range.start; elementId < range.end; ++elementId)
    {
        const auto& element = elements[elementId];

        const auto& elementRotation = m_rotations[elementId];

        sofa::type::Vec<trait::NumberOfDofsInElement, sofa::Real_t<DataTypes>> element_dx(sofa::type::NOINIT);

        for (sofa::Size n = 0; n < trait::NumberOfNodesInElement; ++n)
        {
            element_dx.setsub(n * trait::spatial_dimensions, elementRotation.multTranspose(nodeDx[element[n]]));
        }

        const auto& stiffnessMatrix = elementTangentStiffness[elementId];

        auto& df = elementForcesDeriv[elementId];
        df = stiffnessMatrix * element_dx;

        sofa::type::Vec<trait::spatial_dimensions, sofa::Real_t<DataTypes>> nodedForce { sofa::type::NOINIT };
        for (sofa::Size n = 0; n < trait::NumberOfNodesInElement; ++n)
        {
            df.getsub(n * trait::spatial_dimensions, nodedForce);
            df.setsub(n * trait::spatial_dimensions, elementRotation * nodedForce);
        }
    }
}

template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::buildStiffnessMatrix(
    sofa::core::behavior::StiffnessMatrix* matrix)
{
    auto dfdx = matrix->getForceDerivativeIn(this->sofa::core::behavior::ForceField<DataTypes>::mstate)
        .withRespectToPositionsIn(this->sofa::core::behavior::ForceField<DataTypes>::mstate);

    sofa::type::Mat<trait::spatial_dimensions, trait::spatial_dimensions, sofa::Real_t<DataTypes>> localMatrix(sofa::type::NOINIT);

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);

    if (m_rotations.size() < elements.size() || elementStiffness.size() < elements.size())
    {
        return;
    }

    const auto& elementTangentStiffness = m_tangents.empty() ? elementStiffness.ref() : m_tangents;
    auto elementStiffnessIt = elementTangentStiffness.begin();
    auto rotationMatrixIt = m_rotations.begin();
    for (const auto& element : elements)
    {
        const auto& elementRotation = *rotationMatrixIt++;
        const auto elementRotation_T = elementRotation.transposed();

        const auto& stiffnessMatrix = *elementStiffnessIt++;

        for (sofa::Index n1 = 0; n1 < trait::NumberOfNodesInElement; ++n1)
        {
            for (sofa::Index n2 = 0; n2 < trait::NumberOfNodesInElement; ++n2)
            {
                stiffnessMatrix.getsub(trait::spatial_dimensions * n1, trait::spatial_dimensions * n2, localMatrix);  // extract the submatrix corresponding to the coupling of nodes n1 and n2
                dfdx(element[n1] * trait::spatial_dimensions, element[n2] * trait::spatial_dimensions) += -elementRotation * localMatrix * elementRotation_T;
            }
        }
    }
}

template <class DataTypes, class ElementType>
SReal CorotationalFEMForceField<DataTypes, ElementType>::getPotentialEnergy(
    const sofa::core::MechanicalParams*,
    const sofa::DataVecCoord_t<DataTypes>& x) const
{
    if (this->isComponentStateInvalid())
        return 0;

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    const auto elementStiffness = sofa::helper::getReadAccessor(this->d_elementStiffness);

    if (m_rotations.size() < elements.size())
        return 0;

    const auto positionAccessor = sofa::helper::getReadAccessor(x);
    const auto restPositionAccessor = this->mstate->readRestPositions();

    sofa::Real_t<DataTypes> energy {};

    for (std::size_t elementId = 0; elementId < elements.size(); ++elementId)
    {
        const auto& element = elements[elementId];

        const auto elementNodesCoordinates = extractNodesVectorFromGlobalVector(element, positionAccessor.ref());
        const auto restElementNodesCoordinates = extractNodesVectorFromGlobalVector(element, restPositionAccessor.ref());

        const auto displacement = computeElementLocalDisplacement(
            elementNodesCoordinates, restElementNodesCoordinates, m_rotations[elementId]);

        // Quadratic form of strain energy: 1/2 d^T K d
        energy += displacement * (elementStiffness[elementId] * displacement);
    }

    return static_cast<SReal>(0.5 * energy);
}

template <class DataTypes, class ElementType>
auto CorotationalFEMForceField<DataTypes, ElementType>::translation(
    const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& nodes) const -> sofa::Coord_t<DataTypes>
{
    // return nodes[0];
    return computeCentroid(nodes);
}

template <class DataTypes, class ElementType>
auto CorotationalFEMForceField<DataTypes, ElementType>::computeCentroid(
    const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& nodes) -> sofa::Coord_t<DataTypes>
{
    sofa::Coord_t<DataTypes> centroid;
    for (const auto node : nodes)
    {
        centroid += node;
    }
    centroid /= static_cast<sofa::Real_t<DataTypes>>(trait::NumberOfNodesInElement);
    return centroid;
}

template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::computeRotations(
    sofa::type::vector<RotationMatrix>& rotations,
    const sofa::VecCoord_t<DataTypes>& nodePositions,
    const sofa::VecCoord_t<DataTypes>& nodeRestPositions)
{
    if (!this->l_topology)
        return;

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    sofa::helper::IotaView indices {static_cast<decltype(elements.size())>(0ul), elements.size()};

    rotations.resize(elements.size(), RotationMatrix::Identity());
    if (m_initialRotationsTransposed.size() < elements.size())
    {
        m_initialRotationsTransposed.resize(elements.size(), RotationMatrix::Identity());
    }

    std::for_each(indices.begin(), indices.end(),
        [&](const auto elementId)
        {
            const auto& element = elements[elementId];

            const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement> elementNodesCoordinates =
                extractNodesVectorFromGlobalVector(element, nodePositions);
            const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement> restElementNodesCoordinates =
                extractNodesVectorFromGlobalVector(element, nodeRestPositions);

            m_rotationMethods.computeRotation(rotations[elementId], m_initialRotationsTransposed[elementId], elementNodesCoordinates, restElementNodesCoordinates);
        }
    );
}

template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::computeInitialRotations()
{
    auto restPositionAccessor = this->sofa::core::behavior::ForceField<DataTypes>::mstate->readRestPositions();
    computeRotations(m_initialRotationsTransposed, restPositionAccessor.ref(), restPositionAccessor.ref());

    for (auto& rotation : m_initialRotationsTransposed)
    {
        rotation.transpose();
    }
}

template <class DataTypes, class ElementType>
auto CorotationalFEMForceField<DataTypes, ElementType>::getRotations()
    -> const sofa::type::vector<sofa::type::Mat<3, 3, sofa::Real_t<DataTypes>>>&
{
    using Real = sofa::Real_t<DataTypes>;
    using Mat3x3 = sofa::type::Mat<3, 3, Real>;

    m_nodeRotations.assign(this->mstate->getSize(), Mat3x3{});

    // sum of the rotations of the elements around each node
    if (this->l_topology)
    {
        const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
        const auto nbElements = std::min<std::size_t>(elements.size(), m_rotations.size());
        for (std::size_t elementId = 0; elementId < nbElements; ++elementId)
        {
            for (const auto node : elements[elementId])
            {
                auto& nodeRotation = m_nodeRotations[node];
                for (sofa::Size i = 0; i < trait::spatial_dimensions; ++i)
                {
                    for (sofa::Size j = 0; j < trait::spatial_dimensions; ++j)
                    {
                        nodeRotation(i, j) += m_rotations[elementId](i, j);
                    }
                }
                for (sofa::Size i = trait::spatial_dimensions; i < 3; ++i)
                {
                    nodeRotation(i, i) += 1;
                }
            }
        }
    }

    // the closest rotation to the average is also the closest to the sum
    for (auto& nodeRotation : m_nodeRotations)
    {
        if (nodeRotation == Mat3x3{})
        {
            nodeRotation.identity();
        }
        else
        {
            const auto sum = nodeRotation;
            sofa::helper::Decompose<Real>::polarDecomposition_stable(sum, nodeRotation);
        }
    }

    return m_nodeRotations;
}

template <class DataTypes, class ElementType>
void CorotationalFEMForceField<DataTypes, ElementType>::getRotations(
    sofa::linearalgebra::BaseMatrix* m, int offset)
{
    const auto& nodeRotations = getRotations();
    writeNodeRotations(m, offset, nodeRotations.size(), [&nodeRotations](const sofa::Index node)
    {
        RotationMatrix R { sofa::type::NOINIT };
        nodeRotations[node].getsub(0, 0, R);
        return R;
    });
}

template <class DataTypes, class ElementType>
auto CorotationalFEMForceField<DataTypes, ElementType>::computeStress(
    const DeformationGradient& F, sofa::Size elementId) -> StressVoigtVector
{
    const auto R = (elementId < m_rotations.size()) ? m_rotations[elementId] : RotationMatrix::Identity();
    const auto corotatedF = R.transposed() * F;
    const auto strainTensor = static_cast<Real_t<DataTypes>>(1)/2 * (corotatedF + corotatedF.transposed()) - DeformationGradient::Identity();

    sofa::type::Vec<type::NumberOfIndependentElements<trait::spatial_dimensions>, Real_t<DataTypes>> strainVoigt;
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

    const StressVoigtVector localStressVoigt = elasticityTensor.toVoigtMatSym().toMat() * strainVoigt;

    sofa::type::Mat<trait::spatial_dimensions, trait::spatial_dimensions, Real_t<DataTypes>> localStressMatrix;
    for (sofa::Size i = 0; i < type::NumberOfIndependentElements<trait::spatial_dimensions>; ++i)
    {
        const auto [p, q] = type::toTensorIndices<trait::spatial_dimensions>(i);
        localStressMatrix(p, q) = localStressVoigt[i];
        localStressMatrix(q, p) = localStressVoigt[i];
    }

    const auto globalStressMatrix = R * localStressMatrix * R.transposed();

    StressVoigtVector stressVoigt;
    for (sofa::Size i = 0; i < type::NumberOfIndependentElements<trait::spatial_dimensions>; ++i)
    {
        const auto [p, q] = type::toTensorIndices<trait::spatial_dimensions>(i);
        stressVoigt[i] = globalStressMatrix(p, q);
    }

    return stressVoigt;
}

}  // namespace sofa::component::solidmechanics::fem::elastic
