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
#include <sofa/component/solidmechanics/fem/elastic/FEMForceField.h>
#include <sofa/core/behavior/ForceField.inl>
#include <sofa/core/visual/VisualParams.h>

namespace sofa::component::solidmechanics::fem::elastic
{

template<class DataTypes, class SpatialTypes, class ElementType>
FEMForceField<DataTypes, SpatialTypes, ElementType>::FEMForceField()
    : d_computeForceStrategy(initData(&d_computeForceStrategy, "computeForceStrategy", std::string("The compute strategy used to compute the forces.\n" + ComputeStrategy::dataDescription()).c_str()))
    , d_computeForceDerivStrategy(initData(&d_computeForceDerivStrategy, "computeForceDerivStrategy", std::string("The compute strategy used to compute the forces derivatives.\n" + ComputeStrategy::dataDescription()).c_str()))
    , d_elementSpace(initData(&d_elementSpace, static_cast<sofa::Real_t<SpatialTypes>>(0.125), "elementSpace", "When rendering, the space between elements"))
    , d_elementIndices(initData(&d_elementIndices, "elementIndices", "Indices of the elements contributing to the force field. If empty, all the elements contribute"))
    , d_elementWeights(initData(&d_elementWeights, "elementWeights", "Weights applied on the contribution of the elements, in the same order as elementIndices (or one per element of the topology if elementIndices is empty). If empty, the weights are 1"))
    , d_elementGradients(initData(&d_elementGradients, "elementGradients", "Output: gradient of the energy of each element with respect to its degrees of freedom (e.g. the internal forces in mechanics), without the weight of the element. Only the values of the contributing elements are up-to-date"))
{
    d_elementSpace.setGroup("Visualization");

    d_computeForceStrategy.setGroup("Multithreading");
    d_computeForceDerivStrategy.setGroup("Multithreading");

    d_elementIndices.setGroup("Element selection");
    d_elementWeights.setGroup("Element selection");

    d_elementGradients.setReadOnly(true);
    d_elementGradients.setPersistent(false);
    d_elementGradients.setDisplayed(false);

    this->addUpdateCallback("validateElementSelection", {&d_elementIndices, &d_elementWeights},
        [this](const sofa::core::DataTracker&)
        {
            // before the end of the initialization, the topology may not be ready. The validation is done in init.
            if (this->getComponentState() == sofa::core::objectmodel::ComponentState::Valid && !validateElementSelection())
            {
                return sofa::core::objectmodel::ComponentState::Invalid;
            }
            return this->getComponentState();
        }, {});
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::init()
{
    sofa::core::behavior::ForceField<DataTypes>::init();

    if (!this->isComponentStateInvalid())
    {
        TopologyAccessor::init();
    }

    if (!this->isComponentStateInvalid() && !validateElementSelection())
    {
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    }

    if (!this->isComponentStateInvalid())
    {
        this->initTaskScheduler();
    }
}

template<class DataTypes, class SpatialTypes, class ElementType>
bool FEMForceField<DataTypes, SpatialTypes, ElementType>::validateElementSelection() const
{
    const auto indices = sofa::helper::getReadAccessor(d_elementIndices);
    const auto weights = sofa::helper::getReadAccessor(d_elementWeights);

    if (indices.empty() && weights.empty())
    {
        return true;
    }

    if (!supportsElementSelection())
    {
        msg_error() << "The Data '" << d_elementIndices.getName() << "' and '" << d_elementWeights.getName()
                    << "' are not supported by this component";
        return false;
    }

    if (this->l_topology == nullptr)
    {
        return true;
    }

    const std::size_t nbElements = trait::FiniteElement::getElementSequence(*this->l_topology).size();
    const std::size_t nbContributingElements = indices.empty() ? nbElements : indices.size();

    if (!weights.empty() && weights.size() != nbContributingElements)
    {
        msg_error() << "The size of '" << d_elementWeights.getName() << "' (" << weights.size()
                    << ") does not match the number of contributing elements (" << nbContributingElements << ")";
        return false;
    }

    std::vector<bool> isSelected(nbElements, false);
    for (const auto elementId : indices)
    {
        if (elementId >= nbElements)
        {
            msg_error() << "'" << d_elementIndices.getName() << "' contains the index " << elementId
                        << ", but there are only " << nbElements << " elements in the topology";
            return false;
        }
        if (isSelected[elementId])
        {
            msg_error() << "'" << d_elementIndices.getName() << "' contains the index " << elementId << " more than once";
            return false;
        }
        isSelected[elementId] = true;
    }

    return true;
}

template<class DataTypes, class SpatialTypes, class ElementType>
template<class Function>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::forEachContributingElement(
    const std::size_t nbElements, const Function& f) const
{
    const auto indices = sofa::helper::getReadAccessor(d_elementIndices);
    const auto weights = sofa::helper::getReadAccessor(d_elementWeights);

    const auto getWeight = [&weights](const std::size_t i)
    {
        return static_cast<sofa::Real_t<DataTypes>>(i < weights.size() ? weights[i] : 1_sreal);
    };

    if (indices.empty())
    {
        for (std::size_t elementId = 0; elementId < nbElements; ++elementId)
        {
            f(elementId, getWeight(elementId));
        }
    }
    else
    {
        for (std::size_t i = 0; i < indices.size(); ++i)
        {
            // elements may have been removed from the topology since the validation
            if (indices[i] < nbElements)
            {
                f(static_cast<std::size_t>(indices[i]), getWeight(i));
            }
        }
    }
}

template<class DataTypes, class SpatialTypes, class ElementType>
template<class Function>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::forEachContributingRange(
    const sofa::Data<ComputeStrategy>& strategy, const std::size_t nbElements, const Function& f)
{
    using Range = sofa::simulation::Range<std::size_t>;
    const auto indices = sofa::helper::getReadAccessor(d_elementIndices);

    if (indices.empty())
    {
        sofa::simulation::forEachRange(getExecutionPolicy(strategy), *this->m_taskScheduler,
            static_cast<std::size_t>(0), nbElements, f);
        return;
    }

    sofa::simulation::forEachRange(getExecutionPolicy(strategy), *this->m_taskScheduler,
        static_cast<std::size_t>(0), static_cast<std::size_t>(indices.size()),
        [&indices, &f, nbElements](const Range& selection)
        {
            for (std::size_t i = selection.start; i < selection.end;)
            {
                // consecutive elements are gathered in a single range
                const std::size_t first = indices[i];
                std::size_t last = first + 1;
                for (++i; i < selection.end && indices[i] == last; ++i)
                {
                    ++last;
                }

                // elements may have been removed from the topology since the validation
                last = std::min(last, nbElements);
                if (first < last)
                {
                    f(Range(first, last));
                }
            }
        });
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::addForce(
    const sofa::core::MechanicalParams* mparams,
    sofa::DataVecDeriv_t<DataTypes>& f,
    const sofa::DataVecCoord_t<DataTypes>& x,
    const sofa::DataVecDeriv_t<DataTypes>& v)
{
    SOFA_UNUSED(v);

    if (this->isComponentStateInvalid())
        return;

    auto positionAccessor = sofa::helper::getReadAccessor(x);

    if (this->l_topology == nullptr) return;

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);
    {
        auto elementGradients = sofa::helper::getWriteOnlyAccessor(d_elementGradients);
        elementGradients.resize(elements.size());
        this->computeElementsForces(mparams, elementGradients.wref(), positionAccessor.ref());
    }

    auto forceAccessor = sofa::helper::getWriteOnlyAccessor(f);
    if (forceAccessor.size() < positionAccessor.size())
    {
        forceAccessor.resize(positionAccessor.size());
    }

    // dispatch the element force to the degrees of freedom.
    // this operation is done outside the compute strategy because it is not thread-safe.
    dispatchElementForcesToNodes(elements, forceAccessor.wref());
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::computeElementsForces(
    const sofa::core::MechanicalParams* mparams,
    sofa::type::vector<ElementGradient>& f,
    const sofa::VecCoord_t<DataTypes>& x)
{
    SCOPED_TIMER("ElementForces");
    this->beforeElementForce(mparams, f, x);

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);

    forEachContributingRange(d_computeForceStrategy, elements.size(),
        [this, mparams, &f, &x](const sofa::simulation::Range<std::size_t>& range)
        {
            SCOPED_TIMER_TR("ElementForcesRange");
            this->computeElementsForces(range, mparams, f, x);
        });
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::dispatchElementForcesToNodes(
    const sofa::type::vector<typename trait::TopologyElement>& elements,
    sofa::VecDeriv_t<DataTypes>& nodeForces)
{
    SCOPED_TIMER("DispatchElementForces");

    const auto elementGradients = sofa::helper::getReadAccessor(d_elementGradients);

    forEachContributingElement(elements.size(), [&](const std::size_t elementId, const auto weight)
    {
        const auto& element = elements[elementId];
        const auto& elementGradient = elementGradients[elementId];

        for (sofa::Size j = 0; j < trait::NumberOfNodesInElement; ++j)
        {
            auto& nodeForce = nodeForces[element[j]];
            for (sofa::Size k = 0; k < trait::field_dimensions; ++k)
            {
                nodeForce[k] -= weight * elementGradient[j * trait::field_dimensions + k];
            }
        }
    });
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::addDForce(
    const sofa::core::MechanicalParams* mparams,
    sofa::DataVecDeriv_t<DataTypes>& df,
    const sofa::DataVecDeriv_t<DataTypes>& dx)
{
    if (this->isComponentStateInvalid())
        return;

    auto dfAccessor = sofa::helper::getWriteAccessor(df);
    auto dxAccessor = sofa::helper::getReadAccessor(dx);
    if (dxAccessor.size() != dfAccessor.size())
    {
        dfAccessor.resize(dxAccessor.size());
    }

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);

    if (m_elementDForce.size() != elements.size())
    {
        m_elementDForce.resize(elements.size());
    }

    this->computeElementsForcesDeriv(mparams, m_elementDForce, dxAccessor.ref());

    // dispatch the element dforce to the degrees of freedom.
    // this operation is done outside the compute strategy because it is not thread-safe.
    dispatchElementForcesDerivToNodes(mparams, elements, dfAccessor.wref());
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::computeElementsForcesDeriv(
    const sofa::core::MechanicalParams* mparams, sofa::type::vector<ElementGradient>& df,
    const sofa::VecDeriv_t<DataTypes>& dx)
{
    SCOPED_TIMER("ElementForcesDeriv");

    this->beforeElementForceDeriv(mparams);

    const auto& elements = trait::FiniteElement::getElementSequence(*this->l_topology);

    forEachContributingRange(d_computeForceDerivStrategy, elements.size(),
        [this, mparams, &df, &dx](const sofa::simulation::Range<std::size_t>& range)
        {
            SCOPED_TIMER_TR("ElementForcesDerivRange");
            this->computeElementsForcesDeriv(range, mparams, df, dx);
        });
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::dispatchElementForcesDerivToNodes(const sofa::core::MechanicalParams* mparams,
    const sofa::type::vector<typename trait::TopologyElement>& elements,
    sofa::VecDeriv_t<DataTypes>& nodeForcesDeriv)
{
    SCOPED_TIMER("DispatchElementForcesDeriv");

    const auto kFactor = static_cast<sofa::Real_t<DataTypes>>(sofa::core::mechanicalparams::kFactorIncludingRayleighDamping(
            mparams, this->rayleighStiffness.getValue()));

    forEachContributingElement(elements.size(), [&](const std::size_t elementId, const auto weight)
    {
        const auto& element = elements[elementId];
        const auto& elementDForce = m_elementDForce[elementId];
        const auto weightedKFactor = kFactor * weight;

        for (sofa::Size i = 0; i < trait::NumberOfNodesInElement; ++i)
        {
            const auto nodeId = element[i];
            auto& df = nodeForcesDeriv[nodeId];

            for (sofa::Size dim = 0; dim < trait::field_dimensions; ++dim)
            {
                df[dim] -= weightedKFactor * elementDForce[i * trait::field_dimensions + dim];
            }
        }
    });
}


template<class DataTypes, class SpatialTypes, class ElementType>
sofa::simulation::ForEachExecutionPolicy FEMForceField<DataTypes, SpatialTypes, ElementType>::getExecutionPolicy(
    const sofa::Data<ComputeStrategy>& strategy) const
{
    auto computeForceStrategyAccessor = sofa::helper::getReadAccessor(strategy);
    const auto& computeForceStrategy = computeForceStrategyAccessor->key();

    return (computeForceStrategy == parallelComputeStrategy)
        ? sofa::simulation::ForEachExecutionPolicy::PARALLEL
        : sofa::simulation::ForEachExecutionPolicy::SEQUENTIAL;
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::draw(const sofa::core::visual::VisualParams* vparams)
{
    if (!vparams->displayFlags().getShowForceFields())
        return;

    if (!this->l_topology)
        return;

    const auto stateLifeCycle = vparams->drawTool()->makeStateLifeCycle();

    if (vparams->displayFlags().getShowWireFrame())
        vparams->drawTool()->setPolygonMode(0, true);

    const auto& x = this->mstate->read(sofa::core::vec_id::read_access::position)->getValue();

    m_drawMesh.elementSpace = d_elementSpace.getValue();

    const auto indices = sofa::helper::getReadAccessor(d_elementIndices);
    if (indices.empty() || this->isComponentStateInvalid())
    {
        m_drawMesh.drawAllElements(vparams->drawTool(), x, this->l_topology.get());
    }
    else
    {
        m_drawMesh.drawSomeElements(vparams->drawTool(), x, this->l_topology.get(), indices.ref());
    }
}

template<class DataTypes, class SpatialTypes, class ElementType>
void FEMForceField<DataTypes, SpatialTypes, ElementType>::computeBBox(const core::ExecParams* params, bool onlyVisible)
{
    SOFA_UNUSED(params);

    if(!onlyVisible)
        return;

    auto* vparams = sofa::core::visual::VisualParams::defaultInstance();

    if(onlyVisible && !vparams->displayFlags().getShowForceFields())
        return;

    this->f_bbox.setValue(this->mstate->computeBBox());
}

}  // namespace sofa::component::solidmechanics::fem::elastic
