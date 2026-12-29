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
#include <sofa/component/linearsystem/MappedMassMatrixObserver.h>
#include <sofa/core/BaseMapping.h>
#include <sofa/core/MatrixAccumulator.h>
#include <sofa/core/behavior/BaseMechanicalState.h>
#include <sofa/core/topology/BaseMeshTopology.h>
#include <algorithm>


namespace sofa::component::linearsystem
{

template <class Real>
void MappedMassMatrixObserver<Real>::observe(core::behavior::BaseMass* mass)
{
    m_newObservables |= (mass != m_observedMass);
    m_observedMass = mass;
}

template <class Real>
void MappedMassMatrixObserver<Real>::observe(core::BaseMapping* mapping)
{
    if (std::find(m_mappings.begin(), m_mappings.end(), mapping) == m_mappings.end())
    {
        m_newObservables = true;
        m_mappings.push_back(mapping);
    }
}

template <class Real>
void MappedMassMatrixObserver<Real>::observe(core::behavior::BaseMechanicalState* mstate)
{
    m_newObservables |= (mstate != m_mstate);
    m_mstate = mstate;
}

template <class Real>
core::behavior::BaseMass* MappedMassMatrixObserver<Real>::getObservableMass() const
{
    return m_observedMass;
}

template <class Real>
core::behavior::BaseMechanicalState* MappedMassMatrixObserver<Real>::getObservableState() const
{
    return m_mstate;
}

template <class Real>
bool MappedMassMatrixObserver<Real>::hasObservableChanged()
{
    // searching for the components requires many dynamic_cast: it is done only if a link changed
    bool hasChanged = false;
    if (m_newObservables || haveLinksChanged())
    {
        hasChanged = updateObservedComponents();
    }

    auto signature = computeSignature();
    hasChanged |= signature != m_signature;
    const bool newObservables = m_newObservables;
    m_signature = std::move(signature);
    m_newObservables = false;
    return newObservables || hasChanged;
}

template <class Real>
bool MappedMassMatrixObserver<Real>::haveLinksChanged() const
{
    // The components are visited in the order of m_observedComponents: a slave which has been
    // removed is never accessed, because the change is detected on its master first.
    std::size_t linkId = 0;
    for (const auto* component : m_observedComponents)
    {
        for (const auto* link : component->getLinks())
        {
            // the size is also compared because the counter is not incremented when a link is cleared
            if (linkId >= m_linkStates.size()
                || m_linkStates[linkId] != std::make_pair(link->getCounter(), link->getSize()))
            {
                return true;
            }
            ++linkId;
        }
    }
    return linkId != m_linkStates.size();
}

template <class Real>
bool MappedMassMatrixObserver<Real>::updateObservedComponents()
{
    std::vector<core::objectmodel::BaseComponent*> components;
    std::vector<core::topology::BaseMeshTopology*> topologies;
    m_linkStates.clear();

    const auto addComponent = [&](const auto& self, core::objectmodel::BaseComponent* component) -> void
    {
        components.push_back(component);
        for (const auto* link : component->getLinks())
        {
            m_linkStates.emplace_back(link->getCounter(), link->getSize());
            for (std::size_t i = 0; i < link->getSize(); ++i)
            {
                if (auto* topology = dynamic_cast<core::topology::BaseMeshTopology*>(link->getLinkedBase(i)))
                {
                    topologies.push_back(topology);
                }
            }
        }
        // the slaves (e.g. the mapper of a BarycentricMapping)
        for (const auto& slave : component->getSlaves())
        {
            // the matrix accumulators associated to the components by the linear system are
            // modified at every assembly, and do not take part in the mapped mass matrix
            if (!dynamic_cast<core::MatrixAccumulatorInterface*>(slave.get()))
            {
                self(self, slave.get());
            }
        }
    };

    if (m_observedMass)
    {
        addComponent(addComponent, m_observedMass);
    }
    for (auto* mapping : m_mappings)
    {
        addComponent(addComponent, mapping);
    }

    const bool hasChanged = components != m_observedComponents || topologies != m_linkedTopologies;
    m_observedComponents = std::move(components);
    m_linkedTopologies = std::move(topologies);
    return hasChanged;
}

template <class Real>
std::vector<std::int64_t> MappedMassMatrixObserver<Real>::computeSignature() const
{
    std::vector<std::int64_t> signature;
    signature.reserve(m_signature.size());

    const auto addState = [&signature](const core::behavior::BaseMechanicalState* state)
    {
        if (!state)
        {
            return;
        }
        signature.push_back(state->getSize());
        signature.push_back(state->getMatrixSize());
        if (const auto* topology = state->getContext()->getMeshTopology())
        {
            signature.push_back(topology->getRevision());
        }
    };

    addState(m_mstate);
    for (auto* mapping : m_mappings)
    {
        for (const auto* state : mapping->getMechFrom())
        {
            addState(state);
        }
        for (const auto* state : mapping->getMechTo())
        {
            addState(state);
        }
    }

    for (const auto* component : m_observedComponents)
    {
        for (const auto* data : component->getDataFields())
        {
            // the generic Data of a component do not take part in the mapped mass matrix. Moreover,
            // the bounding box is written at each time step (UpdateBoundingBoxVisitor).
            if (data == &component->name
                || data == &component->f_printLog
                || data == &component->f_tags
                || data == &component->f_bbox
                || data == &component->f_listening)
            {
                continue;
            }
            // the component state is compared by value: its counter is also incremented when the
            // component is renamed (see the constructor of Base)
            if (data == &component->d_componentState)
            {
                signature.push_back(static_cast<std::int64_t>(component->d_componentState.getValue()));
                continue;
            }
            // a dirty Data has a counter which does not reflect its pending modification
            data->updateIfDirty();
            signature.push_back(data->getCounter());
        }
    }

    for (const auto* topology : m_linkedTopologies)
    {
        signature.push_back(topology->getRevision());
    }

    return signature;
}

}
