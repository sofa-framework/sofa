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
#include <sofa/core/behavior/BaseMass.h>
#include <sofa/component/linearsystem/config.h>
#include <sofa/component/linearsystem/MappedMatrix.h>
#include <sofa/component/linearsystem/matrixaccumulators/BaseAssemblingMatrixAccumulator.h>
#include <sofa/core/topology/BaseMeshTopology.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <cstdint>
#include <utility>
#include <vector>


namespace sofa::component::linearsystem
{

/**
 * Pre-compute the mapped mass matrix assuming it is constant and store it.
 * Support cache invalidation: the mapped mass matrix is recomputed when the size of a state of the
 * mapping chain changes, when the revision of a topology of a state of the chain, or of a topology
 * linked by the mass or a mapping, changes (BaseMeshTopology::getRevision()), or when a Data of the
 * mass or of a mapping (or of one of their slaves, e.g. the mapper of a BarycentricMapping) is
 * modified, other than their generic Data (name, printLog, tags, bbox, listening): a component
 * writing one of its other Data at each time step has its mapped mass matrix recomputed at each
 * time step. The component state is compared by value.
 */
template<class Real>
struct MappedMassMatrixObserver
{
    /// The provided mass is observed to track cache invalidation
    void observe(core::behavior::BaseMass* mass);

    void observe(core::BaseMapping* mapping);

    /// The provided state (associated to the mass) is observed to track cache invalidation
    void observe(core::behavior::BaseMechanicalState* mstate);

    /// The mass accumulator associated to the observable mass
    BaseAssemblingMatrixAccumulator<core::matrixaccumulator::Contribution::MASS>* accumulator { nullptr };

    /// Return the observable mass
    core::behavior::BaseMass* getObservableMass() const;

    /// Return the observable state
    core::behavior::BaseMechanicalState* getObservableState() const;

    /// Return true if the tracking of the observables noticed a change since the last call
    [[nodiscard]] bool hasObservableChanged();


    /// The mass matrix before its projection. Its type is defined by the projection method.
    std::shared_ptr<MappedMatrix> m_invariantMassMatrix;
    Data<linearalgebra::CompressedRowSparseMatrix<Real>> m_invariantProjectedMassMatrix;

protected:

    /// Everything the mapped mass matrix depends on, except the positions: sizes of the states,
    /// revisions of the topologies and counters of the Data of the mass and of the mappings
    std::vector<std::int64_t> computeSignature() const;

    std::vector<std::int64_t> m_signature;

    /// Return true if a link of the observed components changed since the last call to
    /// updateObservedComponents()
    bool haveLinksChanged() const;

    /// Search for the slaves of the mass and of the mappings, and for the topologies they link to.
    /// Return true if they are not the same as before.
    bool updateObservedComponents();

    /// The mass, the mappings and their slaves. A component is always before its slaves.
    std::vector<core::objectmodel::BaseComponent*> m_observedComponents;

    /// The topologies linked by the observed components
    std::vector<core::topology::BaseMeshTopology*> m_linkedTopologies;

    /// Counter and size of all the links of the observed components
    std::vector<std::pair<int, std::size_t> > m_linkStates;

    core::behavior::BaseMass* m_observedMass { nullptr };

    /// The mappings from the state associated to the observable mass, to the top most states
    std::vector<core::BaseMapping*> m_mappings;

    /// The state associated to the observable mass
    core::behavior::BaseMechanicalState* m_mstate { nullptr };

    bool m_newObservables = true;
};

#if !defined(SOFA_COMPONENT_LINEARSYSTEM_MAPPEDMASSMATRIXOBSERVER_CPP)
extern template struct SOFA_COMPONENT_LINEARSYSTEM_API MappedMassMatrixObserver<SReal>;
#endif

}
