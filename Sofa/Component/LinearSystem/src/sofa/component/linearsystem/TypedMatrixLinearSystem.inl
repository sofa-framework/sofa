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

#include <sofa/component/linearsystem/TypedMatrixLinearSystem.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/core/behavior/BaseForceField.h>
#include <sofa/core/behavior/BaseMass.h>
#include <sofa/core/BaseMapping.h>
#include <sofa/core/behavior/BaseProjectiveConstraintSet.h>

#include <set>

namespace sofa::component::linearsystem
{

template <class TMatrix, class TVector>
TypedMatrixLinearSystem<TMatrix, TVector>::TypedMatrixLinearSystem()
    : d_matrixChanged(initData(&d_matrixChanged, false, "factorizationInvalidation", "Internal Data indicating a change in the matrix"))
{
    d_matrixChanged.setReadOnly(true);
    d_matrixChanged.setDisplayed(false);
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::buildSystemMatrix(const core::MechanicalParams* mparams)
{
    requestAssemblyIfDofsChanged();
    Inherit1::buildSystemMatrix(mparams);
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::setAssemblyRequestCallback(std::function<void()> callback)
{
    m_assemblyRequestCallback = std::move(callback);
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::requestAssemblyIfDofsChanged()
{
    if (!this->d_enableAssembly.getValue() && m_assemblyRequestCallback && haveDofsChanged())
    {
        m_assemblyRequestCallback();
    }
}

template <class TMatrix, class TVector>
bool TypedMatrixLinearSystem<TMatrix, TVector>::haveDofsChanged()
{
    SCOPED_TIMER("haveDofsChanged");

    if (!m_mappingGraph.isBuilt())
    {
        return true;
    }

    // This function may be called at each time step: a new MappingGraph would be more expensive
    sofa::type::vector<core::objectmodel::BaseComponent*> components;
    getSolveContext()->getObjects(components, core::objectmodel::BaseContext::SearchDown);

    sofa::type::vector<core::behavior::BaseMechanicalState*> states;
    std::set<core::behavior::BaseMechanicalState*> mappedStates;
    for (auto* component : components)
    {
        if (auto* state = component->toBaseMechanicalState())
        {
            states.push_back(state);
        }
        else if (auto* mapping = component->toBaseMapping())
        {
            const auto outputs = mapping->getMechTo();
            mappedStates.insert(outputs.begin(), outputs.end());
        }
    }

    // The main states must be the same, in the same order, and at the same position in the matrix
    const auto& mainStates = m_mappingGraph.getMainMechanicalStates();
    auto mainState = mainStates.begin();
    sofa::Size position = 0;
    for (auto* state : states)
    {
        if (!mappedStates.contains(state))
        {
            if (mainState == mainStates.end() || *mainState != state
                || m_mappingGraph.getPositionInGlobalMatrix(state)[0] != position)
            {
                return true;
            }
            position += state->getMatrixSize();
            ++mainState;
        }
    }

    return mainState != mainStates.end() || position != m_mappingGraph.getTotalNbMainDofs();
}

template<class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::preAssembleSystem(const core::MechanicalParams* mparams)
{
    allocateSystem();

    {
        SCOPED_TIMER_VARNAME(mappingGraphTimer, "getContributors");

        m_forceFields.clear();
        m_masses.clear();
        m_mechanicalMappings.clear();
        m_projectiveConstraints.clear();

        auto* solveContext = getSolveContext();
        if (solveContext)
        {
            solveContext->getObjects(m_forceFields, core::objectmodel::BaseContext::SearchDirection::SearchDown);
            solveContext->getObjects(m_masses, core::objectmodel::BaseContext::SearchDirection::SearchDown);
            solveContext->getObjects(m_mechanicalMappings, core::objectmodel::BaseContext::SearchDirection::SearchDown);
            solveContext->getObjects(m_projectiveConstraints, core::objectmodel::BaseContext::SearchDirection::SearchDown);
        }

        m_mechanicalMappings.erase(
        std::remove_if(m_mechanicalMappings.begin(), m_mechanicalMappings.end(),
            [](const sofa::core::BaseMapping* mapping) { return !mapping->isMechanical();}),
            m_mechanicalMappings.end());
    }

    {
        SCOPED_TIMER_VARNAME(mappingGraphTimer, "buildMappingGraph");
        // build the mapping graph: this is used to know the relationship between the mechanical states and their associated components
        m_mappingGraph.build(getSolveContext());
    }

    associateLocalMatrixToComponents(mparams);

    d_matrixChanged.setValue(true);
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::allocateSystem()
{
    m_linearSystem.allocateSystem();
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::resizeVectors(sofa::Size n)
{
    if (m_linearSystem.rhs)
    {
        m_linearSystem.rhs->resize(n);
    }

    if (m_linearSystem.solution)
    {
        m_linearSystem.solution->resize(n);
    }
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::copyLocalVectorToGlobalVector(core::MultiVecDerivId v, TVector* globalVector)
{
    if (globalVector)
    {
        if (sofa::Size(globalVector->size()) < m_mappingGraph.getTotalNbMainDofs())
        {
            globalVector->resize(m_mappingGraph.getTotalNbMainDofs());
        }

        for (auto& state : m_mappingGraph.getMainMechanicalStates())
        {
            auto pos = m_mappingGraph.getPositionInGlobalMatrix(state);
            state->copyToBaseVector(globalVector, v.getId(state), pos[0]);
        }
    }
}

template <class TMatrix, class TVector>
TMatrix* TypedMatrixLinearSystem<TMatrix, TVector>::getSystemMatrix() const
{
    return m_linearSystem.getMatrix();
}

template <class TMatrix, class TVector>
TVector* TypedMatrixLinearSystem<TMatrix, TVector>::getRHSVector() const
{
    return m_linearSystem.getRHS();
}

template <class TMatrix, class TVector>
TVector* TypedMatrixLinearSystem<TMatrix, TVector>::getSolutionVector() const
{
    return m_linearSystem.getSolution();
}

template <class TMatrix, class TVector>
linearalgebra::BaseMatrix* TypedMatrixLinearSystem<TMatrix, TVector>::getSystemBaseMatrix() const
{
    if constexpr (std::is_base_of_v<sofa::linearalgebra::BaseMatrix, TMatrix>)
    {
        return getSystemMatrix();
    }
    else
    {
        return nullptr;
    }
}
template <class TMatrix, class TVector>
linearalgebra::BaseVector* TypedMatrixLinearSystem<TMatrix, TVector>::getSystemRHSBaseVector() const
{
    if constexpr (std::is_base_of_v<sofa::linearalgebra::BaseVector, TVector>)
    {
        return getRHSVector();
    }
    else
    {
        return nullptr;
    }
}
template <class TMatrix, class TVector>
linearalgebra::BaseVector* TypedMatrixLinearSystem<TMatrix, TVector>::getSystemSolutionBaseVector() const
{
    if constexpr (std::is_base_of_v<sofa::linearalgebra::BaseVector, TVector>)
    {
        return getSolutionVector();
    }
    else
    {
        return nullptr;
    }
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::resizeSystem(sofa::Size n)
{
    m_linearSystem.resizeSystem(n);
    d_matrixChanged.setValue(true);
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::clearSystem()
{
    m_linearSystem.clearSystem();
    d_matrixChanged.setValue(true);
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::setRHS(core::MultiVecDerivId v)
{
    if (!m_mappingGraph.isBuilt()) //note: this check does not make sure the scene graph is different from when the mapping graph has been built
    {
        m_mappingGraph.build(getSolveContext());
    }

    copyLocalVectorToGlobalVector(v, getRHSVector());
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::setSystemSolution(core::MultiVecDerivId v)
{
    if (!m_mappingGraph.isBuilt()) //note: this check does not guarantee the scene graph is not different from when the mapping graph has been built
    {
        m_mappingGraph.build(getSolveContext());
    }

    if (!v.isNull())
    {
        copyLocalVectorToGlobalVector(v, getSolutionVector());
    }
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::dispatchSystemSolution(core::MultiVecDerivId v)
{
    if (getSolutionVector())
    {
        for (auto& state : m_mappingGraph.getMainMechanicalStates())
        {
            auto pos = m_mappingGraph.getPositionInGlobalMatrix(state);
            state->copyFromBaseVector(v.getId(state), getSolutionVector(), pos[0]);
        }
    }
}

template <class TMatrix, class TVector>
void TypedMatrixLinearSystem<TMatrix, TVector>::dispatchSystemRHS(core::MultiVecDerivId v)
{
    if (getRHSVector())
    {
        for (auto& state : m_mappingGraph.getMainMechanicalStates())
        {
            auto pos = m_mappingGraph.getPositionInGlobalMatrix(state);
            state->copyFromBaseVector(v.getId(state), getRHSVector(), pos[0]);
        }
    }
}

template <class TMatrix, class TVector>
core::objectmodel::BaseContext* TypedMatrixLinearSystem<TMatrix, TVector>::getSolveContext()
{
    auto* linearSolver = this->getContext()->template get<sofa::core::behavior::LinearSolver>(
        core::objectmodel::BaseContext::Local);
    if (linearSolver)
    {
        return linearSolver->getContext();
    }
    linearSolver = this->getContext()->template get<sofa::core::behavior::LinearSolver>(
        core::objectmodel::BaseContext::SearchUp);
    if (linearSolver)
    {
        return linearSolver->getContext();
    }

    return this->getContext();
}

}  // namespace sofa::component::linearsystem
