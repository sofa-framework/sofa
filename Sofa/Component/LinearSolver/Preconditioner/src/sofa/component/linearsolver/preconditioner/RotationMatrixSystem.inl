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
#include <sofa/component/linearsolver/preconditioner/RotationMatrixSystem.h>
#include <sofa/core/ObjectFactory.h>
#include <sofa/core/behavior/StateAccessor.h>

#include <algorithm>

namespace sofa::component::linearsolver::preconditioner
{

template <class TMatrix, class TVector>
RotationMatrixSystem<TMatrix, TVector>::RotationMatrixSystem()
    : d_assemblingRate(initData(&d_assemblingRate, 1u, "assemblingRate",
        "Rate of update of the preconditioner matrix"))
    , l_mainAssembledSystem(initLink("mainSystem", "Main assembled linear system that will be warped"))
    , l_rotationFinder(initLink("rotationFinder", "Link toward the rotation finder used to compute the rotation matrix"))
{}

template <class TMatrix, class TVector>
void RotationMatrixSystem<TMatrix, TVector>::init()
{
    linearsystem::TypedMatrixLinearSystem<TMatrix, TVector>::init();

    if (!l_rotationFinder)
    {
        if (auto* rotationFinder = this->getContext()->template get<sofa::core::behavior::BaseRotationFinder>())
        {
            l_rotationFinder.set(rotationFinder);
            msg_info() << "Rotation finder found: '" << l_rotationFinder->getPathName() << "'";
        }
        else
        {
            msg_error() << "A RotationFinder is required by " << this->getClassName() << " but has not "
                          "been found. The list of available rotation finders is: "
                        << core::ObjectFactory::getInstance()->listClassesDerivedFrom<sofa::core::behavior::BaseRotationFinder>();
            this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
            return;
        }
    }

    reinitAssemblyCounter();

    this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
}

template <class TMatrix, class TVector>
void RotationMatrixSystem<TMatrix, TVector>::bwdInit()
{
    linearsystem::TypedMatrixLinearSystem<TMatrix, TVector>::bwdInit();

    // The main system is searched for only now, because the linear solvers may add it to the scene
    // during their initialization
    if (l_mainAssembledSystem.empty())
    {
        msg_info() << "Link \"" << l_mainAssembledSystem.getName() << "\" to the desired linear system should be set to ensure right behavior." << msgendl
                   << "First assembled linear system found in current context will be used (if any).";

        const auto listSystems = this->getContext()->template getObjects<sofa::core::behavior::BaseMatrixLinearSystem>(sofa::core::objectmodel::BaseContext::Local);
        for (const auto& system : listSystems)
        {
            if (system->getTemplateName() != "GraphScattered" && system != this)
            {
                l_mainAssembledSystem.set(system);
                break;
            }
        }
    }

    if (l_mainAssembledSystem.get() == nullptr)
    {
        msg_error() << "No linear system component found at path: " << l_mainAssembledSystem.getLinkedPath() << ", nor in current context: " << this->getContext()->name;
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }

    if (l_mainAssembledSystem->getTemplateName() == "GraphScattered")
    {
        msg_error() << "Cannot use the solver " << l_mainAssembledSystem->getName()
                    << " because it is templated on GraphScatteredType";
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }

    msg_info() << "Linear system path used: '" << l_mainAssembledSystem->getPathName() << "'";
}

template <class TMatrix, class TVector>
void RotationMatrixSystem<TMatrix, TVector>::reset()
{
    reinitAssemblyCounter();
}

template <class TMatrix, class TVector>
void RotationMatrixSystem<TMatrix, TVector>::buildSystemMatrix(
    const core::MechanicalParams* mparams)
{
    if (!l_mainAssembledSystem)
    {
        return;
    }

    bool isMainSystemAssembled = false;
    if (++m_assemblyCounter >= d_assemblingRate.getValue() || haveDofsChanged())
    {
        l_mainAssembledSystem->buildSystemMatrix(mparams);

        // The assembly may be disabled by the main solver, for example during an asynchronous
        // factorization. In this case, it is tried again the next time.
        isMainSystemAssembled = l_mainAssembledSystem->d_enableAssembly.getValue();
        if (isMainSystemAssembled)
        {
            m_assemblyCounter = 0;
        }
    }

    const auto systemSize = getMainSystemSize();
    if (!this->getSystemMatrix() || static_cast<sofa::Size>(this->getSystemMatrix()->rowSize()) != systemSize)
    {
        this->resizeSystem(systemSize);
        this->d_matrixSize.setValue({systemSize, systemSize});
    }

    if (isMainSystemAssembled)
    {
        // the states may be different from the last time
        this->m_mappingGraph.build(this->getSolveContext());
    }

    computeCurrentRotations(systemSize);
    if (isMainSystemAssembled)
    {
        m_newAssemblyRotations = m_currentRotations;
        m_hasNewAssembly = true;
    }
    m_isMatrixOutdated = true;
}

template <class TMatrix, class TVector>
bool RotationMatrixSystem<TMatrix, TVector>::haveDofsChanged()
{
    return l_mainAssembledSystem && l_mainAssembledSystem->haveDofsChanged();
}

template <class TMatrix, class TVector>
sofa::Size RotationMatrixSystem<TMatrix, TVector>::getMainSystemSize() const
{
    const auto* mainMatrix = l_mainAssembledSystem->getSystemBaseMatrix();
    return mainMatrix ? static_cast<sofa::Size>(mainMatrix->rowSize()) : 0;
}

template <class TMatrix, class TVector>
void RotationMatrixSystem<TMatrix, TVector>::updateRotationsSinceFactorization(const bool isLastAssembledMatrix)
{
    if (!this->getSystemMatrix())
    {
        return;
    }

    if (m_hasNewAssembly)
    {
        std::swap(m_previousAssemblyRotations, m_lastAssemblyRotations);
        std::swap(m_lastAssemblyRotations, m_newAssemblyRotations);
        m_hasNewAssembly = false;
        m_isMatrixOutdated = true;
    }

    if (!m_isMatrixOutdated && m_isRelativeToLastAssembly == isLastAssembledMatrix)
    {
        return;
    }

    const auto& assemblyRotations = isLastAssembledMatrix ? m_lastAssemblyRotations : m_previousAssemblyRotations;
    if (assemblyRotations.rowSize() == m_currentRotations.rowSize())
    {
        m_currentRotations.opMulMT(*this->getSystemMatrix(), assemblyRotations);
    }
    else
    {
        this->getSystemMatrix()->setIdentity();
    }

    m_isMatrixOutdated = false;
    m_isRelativeToLastAssembly = isLastAssembledMatrix;
}

template <class TMatrix, class TVector>
void RotationMatrixSystem<TMatrix, TVector>::reinitAssemblyCounter()
{
    m_assemblyCounter = d_assemblingRate.getValue();  // to assemble the first time
}

template <class TMatrix, class TVector>
void RotationMatrixSystem<TMatrix, TVector>::computeCurrentRotations(const sofa::Size systemSize)
{
    if (static_cast<sofa::Size>(m_currentRotations.rowSize()) != systemSize)
    {
        m_currentRotations.resize(systemSize, systemSize);
    }

    // the DOFs which are not associated to the rotation finder do not rotate
    m_currentRotations.setIdentity();

    if (!l_rotationFinder)
    {
        return;
    }

    sofa::Size offset = 0;
    if (const auto* stateAccessor = dynamic_cast<sofa::core::behavior::StateAccessor*>(l_rotationFinder.get()))
    {
        const auto& states = stateAccessor->getMechanicalStates();
        if (states.size() != 1 || !states[0])
        {
            msg_warning_once() << "The rotations are ignored: the rotation finder must be associated to one mechanical state";
            return;
        }

        sofa::core::behavior::BaseMechanicalState* state = states[0];
        const auto& mainStates = this->m_mappingGraph.getMainMechanicalStates();
        if (std::find(mainStates.begin(), mainStates.end(), state) == mainStates.end())
        {
            msg_warning_once() << "The rotations are ignored: the mechanical state '" << state->getPathName()
                << "' associated to the rotation finder is not in the linear system (it is mapped, for example)";
            return;
        }

        offset = this->m_mappingGraph.getPositionInGlobalMatrix(state)[0];
        if (state->getMatrixBlockSize() != 3 || offset % 3 != 0 || offset + state->getMatrixSize() > systemSize)
        {
            msg_warning_once() << "The rotations are ignored: the mechanical state '" << state->getPathName()
                << "' associated to the rotation finder is not compatible with a matrix made of 3x3 blocks";
            return;
        }
    }

    l_rotationFinder->getRotations(&m_currentRotations, static_cast<int>(offset));
}

}  // namespace sofa::component::linearsolver::preconditioner
