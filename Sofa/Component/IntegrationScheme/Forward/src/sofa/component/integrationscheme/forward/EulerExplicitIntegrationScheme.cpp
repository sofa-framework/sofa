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
#include <sofa/component/integrationscheme/forward/EulerExplicitIntegrationScheme.h>
#include <sofa/core/ObjectFactory.h>
#include <sofa/core/behavior/BaseMass.h>
#include <sofa/core/behavior/LinearSolver.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/helper/AdvancedTimer.h>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/simulation/MappingGraph.h>
#include <sofa/simulation/MechanicalOperations.h>
#include <sofa/simulation/VectorOperations.h>

#include "sofa/simulation/integrationscheme/ImplicitIntegrationScheme.h"

namespace sofa::component::integrationscheme::forward
{

using namespace sofa::defaulttype;
using namespace sofa::helper;
using namespace core::behavior;

void registerEulerExplicitIntegrationScheme(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(core::ObjectRegistrationData("The forward Euler and symplectic time integrator.")
        .add< EulerExplicitIntegrationScheme >());
}

EulerExplicitIntegrationScheme::EulerExplicitIntegrationScheme()
    : d_symplectic( initData( &d_symplectic, true, "symplectic", "If true (default), the velocities are updated before the positions and the method is symplectic, more robust. If false, the positions are updated before the velocities (standard Euler, less robust).") )
    , d_threadSafeVisitor(initData(&d_threadSafeVisitor, false, "threadSafeVisitor", "If true, do not use realloc and free visitors in fwdInteractionForceField."))
    , l_linearSolver(initLink("linearSolver", "Linear IntegrationScheme used by this component"))
{
}

void EulerExplicitIntegrationScheme::doIntegrate(const core::ExecParams* params, sofa::core::MultiVecCoordId primaryStateVariableResultId, sofa::core::MultiVecDerivId derivStateVariableResultId)
{
    if (!isComponentStateValid())
    {
        return;
    }

    SCOPED_TIMER("EulerExplicitSolve");

    // Initialize the set of multi-vectors computed by this IntegrationScheme
    MultiVecDeriv stateSecondDerivative (m_vop.get(), core::vec_id::write_access::dx); // second time derivative of the primary state variable. In mechanics, it's the acceleration in M a = f
    MultiVecDeriv odeRhs (m_vop.get(), core::vec_id::write_access::force ); // the right-hand side of the ODE. In mechanics, it's the forces in M a = f.

    addSeparateGravity(m_mop.get(), m_dt, derivStateVariableResultId);
    computeOdeRhs(m_mop.get(), odeRhs);

    // The inverse of the mass matrix may be trivial to compute. Otherwise, it requires the
    // assembly of a linear system and a linear IntegrationScheme to compute its solution.
    if(isMassMatrixTriviallyInvertible(params))
    {
        // stateSecondDerivative = M^-1 * odeRhs
        solveTrivialLinearSystem(m_mop.get(), stateSecondDerivative, odeRhs);
        projectResponse(m_mop.get(), stateSecondDerivative);
        solveConstraints(m_mop.get(), stateSecondDerivative);
    }
    else
    {
        projectResponse(m_mop.get(), odeRhs);

        if (l_linearSolver.get())
        {
            // Build the global matrix. In this IntegrationScheme, it is the global mass matrix
            // Projective constraints are also projected in this step
            assembleSystemMatrix(m_mop.get());

            // Solve the system to find the second time derivative of the state
            // Solve M * stateSecondDerivative = odeRhs
            solveSystem(stateSecondDerivative, odeRhs);
        }
        else
        {
            msg_error() << "Due to the presence of non-diagonal masses, the IntegrationScheme requires a linear IntegrationScheme";
            d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
            return;
        }
    }

    // Compute the new state from the second time derivative
    updateState(m_vop.get(), m_mop.get(), primaryStateVariableResultId, derivStateVariableResultId, stateSecondDerivative);
}

void EulerExplicitIntegrationScheme::updateState(sofa::simulation::common::VectorOperations* vop,
                                      sofa::simulation::common::MappingGraphMechanicalOperations* mop,
                                      sofa::core::MultiVecCoordId primaryStateVariableResultId,
                                      sofa::core::MultiVecDerivId derivStateVariableResultId,
                                      const sofa::core::behavior::MultiVecDeriv& stateSecondDerivative) const
{
    SOFA_UNUSED(mop);
    SCOPED_TIMER("updateState");

    // Initialize the set of multi-vectors computed by this IntegrationScheme
    // "newPrimaryStateVariable" could be "position()" or "freePosition()" depending on the
    // animation loop calling this ODE IntegrationScheme.
    // Similarly, "newDerivStateVariable" could be "velocity()" or "freeVelocity()".
    // In case "newPrimaryStateVariable" refers to "position()", it refers to the
    // same multi-vector as "primaryStateVariable". Similarly, for "newDerivStateVariable" and "derivStateVariable".
    MultiVecCoord newPrimaryStateVariable(vop, primaryStateVariableResultId); // position in mechanics
    MultiVecDeriv newDerivStateVariable(vop, derivStateVariableResultId); // first time derivative of the primary state variable; velocity in mechanics

    // Initialize the set of multi-vectors used to compute the new state
    MultiVecCoord primaryStateVariable(vop, core::vec_id::write_access::position ); //current primary state variable
    MultiVecDeriv derivStateVariable(vop, core::vec_id::write_access::velocity ); //current first time derivative of the primary state variable

    {
        typedef core::behavior::BaseMechanicalState::VMultiOp VMultiOp;

        // Create a set of linear operations that will be executed on two vectors
        // In our case, the operations will be executed to compute the new derivative vector,
        // and the new primary state vector. The order of execution is defined by
        // the symplectic property of the IntegrationScheme.
        VMultiOp ops(2);

        // Change order of operations depending on the symplectic flag
        const VMultiOp::size_type primaryId = d_symplectic.getValue(); // 1 if symplectic, 0 otherwise
        const VMultiOp::size_type derivativeId = 1 - primaryId; // 0 if symplectic, 1 otherwise

        // Access the set of operations corresponding to the derivative vector
        // In case of symplectic IntegrationScheme, these operations are executed first.
        auto& opsDeriv = ops[derivativeId];

        // Associate the new time derivative vector as the result to this set of operations
        opsDeriv.first = newDerivStateVariable;

        // The two following operations are actually a unique operation:
        // newDerivStateVariable = derivStateVariable + dt * stateSecondDerivative
        // The value 1.0 indicates that the first operation is based on the values
        // in the second pair and, therefore, the second operation is discarded.
        opsDeriv.second.emplace_back(derivStateVariable.id(), 1.0);
        opsDeriv.second.emplace_back(stateSecondDerivative.id(), m_dt);

        // Access the set of operations corresponding to the primary state vector
        // In case of symplectic IntegrationScheme, these operations are executed second.
        auto& opsPrimary = ops[primaryId];

        // Associate the new primary state vector as the result to this set of operations
        opsPrimary.first = newPrimaryStateVariable;

        // The two following operations are actually a unique operation:
        // newPrimaryStateVariable = primaryStateVariable + dt * d
        // where d is "newDerivStateVariable" in case of a symplectic IntegrationScheme, and "derivStateVariable" otherwise.
        // If symplectic: newPrimaryStateVariable = primaryStateVariable + dt * newDerivStateVariable,
        //                executed after newDerivStateVariable has been computed
        // If not symplectic: newPrimaryStateVariable = primaryStateVariable + dt * derivStateVariable
        // The value 1.0 indicates that the first operation is based on the values
        // in the second pair and, therefore, the second operation is discarded.
        opsPrimary.second.emplace_back(primaryStateVariable.id(), 1.0);
        opsPrimary.second.emplace_back(d_symplectic.getValue() ? newDerivStateVariable.id() : derivStateVariable.id(), m_dt);

        // Execute the defined operations to compute the new derivative vector and
        // the new primary vector.
        // 1. Calls the "vMultiOp" method of every mapped BaseMechanicalState objects found in the
        // current context tree. This method may be called with different parameters than for the non-mapped
        // BaseMechanicalState objects.
        // 2. Calls the "vMultiOp" method of every BaseMechanicalState objects found in the
        // current context tree.
        vop->v_multiop(ops);

        // Calls "solveConstraint" on every ConstraintIntegrationScheme objects found in the current context tree.
        m_mop->solveConstraint(newDerivStateVariable,core::ConstraintOrder::VEL);
        m_mop->solveConstraint(newPrimaryStateVariable,core::ConstraintOrder::POS);
    }
}

void EulerExplicitIntegrationScheme::init()
{
    Inherit1::init();

    if (!l_linearSolver.get())
    {
        l_linearSolver.set(getContext()->get<LinearSolver>());
        msg_info_when(l_linearSolver ) << "If a linear solver is required, the following will be used: '" << l_linearSolver->getPathName() << "'";
    }

    reinit();
    d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
}

void EulerExplicitIntegrationScheme::addSeparateGravity(sofa::simulation::common::MappingGraphMechanicalOperations* mop, SReal dt, core::MultiVecDerivId v)
{
    SCOPED_TIMER("addSeparateGravity");

    /// Calls the "addGravityToV" method of every BaseMass objects found in the current
    /// context tree, if the BaseMass object has the m_separateGravity flag set to true.
    /// The method "addGravityToV" usually performs v += dt * g
    mop->addSeparateGravity(dt, v);
}

void EulerExplicitIntegrationScheme::computeOdeRhs(sofa::simulation::common::MappingGraphMechanicalOperations* mop, core::MultiVecDerivId odeRhs) const
{
    SCOPED_TIMER("ComputeForce");

    // 1. Clear the ODE right-hand side vector (odeRhs := 0)
    // 2. Go down in the current context tree calling addForce on every forcefields
    // 3. Go up from the current context tree leaves calling applyJT on every mechanical mappings
    mop->computeForce(this->m_mappingGraph, odeRhs, true, true, nullptr);
}

void EulerExplicitIntegrationScheme::solveTrivialLinearSystem(sofa::simulation::common::MappingGraphMechanicalOperations* mop, core::MultiVecDerivId stateSecondDerivativeId, core::ConstMultiVecDerivId odeRhsId)
{
    SCOPED_TIMER("AccFromF");

    // stateSecondDerivative = M^-1 odeRhs
    // Since it requires the inverse of the mass matrix, this method is
    // probably implemented only for trivial matrix inversion, such as
    // a diagonal matrix.
    // For example, for a diagonal mass: a_i := f_i / M_ii
    mop->accFromF(stateSecondDerivativeId, odeRhsId);
}

void EulerExplicitIntegrationScheme::projectResponse(sofa::simulation::common::MappingGraphMechanicalOperations* mop, core::MultiVecDerivId vecId) const
{
    SCOPED_TIMER("projectResponse");

    // Calls the "projectResponse" method of every BaseProjectiveConstraintSet objects found in the
    // current context tree. An example of such constraint set is the FixedProjectiveConstraint. In this case,
    // it will set to 0 every row (i, _) of the input vector for the ith degree of freedom.
    mop->projectResponse(this->m_mappingGraph, vecId);
}

void EulerExplicitIntegrationScheme::solveConstraints(sofa::simulation::common::MappingGraphMechanicalOperations* mop, core::MultiVecDerivId stateSecondDerivative)
{
    SCOPED_TIMER("solveConstraint");

    // Calls "solveConstraint" method of every ConstraintIntegrationScheme objects found in the current context tree.
    mop->solveConstraint(stateSecondDerivative, core::ConstraintOrder::ACC);
}

void EulerExplicitIntegrationScheme::assembleSystemMatrix(sofa::simulation::common::MappingGraphMechanicalOperations* mop) const
{
    SCOPED_TIMER("MBKBuild");

    //    A. For LinearIntegrationScheme using a GraphScatteredMatrix (ie, non-assembled matrices), nothing appends.
    //    B. For LinearIntegrationScheme using other type of matrices (FullMatrix, SparseMatrix, CompressedRowSparseMatrix),
    //       the "addMBKToMatrix" method is called on each BaseForceField objects and the "applyConstraint" method
    //       is called on every BaseProjectiveConstraintSet objects. An example of such constraint set is the
    //       FixedProjectiveConstraint. In this case, it will set to 0 every column (_, i) and row (i, _) of the assembled
    //       matrix for the ith degree of freedom.
    mop->setSystemMBKMatrix(
        core::MatricesFactors::M(1),
        core::MatricesFactors::B(0),
        core::MatricesFactors::K(0), l_linearSolver.get());
}

void EulerExplicitIntegrationScheme::solveSystem(core::MultiVecDerivId solution, core::MultiVecDerivId rhs) const
{
    SCOPED_TIMER("MBKSolve");
    l_linearSolver->getLinearSystem()->setSystemSolution(solution);
    l_linearSolver->getLinearSystem()->setRHS(rhs);
    l_linearSolver->solveSystem();
    l_linearSolver->getLinearSystem()->dispatchSystemSolution(solution);
}


bool EulerExplicitIntegrationScheme::isMassMatrixTriviallyInvertible(const core::ExecParams* params) const
{
    SOFA_UNUSED(params);
    // To achieve a diagonal global mass matrix in this system:
    // 1) Each individual mass matrix must itself be diagonal.
    // 2) The mapped masses must also be mapped through a diagonal Jacobian matrix.

    // Diagonal Jacobian matrices are uncommon and challenging to detect, which means that even if
    // we identify a mapped mass, we cannot guarantee the global mass matrix will remain diagonal.
    // Moreover, computing the inverse of a mapped mass would require a complex API. Therefore, this
    // case is not supported without assembling the global mass matrix.
    bool hasMappedMass = false;
    this->m_mappingGraph.algorithms.traverseComponentGroups_([&hasMappedMass](const sofa::core::behavior::BaseMass&)
    {
        hasMappedMass = true;
    }, simulation::VisitorApplication::ONLY_MAPPED_NODES);
    if (hasMappedMass)
    {
        return false;
    }

    // At this stage, we know that we don't have any mapped mass. We can check if they are all diagonal.
    bool areAllMassesDiagonal = true;
    this->m_mappingGraph.algorithms.traverseComponentGroups_([&areAllMassesDiagonal](const sofa::core::behavior::BaseMass& mass)
    {
        areAllMassesDiagonal &= mass.isDiagonal();
    });

    return areAllMassesDiagonal;
}

} // namespace sofa::component::integrationscheme::forward
