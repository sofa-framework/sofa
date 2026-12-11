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
#include <sofa/component/integrationscheme/forward/config.h>

#include <sofa/core/behavior/LinearSolver.h>
#include <sofa/core/behavior/MultiVec.h>
#include <sofa/simulation/MappingGraphMechanicalOperations.h>

namespace sofa::simulation::common
{
class MechanicalOperations;
class VectorOperations;
}

#include <sofa/simulation/integrationscheme/ExplicitIntegrationScheme.h>

namespace sofa::component::integrationscheme::forward
{

/**
 * The simplest time integration of a second-order ODE.
 *
 * This component integrates a second-order ODE of the form
 *     M * q'' = r(t, q, q')
 * written as a first-order system on the pair (q, q'), where:
 * - q is the primary state variable (the position in mechanics),
 * - q' is its first time derivative (the velocity in mechanics),
 * - q'' is its second time derivative (the acceleration in mechanics),
 * - M is a matrix (the mass matrix in mechanics),
 * - r is the right-hand side of the ODE (the forces in mechanics).
 *
 * Two variants of the Euler method are available in this component:
 * - forward Euler method, also called explicit Euler method
 * - semi-implicit Euler method, also called semi-explicit Euler method or symplectic Euler
 *
 * In both variants, q'' is first computed by solving the linear system M * q'' = r.
 * In case of a diagonal matrix M, M is trivially invertible and q'' can be computed
 * without a linear solver. Otherwise, a linear solver is required.
 *
 * r is evaluated at the current state (q_n, q'_n). In mechanics, it is accumulated by
 * force fields through the addForce function, and mappings can also contribute by
 * projecting the forces of mapped objects.
 *
 * Explicit Euler method:
 * The option "symplectic" must be set to false to use this variant.
 * The explicit Euler method produces an approximate discrete solution by iterating
 * q_{n+1}  = q_n  + q'_n * dt
 * q'_{n+1} = q'_n + q''  * dt
 *
 * Semi-implicit Euler method:
 * The option "symplectic" must be set to true to use this variant.
 * The semi-implicit Euler method produces an approximate discrete solution by iterating
 * q'_{n+1} = q'_n + q''      * dt
 * q_{n+1}  = q_n  + q'_{n+1} * dt
 *
 * The semi-implicit Euler method is more robust than the standard Euler method.
 * For Hamiltonian systems, it is symplectic: the energy error of conservative systems
 * remains bounded over long simulations instead of drifting.
 */
class SOFA_COMPONENT_INTEGRATIONSCHEME_FORWARD_API EulerExplicitIntegrationScheme : public simulation::integrationscheme::ExplicitIntegrationScheme
{
public:
    SOFA_CLASS(EulerExplicitIntegrationScheme, simulation::integrationscheme::ExplicitIntegrationScheme);

protected:
    EulerExplicitIntegrationScheme();

public:

    Data<bool> d_symplectic; ///< If true (default), the velocities are updated before the positions and the method is symplectic, more robust. If false, the positions are updated before the velocities (standard Euler, less robust).
    Data<bool> d_threadSafeVisitor; ///< If true, do not use realloc and free visitors in fwdInteractionForceField.

    SingleLink<EulerExplicitIntegrationScheme, core::behavior::LinearSolver, BaseLink::FLAG_STRONGLINK> l_linearSolver;


    virtual SReal getVelocityIntegrationFactor() const override
    {
        return m_dt;
    }

    virtual SReal getPositionIntegrationFactor() const override
    {
        return d_symplectic.getValue()*m_dt*m_dt;
    }

    void init() override ;

protected:

    virtual void doIntegrate(const core::ExecParams* params, sofa::core::MultiVecCoordId primaryStateVariableResultId, sofa::core::MultiVecDerivId derivStateVariableResultId) override;

    /// Update the state variables (primary state and its first time derivative) based on
    /// the computed second time derivative of the primary state
    /// The update takes constraints into account
    void updateState(sofa::simulation::common::VectorOperations* vop,
                     sofa::simulation::common::MappingGraphMechanicalOperations* mop,
                     sofa::core::MultiVecCoordId primaryStateVariableResultId,
                     sofa::core::MultiVecDerivId derivStateVariableResultId,
                     const sofa::core::behavior::MultiVecDeriv& stateSecondDerivative) const;

    /// Gravity times time step size is added to the velocity for some masses
    /// v += g * dt
    static void addSeparateGravity(sofa::simulation::common::MappingGraphMechanicalOperations* mop, SReal dt, core::MultiVecDerivId v);

    /// Assemble the right-hand side of the ODE (the force vector in mechanics)
    void computeOdeRhs(sofa::simulation::common::MappingGraphMechanicalOperations* mop, core::MultiVecDerivId odeRhs) const;

    /// Compute the second time derivative of the state from the ODE right-hand side and the
    /// inverse of the mass matrix, when this inverse is trivial (e.g. diagonal mass matrix)
    /// stateSecondDerivative = M^-1 * odeRhs
    /// In mechanics: acc = M^-1 * f
    static void solveTrivialLinearSystem(sofa::simulation::common::MappingGraphMechanicalOperations* mop,
                                         core::MultiVecDerivId stateSecondDerivativeId,
                                         core::ConstMultiVecDerivId odeRhsId);

    /// Apply projective constraints, such as FixedProjectiveConstraint
    void projectResponse(sofa::simulation::common::MappingGraphMechanicalOperations* mop, core::MultiVecDerivId vecId) const;

    static void solveConstraints(sofa::simulation::common::MappingGraphMechanicalOperations* mop, core::MultiVecDerivId stateSecondDerivative);

    void assembleSystemMatrix(sofa::simulation::common::MappingGraphMechanicalOperations* mop) const;

    void solveSystem(core::MultiVecDerivId solution, core::MultiVecDerivId rhs) const;

    bool isMassMatrixTriviallyInvertible(const core::ExecParams* params) const;
};

} // namespace sofa::component::integrationscheme::forward
