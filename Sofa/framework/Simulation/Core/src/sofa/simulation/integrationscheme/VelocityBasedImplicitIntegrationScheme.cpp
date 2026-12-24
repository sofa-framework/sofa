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
#include <sofa/simulation/integrationscheme/VelocityBasedImplicitIntegrationScheme.h>

#include <sofa/core/ObjectFactory.h>
#include <sofa/core/behavior/BaseMass.h>
#include <sofa/core/behavior/LinearSolver.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/helper/AdvancedTimer.h>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/simulation/DifferentialOperations.h>

#include <sofa/simulation/mechanicalvisitor/MechanicalVOpVisitor.h>
using sofa::simulation::mechanicalvisitor::MechanicalVOpVisitor;

namespace sofa::simulation::integrationscheme
{

VelocityBasedImplicitIntegrationScheme::VelocityBasedImplicitIntegrationScheme()
: d_firstOrder(initData(&d_firstOrder, false, "firstOrder", "Use this ODE to integrate first order ODE. This will replace the dynamic equation from Ma=f(x,v) to Mv=f(x), meaning that the mass component now acts as capacity."))
, d_computeFinalAcceleration(initData(&d_computeFinalAcceleration, false, "computeFinalAcceleration", "If true the integration scheme will compute the total acceleration of the timestep after updating the positions. If false, the acceleration vector is only a result of an internal computation."))
, d_impulseBased(initData(&d_impulseBased, false, "impulseBased", "If true the integration scheme will compute the right-hand-side in term of impulse instead of forces."))
{}


void VelocityBasedImplicitIntegrationScheme::init()
{
    Inherit1::init();
    Inherit2::init();
    if (d_impulseBased.getValue())
    {
        msg_warning() << "You have activated the impulse-based computation. "
                         "This is a backward compatibility enabling to compute the right-hand-side "
                         "the same way as before the ODE into IntegrationScheme refactoring.\n"
                         "To use with caution, some components have been adapted to force-based "
                         "computation without any compatibility layer (e.g. PrecomputedConstraintcorrection or UncoupledConstraintcorrection)";
    }
}

void VelocityBasedImplicitIntegrationScheme::doSetupIntegrationStep(const core::ExecParams* params, SReal dt, sofa::core::MultiVecCoordId xResult, sofa::core::MultiVecDerivId vResult)
{
    SOFA_UNUSED(dt);
    SOFA_UNUSED(params);
    SOFA_UNUSED(vResult);
    SOFA_UNUSED(xResult);

    // Make sure the states are following the sizes
    simulation::common::VectorOperations::realloc(*m_vop, m_r0, "r0", this, true);
    simulation::common::VectorOperations::realloc(*m_vop, m_r1, "r1", this, true);
    simulation::common::VectorOperations::realloc(*m_vop, m_acceleration, "acceleration", this, true);
    simulation::common::VectorOperations::realloc(*m_vop, m_systemUnknown, "dv", this, true);


    // This is only there for lagrangian based simulation, to make sure we start using the real pose
    // instead of the free pos (same for velocity)
    simulation::mechanicalvisitor::MechanicalVOpVisitor copyPoseInFreePose(params, m_xResult, core::vec_id::write_access::position);
    simulation::mechanicalvisitor::MechanicalVOpVisitor copyVelInFreeVel(params, m_vResult, core::vec_id::write_access::velocity);
    copyVelInFreeVel.setMapped(true);
    copyPoseInFreePose.setMapped(true);
    this->getContext()->executeVisitor(&copyPoseInFreePose);
    this->getContext()->executeVisitor(&copyVelInFreeVel);

    // Deal with higher order integration scheme
    const Size order = getIntegrationSchemeTimeOrder();

    m_x0.resize(order);
    m_v0.resize(order);

    if (order == 0)
    {
        //Early return to avoid any overflow in for loops
        return;
    }

    for (unsigned i = 0; i < order; ++i)
    {
        // If first order, don't add the subscript
        simulation::common::VectorOperations::realloc(*m_vop, m_x0[i], "x0" + (order != 1 ? "_" + std::to_string(i)  : ""), this, false, false);
        simulation::common::VectorOperations::realloc(*m_vop, m_v0[i], "v0" + (order != 1 ? "_" + std::to_string(i)  : ""), this,false, false);

        // Only at the start of the simulation, copy the position/velocity values inside the stored
        // states to recreate the past
        if (!m_passedStatesValid)
        {
            sofa::core::behavior::MultiVecDeriv v0(m_vop.get(), m_v0[i]);
            v0.eq(core::vec_id::write_access::velocity);

            sofa::core::behavior::MultiVecCoord x0(m_vop.get(), m_x0[i]);
            x0.eq(core::vec_id::write_access::position);
        }
    }

    // Now shift all states to advance in time (skipped at the start of the simulation)
    if (m_passedStatesValid)
    {
        for (unsigned i = 0; i + 1 < order; ++i)
        {
            sofa::core::behavior::MultiVecCoord x(m_vop.get(), m_x0[i]);
            x.eq(m_x0[i+1]);
            sofa::core::behavior::MultiVecDeriv v(m_vop.get(), m_v0[i]);
            v.eq(m_v0[i+1]);

        }
    }
    m_passedStatesValid = true;

    // Store the previous state in its right position in the state vector
    sofa::core::behavior::MultiVecDeriv v0(m_vop.get(), m_v0[order - 1]);
    v0.eq(core::vec_id::write_access::velocity);

    sofa::core::behavior::MultiVecCoord x0(m_vop.get(), m_x0[order - 1]);
    x0.eq(core::vec_id::write_access::position);

}

void VelocityBasedImplicitIntegrationScheme::computeLHS(bool firstIteration)
{
    SOFA_UNUSED(firstIteration);

    // Make sure no one modified this
    m_mop->cparams.setX(m_xResult);
    m_mop->cparams.setV(m_vResult);

    m_mop->mparams.setX(m_xResult);
    m_mop->mparams.setV(m_vResult);

    // Set the factor of the left hand side taking into account the rayleigh damping
    // If we are in first order, no impulse scaling
    SCOPED_TIMER("setSystemMBKMatrix");
    const core::MatricesFactors::M mFact(d_firstOrder.getValue() ? 1.0_sreal
                                                                 : ((d_impulseBased.getValue() ? 1.0_sreal/this->getInverseVelocityUpdateDerivedFromVelocity() : 1.0_sreal ) * (this->getInverseVelocityUpdateDerivedFromVelocity() + d_rayleighMass.getValue())));
    const core::MatricesFactors::B bFact(d_firstOrder.getValue() ? 0
                                                                 : ((d_impulseBased.getValue() ? 1.0_sreal/this->getInverseVelocityUpdateDerivedFromVelocity() : 1.0_sreal ) * -1.0_sreal ));
    const core::MatricesFactors::K kFact(d_firstOrder.getValue() ? -this->getPositionUpdateDerivedFromVelocity()
                                                                 : ((d_impulseBased.getValue() ? 1.0_sreal/this->getInverseVelocityUpdateDerivedFromVelocity() : 1.0_sreal ) * -(this->getPositionUpdateDerivedFromVelocity() +d_rayleighStiffness.getValue())));

    m_mop->setSystemMBKMatrix(mFact, bFact, kFact, l_linearSolver.get());
}

void VelocityBasedImplicitIntegrationScheme::computeRHS(bool firstIteration)
{
    // Make sure no one modified this
    m_mop->cparams.setX(m_xResult);
    m_mop->cparams.setV(m_vResult);

    m_mop->mparams.setX(m_xResult);
    m_mop->mparams.setV(m_vResult);

    sofa::core::behavior::MultiVecDeriv f(m_vop.get(), core::vec_id::write_access::force );
    // Let's make sure f is cleared between each Newton steps
    f.clear();
    // The other one don't need to be clear as they are recomputed and not updated by the real IS impl

    {
        SCOPED_TIMER("ComputeForce");
        m_mop->mparams.setImplicit(true); // this solver is implicit
        // compute the net forces at the beginning of the time step
        m_mop->computeForce(m_mappingGraph, f, true, true, nullptr);
    }

    {
        SCOPED_TIMER("ComputeRHTerm");
        m_vop->v_eq(m_r0, f, 1.0);

        auto backV = m_mop->mparams.v();

        // This computes the explicit part of the Rayleigh damping
        // If we are in first order, no damping
        if ( !d_firstOrder.getValue()  && (fabs(d_rayleighMass.getValue()) > std::numeric_limits<SReal>::epsilon()
            || fabs(d_rayleighStiffness.getValue()) > std::numeric_limits<SReal>::epsilon()))
        {
            m_mop->mparams.setV(m_vResult);

            m_mop->addMBKv(m_mappingGraph,m_r0, core::MatricesFactors::M(-d_rayleighMass.getValue()),
            core::MatricesFactors::B(0),
            core::MatricesFactors::K(d_rayleighStiffness.getValue()));
        }

        // R1 should be equal to 0 in theory when integration scheme is linear. But let's recompute
        // it anyway to compute the residual
        computeCurrentPositionIntegrationError(*m_vop, m_r1, m_xResult, m_vResult);
        if (firstIteration)
        {
            // This propagation is needed for forcefields that are applied to mapped objects. Then,
            // those mapped objects need to have the r1 up to date otherwise it'll add 0.
            simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r1);

            m_mop->mparams.setV(m_r1);
            m_mop->addMBKv(m_mappingGraph,m_r0, core::MatricesFactors::M(0.0),
                        core::MatricesFactors::B(0),
                        core::MatricesFactors::K(-1.0));
        }

        // If we are in first order, no acceleration in rhs
        if (! d_firstOrder.getValue() )
        {
            // In velocity-based IS the acceleration is not integrated but estimated using first order
            // backward finite difference on the velocity
            computeAccelerationFromVelocity(*m_vop, m_acceleration, m_vResult);

            // Again, as for m_r1, this propagation is needed for Mapped mass.
            // The acceleration of mapped states is J a + dJ v. The second term is responsible for
            // Coriolis and centrifugal effects of mapped masses. It requires the velocity of all
            // the parents, including mapped parents in a chain of mappings: it is pushed forward first.
            simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_vResult);
            simulation::common::DifferentialOperations::pushforwardSecondOrderTangent(m_mappingGraph, m_mop->mparams, m_acceleration, m_vResult);

            m_mop->mparams.setV(m_acceleration);
            m_mop->addMBKv(m_mappingGraph,m_r0, core::MatricesFactors::M(-1.0),
                        core::MatricesFactors::B(0),
                        core::MatricesFactors::K(0));
        }
        else
        {
            //When in first order, the RHS contains Mv to get an unknown in delta v and not in v
            m_mop->mparams.setV(m_vResult);
            m_mop->addMBKv(m_mappingGraph,m_r0, core::MatricesFactors::M(-1.0),
                        core::MatricesFactors::B(0),
                        core::MatricesFactors::K(0));
        }

        m_mop->mparams.setV(backV);

        // If we are in first order, no impulse scaling of the rhs
        if (d_impulseBased.getValue() && !d_firstOrder.getValue())
            m_vop->v_teq(m_r0, 1.0_sreal/this->getInverseVelocityUpdateDerivedFromVelocity());

        // Set the factor of the left hand side taking into account the rayleigh damping
        // Apply projective constraints to the full residual
        m_mop->projectResponse(m_mappingGraph,m_r0);
        m_mop->projectResponse(m_mappingGraph,m_r1);

        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r0);
        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r1);
    }

}


SReal VelocityBasedImplicitIntegrationScheme::evaluateResidual()
{
    core::behavior::MultiVecDeriv r0(m_vop.get(), m_r0);
    core::behavior::MultiVecDeriv r1(m_vop.get(), m_r1);

    return r0.dot(r0) + r1.dot(r1);
}

void VelocityBasedImplicitIntegrationScheme::solveLinearEquation()
{
    SCOPED_TIMER("MBKSolve");
    l_linearSolver->getLinearSystem()->setSystemSolution(m_systemUnknown);
    l_linearSolver->getLinearSystem()->setRHS(m_r0);
    l_linearSolver->solveSystem();
    l_linearSolver->getLinearSystem()->dispatchSystemSolution(m_systemUnknown);

    simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_systemUnknown);
}

void VelocityBasedImplicitIntegrationScheme::updateStatesFromLinearSolution(SReal alpha, bool firstIteration)
{
    sofa::core::behavior::MultiVecCoord pos(m_vop.get(), m_xResult);
    sofa::core::behavior::MultiVecDeriv vel(m_vop.get(), m_vResult );

    //Update position w/r to unknown
    pos.peq(m_systemUnknown, alpha * getPositionUpdateDerivedFromVelocity());

    //TODO make this work with alpha, iteration might be still 0 but we are in the linesearch algo and we don't want to remove this each time...
    // R1 should be equal to 0, avoids computation
    if (firstIteration)
    {
        //Update position w/r R1
        pos.peq(m_r1, -1.0);
    }

    // Accumulate the velocity
    vel.peq(m_systemUnknown, alpha);

    // TODO this collides with Free motion propagation using a MechanicalVOpVisitor and expecting a EulerImplicit
    //      future implementation of global Newton will reactivate those
    // simulation::common::DifferentialOperations::pushforwardCoord(m_mappingGraph, m_mop->mparams, pos);
    // simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, vel);

}


void VelocityBasedImplicitIntegrationScheme::finalizeIntegrationStep()
{
    if (d_computeFinalAcceleration.getValue())
    {
        computeAccelerationFromVelocity(*m_vop, m_acceleration, m_vResult);
        // The acceleration of mapped states is J a + dJ v: the velocity is pushed forward first
        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_vResult);
        simulation::common::DifferentialOperations::pushforwardSecondOrderTangent(m_mappingGraph, m_mop->mparams, m_acceleration, m_vResult);
    }
}

SReal VelocityBasedImplicitIntegrationScheme::getVelocityIntegrationFactor() const
{
    return 1.0_sreal;
}

SReal VelocityBasedImplicitIntegrationScheme::getPositionIntegrationFactor() const
{
    return getPositionUpdateDerivedFromVelocity();
}

} // namespace sofa::component::integrationscheme::forward
