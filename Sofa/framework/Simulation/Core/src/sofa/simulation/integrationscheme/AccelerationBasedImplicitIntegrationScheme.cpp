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
#include <sofa/simulation/integrationscheme/AccelerationBasedImplicitIntegrationScheme.h>

#include <sofa/core/ObjectFactory.h>
#include <sofa/core/behavior/BaseMass.h>
#include <sofa/core/behavior/LinearSolver.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/helper/AdvancedTimer.h>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/simulation/DifferentialOperations.h>
#include <sofa/simulation/mechanicalvisitor/MechanicalVOpVisitor.h>




namespace sofa::simulation::integrationscheme
{

void AccelerationBasedImplicitIntegrationScheme::doSetupIntegrationStep(const core::ExecParams* params, SReal dt, sofa::core::MultiVecCoordId xResult, sofa::core::MultiVecDerivId vResult)
{
    SOFA_UNUSED(dt);
    SOFA_UNUSED(params);
    SOFA_UNUSED(vResult);
    SOFA_UNUSED(xResult);

    // Make sure the states are following the sizes
    simulation::common::VectorOperations::realloc(*m_vop, m_r0, "r0", this, true);
    simulation::common::VectorOperations::realloc(*m_vop, m_r1, "r1", this, true);
    simulation::common::VectorOperations::realloc(*m_vop, m_r2, "r2", this, true);
    simulation::common::VectorOperations::realloc(*m_vop, m_acceleration, "acceleration", this, true);
    simulation::common::VectorOperations::realloc(*m_vop, m_systemUnknown, "da", this, true);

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
    m_a0.resize(order);

    if (order == 0)
    {
        //Early return to avoid any overflow in for loops
        return;
    }

    if (!m_passedStatesValid)
    {
        //This is the first time we go through this function, this means the acceleration needs to be computed
        m_mop->computeAcc(0,m_acceleration,m_xResult,m_vResult);
    }

    for (unsigned i = 0; i < order; ++i)
    {
        // If first order, don't add the subscript
        simulation::common::VectorOperations::realloc(*m_vop, m_x0[i], "x0" + (order != 1 ? "_" + std::to_string(i)  : ""), this);
        simulation::common::VectorOperations::realloc(*m_vop, m_v0[i], "v0" + (order != 1 ? "_" + std::to_string(i)  : ""), this);
        simulation::common::VectorOperations::realloc(*m_vop, m_a0[i], "a0" + (order != 1 ? "_" + std::to_string(i)  : ""), this, true);

        // Only at the start of the simulation, copy the position/velocity values inside the stored
        // states to recreate the past
        if (!m_passedStatesValid)
        {
            sofa::core::behavior::MultiVecDeriv v0(m_vop.get(), m_v0[i]);
            v0.eq(core::vec_id::write_access::velocity);
            sofa::core::behavior::MultiVecCoord x0(m_vop.get(), m_x0[i]);
            x0.eq(core::vec_id::write_access::position);
            sofa::core::behavior::MultiVecDeriv a0(m_vop.get(), m_a0[i]);
            m_vop->v_eq(a0, m_acceleration);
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
            sofa::core::behavior::MultiVecDeriv a(m_vop.get(), m_a0[i]);
            a.eq(m_a0[i+1]);
        }
    }
    m_passedStatesValid = true;

    // Store the previous state in its right position in the state vector
    sofa::core::behavior::MultiVecDeriv v0(m_vop.get(), m_v0[order - 1]);
    v0.eq(core::vec_id::write_access::velocity);
    sofa::core::behavior::MultiVecCoord x0(m_vop.get(), m_x0[order - 1]);
    x0.eq(core::vec_id::write_access::position);
    sofa::core::behavior::MultiVecDeriv a0(m_vop.get(), m_a0[order - 1]);
    a0.eq(m_acceleration);

    //Propagate intermediate vectors
    for (unsigned i = 0; i < order; ++i)
    {
        simulation::common::DifferentialOperations::pushforwardCoord(m_mappingGraph, m_mop->mparams, m_x0[i]);
        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_v0[i]);
        simulation::common::DifferentialOperations::pushforwardSecondOrderTangent(m_mappingGraph, m_mop->mparams, m_a0[i], m_v0[i]);
    }

}

void AccelerationBasedImplicitIntegrationScheme::computeLHS(bool firstIteration)
{
    SOFA_UNUSED(firstIteration);

    // Make sure no one modified this
    m_mop->cparams.setX(m_xResult);
    m_mop->cparams.setV(m_vResult);

    m_mop->mparams.setX(m_xResult);
    m_mop->mparams.setV(m_vResult);

    // Those two factors relate the position (DGx) and the velocity (DGv) to the acceleration
    // We can think of them as the first order approximation of the IS in term of acceleration
    const SReal DGx = getPositionUpdateDerivedFromVelocity()*getVelocityUpdateDerivedFromAcceleration() + getPositionUpdateDerivedFromAcceleration();
    const SReal DGv = getVelocityUpdateDerivedFromAcceleration();

    // Set the factor of the left hand side taking into account the rayleigh damping
    SCOPED_TIMER("setSystemMBKMatrix");
    const core::MatricesFactors::M mFact( 1 + DGv * d_rayleighMass.getValue() );
    const core::MatricesFactors::B bFact( -DGv );
    const core::MatricesFactors::K kFact( - DGx - DGv * d_rayleighStiffness.getValue() );

    m_mop->setSystemMBKMatrix(mFact, bFact, kFact, l_linearSolver.get());
}

void AccelerationBasedImplicitIntegrationScheme::computeRHS(bool firstIteration)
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

        // This computes the explicit part of the Rayleigh damping
        if (   fabs(d_rayleighMass.getValue()) > std::numeric_limits<SReal>::epsilon()
            || fabs(d_rayleighStiffness.getValue()) > std::numeric_limits<SReal>::epsilon())
        {
            m_mop->addMBKv(m_mappingGraph, m_r0, core::MatricesFactors::M(-d_rayleighMass.getValue()),
            core::MatricesFactors::B(0),
            core::MatricesFactors::K(d_rayleighStiffness.getValue()));
        }



        auto backV = m_mop->mparams.v();

        // R1 and R2 should be equal to 0 in theory when integration scheme is linear. But let's
        // recompute them anyway to compute the residual
        computeCurrentPositionIntegrationError (*m_vop, m_r1, m_xResult, m_vResult, m_acceleration);
        computeCurrentVelocityIntegrationError (*m_vop, m_r2, m_vResult, m_acceleration);

        if (firstIteration)
        {
            simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r1);
            simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r2);

            m_mop->mparams.setV(m_r1);
            m_mop->addMBKv(m_mappingGraph, m_r0, core::MatricesFactors::M(0.0),
                           core::MatricesFactors::B(0),
                           core::MatricesFactors::K(-1.0));

            m_mop->mparams.setV(m_r2);
            m_mop->addMBKv(m_mappingGraph, m_r0, core::MatricesFactors::M(d_rayleighMass.getValue()),
                        core::MatricesFactors::B(-1.0),
                        core::MatricesFactors::K(-getPositionUpdateDerivedFromVelocity() - d_rayleighStiffness.getValue()));
        }

        // The acceleration of mapped states is J a + dJ v. The second term is responsible for
        // Coriolis and centrifugal effects of mapped masses. It requires the velocity of all
        // the parents, including mapped parents in a chain of mappings: it is pushed forward first.
        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_vResult);
        m_mop->mparams.setV(m_acceleration);
        simulation::common::DifferentialOperations::pushforwardSecondOrderTangent(m_mappingGraph, m_mop->mparams, m_acceleration, m_vResult);

        m_mop->addMBKv(m_mappingGraph, m_r0, core::MatricesFactors::M(-1.0),
                    core::MatricesFactors::B(0),
                    core::MatricesFactors::K(0));
        m_mop->mparams.setV(backV);

        // Apply projective constraints to the full residual
        m_mop->projectResponse(m_mappingGraph, m_r0);
        m_mop->projectResponse(m_mappingGraph, m_r1);
        m_mop->projectResponse(m_mappingGraph, m_r2);

        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r0);
        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r1);
        simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_r2);
    }

}

SReal AccelerationBasedImplicitIntegrationScheme::evaluateResidual()
{
    core::behavior::MultiVecDeriv r0(m_vop.get(), m_r0);
    core::behavior::MultiVecDeriv r1(m_vop.get(), m_r1);
    core::behavior::MultiVecDeriv r2(m_vop.get(), m_r2);

    return r0.dot(r0) + r1.dot(r1) + r2.dot(r2);
}

void AccelerationBasedImplicitIntegrationScheme::solveLinearEquation()
{
    SCOPED_TIMER("MBKSolve");

    l_linearSolver->getLinearSystem()->setSystemSolution(m_systemUnknown);
    l_linearSolver->getLinearSystem()->setRHS(m_r0);
    l_linearSolver->solveSystem();
    l_linearSolver->getLinearSystem()->dispatchSystemSolution(m_systemUnknown);

    simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, m_systemUnknown);
}

void AccelerationBasedImplicitIntegrationScheme::updateStatesFromLinearSolution(SReal alpha, bool firstIteration)
{
    sofa::core::behavior::MultiVecCoord pos(m_vop.get(), m_xResult);
    sofa::core::behavior::MultiVecDeriv vel(m_vop.get(), m_vResult );
    sofa::core::behavior::MultiVecDeriv acc(m_vop.get(), m_acceleration );


    // Those two factors relate the position (DGx) and the velocity (DGv) to the acceleration
    // We can think of them as the first order approximation of the IS in term of acceleration
    const SReal DGx = getPositionUpdateDerivedFromVelocity()*getVelocityUpdateDerivedFromAcceleration() + getPositionUpdateDerivedFromAcceleration();
    const SReal DGv = getVelocityUpdateDerivedFromAcceleration();

    //Update position, velocity and acceleration w/r to unknown
    acc.peq(m_systemUnknown, alpha);
    vel.peq(m_systemUnknown, alpha * DGv);
    pos.peq(m_systemUnknown, alpha * DGx);

    //TODO make this work with alpha, iteration might be still 0 but we are in the linesearch algo and we don't want to remove this each time...
    if (firstIteration)
    {
        vel.peq(m_r2, -1.0);
        pos.peq(m_r1, -1.0);

        const SReal pudfv = getPositionUpdateDerivedFromVelocity();
        if ( fabs(pudfv) > std::numeric_limits<SReal>::epsilon() )
            pos.peq(m_r2, -pudfv);
    }

    // TODO this collides with Free motion propagation using a MechanicalVOpVisitor and expecting a EulerImplicit
    //      future implementation of global Newton will reactivate those
    // simulation::common::DifferentialOperations::pushforwardCoord(m_mappingGraph, m_mop->mparams, pos);
    // simulation::common::DifferentialOperations::pushforwardTangent(m_mappingGraph, m_mop->mparams, vel);
    // The acceleration must be pushed forward after the velocity, as J a + dJ v:
    // simulation::common::DifferentialOperations::pushforwardSecondOrderTangent(m_mappingGraph, m_mop->mparams, acc, vel);
}



SReal AccelerationBasedImplicitIntegrationScheme::getVelocityIntegrationFactor() const
{
    return getVelocityUpdateDerivedFromAcceleration();
}

SReal AccelerationBasedImplicitIntegrationScheme::getPositionIntegrationFactor() const
{
    return getPositionUpdateDerivedFromVelocity()*getVelocityUpdateDerivedFromAcceleration() + getPositionUpdateDerivedFromAcceleration();
}




} // namespace sofa::component::integrationscheme::forward
