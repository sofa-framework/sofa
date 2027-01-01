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
#include <sofa/core/behavior/BaseIntegrationScheme.h>
#include <sofa/simulation/integrationscheme/ImplicitIntegrationScheme.h>
#include <cstdlib>
#include <cmath>
#include <sofa/core/objectmodel/BaseNode.h>

#include <sofa/simulation/MechanicalOperations.h>
#include <sofa/simulation/VectorOperations.h>

namespace sofa::simulation::integrationscheme
{


ImplicitIntegrationScheme::ImplicitIntegrationScheme()
: d_rayleighStiffness(initData(&d_rayleighStiffness, 0.0_sreal, "rayleighStiffness", "Rayleigh damping coefficient related to stiffness, > 0") )
, d_rayleighMass(initData(&d_rayleighMass, 0.0_sreal, "rayleighMass", "Rayleigh damping coefficient related to mass, > 0"))
, l_unknownPredictor(initLink("unknownPredictor", "Link to an object of type UnknownPredictor enabling to make a first guess and start the Newton in a better place"))
, m_vop(nullptr)
, m_mop(nullptr)
, m_params(nullptr)
, m_passedStatesValid(false)
, m_previousStepRejected(false)
{

}

void ImplicitIntegrationScheme::reset()
{
    m_passedStatesValid = false;
}

void ImplicitIntegrationScheme::setupIntegrationStep(const core::ExecParams* params, SReal dt, sofa::core::MultiVecCoordId xResult, sofa::core::MultiVecDerivId vResult)
{

    m_vop = std::make_shared<sofa::simulation::common::VectorOperations>( params, this->getContext() );
    m_mop = std::make_unique<sofa::simulation::common::MappingGraphMechanicalOperations >( params, this->getContext() );

    m_params = params;
    m_dt = dt;
    m_xResult = xResult;
    m_vResult = vResult;

    this->m_mappingGraph.build(this->getContext());


    // dx is no longer allocated by default (but it will be deleted automatically by the mechanical objects)
    sofa::core::behavior::MultiVecDeriv dx(m_vop.get(), core::vec_id::write_access::dx);
    dx.realloc(m_vop.get(), true, true);

    doSetupIntegrationStep(params, dt, xResult, vResult);

    if (l_unknownPredictor)
    {
        l_unknownPredictor->makeAndApplyPrediction(this);
    }

}


void ImplicitIntegrationScheme::finalizeIntegrationStep(bool advanceTime)
{
    if (!advanceTime)
    {
        m_vop->v_eq(m_xResult, m_x0.back());
        m_vop->v_eq(m_vResult, m_v0.back());
        m_mop->propagateXAndV(m_xResult,m_vResult );
    }
    m_previousStepRejected = !advanceTime;
    doFinalizeIntegrationStep(advanceTime);
};

void ImplicitIntegrationScheme::integrate(const core::ExecParams* params, SReal dt, sofa::core::MultiVecCoordId xResult, sofa::core::MultiVecDerivId vResult)
{
    setupIntegrationStep(params, dt, xResult, vResult);
    computeRHS(true);
    computeLHS();
    solveLinearEquation();
    updateStatesFromLinearSolution(1.0, false);
    finalizeIntegrationStep(true);
}

}
