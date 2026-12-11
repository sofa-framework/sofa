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
#include <sofa/component/integrationscheme/backward/config.h>

#include <sofa/core/behavior/LinearSolver.h>
#include <sofa/core/behavior/MultiVec.h>
#include <sofa/core/behavior/LinearSolverAccessor.h>
#include <sofa/simulation/integrationscheme/ImplicitIntegrationScheme.h>

namespace sofa::simulation::common
{
class MechanicalOperations;
class VectorOperations;
}

namespace sofa::component::integrationscheme::backward
{

class SOFA_COMPONENT_INTEGRATIONSCHEME_BACKWARD_API StaticEquilibriumIntegrationScheme :
                            public sofa::simulation::integrationscheme::ImplicitIntegrationScheme
{
public:
    SOFA_CLASS(StaticEquilibriumIntegrationScheme, ImplicitIntegrationScheme);

    StaticEquilibriumIntegrationScheme();


    virtual void computeLHS() override;
    virtual void computeRHS(bool recompute) override;
    virtual SReal evaluateResidual(bool recompute) override;
    virtual void solveLinearEquation() override;
    virtual void updateStatesFromLinearSolution(SReal alpha, bool pushForwardStates = true) override;

    virtual SReal getVelocityIntegrationFactor() const override final;
    virtual SReal getPositionIntegrationFactor() const override final;

    virtual void finalizeIntegrationStep(bool advanceTime) override;

protected:
    virtual void doSetupIntegrationStep(const core::ExecParams* params, SReal dt, sofa::core::MultiVecCoordId xResult, sofa::core::MultiVecDerivId vResult) override;

    virtual sofa::Size getIntegrationSchemeTimeOrder() const override;

    void computeG0();


    virtual unsigned getUnknownDerivativeOrder() const override
    {
        return 0;
    }

};

} // namespace sofa::component::integrationscheme::backward
