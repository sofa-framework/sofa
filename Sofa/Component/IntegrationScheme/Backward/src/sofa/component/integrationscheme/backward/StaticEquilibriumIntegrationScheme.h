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
#include <sofa/core/objectmodel/lifecycle/RemovedData.h>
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

    core::objectmodel::lifecycle::RemovedData d_maxNbIterationsNewton {this, "v26.12", "v26.12", "maxNbIterationsNewton", "This parameter has moved to the NewtonRaphson component. Add a NewtonRaphson at the root of the scene and set it there instead."};
    core::objectmodel::lifecycle::RemovedData d_maxNbIterationsLineSearch {this, "v26.12", "v26.12", "maxNbIterationsLineSearch", "This parameter has moved to the NewtonRaphson component. Add a NewtonRaphson at the root of the scene and set it there instead."};
    core::objectmodel::lifecycle::RemovedData d_newtonStepSize {this, "v26.12", "v26.12", "newtonStepSize", "This parameter has moved to the NewtonRaphson component. Add a NewtonRaphson at the root of the scene and set it there instead."};
    core::objectmodel::lifecycle::RemovedData d_lineSearchReductionRate {this, "v26.12", "v26.12", "lineSearchReductionRate", "This parameter has moved to the NewtonRaphson component. Add a NewtonRaphson at the root of the scene and set it there instead."};
    core::objectmodel::lifecycle::RemovedData d_lineSearchArmijoFactor {this, "v26.12", "v26.12", "lineSearchArmijoFactor", "This parameter has moved to the NewtonRaphson component. Add a NewtonRaphson at the root of the scene and set it there instead."};
    core::objectmodel::lifecycle::RemovedData d_residualThreshold {this, "v26.12", "v26.12", "residualThreshold", "This parameter has moved to the NewtonRaphson component. Add a NewtonRaphson at the root of the scene and set it there instead."};
    core::objectmodel::lifecycle::RemovedData d_currentResidual {this, "v26.12", "v26.12", "currentResidual", "This data has moved to the NewtonRaphson component. Add a NewtonRaphson at the root of the scene and read it there instead."};
    core::objectmodel::lifecycle::RemovedData d_alwaysAdvanceNewton {this, "v26.12", "v26.12", "alwaysAdvanceNewton", "This parameter has moved to the NewtonRaphson component (as alwaysAdvanceTime). Add a NewtonRaphson at the root of the scene and set it there instead."};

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
