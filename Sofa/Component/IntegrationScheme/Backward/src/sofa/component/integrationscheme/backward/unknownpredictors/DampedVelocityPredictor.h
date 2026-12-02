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
#include <sofa/simulation/config.h>
#include <sofa/component/integrationscheme/backward/config.h>

#include <sofa/simulation/integrationscheme/UnknownPredictor.h>
#include <sofa/simulation/integrationscheme/ImplicitIntegrationScheme.h>


namespace sofa::component::integrationscheme::backward::unknownpredictors
{

class SOFA_COMPONENT_INTEGRATIONSCHEME_BACKWARD_API DampedVelocityPredictor :
                            public sofa::simulation::integrationscheme::UnknownPredictor
{
public:
    SOFA_CLASS(DampedVelocityPredictor, sofa::simulation::integrationscheme::UnknownPredictor);

    DampedVelocityPredictor();
private:

    virtual void setUnknown(simulation::integrationscheme::ImplicitIntegrationScheme * integrationScheme, unsigned unknownDerivativeOrder);

    sofa::core::objectmodel::Data<SReal> d_dampingCoefficient;
};
} // namespace sofa::component::integrationscheme::backward::unknownpredictors


