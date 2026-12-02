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
#include <sofa/core/objectmodel/BaseComponent.h>


namespace sofa::simulation::integrationscheme
{

class ImplicitIntegrationScheme;

/**
 * Component responsible of bootstrapping the Newton-Raphson integration step by providing a first guess.
 * This first guess must be a step in the unknown that will then be integrated by the integration
 * schemes.
 *
 * The actual implementation will be in the overridden 'setUnknownMethod' relying on the time
 * derivation degree of the unknown with respect to the Coord state.
 */
class SOFA_SIMULATION_CORE_API UnknownPredictor :
                            public sofa::core::objectmodel::BaseComponent
{
public:
    SOFA_ABSTRACT_CLASS(UnknownPredictor, sofa::core::objectmodel::BaseComponent);

    UnknownPredictor() = default;

    /**
     * Function called by the time integrator on every integration scheme to apply the prediction
     * to start the solving at this guess
     */
    void makeAndApplyPrediction(ImplicitIntegrationScheme * integrationScheme);

private:

    /**
     * True implementation of the unknown computation.
     */
    virtual void setUnknown(ImplicitIntegrationScheme * integrationScheme, unsigned unknownDerivativeOrder) = 0;
};
} // namespace sofa::component::integrationscheme


