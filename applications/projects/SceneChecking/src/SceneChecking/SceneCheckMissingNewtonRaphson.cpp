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
#include <SceneChecking/SceneCheckMissingNewtonRaphson.h>

#include <sofa/component/integrationscheme/backward/StaticEquilibriumIntegrationScheme.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/NewtonRaphson.h>
#include <sofa/simulation/SceneCheckMainRegistry.h>

namespace sofa::_scenechecking_
{

const bool SceneCheckMissingNewtonRaphsonRegistered = sofa::simulation::SceneCheckMainRegistry::addToRegistry(SceneCheckMissingNewtonRaphson::newSPtr());

using sofa::simulation::Node;
using sofa::component::integrationscheme::backward::StaticEquilibriumIntegrationScheme;

const std::string SceneCheckMissingNewtonRaphson::getName()
{
    return "SceneCheckMissingNewtonRaphson";
}

const std::string SceneCheckMissingNewtonRaphson::getDesc()
{
    return "Check that a StaticEquilibriumIntegrationScheme is driven by a NewtonRaphson";
}

void SceneCheckMissingNewtonRaphson::doInit(Node* node)
{
    SOFA_UNUSED(node);
    m_checkDone = false;
    m_message.str("");
}

void SceneCheckMissingNewtonRaphson::doCheckOn(Node* node)
{
    if(m_checkDone)
        return;

    const sofa::core::objectmodel::BaseContext* root = node->getContext()->getRootContext();

    std::vector<StaticEquilibriumIntegrationScheme*> staticSchemes;
    root->get<StaticEquilibriumIntegrationScheme>(&staticSchemes, sofa::core::objectmodel::BaseContext::SearchDown);

    m_checkDone = true;

    if(staticSchemes.empty())
        return;

    sofa::simulation::NewtonRaphson* newtonRaphson = nullptr;
    root->get(newtonRaphson, sofa::core::objectmodel::BaseContext::SearchRoot);

    if(!newtonRaphson)
    {
        for(const auto* scheme : staticSchemes)
        {
            m_message << "The component \"" << scheme->getName() << "\" (StaticEquilibriumIntegrationScheme) is used without a NewtonRaphson." << msgendl;
        }
        m_message << "Without NewtonRaphson, only a single linear solve is performed and the static equilibrium is not reached." << msgendl;
        m_message << "Add a NewtonRaphson component at the root of the scene to fix this." << msgendl;
    }
}

void SceneCheckMissingNewtonRaphson::doPrintSummary()
{
    if(m_checkDone && m_message.str() != "")
    {
        scnchecking_warning(this->getName()) << m_message.str();
    }
}

} // namespace sofa::_scenechecking_
