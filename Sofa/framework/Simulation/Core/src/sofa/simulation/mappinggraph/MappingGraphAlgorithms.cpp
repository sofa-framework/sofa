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
#include <sofa/simulation/MappingGraph.h>
#include <sofa/simulation/mappinggraph/MappingGraphAlgorithms.h>
#include <sofa/simulation/task/ParallelForEach.h>

namespace sofa::simulation
{

namespace
{
bool shouldVisit(const BaseMappingGraphNode* node, VisitorApplication scope)
{
    // The nodes in or below a cycle are not ordered: they are ignored by all the traversals.
    if (node && node->isOrdered())
    {
        switch (scope)
        {
            case VisitorApplication::ONLY_MAPPED_NODES:
                return node->isMapped();
            case VisitorApplication::ONLY_MAIN_NODES:
                return !node->isMapped();
            case VisitorApplication::ALL_NODES:
            default:
                return true; // Visit all nodes.
        }
    }
    return false;
}
}

void MappingGraphAlgorithms::traverse(MappingGraphVisitor& visitor, VisitorApplication scope) const
{
    for (auto& node : m_mappingGraph->m_allNodes)
    {
        if (shouldVisit(node.get(), scope))
        {
            node->accept(visitor);
        }
    }
}

void MappingGraphAlgorithms::traverse(MappingGraphVisitor& visitor,
    VisitorApplication scope, TaskScheduler* taskScheduler) const
{
    if (taskScheduler)
    {
        sofa::type::vector<BaseMappingGraphNode::SPtr> visitableNodes;
        for (const auto& node : m_mappingGraph->m_allNodes)
        {
            if (shouldVisit(node.get(), scope))
            {
                visitableNodes.push_back(node);
            }
        }

        sofa::simulation::parallelForEach(*taskScheduler,
            visitableNodes.begin(), visitableNodes.end(),
            [&visitor](const auto& node)
            {
                node->accept(visitor);
            });
    }
    else
    {
        traverse(visitor, scope);
    }
}

void MappingGraphAlgorithms::traverseTopDown(MappingGraphVisitor& visitor,
                                             VisitorApplication scope) const
{
    // The topological order is computed once when the graph is built: the traversal does not
    // modify the nodes, so it can be nested in another traversal.
    for (const auto* node : m_mappingGraph->m_topologicalOrder)
    {
        if (shouldVisit(node, scope))
        {
            node->accept(visitor);
        }
    }
}

void MappingGraphAlgorithms::traverseBottomUp(MappingGraphVisitor& visitor,
                                              VisitorApplication scope) const
{
    // The bottom-up traversal is the reversed top-down (topological) order.
    const auto& order = m_mappingGraph->m_topologicalOrder;
    for (auto it = order.crbegin(); it != order.crend(); ++it)
    {
        if (shouldVisit(*it, scope))
        {
            (*it)->accept(visitor);
        }
    }
}

void MappingGraphAlgorithms::traverseComponentGroups(
    MappingGraphVisitor& visitor, VisitorApplication scope) const
{
    for (auto& [states, node] : m_mappingGraph->m_groupIndex)
    {
        if (shouldVisit(node.get(), scope))
        {
            for (auto& child : node->m_children)
            {
                child->accept(visitor);
            }
        }
    }
}

void MappingGraphAlgorithms::traverseComponentGroups(MappingGraphVisitor& visitor,
                                                     VisitorApplication scope,
                                                     TaskScheduler* taskScheduler) const
{
    if (taskScheduler)
    {
        sofa::type::vector<BaseMappingGraphNode::SPtr> parallelNodes, sequentialNodes;
        for (const auto& [states, node] : m_mappingGraph->m_groupIndex)
        {
            if (shouldVisit(node.get(), scope))
            {
                //with a size of 1, we are sure that they are all different, preventing data races
                if ( states.size() == 1)
                {
                    parallelNodes.push_back(node);
                }
                else
                {
                    sequentialNodes.push_back(node);
                }
            }
        }

        sofa::simulation::parallelForEach(*taskScheduler,
            parallelNodes.begin(), parallelNodes.end(),
            [&visitor](const auto& node)
            {
                for (auto& child : node->m_children)
                {
                    child->accept(visitor);
                }
            });

        for (const auto& node : sequentialNodes)
        {
            for (auto& child : node->m_children)
            {
                child->accept(visitor);
            }
        }
    }
    else
    {
        traverseComponentGroups(visitor, scope);
    }
}


}  // namespace sofa::simulation
