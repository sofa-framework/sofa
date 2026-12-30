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
#include <limits>
#include <memory>
#include <sofa/simulation/config.h>
#include <sofa/simulation/mappinggraph/MappingGraphVisitor.h>

namespace sofa::simulation
{


/**
 * @brief Abstract base class for nodes in the mapping graph.
 *
 * Provides common functionality for tracking prerequisites (parents) and dependencies
 * (children), forming a Directed Acyclic Graph (DAG). It implements the Visitor pattern.
 */
class SOFA_SIMULATION_CORE_API BaseMappingGraphNode : public std::enable_shared_from_this<BaseMappingGraphNode>
{
public:
    using SPtr = std::shared_ptr<BaseMappingGraphNode>;
    friend class MappingGraph;
    friend struct MappingGraphAlgorithms;

    virtual ~BaseMappingGraphNode() = default;

    /**
     * @brief Accepts a visitor, allowing the graph to be processed by an external algorithm.
     * @param visitor The concrete visitor implementation.
     */
    virtual void accept(MappingGraphVisitor& visitor) const = 0;

    /**
     * @brief Gets the name of the component represented by this node.
     * @return The name string.
     */
    virtual std::string getName() const { return {}; }

    enum class NodeType {
        MechanicalState,
        Mapping,
        Component,
        Group
    };

    virtual NodeType getType() const = 0;

    /**
     * @return True if the node has an ancestor which is a mapping node. The value is computed when
     * the graph is built.
     */
    bool isMapped() const;

    /**
     * @return True if the node has a position in the topological order computed when the graph is
     * built. False for the nodes in or below a cycle: they are ignored by the traversals.
     */
    bool isOrdered() const { return m_topologicalIndex != InvalidTopologicalIndex; }

    /// The parents and children are owned by the MappingGraph: they are valid as long as the graph
    /// is not cleared, rebuilt or destroyed.
    const sofa::type::vector<BaseMappingGraphNode*>& getParents() const { return m_parents; }
    const sofa::type::vector<BaseMappingGraphNode*>& getChildren() const { return m_children; }

    static constexpr std::size_t InvalidTopologicalIndex = std::numeric_limits<std::size_t>::max();

private:
    /// Prerequisite nodes (nodes pointing to this one) and dependent nodes (nodes pointed from
    /// this one). Every node is owned by MappingGraph::m_allNodes, so the edges are non-owning:
    /// they do not create reference cycles and adding an edge does not touch any reference count.
    sofa::type::vector<BaseMappingGraphNode*> m_parents;
    sofa::type::vector<BaseMappingGraphNode*> m_children;

    /// Position of the node in the topological (top-down) order computed by MappingGraph::build.
    /// It is written once per build and only read afterward: traversals do not modify the nodes,
    /// so they can be nested or run concurrently. Nodes in or below a cycle keep the invalid value.
    std::size_t m_topologicalIndex = InvalidTopologicalIndex;

    /// True if the node has an ancestor which is a mapping node. Computed by MappingGraph::build
    /// (in topological order), so that isMapped() does not modify the node during a traversal.
    /// Nodes in or below a cycle are not ordered and keep false.
    bool m_isMapped = false;
};


}
