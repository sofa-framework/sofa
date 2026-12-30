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

/**
 * @file MappingGraph.h
 * @brief Implements a mapping graph structure for simulating mechanical systems in SOFA.
 *
 * This header defines the core structures necessary to represent how various
 * physical components and behavioral states are linked together during simulation.
 * It allows for top-down (prerequisite check) and bottom-up (dependency accumulation)
 * traversals of a component hierarchy, ensuring that inputs are calculated correctly
 * before they are needed by dependent nodes or mappings.
 */

#pragma once
#include <sofa/simulation/Node.h>
#include <sofa/simulation/config.h>
#include <sofa/simulation/mappinggraph/ComponentGroupMappingGraphNode.h>
#include <sofa/simulation/mappinggraph/MappingGraphAlgorithms.h>

namespace sofa::simulation
{
class TaskScheduler;

/**
 * @brief Represents the overall mechanical simulation graph structure (Mapping Graph).
 * 
 * This class builds and manages a dependency graph connecting all major components 
 * (MechanicalStates, Mappings, ForceFields, Masses) within an SOFA scene. 
 * It allows for systematic traversal (Top-down/Bottom-up) to determine the correct 
 * order of calculation required during simulation initialization or execution.
 */
class SOFA_SIMULATION_CORE_API MappingGraph
{
public:
    using MappingInputs = type::vector<core::behavior::BaseMechanicalState*>;

    /**
     * @brief Container struct holding lists of all potential input components 
     * collected from a scene context.
     */
    struct SOFA_SIMULATION_CORE_API InputLists
    {
        sofa::type::vector<core::behavior::BaseMechanicalState*> mechanicalStates;
        sofa::type::vector<core::BaseMapping*> mappings;
        sofa::type::vector<core::behavior::BaseForceField*> forceFields;
        sofa::type::vector<core::behavior::BaseMass*> masses;
        sofa::type::vector<core::behavior::BaseProjectiveConstraintSet*> projectedConstraints;

        /**
         * @brief Creates InputLists from a context pointer.
         * @param node The SOFA object model base context associated with the component list.
         * @return A populated InputLists structure.
         */
        static InputLists makeFromNode(core::objectmodel::BaseContext* node);

        /**
         * @brief Creates InputLists from a shared pointer context.
         * @param node The SOFA object model base context smart pointer.
         * @return A populated InputLists structure.
         */
        static InputLists makeFromNode(core::objectmodel::BaseContext::SPtr node) { return makeFromNode(node.get()); }
    };

    /**
     * @brief Default constructor initializes an empty graph.
     */
    MappingGraph() = default;

    /**
     * @brief Constructs the graph using pre-collected input lists.
     * @param input The list of all components found in the scene.
     */
    explicit MappingGraph(const InputLists& input);

    /**
     * @brief Constructs the graph by traversing a starting node in the SOFA object model context.
     * @param node The root context node from which to build the graph.
     */
    explicit MappingGraph(core::objectmodel::BaseContext* node);

    void clear();

    /**
     * @brief Returns the root node used during the initial construction of the graph.
     * @return A pointer to the root object model context.
     */
    [[nodiscard]] core::objectmodel::BaseContext* getRootNode() const;

    friend struct MappingGraphAlgorithms;
    MappingGraphAlgorithms algorithms { this };

    /**
     * @brief Gets the list of all main mechanical states that are not used as outputs 
     * in any mapping (i.e., they are root inputs).
     * @return Const reference to the vector of non-mapped mechanical state pointers.
     */
    [[nodiscard]] const sofa::type::vector<core::behavior::BaseMechanicalState*>& getMainMechanicalStates() const;

    /**
     * @brief Recursively finds top-most mechanical states that are unmapped but serve as 
     * inputs to a mapping involving the provided state.
     * 
     * This search is recursive, handling multiple levels of dependencies. Each top-most state
     * appears once, even if it is reachable through several paths (diamond).
     *
     * @param state The starting mechanical state for dependency checking.
     * @return A list of top-most unmapped mechanical states required by `state`, in top-down order.
     */
    MappingInputs getTopMostMechanicalStates(core::behavior::BaseMechanicalState* state) const;

    /**
     * @brief Recursively finds top-most mechanical states that are unmapped but serve as 
     * inputs to a mapping involving the mechanical states associated with a given accessor.
     * 
     * This search is recursive, handling multiple levels of dependencies.
     * 
     * @param stateAccessor The starting state accessor for dependency checking.
     * @return A list of top-most unmapped mechanical states required by `stateAccessor`.
     */
    MappingInputs getTopMostMechanicalStates(core::behavior::StateAccessor* stateAccessor) const;

    /**
     * @brief Checks if any mapping exists anywhere in the graph structure.
     * @return True if at least one mapping is present, false otherwise.
     */
    [[nodiscard]] bool hasAnyMapping() const;

    /**
     * @brief Determines if a specific mechanical state is an output of any mapping node 
     * connected to the graph.
     * @param mstate The mechanical state to check.
     * @return True if `mstate` is an output, false otherwise.
     */
    bool hasAnyMappingInput(core::behavior::BaseMechanicalState* mstate) const;

    /**
     * @brief Determines if the mechanical states associated with a component are outputs 
     * of any mapping node connected to the graph.
     * @param stateAccessor The state accessor for the component to check.
     * @return True if the associated states are mapped output, false otherwise.
     */
    bool hasAnyMappingInput(core::behavior::StateAccessor* stateAccessor) const;

    /**
     * @brief Calculates the total number of degrees of freedom (DoF) contributed 
     * by all main mechanical states in the graph.
     * @return The sum of DoFs across all primary states.
     */
    [[nodiscard]] sofa::Size getTotalNbMainDofs() const;

    /**
     * @brief Finds the global matrix indices (row/column) where a specific state 
     * contributes its degrees of freedom.
     * @param mstate The mechanical state.
     * @return A pair representing (global row index, global column index).
     */
    type::Vec2u getPositionInGlobalMatrix(core::behavior::BaseMechanicalState* mstate) const;

    /**
     * @brief Finds the global matrix indices where two specified states contribute 
     * their degrees of freedom. (Used for cross-axis checks).
     * @param a The first mechanical state.
     * @param b The second mechanical state.
     * @return A pair representing (global row index, global column index) for the combined contribution.
     */
    type::Vec2u getPositionInGlobalMatrix(core::behavior::BaseMechanicalState* a,
                                              core::behavior::BaseMechanicalState* b) const;

    /**
     * @brief Retrieves all the mappings located above the provided mechanical state, i.e. the
     * mappings the state depends on, directly or not.
     *
     * The mappings are sorted bottom-up: a mapping comes after every mapping that writes into one
     * of its outputs. Each mapping appears once, even if it is reachable through several paths
     * (diamond). Applying applyJT in this order pulls a quantity back from the state to its
     * top-most states. Mappings that do not lead to the state are not included, neither the
     * mappings in or below a cycle.
     * @param mstate The mechanical state from which the search starts.
     * @return The mappings, in bottom-up order.
     */
    sofa::type::vector<core::BaseMapping*> getBottomUpMappingsFrom(
        core::behavior::BaseMechanicalState*) const;

    /**
     * @brief Checks if the graph has been successfully built and analyzed.
     * @return True if building is complete, false otherwise.
     */
    [[nodiscard]] bool isBuilt() const;

    // ------------------------------------------------------------------
    // Graph construction methods:
    // ------------------------------------------------------------------

    /**
     * @brief Builds the mapping graph using a provided set of input components.
     * @param input The collected list of all potential SOFA components.
     */
    void build(const InputLists& input);

    /**
     * @brief Builds the mapping graph by traversing and collecting components 
     * starting from a specific root node in the object model hierarchy.
     * @param rootNode The starting context node.
     */
    void build(core::objectmodel::BaseContext* rootNode);

    const sofa::type::vector<BaseMappingGraphNode::SPtr>& getAllNodes() const { return m_allNodes; }

private:
    ///< Root node used to start graph exploration during construction.
    core::objectmodel::BaseContext* m_rootNode { nullptr };

    bool m_isBuilt = false; ///< Flag indicating if the graph structure is finalized.
    bool m_hasAnyMapping = false; ///< Flag indicating if any mapping exists in the graph.

    sofa::Size m_totalNbMainDofs {}; ///< Total number of primary degrees of freedom managed by the system.

    /**
     * @brief Map storing the global indices (row, column) for each main mechanical state's contribution matrix block.
     */
    std::map<core::behavior::BaseMechanicalState*, type::Vec2u > m_positionInGlobalMatrix;

    // Graph ownership structures:
    sofa::type::vector<BaseMappingGraphNode::SPtr> m_allNodes; ///< All nodes in the graph.

    /// All nodes reachable from the roots, in top-down (topological) order: a node always comes
    /// after all its parents. Computed once in build(). Nodes in or below a cycle are not included.
    sofa::type::vector<BaseMappingGraphNode*> m_topologicalOrder;
    sofa::type::vector<core::behavior::BaseMechanicalState*> m_rootStates {}; ///< List of initial, unmapped mechanical states (graph roots).
    std::unordered_map<core::behavior::BaseMechanicalState*, BaseMappingGraphNode*> m_stateIndex; ///< Quick lookup for a state's node.
    std::vector<std::pair<
        std::vector<core::behavior::BaseMechanicalState::SPtr>,
        ComponentGroupMappingGraphNode::SPtr>> m_groupIndex; ///< Indexing mechanism for group nodes.
    /// Quick lookup for a group node from the ordered list of its states (same keys as m_groupIndex).
    std::map<std::vector<core::behavior::BaseMechanicalState*>, ComponentGroupMappingGraphNode::SPtr> m_groupLookup;
    /// Quick lookup for a group node from the set of its states, whatever their order. When several
    /// groups have the same set of states, the first created one is stored: the result does not
    /// depend on the addresses of the states.
    std::map<std::vector<core::behavior::BaseMechanicalState*>, ComponentGroupMappingGraphNode::SPtr> m_groupLookupBySet;

    // ------------------------------------------------------------------

    /**
     * @brief Locates or creates a component group node encompassing the given set of states.
     * @param states The mechanical states belonging to the group.
     * @return A shared pointer to the found/created ComponentGroupMappingGraphNode.
     */
    ComponentGroupMappingGraphNode::SPtr findGroupNode(const std::vector<core::behavior::BaseMechanicalState::SPtr>& states);

    /**
     * @brief Finds an existing component group node whose states are the given states, whatever
     * their order and multiplicity.
     * If several groups have the same set of states, the first created one is returned.
     * @param states The mechanical states to look for (e.g. the inputs of a mapping).
     * @return The group node, or nullptr if no group has this set of states.
     */
    ComponentGroupMappingGraphNode::SPtr findInGroupNodes(const MappingInputs& states) const;

    /// Sorted list of the states without duplicates: a key independent of the order of the states.
    static std::vector<core::behavior::BaseMechanicalState*> makeStateSetKey(
        std::vector<core::behavior::BaseMechanicalState*> states);

    /**
     * @brief Finds the graph node corresponding to a raw mechanical state pointer.
     * @param raw The mechanical state raw pointer.
     * @return Pointer to the associated BaseMappingGraphNode, or nullptr if not found.
     */
    BaseMappingGraphNode* findStateNode(core::behavior::BaseMechanicalState* raw) const;

    /**
     * @brief Adds a directed edge between two nodes in the graph structure (from -> to).
     * 
     * Both 'from' and 'to' pointers are added to the respective parent/child lists, 
     * ensuring that the graph manages ownership of all nodes via `SPtr`.
     * @param from The starting node.
     * @param to   The ending node.
     */
    static void addEdge(BaseMappingGraphNode* from, BaseMappingGraphNode* to);

    /**
     * @brief Computes m_topologicalOrder and the topological index of every node (Kahn's algorithm).
     * Reports an error if the graph contains a cycle: the nodes in or below the cycle cannot be ordered.
     */
    void computeTopologicalOrder();

    /**
     * @brief Collects the given node and all its ancestors, each one exactly once, sorted by
     * topological index (top-down order).
     * In a diamond, a node reachable through several paths is still collected once.
     * Nodes in or below a cycle are not included.
     */
    static sofa::type::vector<BaseMappingGraphNode*> collectAncestors(BaseMappingGraphNode* start);
};


/**
 * @brief Manages Jacobian matrix contributions for a single mechanical state.
 * 
 * This class holds and retrieves the Jacobian matrices calculated during 
 * graph construction. It maps input states (which require Jacobians) to their 
 * corresponding Jacobian calculation object.
 * 
 * @tparam JacobianMatrixType The concrete type used for the Jacobian matrix structure.
 */
template<class JacobianMatrixType>
class MappingJacobians
{
    const core::behavior::BaseMechanicalState& m_mappedState; ///< The mechanical state whose Jacobians are being managed.

    /**
     * @brief Map from an input mechanical state to its calculated Jacobian matrix.
     */
    std::map< core::behavior::BaseMechanicalState*, std::shared_ptr<JacobianMatrixType> > m_map;

public:
    /**
     * @brief Deleted constructor enforces usage via the parameterized constructor.
     */
    MappingJacobians() = delete;

    /**
     * @brief Constructs the Jacobian manager for a specific mechanical state.
     * @param mappedState Reference to the mechanical state being managed.
     */
    MappingJacobians(const core::behavior::BaseMechanicalState& mappedState) : m_mappedState(mappedState) {}

    /**
     * @brief Associates a calculated Jacobian matrix with a top-most parent state.
     * @param jacobian The shared pointer to the Jacobian matrix.
     * @param topMostParent The mechanical state that uses this Jacobian as input.
     */
    void addJacobianToTopMostParent(std::shared_ptr<JacobianMatrixType> jacobian, core::behavior::BaseMechanicalState* topMostParent)
    {
        m_map[topMostParent] = jacobian;
    }

    /**
     * @brief Retrieves the Jacobian matrix associated with a given mechanical state.
     * @param mstate The state whose Jacobian is requested.
     * @return A shared pointer to the Jacobian, or nullptr if not found.
     */
    std::shared_ptr<JacobianMatrixType> getJacobianFrom(core::behavior::BaseMechanicalState* mstate) const
    {
        const auto it = m_map.find(mstate);
        if (it != m_map.end())
            return it->second;
        return nullptr;
    }
};

}
