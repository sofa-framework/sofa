#include <sofa/simulation/MappingGraph.h>
#include <sofa/simulation/task/ParallelForEach.h>

#include <sofa/simulation/mappinggraph/MappingGraphNode.h>

#include <algorithm>
#include <queue>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <sofa/core/ExecParams.h>
#include <sofa/simulation/Visitor.h>

namespace sofa::simulation
{

namespace
{
/// Collects all the components required by the mapping graph in a single traversal of the scene
/// graph. The components are visited in the same order as BaseContext::getObjects(SearchDown), but
/// the scene graph is traversed once instead of once per component type, and the type checks use
/// the virtual cast methods of Base instead of dynamic_cast.
class CollectMappingGraphInputsVisitor final : public Visitor
{
public:
    explicit CollectMappingGraphInputsVisitor(MappingGraph::InputLists& inputLists)
        : Visitor(core::execparams::defaultInstance())
        , m_inputLists(inputLists)
    {}

    Result processNodeTopDown(Node* node) override
    {
        for (const auto& object : node->object)
        {
            auto* component = object.get();
            if (auto* mstate = component->toBaseMechanicalState())
                m_inputLists.mechanicalStates.push_back(mstate);
            if (auto* mapping = component->toBaseMapping())
                m_inputLists.mappings.push_back(mapping);
            if (auto* forceField = component->toBaseForceField())
                m_inputLists.forceFields.push_back(forceField);
            if (auto* mass = component->toBaseMass())
                m_inputLists.masses.push_back(mass);
            if (auto* projectiveConstraint = component->toBaseProjectiveConstraintSet())
                m_inputLists.projectedConstraints.push_back(projectiveConstraint);
        }
        return RESULT_CONTINUE;
    }

    bool isThreadSafe() const override { return false; }
    const char* getCategoryName() const override { return "CollectMappingGraphInputsVisitor"; }
    const char* getClassName() const override { return "CollectMappingGraphInputsVisitor"; }

private:
    MappingGraph::InputLists& m_inputLists;
};
}

MappingGraph::InputLists MappingGraph::InputLists::makeFromNode(core::objectmodel::BaseContext* node)
{
    InputLists inputLists;
    if (auto* simulationNode = dynamic_cast<Node*>(node))
    {
        CollectMappingGraphInputsVisitor visitor(inputLists);
        simulationNode->executeVisitor(&visitor);
    }
    else if (node)
    {
        node->getObjects(inputLists.mechanicalStates, core::objectmodel::BaseContext::SearchDirection::SearchDown);
        node->getObjects(inputLists.mappings, core::objectmodel::BaseContext::SearchDirection::SearchDown);
        node->getObjects(inputLists.forceFields, core::objectmodel::BaseContext::SearchDirection::SearchDown);
        node->getObjects(inputLists.masses, core::objectmodel::BaseContext::SearchDirection::SearchDown);
        node->getObjects(inputLists.projectedConstraints, core::objectmodel::BaseContext::SearchDirection::SearchDown);
    }
    return inputLists;
}

MappingGraph::MappingGraph(const InputLists& input)
{
    build(input);
}

MappingGraph::MappingGraph(core::objectmodel::BaseContext* node)
{
    build(node);
}

void MappingGraph::clear()
{
    m_rootNode = nullptr;
    m_isBuilt = false;
    m_hasAnyMapping = false;
    m_totalNbMainDofs = 0;
    m_positionInGlobalMatrix.clear();
    m_groupLookup.clear();
    m_groupLookupBySet.clear();
    m_allNodes.clear();
    m_rootStates.clear();
    m_stateIndex.clear();
    m_groupIndex.clear();
    m_topologicalOrder.clear();
}

core::objectmodel::BaseContext* MappingGraph::getRootNode() const
{
    return m_rootNode;
}

const sofa::type::vector<core::behavior::BaseMechanicalState*>&
MappingGraph::getMainMechanicalStates() const
{
    return m_rootStates;
}
MappingGraph::MappingInputs MappingGraph::getTopMostMechanicalStates(
    core::behavior::BaseMechanicalState* state) const
{
    auto* sn = findStateNode(state);
    if (sn)
    {
        struct CollectInput : public MappingGraphVisitor
        {
            void visit(core::behavior::BaseMechanicalState& state) override
            {
                inputs.push_back(&state);
            }

            MappingInputs inputs;
        } visitor;

        // Each ancestor is collected once, so a top-most state reachable through several
        // paths (diamond) is reported once.
        for (auto* node : collectAncestors(sn))
        {
            if (node->m_parents.empty())
            {
                node->accept(visitor);
            }
        }

        return visitor.inputs;
    }

    return {};
}

MappingGraph::MappingInputs MappingGraph::getTopMostMechanicalStates(
    core::behavior::StateAccessor* stateAccessor) const
{
    if (stateAccessor == nullptr)
    {
        dmsg_error("MappingGraph") << "Requested mass is invalid";
        return {};
    }

    const auto& associatedMechanicalStates = stateAccessor->getMechanicalStates();
    MappingInputs topMostMechanicalStates;
    for (auto* mstate : associatedMechanicalStates)
    {
        const auto mstates = getTopMostMechanicalStates(mstate);
        topMostMechanicalStates.insert(topMostMechanicalStates.end(), mstates.begin(), mstates.end());
    }
    return topMostMechanicalStates;
}

bool MappingGraph::hasAnyMapping() const
{
    return m_hasAnyMapping;
}
bool MappingGraph::hasAnyMappingInput(core::behavior::BaseMechanicalState* mstate) const
{
    if (m_rootNode == nullptr)
    {
        msg_error("MappingGraph") << "Graph is not built yet";
        return false;
    }

    if (mstate == nullptr)
    {
        msg_error("MappingGraph") << "Requested mechanical state is not valid : cannot get its position in the global matrix";
        return false;
    }

    //only main (non mapped) mechanical states are in this map
    return !m_positionInGlobalMatrix.contains(mstate);
}

bool MappingGraph::hasAnyMappingInput(core::behavior::StateAccessor* stateAccessor) const
{
    for (auto* mstate : stateAccessor->getMechanicalStates())
    {
        if (mstate)
        {
            if (hasAnyMappingInput(mstate))
            {
                return true;
            }
        }
    }
    return false;
}

sofa::Size MappingGraph::getTotalNbMainDofs() const
{
    return m_totalNbMainDofs;
}

type::Vec2u MappingGraph::getPositionInGlobalMatrix(core::behavior::BaseMechanicalState* mstate) const
{
    if (m_rootNode == nullptr)
    {
        msg_error("MappingGraph") << "Graph is not built yet";
        return type::Vec2u{};
    }

    if (mstate == nullptr)
    {
        msg_error("MappingGraph") << "Requested mechanical state is not valid : cannot get its position in the global matrix";
        return type::Vec2u{};
    }

    if (const auto it = m_positionInGlobalMatrix.find(mstate); it != m_positionInGlobalMatrix.end())
        return it->second;

    msg_error("MappingGraph") << "Requested mechanical state (" << mstate->getPathName() <<
        ") is probably mapped or unknown from the graph: only main mechanical states have an associated submatrix in the global matrix";
    return type::Vec2u{};
}

type::Vec2u MappingGraph::getPositionInGlobalMatrix(core::behavior::BaseMechanicalState* a,
                                                     core::behavior::BaseMechanicalState* b) const
{
    const auto pos_a = getPositionInGlobalMatrix(a);
    const auto pos_b = getPositionInGlobalMatrix(b);
    return {pos_a[0], pos_b[1]};
}

sofa::type::vector<core::BaseMapping*> MappingGraph::getBottomUpMappingsFrom(
    core::behavior::BaseMechanicalState* state) const
{
    auto* sn = findStateNode(state);
    if (sn)
    {
        struct CollectMapping final : public MappingGraphVisitor
        {
            void visit(core::BaseMapping& mapping) override
            {
                mappings.push_back(&mapping);
            }

            sofa::type::vector<core::BaseMapping*> mappings;
        } visitor;

        // The ancestors are sorted top-down: reversing them gives a bottom-up order where a
        // mapping comes after every mapping writing into its outputs, i.e. after all the
        // contributions to its outputs have been accumulated.
        const auto ancestors = collectAncestors(sn);
        for (auto it = ancestors.crbegin(); it != ancestors.crend(); ++it)
        {
            (*it)->accept(visitor);
        }

        return visitor.mappings;
    }

    return {};
}

sofa::type::vector<BaseMappingGraphNode*> MappingGraph::collectAncestors(BaseMappingGraphNode* start)
{
    sofa::type::vector<BaseMappingGraphNode*> ancestors;
    if (!start)
    {
        return ancestors;
    }

    // A node is marked as seen when it is queued, not when it is processed: a node reachable
    // through several paths is queued only once.
    std::unordered_set<const BaseMappingGraphNode*> seen { start };
    std::queue<BaseMappingGraphNode*> queue;
    queue.push(start);

    while (!queue.empty())
    {
        BaseMappingGraphNode* current = queue.front();
        queue.pop();

        // The nodes in or below a cycle cannot be ordered: they are ignored, but not their ancestors.
        if (current->isOrdered())
        {
            ancestors.push_back(current);
        }

        for (auto* parent : current->m_parents)
        {
            if (seen.insert(parent).second)
            {
                queue.push(parent);
            }
        }
    }

    // The indices are unique: the order is deterministic.
    std::sort(ancestors.begin(), ancestors.end(),
        [](const BaseMappingGraphNode* a, const BaseMappingGraphNode* b)
        {
            return a->m_topologicalIndex < b->m_topologicalIndex;
        });

    return ancestors;
}

void MappingGraph::computeTopologicalOrder()
{
    m_topologicalOrder.clear();
    m_topologicalOrder.reserve(m_allNodes.size());

    // Kahn's algorithm. m_topologicalOrder is also the queue of the nodes ready to be ordered: the
    // nodes before 'next' are ordered, the nodes after are ready.
    // While a node is not ready, its m_topologicalIndex is used as the counter of its parents not
    // ordered yet. This avoids an associative container. When a node becomes ready, the counter is
    // 0 and it is not modified anymore until the node gets its final index. The graph is not
    // traversed during build(), so no traversal can see the counters.
    for (const auto& node : m_allNodes)
    {
        node->m_topologicalIndex = node->m_parents.size();
        if (node->m_parents.empty())
        {
            m_topologicalOrder.push_back(node.get());
        }
    }

    for (std::size_t next = 0; next < m_topologicalOrder.size(); ++next)
    {
        BaseMappingGraphNode* current = m_topologicalOrder[next];
        current->m_topologicalIndex = next;

        // All the parents are already ordered, so their m_isMapped is final.
        current->m_isMapped = std::any_of(current->m_parents.begin(), current->m_parents.end(),
            [](const BaseMappingGraphNode* parent)
            {
                return parent->getType() == BaseMappingGraphNode::NodeType::Mapping || parent->m_isMapped;
            });

        for (auto* child : current->m_children)
        {
            if (--child->m_topologicalIndex == 0)
            {
                m_topologicalOrder.push_back(child);
            }
        }
    }

    if (m_topologicalOrder.size() != m_allNodes.size())
    {
        // The nodes in or below a cycle still hold a counter: they are the nodes that are not found at
        // their index in the order.
        for (const auto& node : m_allNodes)
        {
            const auto index = node->m_topologicalIndex;
            if (index >= m_topologicalOrder.size() || m_topologicalOrder[index] != node.get())
            {
                node->m_topologicalIndex = BaseMappingGraphNode::InvalidTopologicalIndex;
            }
        }

        msg_error("MappingGraph") << "The mapping graph contains a cycle: "
            << m_allNodes.size() - m_topologicalOrder.size()
            << " node(s) cannot be ordered and will be ignored by the traversals.";
    }
}

bool MappingGraph::isBuilt() const { return m_isBuilt; }

template<class TComponent>
typename MappingGraphNode<TComponent>::SPtr makeMappingGraphNode(typename TComponent::SPtr s)
{
    // make_shared: a single allocation for the node and its control block
    return std::make_shared<MappingGraphNode<TComponent>>(std::move(s));
}

void MappingGraph::build(const InputLists& input)
{
    clear();

    m_hasAnyMapping = input.mappings.size() > 0;

    // 1. Create one wrapper node per object; index state nodes by raw ptr.
    m_allNodes.reserve(input.mechanicalStates.size() + input.mappings.size() + 2 * (input.forceFields.size()
        + input.masses.size() + input.projectedConstraints.size()));
    m_stateIndex.reserve(input.mechanicalStates.size());

    std::vector<MappingGraphNode<sofa::core::behavior::BaseMechanicalState>*> mechanicalStateNodes;
    mechanicalStateNodes.reserve(input.mechanicalStates.size());
    for (auto* s : input.mechanicalStates)
    {
        auto node = makeMappingGraphNode<sofa::core::behavior::BaseMechanicalState>(s);
        mechanicalStateNodes.push_back(node.get());
        m_stateIndex[s] = node.get();
        m_allNodes.push_back(std::move(node));
    }

    // Collect (leafNode*, connected states) for every leaf component type.
    std::vector<std::pair<BaseMappingGraphNode*, std::vector<core::behavior::BaseMechanicalState::SPtr>>>
        leafConnections;
    leafConnections.reserve(input.forceFields.size() + input.masses.size() + input.projectedConstraints.size());

    const auto processComponents = [&leafConnections, this]<class TComponent>(const sofa::type::vector<TComponent*>& components)
    {
        for (const auto& component : components)
        {
            auto node = makeMappingGraphNode<TComponent>(component);

            const auto& states = component->getMechanicalStates();
            std::vector<core::behavior::BaseMechanicalState::SPtr> statesVector{states.begin(),
                                                                                states.end()};
            leafConnections.emplace_back(node.get(), std::move(statesVector));

            m_allNodes.push_back(std::move(node));
        }
    };

    processComponents(input.forceFields);
    processComponents(input.masses);
    processComponents(input.projectedConstraints);

    // 2. Wire leaf component edges:  connectedState → leafComponent
    for (auto& [leafNode, states] : leafConnections)
    {
        auto sn = findGroupNode(states);
        if (sn)
        {
            addEdge(sn.get(), leafNode);
        }
    }

    std::vector<BaseMappingGraphNode*> mappingNodePtrs;
    mappingNodePtrs.reserve(input.mappings.size());
    for (auto& m : input.mappings)
    {
        auto node = makeMappingGraphNode<sofa::core::BaseMapping>(m);
        mappingNodePtrs.push_back(node.get());
        m_allNodes.push_back(std::move(node));
    }

    // 3. Wire mapping edges:  inputState → mapping → outputState
    for (size_t i = 0; i < input.mappings.size(); ++i)
    {
        BaseMappingGraphNode* mappingNode = mappingNodePtrs[i];
        const auto mappingInputs = input.mappings[i]->getMechFrom();
        if (auto groupNode = findInGroupNodes(mappingInputs))
        {
            addEdge(groupNode.get(), mappingNode);
        }
        else
        {
            for (auto* s : mappingInputs)
            {
                if (auto* sn = findStateNode(s))
                {
                    addEdge(sn, mappingNode);
                }
                else
                {
                    thread_local sofa::helper::logging::OnceTracker sofaMsgOnceTracker;
                    const bool firstTimeMapping = sofaMsgOnceTracker.firstTimeFor(static_cast<const void*>(input.mappings[i]));
                    const bool firstTimeState = sofaMsgOnceTracker.firstTimeFor(static_cast<const void*>(s));
                    if (firstTimeMapping || firstTimeState)
                    {
                        msg_warning(input.mappings[i]) << "Mapping input '" << s->getPathName() << "' is not contained in the mapping graph context. It will not be considered when traversing the graph, neither the components relying on it.";
                    }
                }
            }
        }

        for (auto& s : input.mappings[i]->getMechTo())
        {
            if (auto* sn = findStateNode(s))
            {
                addEdge(mappingNode, sn);
            }
            else
            {
                thread_local sofa::helper::logging::OnceTracker sofaMsgOnceTracker;
                const bool firstTimeMapping = sofaMsgOnceTracker.firstTimeFor(static_cast<const void*>(input.mappings[i]));
                const bool firstTimeState = sofaMsgOnceTracker.firstTimeFor(static_cast<const void*>(s));
                if (firstTimeMapping || firstTimeState)
                {
                    msg_warning(input.mappings[i]) << "Mapping output '" << s->getPathName() << "' is not contained in the mapping graph context. It will not be considered when traversing the graph, neither the components relying on it.";
                }
            }
        }
    }

    // 4. Roots: MechanicalState nodes with no parents.
    m_totalNbMainDofs = 0;
    for (const auto& node : mechanicalStateNodes)
    {
        if (node->m_parents.empty())
        {
            m_rootStates.push_back(node->m_component.get());
            m_positionInGlobalMatrix[node->m_component.get()] = type::Vec2u(m_totalNbMainDofs, m_totalNbMainDofs);
            m_totalNbMainDofs += node->m_component->getMatrixSize();
        }
    }

    computeTopologicalOrder();

    m_isBuilt = true;
}

void MappingGraph::build(core::objectmodel::BaseContext* rootNode)
{
    if (rootNode)
    {
        build(InputLists::makeFromNode(rootNode));
    }
    m_rootNode = rootNode;
}

ComponentGroupMappingGraphNode::SPtr MappingGraph::findGroupNode(
    const std::vector<core::behavior::BaseMechanicalState::SPtr>& states)
{
    std::vector<core::behavior::BaseMechanicalState*> key;
    key.reserve(states.size());
    for (const auto& state : states)
    {
        key.push_back(state.get());
    }
    auto setKey = makeStateSetKey(key);
    const auto [it, inserted] = m_groupLookup.try_emplace(std::move(key), nullptr);
    if (!inserted)
        return it->second;

    auto group = std::make_shared<ComponentGroupMappingGraphNode>();
    for (const auto& state : states)
    {
        if (auto* sn = findStateNode(state.get()))
        {
            addEdge(sn, group.get());
        }
    }
    it->second = group;
    // try_emplace: if a group with the same set of states (in another order) already exists, the
    // first created one is kept, so the lookup by set is deterministic.
    m_groupLookupBySet.try_emplace(std::move(setKey), group);
    m_groupIndex.emplace_back(states, group);
    m_allNodes.push_back(group);
    return group;
}

std::vector<core::behavior::BaseMechanicalState*> MappingGraph::makeStateSetKey(
    std::vector<core::behavior::BaseMechanicalState*> states)
{
    // Sorting by address only gives a canonical form to compare sets: the key is never iterated,
    // so the addresses do not influence any order in the graph.
    std::sort(states.begin(), states.end());
    states.erase(std::unique(states.begin(), states.end()), states.end());
    return states;
}

ComponentGroupMappingGraphNode::SPtr MappingGraph::findInGroupNodes(const MappingInputs& states) const
{
    const auto it = m_groupLookupBySet.find(
        makeStateSetKey(std::vector<core::behavior::BaseMechanicalState*>(states.begin(), states.end())));
    if (it != m_groupLookupBySet.end())
        return it->second;
    return nullptr;
}

BaseMappingGraphNode* MappingGraph::findStateNode(core::behavior::BaseMechanicalState* raw) const
{
    auto it = m_stateIndex.find(raw);
    return (it != m_stateIndex.end()) ? it->second : nullptr;
}

void MappingGraph::addEdge(BaseMappingGraphNode* from, BaseMappingGraphNode* to)
{
    from->m_children.push_back(to);
    to->m_parents.push_back(from);
}

}  // namespace sofa::simulation
