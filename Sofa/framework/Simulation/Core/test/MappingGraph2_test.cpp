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
#include <gtest/gtest.h>
#include <sofa/Modules.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/MappingGraph.h>
#include <sofa/simulation/mappinggraph/ExportDot.h>
#include <algorithm>
#include <sofa/simulation/Node.h>

namespace sofa
{

TEST(MappingGraph, DefaultConstructor)
{
    sofa::simulation::MappingGraph mappingGraph;
    EXPECT_FALSE(mappingGraph.isBuilt());
}

TEST(MappingGraph, Build)
{
    sofa::simulation::MappingGraph mappingGraph;
    sofa::simulation::MappingGraph::InputLists input;
    mappingGraph.build(input);
    EXPECT_TRUE(mappingGraph.isBuilt());
}

struct CollectNamesVisitor : public sofa::simulation::MappingGraphVisitor
{
    void visit(core::BaseMapping& mapping) override
    {
        names.push_back("[MAPPING]" + mapping.getName());
    }

    void visit(core::behavior::BaseMechanicalState& state) override
    {
        names.push_back("[STATE]" + state.getName());
    }

    void visit(core::behavior::BaseForceField& ff) override
    {
        names.push_back("[FORCEFIELD]" + ff.getName());
    }

    void visit(core::behavior::BaseMass& mass) override
    {
        names.push_back("[MASS]" + mass.getName());
    }

    std::vector<std::string> names;
};

TEST(MappingGraph, SingleState)
{
    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);
    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state"}});

    auto inputs = sofa::simulation::MappingGraph::InputLists::makeFromNode(root.get());
    ASSERT_EQ(inputs.mechanicalStates.size(), 1);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    mappingGraph.algorithms.traverseTopDown(visitor);
    ASSERT_EQ(visitor.names.size(), 1);
    EXPECT_EQ(visitor.names[0], "[STATE]state");
}

TEST(MappingGraph, SingleMappingInSingleNode)
{
    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);

    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state1"}});
    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state2"}});
    sofa::simpleapi::createObject(root, "IdentityMapping", {{"name", "mapping"}, {"input", "@state1"}, {"output", "@state2"}});

    auto inputs = sofa::simulation::MappingGraph::InputLists::makeFromNode(root.get());
    ASSERT_EQ(inputs.mappings.size(), 1);
    ASSERT_EQ(inputs.mechanicalStates.size(), 2);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    mappingGraph.algorithms.traverseTopDown(visitor);
    ASSERT_EQ(visitor.names.size(), 3);
    EXPECT_EQ(visitor.names[0], "[STATE]state1");
    EXPECT_EQ(visitor.names[1], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[2], "[STATE]state2");

    visitor.names.clear();
    mappingGraph.algorithms.traverseBottomUp(visitor);
    ASSERT_EQ(visitor.names.size(), 3);
    EXPECT_EQ(visitor.names[0], "[STATE]state2");
    EXPECT_EQ(visitor.names[1], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[2], "[STATE]state1");
}

TEST(MappingGraph, SingleMappingWithIntermediateNode)
{
    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);

    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state1"}});
    const auto node1 = root->createChild("node1");
    sofa::simpleapi::createObject(node1, "MechanicalObject", {{"name", "state2"}});
    sofa::simpleapi::createObject(node1, "IdentityMapping", {{"name", "mapping"}, {"input", "@state1"}, {"output", "@state2"}});

    auto inputs = sofa::simulation::MappingGraph::InputLists::makeFromNode(root);
    ASSERT_EQ(inputs.mappings.size(), 1);
    ASSERT_EQ(inputs.mechanicalStates.size(), 2);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    mappingGraph.algorithms.traverseTopDown(visitor);
    ASSERT_EQ(visitor.names.size(), 3);
    EXPECT_EQ(visitor.names[0], "[STATE]state1");
    EXPECT_EQ(visitor.names[1], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[2], "[STATE]state2");

    visitor.names.clear();
    mappingGraph.algorithms.traverseBottomUp(visitor);
    ASSERT_EQ(visitor.names.size(), 3);
    EXPECT_EQ(visitor.names[0], "[STATE]state2");
    EXPECT_EQ(visitor.names[1], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[2], "[STATE]state1");
}

TEST(MappingGraph, SingleMappingWithIntermediateNodeInverseInputOutput)
{
    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);

    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state1"}});
    const auto node1 = root->createChild("node1");
    sofa::simpleapi::createObject(node1, "MechanicalObject", {{"name", "state2"}});
    sofa::simpleapi::createObject(node1, "IdentityMapping", {{"name", "mapping"}, {"input", "@state2"}, {"output", "@state1"}});

    auto inputs = sofa::simulation::MappingGraph::InputLists::makeFromNode(root);
    ASSERT_EQ(inputs.mappings.size(), 1);
    ASSERT_EQ(inputs.mechanicalStates.size(), 2);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    mappingGraph.algorithms.traverseTopDown(visitor);
    ASSERT_EQ(visitor.names.size(), 3);
    EXPECT_EQ(visitor.names[0], "[STATE]state2");
    EXPECT_EQ(visitor.names[1], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[2], "[STATE]state1");

    visitor.names.clear();
    mappingGraph.algorithms.traverseBottomUp(visitor);
    ASSERT_EQ(visitor.names.size(), 3);
    EXPECT_EQ(visitor.names[0], "[STATE]state1");
    EXPECT_EQ(visitor.names[1], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[2], "[STATE]state2");
}

/**
 * @brief Sets up the complex graph environment for testing, creating nodes and components.
 * 
 * @return std::tuple<sofa::simulation::Node::SPtr, sofa::simulation::MappingGraph::InputLists> A tuple containing the root node pointer and collected input lists.
 */
auto setupComplexGraphEnvironment() -> std::pair<const sofa::simulation::Node::SPtr, sofa::simulation::MappingGraph::InputLists>
{
    // Setup common plugins required for both complex graph tests
    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);
    sofa::simpleapi::importPlugin(Sofa.Component.MechanicalLoad);
    sofa::simpleapi::importPlugin(Sofa.Component.Mass);

    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    // Components on the root node (state1)
    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state1"}});
    sofa::simpleapi::createObject(root, "ConstantForceField", {{"name", "ff1"}, {"state", "@state1"}, {"forces", "1 0 0"}});
    sofa::simpleapi::createObject(root, "UniformMass", {{"name", "mass1"}});
    
    // Components on the child node (state2)
    const auto node1 = root->createChild("node1");
    sofa::simpleapi::createObject(node1, "MechanicalObject", {{"name", "state2"}});
    sofa::simpleapi::createObject(node1, "ConstantForceField", {{"name", "ff2"}, {"state", "@state2"}, {"forces", "1 0 0"}});
    sofa::simpleapi::createObject(node1, "UniformMass", {{"name", "mass2"}});

    // Mapping connecting state1 to state2
    sofa::simpleapi::createObject(node1, "IdentityMapping", {{"name", "mapping"}, {"input", "@state1"}, {"output", "@state2"}});

    // Initialize the root node structure
    sofa::simulation::node::initRoot(root.get());

    auto inputs = sofa::simulation::MappingGraph::InputLists::makeFromNode(root);
    return {root, inputs};
}


TEST(MappingGraph, ComplexGraph)
{
    // Setup environment using helper function
    auto [root, inputs] = setupComplexGraphEnvironment();

    ASSERT_EQ(inputs.mappings.size(), 1);
    ASSERT_EQ(inputs.mechanicalStates.size(), 2);
    ASSERT_EQ(inputs.forceFields.size(), 4);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    // Top Down Traversal Check
    mappingGraph.algorithms.traverseTopDown(visitor);
    ASSERT_EQ(visitor.names.size(), 9); // 9 and not 7 because a UniformMass is a BaseMass and also a BaseForceField

    EXPECT_EQ(visitor.names[0], "[STATE]state1");
    EXPECT_EQ(visitor.names[1], "[FORCEFIELD]ff1");
    EXPECT_EQ(visitor.names[2], "[FORCEFIELD]mass1");
    EXPECT_EQ(visitor.names[3], "[MASS]mass1");

    EXPECT_EQ(visitor.names[4], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[5], "[STATE]state2");
    EXPECT_EQ(visitor.names[6], "[FORCEFIELD]ff2");
    EXPECT_EQ(visitor.names[7], "[FORCEFIELD]mass2");
    EXPECT_EQ(visitor.names[8], "[MASS]mass2");

    visitor.names.clear();
    // Bottom Up Traversal Check
    mappingGraph.algorithms.traverseBottomUp(visitor);
    ASSERT_EQ(visitor.names.size(), 9);

    EXPECT_EQ(visitor.names[0], "[MASS]mass2");
    EXPECT_EQ(visitor.names[1], "[FORCEFIELD]mass2");
    EXPECT_EQ(visitor.names[2], "[FORCEFIELD]ff2");
    EXPECT_EQ(visitor.names[3], "[STATE]state2");

    EXPECT_EQ(visitor.names[4], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[5], "[MASS]mass1");
    EXPECT_EQ(visitor.names[6], "[FORCEFIELD]mass1");
    EXPECT_EQ(visitor.names[7], "[FORCEFIELD]ff1");
    EXPECT_EQ(visitor.names[8], "[STATE]state1");
}

/**
 * @brief Tests scoped traversal using different VisitorApplication scopes, limiting results to mapped nodes only.
 */
TEST(MappingGraph, ComplexGraph_OnlyMappedNodes)
{
    // Setup environment using helper function
    auto [root, inputs] = setupComplexGraphEnvironment();

    ASSERT_EQ(inputs.mappings.size(), 1);
    ASSERT_EQ(inputs.mechanicalStates.size(), 2);
    ASSERT_EQ(inputs.forceFields.size(), 4);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    // Test ONLY_MAPPED_NODES scope
    mappingGraph.algorithms.traverseTopDown(visitor, sofa::simulation::VisitorApplication::ONLY_MAPPED_NODES);
    ASSERT_EQ(visitor.names.size(), 4);
    EXPECT_EQ(visitor.names[0], "[STATE]state2");
    EXPECT_EQ(visitor.names[1], "[FORCEFIELD]ff2");
    EXPECT_EQ(visitor.names[2], "[FORCEFIELD]mass2");
    EXPECT_EQ(visitor.names[3], "[MASS]mass2");

    visitor.names.clear();
    // Bottom Up Traversal Check
    mappingGraph.algorithms.traverseBottomUp(visitor, sofa::simulation::VisitorApplication::ONLY_MAPPED_NODES);
    ASSERT_EQ(visitor.names.size(), 4);

    EXPECT_EQ(visitor.names[0], "[MASS]mass2");
    EXPECT_EQ(visitor.names[1], "[FORCEFIELD]mass2");
    EXPECT_EQ(visitor.names[2], "[FORCEFIELD]ff2");
    EXPECT_EQ(visitor.names[3], "[STATE]state2");

}

/**
 * @brief Tests scoped traversal using different VisitorApplication scopes, limiting results to main nodes only.
 */
TEST(MappingGraph, ComplexGraph_OnlyMainNodes)
{
    // Setup environment using helper function
    auto [root, inputs] = setupComplexGraphEnvironment();

    ASSERT_EQ(inputs.mappings.size(), 1);
    ASSERT_EQ(inputs.mechanicalStates.size(), 2);
    ASSERT_EQ(inputs.forceFields.size(), 4);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    // Test ONLY_MAIN_NODES scope
    mappingGraph.algorithms.traverseTopDown(visitor, sofa::simulation::VisitorApplication::ONLY_MAIN_NODES);
    ASSERT_EQ(visitor.names.size(), 5);

    EXPECT_EQ(visitor.names[0], "[STATE]state1");
    EXPECT_EQ(visitor.names[1], "[FORCEFIELD]ff1");
    EXPECT_EQ(visitor.names[2], "[FORCEFIELD]mass1");
    EXPECT_EQ(visitor.names[3], "[MASS]mass1");
    EXPECT_EQ(visitor.names[4], "[MAPPING]mapping");

    visitor.names.clear();
    // Bottom Up Traversal Check
    mappingGraph.algorithms.traverseBottomUp(visitor, sofa::simulation::VisitorApplication::ONLY_MAIN_NODES);
    ASSERT_EQ(visitor.names.size(), 5);

    EXPECT_EQ(visitor.names[0], "[MAPPING]mapping");
    EXPECT_EQ(visitor.names[1], "[MASS]mass1");
    EXPECT_EQ(visitor.names[2], "[FORCEFIELD]mass1");
    EXPECT_EQ(visitor.names[3], "[FORCEFIELD]ff1");
    EXPECT_EQ(visitor.names[4], "[STATE]state1");
}

TEST(MappingGraph, ComplexGraphUsingLambdas)
{
    // Setup environment using helper function
    auto [root, inputs] = setupComplexGraphEnvironment();

    ASSERT_EQ(inputs.mappings.size(), 1);
    ASSERT_EQ(inputs.mechanicalStates.size(), 2);
    ASSERT_EQ(inputs.forceFields.size(), 4);
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    sofa::type::vector<std::string> visited;

    mappingGraph.algorithms.traverseTopDown_([&visited](const core::behavior::BaseMechanicalState& state)
    {
        visited.push_back(state.getName());
    });
    ASSERT_EQ(visited.size(), 2);

    EXPECT_EQ(visited[0], "state1");
    EXPECT_EQ(visited[1], "state2");

    visited.clear();
    mappingGraph.algorithms.traverseTopDown_([&visited](const core::BaseMapping& mapping)
    {
        visited.push_back(mapping.getName());
    });
    ASSERT_EQ(visited.size(), 1);

    EXPECT_EQ(visited[0], "mapping");
}


TEST(MappingGraph, ComplexGraphInteractionForceField)
{
    // Setup common plugins required for both complex graph tests
    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);
    sofa::simpleapi::importPlugin(Sofa.Component.MechanicalLoad);
    sofa::simpleapi::importPlugin(Sofa.Component.Mass);
    sofa::simpleapi::importPlugin(Sofa.Component.SolidMechanics.Spring);

    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    const auto node1 = root->createChild("node1");
    sofa::simpleapi::createObject(node1, "MechanicalObject", {{"name", "state1"}});
    sofa::simpleapi::createObject(node1, "ConstantForceField", {{"name", "ff1"}, {"state", "@state1"}, {"forces", "1 0 0"}});
    sofa::simpleapi::createObject(node1, "UniformMass", {{"name", "mass1"}});

    const auto node2 = root->createChild("node2");
    sofa::simpleapi::createObject(node2, "MechanicalObject", {{"name", "state2"}});
    sofa::simpleapi::createObject(node2, "ConstantForceField", {{"name", "ff2"}, {"state", "@state2"}, {"forces", "1 0 0"}});
    sofa::simpleapi::createObject(node2, "UniformMass", {{"name", "mass2"}});

    // const auto node3 = root->createChild("node3");
    // sofa::simpleapi::createObject(node3, "MechanicalObject", {{"name", "state3"}});

    sofa::simpleapi::createObject(root, "SpringForceField", {{"name", "spring"}, {"object1", "@node1/state1"}, {"object2", "@node2/state2"}});

    // Initialize the root node structure
    sofa::simulation::node::initRoot(root.get());

    sofa::simulation::MappingGraph mappingGraph(root.get());
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;

    // Top Down Traversal Check
    mappingGraph.algorithms.traverseTopDown(visitor);
    // ASSERT_EQ(visitor.names.size(), 9); // 9 and not 7 because a UniformMass is a BaseMass and also a BaseForceField

    EXPECT_EQ(visitor.names[0], "[STATE]state1");
}

/**
 * @brief Passing a null TaskScheduler must fall back to the sequential traversal with the
 * requested scope, not with the default scope (ALL_NODES).
 */
TEST(MappingGraph, ComplexGraph_ScopeIsKeptWithoutTaskScheduler)
{
    auto [root, inputs] = setupComplexGraphEnvironment();
    sofa::simulation::MappingGraph mappingGraph(inputs);
    ASSERT_TRUE(mappingGraph.isBuilt());

    for (const auto scope : {sofa::simulation::VisitorApplication::ONLY_MAPPED_NODES,
                             sofa::simulation::VisitorApplication::ONLY_MAIN_NODES})
    {
        CollectNamesVisitor expected, actual;

        mappingGraph.algorithms.traverse(expected, scope);
        mappingGraph.algorithms.traverse(actual, scope, nullptr);
        EXPECT_EQ(actual.names, expected.names);

        expected.names.clear();
        actual.names.clear();

        mappingGraph.algorithms.traverseComponentGroups(expected, scope);
        mappingGraph.algorithms.traverseComponentGroups(actual, scope, nullptr);
        EXPECT_EQ(actual.names, expected.names);
    }

    CollectNamesVisitor visitor;
    mappingGraph.algorithms.traverse(visitor, sofa::simulation::VisitorApplication::ONLY_MAPPED_NODES, nullptr);
    EXPECT_EQ(visitor.names.size(), 4); // state2, ff2, mass2 (as a force field), mass2 (as a mass)
}

namespace
{
struct DiamondScene
{
    sofa::simulation::Node::SPtr root;
    core::behavior::BaseMechanicalState* top { nullptr };
    core::behavior::BaseMechanicalState* bottom { nullptr };
};

/**
 * Builds a diamond mapping graph made of identity mappings and a SubsetMultiMapping.
 *
 * Equal depth:                          Unequal depth:
 *
 *   top -Ma-> X -Mb-> left  --\          top -Ma-> X -Mb-------------> left  --\
 *              \               M-> bottom           \                           M-> bottom
 *               -Mc-> right --/                      -Md-> Y -Mc-----> right --/
 *
 * top has 2 Vec3 DoFs. bottom[0] = left[0] and bottom[1] = right[0], so both rows of
 * bottom depend on top[0], through two different paths.
 */
DiamondScene createDiamondScene(bool unequalDepth)
{
    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);

    DiamondScene scene;
    scene.root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");
    const auto top = sofa::simpleapi::createObject(scene.root, "MechanicalObject", {{"name", "top"}, {"position", "0 0 0  1 0 0"}});

    const auto nodeX = scene.root->createChild("nodeX");
    sofa::simpleapi::createObject(nodeX, "MechanicalObject", {{"name", "X"}});
    sofa::simpleapi::createObject(nodeX, "IdentityMapping", {{"name", "Ma"}, {"input", "@/top"}, {"output", "@X"}});

    const auto nodeLeft = scene.root->createChild("nodeLeft");
    sofa::simpleapi::createObject(nodeLeft, "MechanicalObject", {{"name", "left"}});
    sofa::simpleapi::createObject(nodeLeft, "IdentityMapping", {{"name", "Mb"}, {"input", "@/nodeX/X"}, {"output", "@left"}});

    std::string rightInput = "@/nodeX/X";
    if (unequalDepth)
    {
        const auto nodeY = scene.root->createChild("nodeY");
        sofa::simpleapi::createObject(nodeY, "MechanicalObject", {{"name", "Y"}});
        sofa::simpleapi::createObject(nodeY, "IdentityMapping", {{"name", "Md"}, {"input", "@/nodeX/X"}, {"output", "@Y"}});
        rightInput = "@/nodeY/Y";
    }

    const auto nodeRight = scene.root->createChild("nodeRight");
    sofa::simpleapi::createObject(nodeRight, "MechanicalObject", {{"name", "right"}});
    sofa::simpleapi::createObject(nodeRight, "IdentityMapping", {{"name", "Mc"}, {"input", rightInput}, {"output", "@right"}});

    const auto nodeBottom = scene.root->createChild("nodeBottom");
    const auto bottom = sofa::simpleapi::createObject(nodeBottom, "MechanicalObject", {{"name", "bottom"}});
    sofa::simpleapi::createObject(nodeBottom, "SubsetMultiMapping", {
        {"name", "M"}, {"template", "Vec3d,Vec3d"}, {"indexPairs", "0 0 1 0"},
        {"input", "@/nodeLeft/left @/nodeRight/right"}, {"output", "@bottom"}});

    sofa::simulation::node::initRoot(scene.root.get());

    scene.top = dynamic_cast<core::behavior::BaseMechanicalState*>(top.get());
    scene.bottom = dynamic_cast<core::behavior::BaseMechanicalState*>(bottom.get());
    return scene;
}

}

/**
 * A traversal must not be disturbed by a query made from inside it (nested traversal).
 */
TEST(MappingGraph, NestedTraversal)
{
    const auto scene = createDiamondScene(true);
    sofa::simulation::MappingGraph mappingGraph(scene.root.get());
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor expected;
    mappingGraph.algorithms.traverseTopDown(expected);

    sofa::type::vector<std::string> actual;
    mappingGraph.algorithms.traverseTopDown_([&](core::BaseMapping& mapping)
    {
        actual.push_back("[MAPPING]" + mapping.getName());
        // queries and traversals made during the traversal
        mappingGraph.getBottomUpMappingsFrom(scene.bottom);
        mappingGraph.getTopMostMechanicalStates(scene.bottom);
        CollectNamesVisitor inner;
        mappingGraph.algorithms.traverseBottomUp(inner);
    });

    sofa::type::vector<std::string> expectedMappings;
    std::copy_if(expected.names.begin(), expected.names.end(), std::back_inserter(expectedMappings),
                 [](const std::string& name){ return name.starts_with("[MAPPING]"); });
    EXPECT_EQ(actual, expectedMappings);
}

}
