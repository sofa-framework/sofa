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
#include <sofa/helper/StringUtils.h>
#include <algorithm>
#include <sofa/core/ConstraintParams.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/task/MainTaskSchedulerFactory.h>
#include <sofa/simulation/task/TaskScheduler.h>
#include <sofa/simulation/mechanicalvisitor/MechanicalResetConstraintVisitor.h>
#include <sofa/testing/TestMessageHandler.h>
#include <sofa/component/statecontainer/MechanicalObject.h>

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
sofa::type::vector<std::string> getBottomUpMappingNames(const sofa::simulation::MappingGraph& mappingGraph,
                                                       core::behavior::BaseMechanicalState* state)
{
    sofa::type::vector<std::string> names;
    for (const auto* mapping : mappingGraph.getBottomUpMappingsFrom(state))
    {
        names.push_back(mapping->getName());
    }
    return names;
}

std::ptrdiff_t positionOf(const sofa::type::vector<std::string>& names, const std::string& name)
{
    return std::distance(names.begin(), std::find(names.begin(), names.end(), name));
}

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

/**
 * Computes the Jacobian of bottom with respect to top the same way as
 * MatrixProjectionMethod::computeJacobiansFrom: identity blocks in bottom, then applyJT
 * of each mapping returned by getBottomUpMappingsFrom, in that order.
 */
linearalgebra::FullMatrix<SReal> computeJacobianLikeMatrixProjection(const DiamondScene& scene,
                                                                     const sofa::simulation::MappingGraph& mappingGraph)
{
    const core::ConstraintParams cparams;
    sofa::simulation::mechanicalvisitor::MechanicalResetConstraintVisitor(&cparams).execute(scene.root.get());

    auto mappingJacobianId = sofa::core::vec_id::write_access::mappingJacobian;
    scene.bottom->buildIdentityBlocksInJacobian({0, 1}, mappingJacobianId);

    for (auto* mapping : mappingGraph.getBottomUpMappingsFrom(scene.bottom))
    {
        mapping->applyJT(&cparams, mappingJacobianId, mappingJacobianId);
    }

    linearalgebra::FullMatrix<SReal> J(scene.bottom->getMatrixSize(), scene.top->getMatrixSize());
    J.clear();
    unsigned int offset {};
    scene.top->copyToBaseMatrix(&J, mappingJacobianId, offset);
    return J;
}

/// Expected Jacobian of bottom with respect to top: both bottom DoFs are copies of top[0].
void checkDiamondJacobian(const linearalgebra::FullMatrix<SReal>& J)
{
    ASSERT_EQ(J.rowSize(), 6);
    ASSERT_EQ(J.colSize(), 6);
    for (linearalgebra::BaseMatrix::Index i = 0; i < 6; ++i)
    {
        for (linearalgebra::BaseMatrix::Index j = 0; j < 6; ++j)
        {
            const SReal expected = (j < 3 && j == i % 3) ? 1 : 0;
            EXPECT_DOUBLE_EQ(J.element(i, j), expected) << "J(" << i << ", " << j << ")";
        }
    }
}
}

/**
 * Equal-depth diamond: each mapping must be returned exactly once by
 * getBottomUpMappingsFrom(bottom), otherwise a caller accumulating J^T
 * (e.g. MatrixProjectionMethod) would apply Ma twice.
 */
TEST(MappingGraph, BottomUpMappings_DiamondEqualDepth_NoDuplicate)
{
    const auto scene = createDiamondScene(false);
    ASSERT_NE(scene.bottom, nullptr);

    sofa::simulation::MappingGraph mappingGraph(scene.root.get());
    ASSERT_TRUE(mappingGraph.isBuilt());
    ASSERT_EQ(mappingGraph.getAllNodes().size(), 9); // 5 states + 4 mappings

    const auto names = getBottomUpMappingNames(mappingGraph, scene.bottom);
    const auto joined = sofa::helper::join(names, ' ');
    ASSERT_EQ(names.size(), 4) << joined;
    EXPECT_EQ(std::count(names.begin(), names.end(), "Ma"), 1) << joined;

    EXPECT_LT(positionOf(names, "M"), positionOf(names, "Mb")) << joined;
    EXPECT_LT(positionOf(names, "M"), positionOf(names, "Mc")) << joined;
    EXPECT_LT(positionOf(names, "Mb"), positionOf(names, "Ma")) << joined;
    EXPECT_LT(positionOf(names, "Mc"), positionOf(names, "Ma")) << joined;

    // the top-most state is reached through 2 paths, but reported once
    EXPECT_EQ(mappingGraph.getTopMostMechanicalStates(scene.bottom),
              sofa::type::vector<core::behavior::BaseMechanicalState*>{scene.top});
}

/**
 * Unequal-depth diamond: getBottomUpMappingsFrom(bottom) is applied in order to pull J^T back
 * to the top-most state. A mapping must come after every mapping that writes into its
 * output, i.e. Ma after Mb and Md.
 */
TEST(MappingGraph, BottomUpMappings_DiamondUnequalDepth_Order)
{
    const auto scene = createDiamondScene(true);
    ASSERT_NE(scene.bottom, nullptr);

    sofa::simulation::MappingGraph mappingGraph(scene.root.get());
    ASSERT_TRUE(mappingGraph.isBuilt());
    ASSERT_EQ(mappingGraph.getAllNodes().size(), 11); // 6 states + 5 mappings

    const auto names = getBottomUpMappingNames(mappingGraph, scene.bottom);
    const auto joined = sofa::helper::join(names, ' ');
    ASSERT_EQ(names.size(), 5) << joined;

    EXPECT_LT(positionOf(names, "M"), positionOf(names, "Mb")) << joined;
    EXPECT_LT(positionOf(names, "M"), positionOf(names, "Mc")) << joined;
    EXPECT_LT(positionOf(names, "Mc"), positionOf(names, "Md")) << joined;
    EXPECT_LT(positionOf(names, "Mb"), positionOf(names, "Ma")) << joined;
    EXPECT_LT(positionOf(names, "Md"), positionOf(names, "Ma")) << joined;

    EXPECT_EQ(mappingGraph.getTopMostMechanicalStates(scene.bottom),
              sofa::type::vector<core::behavior::BaseMechanicalState*>{scene.top});
}

/**
 * End-to-end check of the Jacobian projected through a diamond: at X, the contributions of both
 * branches must be accumulated before Ma pulls them back to top, and Ma must be applied once.
 */
TEST(MappingGraph, DiamondJacobian)
{
    for (const bool unequalDepth : {false, true})
    {
        SCOPED_TRACE(unequalDepth ? "unequal depth" : "equal depth");

        const auto scene = createDiamondScene(unequalDepth);
        ASSERT_NE(scene.top, nullptr);
        ASSERT_NE(scene.bottom, nullptr);
        ASSERT_EQ(scene.top->getSize(), 2);
        ASSERT_EQ(scene.bottom->getSize(), 2);

        sofa::simulation::MappingGraph mappingGraph(scene.root.get());
        ASSERT_TRUE(mappingGraph.isBuilt());

        checkDiamondJacobian(computeJacobianLikeMatrixProjection(scene, mappingGraph));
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

TEST(MappingGraph, CycleIsExcludedFromTraversals)
{
    // required to be able to use EXPECT_MSG_EMIT
    sofa::helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance());

    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);

    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "independent"}});
    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state1"}});
    sofa::simpleapi::createObject(root, "MechanicalObject", {{"name", "state2"}});
    // state1 -> state2 -> state1: a cycle
    sofa::simpleapi::createObject(root, "IdentityMapping", {{"name", "mapping12"}, {"input", "@state1"}, {"output", "@state2"}});
    sofa::simpleapi::createObject(root, "IdentityMapping", {{"name", "mapping21"}, {"input", "@state2"}, {"output", "@state1"}});

    const auto inputs = sofa::simulation::MappingGraph::InputLists::makeFromNode(root.get());
    ASSERT_EQ(inputs.mechanicalStates.size(), 3);
    ASSERT_EQ(inputs.mappings.size(), 2);

    sofa::simulation::MappingGraph mappingGraph;
    {
        EXPECT_MSG_EMIT(Error);
        mappingGraph.build(inputs);
    }
    ASSERT_TRUE(mappingGraph.isBuilt());

    CollectNamesVisitor visitor;
    mappingGraph.algorithms.traverseTopDown(visitor);
    EXPECT_EQ(visitor.names, std::vector<std::string>{"[STATE]independent"});

    visitor.names.clear();
    mappingGraph.algorithms.traverseBottomUp(visitor);
    EXPECT_EQ(visitor.names, std::vector<std::string>{"[STATE]independent"});

    // Rebuilding the same graph gives the same result
    {
        EXPECT_MSG_EMIT(Error);
        mappingGraph.build(inputs);
    }
    visitor.names.clear();
    mappingGraph.algorithms.traverseTopDown(visitor);
    EXPECT_EQ(visitor.names, std::vector<std::string>{"[STATE]independent"});
}

/**
 * root -> state1 <-> state2 -> state3: state1 and state2 are in a cycle, state3 is below it. None of
 * them can be ordered, so they must be ignored by every traversal, with their components.
 */
TEST(MappingGraph, NodesInOrBelowCycleAreIgnored)
{
    // required to be able to use EXPECT_MSG_EMIT
    sofa::helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance());

    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);
    sofa::simpleapi::importPlugin(Sofa.Component.Mass);

    const auto main = sofa::simpleapi::createChild(root, "main");
    sofa::simpleapi::createObject(main, "MechanicalObject", {{"name", "rootState"}});
    sofa::simpleapi::createObject(main, "UniformMass", {{"name", "rootMass"}, {"totalMass", "1"}});

    const auto cycle = sofa::simpleapi::createChild(root, "cycle");
    sofa::simpleapi::createObject(cycle, "MechanicalObject", {{"name", "state1"}});
    sofa::simpleapi::createObject(cycle, "MechanicalObject", {{"name", "state2"}});

    const auto below = sofa::simpleapi::createChild(root, "below");
    const auto state3 = sofa::simpleapi::createObject(below, "MechanicalObject", {{"name", "state3"}});
    sofa::simpleapi::createObject(below, "UniformMass", {{"name", "mass3"}, {"totalMass", "1"}});

    const auto addMapping = [&root](const std::string& name, const std::string& input, const std::string& output)
    {
        sofa::simpleapi::createObject(root, "IdentityMapping", {{"name", name}, {"input", input}, {"output", output}});
    };
    addMapping("m0", "@main/rootState", "@cycle/state1");
    addMapping("m12", "@cycle/state1", "@cycle/state2");
    addMapping("m21", "@cycle/state2", "@cycle/state1");
    addMapping("m23", "@cycle/state2", "@below/state3");

    const auto inputs = sofa::simulation::MappingGraph::InputLists::makeFromNode(root.get());
    ASSERT_EQ(inputs.mechanicalStates.size(), 4);
    ASSERT_EQ(inputs.mappings.size(), 4);
    ASSERT_EQ(inputs.masses.size(), 2);

    // The masses are associated to their state, as initialization would do
    for (auto* mass : inputs.masses)
    {
        mass->init();
        ASSERT_EQ(mass->getMechanicalStates().size(), 1);
    }

    sofa::simulation::MappingGraph mappingGraph;
    {
        EXPECT_MSG_EMIT(Error);
        mappingGraph.build(inputs);
    }
    ASSERT_TRUE(mappingGraph.isBuilt());

    using sofa::simulation::VisitorApplication;
    auto* taskScheduler = sofa::simulation::MainTaskSchedulerFactory::createInRegistry();
    ASSERT_NE(taskScheduler, nullptr);
    taskScheduler->init(1);

    const auto ignored = [](const std::string& name)
    {
        return name.ends_with("state1") || name.ends_with("state2") || name.ends_with("state3")
            || name.ends_with("mass3") || name.ends_with("m12") || name.ends_with("m21") || name.ends_with("m23");
    };
    const auto contains = [](const std::vector<std::string>& names, const std::string& name)
    {
        return std::find(names.begin(), names.end(), name) != names.end();
    };

    for (auto* scheduler : {static_cast<sofa::simulation::TaskScheduler*>(nullptr), taskScheduler})
    {
        for (const auto scope : {VisitorApplication::ALL_NODES, VisitorApplication::ONLY_MAIN_NODES, VisitorApplication::ONLY_MAPPED_NODES})
        {
            CollectNamesVisitor nodes;
            mappingGraph.algorithms.traverse(nodes, scope, scheduler);
            EXPECT_TRUE(std::none_of(nodes.names.begin(), nodes.names.end(), ignored));
            EXPECT_EQ(contains(nodes.names, "[STATE]rootState"), scope != VisitorApplication::ONLY_MAPPED_NODES);

            CollectNamesVisitor groups;
            mappingGraph.algorithms.traverseComponentGroups(groups, scope, scheduler);
            EXPECT_TRUE(std::none_of(groups.names.begin(), groups.names.end(), ignored));
            EXPECT_EQ(contains(groups.names, "[MASS]rootMass"), scope != VisitorApplication::ONLY_MAPPED_NODES);
        }
    }

    // Only the mapping above the cycle can be ordered
    auto* bottom = state3->toBaseMechanicalState();
    ASSERT_NE(bottom, nullptr);
    EXPECT_EQ(getBottomUpMappingNames(mappingGraph, bottom), sofa::type::vector<std::string>{"m0"});

    const auto topMost = mappingGraph.getTopMostMechanicalStates(bottom);
    ASSERT_EQ(topMost.size(), 1);
    EXPECT_EQ(topMost[0]->getName(), "rootState");
}

/// A MechanicalObject counting its destructions, to check that the graph does not keep the
/// components alive.
class CountingState : public sofa::component::statecontainer::MechanicalObject<sofa::defaulttype::Vec3Types>
{
public:
    SOFA_CLASS(CountingState, SOFA_TEMPLATE(sofa::component::statecontainer::MechanicalObject, sofa::defaulttype::Vec3Types));
    CountingState() = default;
    ~CountingState() override { ++nbDestructions; }
    static inline int nbDestructions = 0;
};

/**
 * Two states connected by an interaction force field (a group node with 2 states), and a
 * multi-mapping with the same 2 states as inputs.
 */
sofa::simulation::Node::SPtr createInteractionScene(bool reversedSpringStates, bool reversedMappingInputs, bool countingStates)
{
    sofa::simpleapi::importPlugin(Sofa.Component.Mapping.Linear);
    sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);
    sofa::simpleapi::importPlugin(Sofa.Component.Mass);
    sofa::simpleapi::importPlugin(Sofa.Component.SolidMechanics.Spring);

    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    const auto addState = [countingStates](const sofa::simulation::Node::SPtr& node, const std::string& name)
    {
        if (countingStates)
        {
            const auto state = sofa::core::objectmodel::New<CountingState>();
            state->setName(name);
            node->addObject(state);
        }
        else
        {
            sofa::simpleapi::createObject(node, "MechanicalObject", {{"name", name}});
        }
    };

    const auto node1 = root->createChild("node1");
    addState(node1, "state1");
    sofa::simpleapi::createObject(node1, "UniformMass", {{"name", "mass1"}});

    const auto node2 = root->createChild("node2");
    addState(node2, "state2");
    sofa::simpleapi::createObject(node2, "UniformMass", {{"name", "mass2"}});

    sofa::simpleapi::createObject(root, "SpringForceField", {{"name", "spring"},
        {"object1", reversedSpringStates ? "@node2/state2" : "@node1/state1"},
        {"object2", reversedSpringStates ? "@node1/state1" : "@node2/state2"}});

    const auto node3 = root->createChild("node3");
    addState(node3, "state3");
    const std::string inputs = reversedMappingInputs ? "@/node2/state2 @/node1/state1" : "@/node1/state1 @/node2/state2";
    sofa::simpleapi::createObject(node3, "SubsetMultiMapping", {
        {"name", "M"}, {"template", "Vec3d,Vec3d"}, {"indexPairs", "0 0 1 0"},
        {"input", inputs}, {"output", "@state3"}});
    sofa::simpleapi::createObject(node3, "UniformMass", {{"name", "mass3"}});

    sofa::simulation::node::initRoot(root.get());
    return root;
}

const sofa::simulation::BaseMappingGraphNode* findGraphNode(const sofa::simulation::MappingGraph& graph, const std::string& name)
{
    for (const auto& node : graph.getAllNodes())
    {
        if (node->getName() == name)
        {
            return node.get();
        }
    }
    return nullptr;
}

/**
 * A mapping whose inputs are the states of an existing group is connected to the group, whatever
 * the order of the states in the group and in the mapping inputs. It used to depend on the
 * addresses of the states: the mapping was connected to the group only if the states of the group
 * were sorted by address. With both orders of the spring states, one of them is not sorted.
 */
TEST(MappingGraph, MappingConnectedToGroupWhateverTheStateOrder)
{
    for (const bool reversedSpring : {false, true})
    for (const bool reversed : {false, true})
    {
        SCOPED_TRACE("reversedSpring=" + std::to_string(reversedSpring) + " reversedMapping=" + std::to_string(reversed));
        const auto root = createInteractionScene(reversedSpring, reversed, false);
        const sofa::simulation::MappingGraph graph(root.get());

        const auto* mapping = findGraphNode(graph, "M");
        const auto* spring = findGraphNode(graph, "spring");
        ASSERT_NE(mapping, nullptr);
        ASSERT_NE(spring, nullptr);

        ASSERT_EQ(mapping->getParents().size(), 1);
        const auto* group = mapping->getParents().front();
        EXPECT_EQ(group->getType(), sofa::simulation::BaseMappingGraphNode::NodeType::Group);
        ASSERT_EQ(spring->getParents().size(), 1);
        EXPECT_EQ(spring->getParents().front(), group);

        sofa::simulation::node::unload(root);
    }
}

/**
 * Two instances of the same scene give the same graph: same traversal orders and same export,
 * although the components have different addresses.
 */
TEST(MappingGraph, SameSceneSameOrder)
{
    struct Result
    {
        std::vector<std::string> topDown, bottomUp, groups;
        std::string dot;
    };
    const auto compute = []()
    {
        const auto root = createInteractionScene(true, true, false);
        Result result;
        {
            const sofa::simulation::MappingGraph graph(root.get());
            CollectNamesVisitor visitor;
            graph.algorithms.traverseTopDown(visitor);
            result.topDown = visitor.names;
            visitor.names.clear();
            graph.algorithms.traverseBottomUp(visitor);
            result.bottomUp = visitor.names;
            visitor.names.clear();
            graph.algorithms.traverseComponentGroups(visitor);
            result.groups = visitor.names;
            result.dot = sofa::simulation::exportToDotFormat(graph);
        }
        sofa::simulation::node::unload(root);
        return result;
    };

    const auto first = compute();
    ASSERT_FALSE(first.topDown.empty());
    for (int i = 0; i < 5; ++i)
    {
        const auto other = compute();
        EXPECT_EQ(other.topDown, first.topDown);
        EXPECT_EQ(other.bottomUp, first.bottomUp);
        EXPECT_EQ(other.groups, first.groups);
        EXPECT_EQ(other.dot, first.dot);
    }
}

/// The graph nodes are released when the graph is rebuilt, cleared or destroyed.
TEST(MappingGraph, GraphNodesAreReleased)
{
    const auto root = createInteractionScene(false, false, false);

    const auto observe = [](const sofa::simulation::MappingGraph& graph)
    {
        std::vector<std::weak_ptr<sofa::simulation::BaseMappingGraphNode>> nodes;
        for (const auto& node : graph.getAllNodes())
        {
            nodes.push_back(node);
        }
        return nodes;
    };
    const auto allExpired = [](const auto& nodes)
    {
        return std::all_of(nodes.begin(), nodes.end(), [](const auto& n) { return n.expired(); });
    };

    std::vector<std::weak_ptr<sofa::simulation::BaseMappingGraphNode>> destroyedWithGraph;
    {
        sofa::simulation::MappingGraph graph(root.get());
        const auto firstBuild = observe(graph);
        ASSERT_FALSE(firstBuild.empty());
        EXPECT_FALSE(allExpired(firstBuild));

        graph.build(root.get());
        EXPECT_TRUE(allExpired(firstBuild));

        const auto secondBuild = observe(graph);
        graph.clear();
        EXPECT_TRUE(allExpired(secondBuild));

        graph.build(root.get());
        destroyedWithGraph = observe(graph);
        EXPECT_FALSE(allExpired(destroyedWithGraph));
    }
    EXPECT_TRUE(allExpired(destroyedWithGraph));

    sofa::simulation::node::unload(root);
}

/// The graph keeps the components alive while it exists, and releases them when it is cleared or destroyed.
TEST(MappingGraph, ComponentsAreReleased)
{
    // the graph is cleared before the scene is destroyed
    {
        CountingState::nbDestructions = 0;
        auto root = createInteractionScene(false, false, true);
        sofa::simulation::MappingGraph graph(root.get());
        graph.build(root.get());
        graph.clear();
        sofa::simulation::node::unload(root);
        root.reset();
        EXPECT_EQ(CountingState::nbDestructions, 3);
    }

    // the scene is destroyed before the graph
    {
        CountingState::nbDestructions = 0;
        auto root = createInteractionScene(false, false, true);
        {
            sofa::simulation::MappingGraph graph(root.get());
            sofa::simulation::node::unload(root);
            root.reset();
            EXPECT_EQ(CountingState::nbDestructions, 0); // still referenced by the graph
        }
        EXPECT_EQ(CountingState::nbDestructions, 3);
    }
}

}
