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
#include <sofa/core/behavior/BaseForceField.h>
#include <sofa/simulation/CollisionVisitor.h>
#include <sofa/simulation/Simulation.h>

#include "AssemblyTestUtilities.h"

namespace sofa
{

using namespace component::linearsystem::testing;

static constexpr Factors factors{2_sreal, 0.5_sreal, -0.25_sreal};

/// Compute the forces, assemble the matrix and compare it to the matrix-free product
static void assembleAndCheck(simulation::Node* root, core::behavior::BaseMatrixLinearSystem* system,
                             const std::string& when)
{
    EXPECT_MSG_NOEMIT(Error);
    const auto mparams = makeMechanicalParams(factors);
    computeForces(root, mparams);
    system->buildSystemMatrix(&mparams);
    EXPECT_TRUE(
        matchesMatrixFreeProduct(root, system, factors, MechanicalScene::hasProjectiveConstraints))
        << when;
}

class AssemblyWithSceneChanges : public sofa::testing::BaseTest,
                                 public ::testing::WithParamInterface<SystemParameters>
{
   public:
    /// Known failure: ConstantSparsityPatternSystem records the sparsity pattern at the first
    /// assembly, and does not take into account the components added afterwards. The matrix is then
    /// wrong, without any message.
    static bool isKnownFailure(const SystemParameters& parameters)
    {
        return parameters.linearSystem == "ConstantSparsityPatternSystem";
    }
    static constexpr const char* knownFailure =
        "known failure: ConstantSparsityPatternSystem ignores the components added after the first "
        "assembly";
};

/// Force fields acting on mapped states are added and removed between two assemblies: the
/// projections they require appear and disappear
TEST_P(AssemblyWithSceneChanges, mappedForceFieldsAddedAndRemoved)
{
    if (isKnownFailure(GetParam()))
    {
        GTEST_SKIP() << knownFailure;
    }

    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), GetParam());
    simulation::node::initRoot(root.get());
    auto* system = asLinearSystem(scene.linearSystem);
    ASSERT_NE(system, nullptr);

    assembleAndCheck(root.get(), system, "before any change");

    const auto pointsNode = root->getChild("rigid")->getChild("points");
    ASSERT_NE(pointsNode, nullptr);

    for (unsigned int i = 0; i < 3; ++i)
    {
        // between two points mapped on two different rigid frames
        const auto mappedSpring = simpleapi::createObject(
            pointsNode, "SpringForceField", {{"name", "addedSpring"}, {"spring", "0 3 30 0 1"}});
        // between a non-mapped particle and a mapped point
        const auto interactionSpring = simpleapi::createObject(root, "SpringForceField",
                                                               {{"name", "addedInteractionSpring"},
                                                                {"object1", "@deformable/dofs"},
                                                                {"object2", "@rigid/points/dofs"},
                                                                {"spring", "5 2 40 0 3"}});
        mappedSpring->init();
        interactionSpring->init();

        assembleAndCheck(root.get(), system,
                         "after adding force fields, iteration " + std::to_string(i));

        pointsNode->removeObject(mappedSpring);
        assembleAndCheck(root.get(), system,
                         "after removing the mapped force field, iteration " + std::to_string(i));

        root->removeObject(interactionSpring);
        assembleAndCheck(
            root.get(), system,
            "after removing the interaction force field, iteration " + std::to_string(i));
    }

    simulation::node::unload(root);
}

/// A node with a new mapped state and a force field is added, then removed, as the collision
/// response does for the contacts: the mapping graph changes between two assemblies
TEST_P(AssemblyWithSceneChanges, mappedStatesAddedAndRemoved)
{
    if (isKnownFailure(GetParam()))
    {
        GTEST_SKIP() << knownFailure;
    }

    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), GetParam());
    simulation::node::initRoot(root.get());
    auto* system = asLinearSystem(scene.linearSystem);
    ASSERT_NE(system, nullptr);

    assembleAndCheck(root.get(), system, "before any change");

    const auto deformableNode = root->getChild("deformable");
    ASSERT_NE(deformableNode, nullptr);

    for (unsigned int i = 0; i < 3; ++i)
    {
        const auto mappedNode = simpleapi::createChild(deformableNode, "contactLike");
        simpleapi::createObject(mappedNode, "MechanicalObject",
                                {{"name", "dofs"}, {"template", "Vec3"}});
        simpleapi::createObject(
            mappedNode, "SubsetMapping",
            {{"indices", i % 2 ? "3 7" : "7 2 9"}, {"handleTopologyChange", "false"}});
        const auto spring = simpleapi::createObject(root, "SpringForceField",
                                                    {{"name", "contactLikeSpring"},
                                                     {"object1", "@deformable/contactLike/dofs"},
                                                     {"object2", "@rigid/points/dofs"},
                                                     {"spring", "0 1 60 0 2.5  1 3 60 0 3"}});
        mappedNode->init(core::execparams::defaultInstance());
        spring->init();

        assembleAndCheck(root.get(), system,
                         "after adding a mapped state, iteration " + std::to_string(i));

        root->removeObject(spring);
        deformableNode->removeChild(mappedNode);

        assembleAndCheck(root.get(), system,
                         "after removing the mapped state, iteration " + std::to_string(i));
    }

    simulation::node::unload(root);
}

/// Number of force fields in the scene graph
static std::size_t countForceFields(simulation::Node* root)
{
    sofa::type::vector<core::behavior::BaseForceField*> forceFields;
    root->getTreeObjects<core::behavior::BaseForceField>(&forceFields);
    return forceFields.size();
}

/// Penalty contacts created by the collision pipeline appear and disappear between two
/// assemblies. The contacts act on the points mapped on the rigid frames: the contact response
/// creates new mapped states (two levels of mappings) and interaction force fields.
TEST_P(AssemblyWithSceneChanges, contactsAppearAndDisappear)
{
    if (isKnownFailure(GetParam()))
    {
        GTEST_SKIP() << knownFailure;
    }

    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");

    simpleapi::createObject(root, "CollisionPipeline", {});
    simpleapi::createObject(root, "BruteForceBroadPhase", {});
    simpleapi::createObject(root, "BVHNarrowPhase", {});
    simpleapi::createObject(root, "MinProximityIntersection",
                            {{"alarmDistance", "0.2"}, {"contactDistance", "0.1"}});
    simpleapi::createObject(root, "CollisionResponse", {{"response", "PenalityContactForceField"}});

    const MechanicalScene scene(root.get(), GetParam());
    simpleapi::createObject(root->getChild("rigid")->getChild("points"), "SphereCollisionModel",
                            {{"radius", "0.3"}});

    // an obstacle, not simulated but moved between the steps, close to the points mapped on the
    // first rigid frame
    const auto obstacleNode = simpleapi::createChild(root, "obstacle");
    auto* obstacle = dynamic_cast<core::behavior::MechanicalState<defaulttype::Vec3Types>*>(
        simpleapi::createObject(
            obstacleNode, "MechanicalObject",
            {{"name", "dofs"}, {"template", "Vec3"}, {"position", "0.2 0.1 4.85  -0.1 0.3 3.25"}})
            .get());
    simpleapi::createObject(obstacleNode, "SphereCollisionModel",
                            {{"radius", "0.3"}, {"simulated", "false"}});

    simulation::node::initRoot(root.get());
    auto* system = asLinearSystem(scene.linearSystem);
    ASSERT_NE(system, nullptr);
    ASSERT_NE(obstacle, nullptr);

    const auto restObstacle = obstacle->read(core::vec_id::read_access::position)->getValue();
    const std::size_t nbForceFieldsWithoutContact = countForceFields(root.get());

    const auto detectCollisions = [&root]()
    {
        computeForces(root.get(), makeMechanicalParams(factors));  // propagate the positions
        simulation::CollisionVisitor collision(core::execparams::defaultInstance());
        root->execute(&collision);
    };

    const auto moveObstacle = [&](const type::Vec3& translation)
    {
        auto x = helper::getWriteAccessor(*obstacle->write(core::vec_id::write_access::position));
        for (std::size_t j = 0; j < x.size(); ++j)
        {
            x[j] = restObstacle[j] + translation;
        }
    };

    // the first assembly is without contact: the contacts are new components for the linear system
    for (unsigned int i = 0; i < 3; ++i)
    {
        moveObstacle({10, 0, 0});
        detectCollisions();
        ASSERT_EQ(countForceFields(root.get()), nbForceFieldsWithoutContact)
            << "contacts not removed, iteration " << i;
        assembleAndCheck(root.get(), system, "without contact, iteration " + std::to_string(i));

        moveObstacle({0, 0, 0});
        detectCollisions();
        ASSERT_GT(countForceFields(root.get()), nbForceFieldsWithoutContact)
            << "no contact created, iteration " << i;
        assembleAndCheck(root.get(), system, "with contacts, iteration " + std::to_string(i));
    }

    simulation::node::unload(root);
}

INSTANTIATE_TEST_SUITE_P(LinearSystem, AssemblyWithSceneChanges,
                         ::testing::ValuesIn(allLinearSystems()), systemName);

}  // namespace sofa
