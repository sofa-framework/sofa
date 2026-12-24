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
#include <sofa/simulation/Simulation.h>

#include "AssemblyTestUtilities.h"

namespace sofa
{

using namespace component::linearsystem::testing;

class MappedTermsFiniteDifferences : public sofa::testing::BaseTest,
                                     public ::testing::WithParamInterface<SystemParameters>
{
};

/// The stiffness matrix of a mapped force is J^T K J + (dJ^T/dx) f. Both terms are assembled far
/// from each other (the first one by the projection of the mapped matrices, the second one as the
/// geometric stiffness of the mappings). Their sum must be the derivative of the forces on the DoFs
/// of the system, computed by finite differences.
///
/// The scene has two levels of non-linear mappings (RigidMapping, then DistanceMapping), forces on
/// both levels, couplings between non-mapped and mapped states, and the gravity on a mapped mass.
TEST_P(MappedTermsFiniteDifferences, stiffnessIsTheDerivativeOfTheForces)
{
    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), GetParam());
    scene.linearSystem->findData("applyProjectiveConstraints")->read("false");
    simulation::node::initRoot(root.get());
    auto* system = asLinearSystem(scene.linearSystem);
    ASSERT_NE(system, nullptr);

    for (unsigned int step = 0; step < 2; ++step)
    {
        EXPECT_MSG_NOEMIT(Error, Warning);
        scene.move(step + 1);
        EXPECT_TRUE(matchesFiniteDifferences(root.get(), system)) << "at step " << step;
    }

    simulation::node::unload(root);
}

/// Guard of the test above: without the geometric stiffness, the matrix is not the derivative of
/// the forces, so the test is able to detect a missing term
TEST(MappedTermsFiniteDifferences, detectsAMissingGeometricStiffness)
{
    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), {"MatrixLinearSystem", "FullMatrix"});
    scene.linearSystem->findData("applyProjectiveConstraints")->read("false");
    scene.linearSystem->findData("assembleGeometricStiffness")->read("false");
    simulation::node::initRoot(root.get());
    scene.move(1);

    EXPECT_FALSE(matchesFiniteDifferences(root.get(), asLinearSystem(scene.linearSystem)));

    simulation::node::unload(root);
}

INSTANTIATE_TEST_SUITE_P(LinearSystem, MappedTermsFiniteDifferences,
                         ::testing::ValuesIn(allLinearSystems()), systemName);

}  // namespace sofa
