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

static constexpr Factors factors{2_sreal, 0.5_sreal, -0.25_sreal};

class TwoLinearSystems : public sofa::testing::BaseTest,
                         public ::testing::WithParamInterface<SystemParameters>
{
};

/// Two linear systems assemble the same components, alternately and over several steps. Each
/// one creates its own matrix accumulators for the components: they must not interfere.
TEST_P(TwoLinearSystems, onTheSameComponents)
{
    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), GetParam());

    // the second system is of another type than the first one
    const SystemParameters other =
        GetParam().linearSystem == "MatrixLinearSystem"
            ? SystemParameters{"ConstantSparsityPatternSystem", "CompressedRowSparseMatrixd"}
            : SystemParameters{"MatrixLinearSystem", "CompressedRowSparseMatrixMat3x3d"};
    const auto secondSystemObject = simpleapi::createObject(
        root, other.linearSystem, {{"name", "secondSystem"}, {"template", other.matrixTemplate}});

    simulation::node::initRoot(root.get());

    auto* firstSystem = asLinearSystem(scene.linearSystem);
    auto* secondSystem = asLinearSystem(secondSystemObject);
    ASSERT_NE(firstSystem, nullptr);
    ASSERT_NE(secondSystem, nullptr);

    const auto mparams = makeMechanicalParams(factors);
    for (unsigned int step = 0; step < 4; ++step)
    {
        EXPECT_MSG_NOEMIT(Error, Warning);
        scene.move(step);
        computeForces(root.get(), mparams);

        // the order of the assemblies alternates
        auto* first = step % 2 ? secondSystem : firstSystem;
        auto* second = step % 2 ? firstSystem : secondSystem;

        first->buildSystemMatrix(&mparams);
        second->buildSystemMatrix(&mparams);

        EXPECT_TRUE(matchesMatrixFreeProduct(root.get(), firstSystem, factors,
                                             MechanicalScene::hasProjectiveConstraints))
            << "first system at step " << step;
        EXPECT_TRUE(matchesMatrixFreeProduct(root.get(), secondSystem, factors,
                                             MechanicalScene::hasProjectiveConstraints))
            << "second system at step " << step;
    }

    simulation::node::unload(root);
}

INSTANTIATE_TEST_SUITE_P(LinearSystem, TwoLinearSystems, ::testing::ValuesIn(allLinearSystems()),
                         systemName);

class CompositeLinearSystemTest : public sofa::testing::BaseTest,
                                  public ::testing::WithParamInterface<SystemParameters>
{
};

/// A CompositeLinearSystem assembles three matrices, as in the example scene
/// CompositeLinearSystem.scn: the matrix of the solver, the stiffness alone and the mass alone.
/// The partial matrices are multiplied by the factors of the time integration (here, without
/// Rayleigh damping), and the projective constraints are not applied on them.
TEST_P(CompositeLinearSystemTest, stiffnessAndMassAlone)
{
    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), GetParam(), "system");

    const auto& matrixTemplate = GetParam().matrixTemplate;
    const auto stiffnessObject = simpleapi::createObject(root, "MatrixLinearSystem",
                                                         {{"name", "K"},
                                                          {"template", matrixTemplate},
                                                          {"assembleMass", "false"},
                                                          {"assembleDamping", "false"},
                                                          {"applyProjectiveConstraints", "false"}});
    const auto massObject = simpleapi::createObject(root, "MatrixLinearSystem",
                                                    {{"name", "M"},
                                                     {"template", matrixTemplate},
                                                     {"assembleStiffness", "false"},
                                                     {"assembleDamping", "false"},
                                                     {"assembleGeometricStiffness", "false"},
                                                     {"applyProjectiveConstraints", "false"}});
    const auto compositeObject = simpleapi::createObject(root, "CompositeLinearSystem",
                                                         {{"name", "composite"},
                                                          {"template", matrixTemplate},
                                                          {"linearSystems", "@system @K @M"},
                                                          {"solverLinearSystem", "@system"}});

    simulation::node::initRoot(root.get());

    auto* system = asLinearSystem(scene.linearSystem);
    auto* stiffness = asLinearSystem(stiffnessObject);
    auto* mass = asLinearSystem(massObject);
    auto* composite = asLinearSystem(compositeObject);
    ASSERT_NE(system, nullptr);
    ASSERT_NE(stiffness, nullptr);
    ASSERT_NE(mass, nullptr);
    ASSERT_NE(composite, nullptr);

    const auto mparams = makeMechanicalParams(factors);
    for (unsigned int step = 0; step < 3; ++step)
    {
        EXPECT_MSG_NOEMIT(Error, Warning);
        scene.move(step);
        computeForces(root.get(), mparams);
        composite->buildSystemMatrix(&mparams);

        // the composite gives access to the matrix of the solver
        EXPECT_EQ(composite->getSystemBaseMatrix(), system->getSystemBaseMatrix());

        EXPECT_TRUE(matchesMatrixFreeProduct(root.get(), system, factors,
                                             MechanicalScene::hasProjectiveConstraints))
            << "system at step " << step;
        EXPECT_TRUE(
            matchesMatrixFreeProduct(root.get(), stiffness, {0_sreal, 0_sreal, factors.k}, false))
            << "stiffness at step " << step;
        EXPECT_TRUE(
            matchesMatrixFreeProduct(root.get(), mass, {factors.m, 0_sreal, 0_sreal}, false))
            << "mass at step " << step;
    }

    simulation::node::unload(root);
}

// CompositeLinearSystem is not registered with ConstantSparsityPatternSystem as a template, but the
// matrix types are the same
INSTANTIATE_TEST_SUITE_P(LinearSystem, CompositeLinearSystemTest,
                         ::testing::ValuesIn(allLinearSystems()), systemName);

/// Documents the current behavior: a linear system assembling only the stiffness, or only the
/// mass, multiplies them by the factors of the time integration including the Rayleigh damping,
/// i.e. (k + b * rayleighStiffness) K and (m - b * rayleighMass) M. They are not the pure K and M.
class PartialMatrices : public sofa::testing::BaseTest
{
};

TEST_F(PartialMatrices, includeTheRayleighFactors)
{
    const auto plugins = loadAssemblyTestPlugins();

    static constexpr SReal rayleighStiffness = 0.1;
    static constexpr SReal rayleighMass = 0.2;

    const auto assemble = [](const Factors& factors, const std::string& onlyContribution)
    {
        const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
        simpleapi::createObject(root, "DefaultAnimationLoop", {});
        const bool stiffnessOnly = onlyContribution == "stiffness";
        const auto systemObject =
            simpleapi::createObject(root, "MatrixLinearSystem",
                                    {{"template", "FullMatrix"},
                                     {"assembleStiffness", stiffnessOnly ? "true" : "false"},
                                     {"assembleMass", stiffnessOnly ? "false" : "true"},
                                     {"assembleDamping", "false"},
                                     {"assembleGeometricStiffness", "false"}});
        simpleapi::createObject(root, "MechanicalObject",
                                {{"template", "Vec3"}, {"position", "0 0 0  1 0.2 0"}});
        simpleapi::createObject(
            root, "UniformMass",
            {{"vertexMass", "0.7"}, {"rayleighMass", std::to_string(rayleighMass)}});
        simpleapi::createObject(root, "SpringForceField",
                                {{"spring", "0 1 100 0 0.5"},
                                 {"rayleighStiffness", std::to_string(rayleighStiffness)}});
        simulation::node::initRoot(root.get());

        auto* system = asLinearSystem(systemObject);
        const auto mparams = makeMechanicalParams(factors);
        computeForces(root.get(), mparams);
        system->buildSystemMatrix(&mparams);
        auto matrix = copyMatrix(*system->getSystemBaseMatrix());
        simulation::node::unload(root);
        return matrix;
    };

    const auto pureStiffness = assemble({0_sreal, 0_sreal, 1_sreal}, "stiffness");
    const auto pureMass = assemble({1_sreal, 0_sreal, 0_sreal}, "mass");
    const auto stiffness = assemble(factors, "stiffness");
    const auto mass = assemble(factors, "mass");

    auto expectedStiffness = pureStiffness;
    auto expectedMass = pureMass;
    for (linearalgebra::BaseMatrix::Index i = 0; i < pureStiffness.rowSize(); ++i)
    {
        for (linearalgebra::BaseMatrix::Index j = 0; j < pureStiffness.colSize(); ++j)
        {
            expectedStiffness.set(
                i, j, (factors.k + factors.b * rayleighStiffness) * pureStiffness.element(i, j));
            expectedMass.set(i, j, (factors.m - factors.b * rayleighMass) * pureMass.element(i, j));
        }
    }
    EXPECT_TRUE(sameMatrices(stiffness, expectedStiffness));
    EXPECT_TRUE(sameMatrices(mass, expectedMass));
}

}  // namespace sofa
