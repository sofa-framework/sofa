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

/// The linear system, and one of its boolean Data
struct DataParameters
{
    SystemParameters system;
    std::string dataName;
    bool changesTheMatrix;
    std::string knownFailure;
};

static std::string dataTestName(const ::testing::TestParamInfo<DataParameters>& info)
{
    return info.param.system.linearSystem + "_" + info.param.system.matrixTemplate + "_" +
           info.param.dataName;
}

static std::vector<DataParameters> allDataParameters()
{
    struct Data
    {
        std::string name;
        bool changesTheMatrix;
        std::string knownFailure;
    };
    static const std::vector<Data> data{
        {"assembleStiffness", true, {}},
        {"assembleMass", true, {}},
        {"assembleDamping", true, {}},
        {"assembleGeometricStiffness", true, {}},
        {"applyProjectiveConstraints", true, {}},
        {"applyMappedComponents", true, {}},
        // The index verification of a component uses a single range for all its pairs of
        // mechanical states: the range of the last pair. An interaction force field between two
        // states of different sizes is reported out of range.
        {"checkIndices", false,
         "known failure: the index verification reports false errors for "
         "interaction force fields between states of different sizes"},
        {"parallelAssemblyIndependentMatrices", false, {}},
    };
    std::vector<DataParameters> parameters;
    for (const auto& system : allLinearSystems())
    {
        for (const auto& d : data)
        {
            parameters.push_back({system, d.name, d.changesTheMatrix, d.knownFailure});
        }
    }
    return parameters;
}

class ToggledData : public sofa::testing::BaseTest,
                    public ::testing::WithParamInterface<DataParameters>
{
};

/// A boolean Data of the linear system is toggled several times between two assemblies. After
/// each change, the matrix must be the same as the one of a linear system created with this value.
TEST_P(ToggledData, sameMatrixAsWithTheValueFromTheStart)
{
    const auto& parameters = GetParam();
    if (!parameters.knownFailure.empty())
    {
        GTEST_SKIP() << parameters.knownFailure;
    }

    const auto plugins = loadAssemblyTestPlugins();
    const auto mparams = makeMechanicalParams(factors);

    /// Matrix assembled by a new scene, with the Data set from the start
    const auto referenceMatrix = [&](bool value)
    {
        const simulation::Node::SPtr root =
            simulation::getSimulation()->createNewGraph("reference");
        const MechanicalScene scene(root.get(), parameters.system);
        scene.linearSystem->findData(parameters.dataName)->read(value ? "true" : "false");
        simulation::node::initRoot(root.get());
        scene.move(1);
        computeForces(root.get(), mparams);
        auto* system = asLinearSystem(scene.linearSystem);
        system->buildSystemMatrix(&mparams);
        auto matrix = copyMatrix(*system->getSystemBaseMatrix());
        simulation::node::unload(root);
        return matrix;
    };

    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), parameters.system);
    simulation::node::initRoot(root.get());
    scene.move(1);
    computeForces(root.get(), mparams);
    auto* system = asLinearSystem(scene.linearSystem);
    ASSERT_NE(system, nullptr);

    auto* data = scene.linearSystem->findData(parameters.dataName);
    ASSERT_NE(data, nullptr) << parameters.dataName;
    const bool initialValue = data->getValueString() == "1" || data->getValueString() == "true";

    const auto initialMatrix = referenceMatrix(initialValue);
    const auto toggledMatrix = referenceMatrix(!initialValue);
    if (parameters.changesTheMatrix)
    {
        // guard: otherwise the test would not detect anything
        EXPECT_FALSE(sameMatrices(toggledMatrix, initialMatrix));
    }

    bool value = initialValue;
    for (unsigned int i = 0; i < 4; ++i)
    {
        EXPECT_MSG_NOEMIT(Error, Warning);
        system->buildSystemMatrix(&mparams);
        EXPECT_TRUE(sameMatrices(*system->getSystemBaseMatrix(),
                                 value == initialValue ? initialMatrix : toggledMatrix))
            << parameters.dataName << " = " << value << " (change " << i << ")";

        value = !value;
        data->read(value ? "true" : "false");
    }

    simulation::node::unload(root);
}

INSTANTIATE_TEST_SUITE_P(LinearSystem, ToggledData, ::testing::ValuesIn(allDataParameters()),
                         dataTestName);

class ParallelAssembly : public sofa::testing::BaseTest,
                         public ::testing::WithParamInterface<SystemParameters>
{
};

/// The parallel assembly gives exactly the same matrix as the sequential one, at each assembly.
/// The scene has components contributing to both mapped and non-mapped states (interaction
/// springs between a deformable object and points mapped on rigid frames), which write into the
/// global matrix and into the mapped matrices. A data race would make some assemblies differ.
TEST_P(ParallelAssembly, sameMatrixAsSequentialAtEachAssembly)
{
    const auto plugins = loadAssemblyTestPlugins();
    const auto mparams = makeMechanicalParams(factors);

    const auto createScene = [&](const std::string& name, bool parallel)
    {
        const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph(name);
        const MechanicalScene scene(root.get(), GetParam());
        scene.linearSystem->findData("parallelAssemblyIndependentMatrices")
            ->read(parallel ? "true" : "false");
        simulation::node::initRoot(root.get());
        scene.move(1);
        computeForces(root.get(), mparams);
        return std::make_pair(root, asLinearSystem(scene.linearSystem));
    };

    // The two scenes are assembled the same number of times: the first assembly differs from the
    // next ones in the order of the additions (e.g. the mapped masses are projected only once)
    const auto [sequentialRoot, sequentialSystem] = createScene("sequential", false);
    const auto [parallelRoot, parallelSystem] = createScene("parallel", true);
    for (unsigned int i = 0; i < 50; ++i)
    {
        sequentialSystem->buildSystemMatrix(&mparams);
        parallelSystem->buildSystemMatrix(&mparams);
        ASSERT_TRUE(sameMatrices(*parallelSystem->getSystemBaseMatrix(),
                                 *sequentialSystem->getSystemBaseMatrix(), 0_sreal))
            << "assembly " << i;
    }
    simulation::node::unload(sequentialRoot);
    simulation::node::unload(parallelRoot);
}

INSTANTIATE_TEST_SUITE_P(LinearSystem, ParallelAssembly, ::testing::ValuesIn(allLinearSystems()),
                         systemName);

}  // namespace sofa
