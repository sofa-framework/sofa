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

class AssemblyOverSteps : public sofa::testing::BaseTest,
                          public ::testing::WithParamInterface<SystemParameters>
{
};

/// The scene is assembled at several steps, with the DoFs moving between the steps. The values of
/// the matrix change, but not its sparsity pattern: the systems relying on a constant sparsity
/// pattern record it at the first assembly, and only replay it afterwards.
/// At each step, the assembled matrix must match the matrix-free product.
TEST_P(AssemblyOverSteps, matchesMatrixFreeProductAtEachStep)
{
    const auto plugins = loadAssemblyTestPlugins();
    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const MechanicalScene scene(root.get(), GetParam());
    simulation::node::initRoot(root.get());

    auto* system = asLinearSystem(scene.linearSystem);
    ASSERT_NE(system, nullptr);

    static constexpr Factors factors{2_sreal, 0.5_sreal, -0.25_sreal};
    const auto mparams = makeMechanicalParams(factors);

    sofa::type::vector<SReal> previousProduct;
    for (unsigned int step = 0; step < 5; ++step)
    {
        EXPECT_MSG_NOEMIT(Error, Warning);

        scene.move(step);
        computeForces(root.get(), mparams);
        system->buildSystemMatrix(&mparams);

        EXPECT_TRUE(matchesMatrixFreeProduct(root.get(), system, factors,
                                             MechanicalScene::hasProjectiveConstraints))
            << "at step " << step;

        // guard: the values of the matrix must change from one step to the next, otherwise
        // replaying a recorded assembly would not be tested
        const auto product =
            multiply(*system->getSystemBaseMatrix(),
                     sofa::type::vector<SReal>(system->getSystemBaseMatrix()->colSize(), 1_sreal));
        if (step > 0)
        {
            EXPECT_GT(relativeDifference(product, previousProduct), 1e-6_sreal)
                << "at step " << step;
        }
        previousProduct = product;
    }

    simulation::node::unload(root);
}

INSTANTIATE_TEST_SUITE_P(LinearSystem, AssemblyOverSteps, ::testing::ValuesIn(allLinearSystems()),
                         systemName);

}  // namespace sofa
