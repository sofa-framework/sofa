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
#include <sofa/component/diffusion/DiffusionFEMForceField.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/component/topology/container/constant/MeshTopology.h>
#include <sofa/simulation/Node.h>
#include <sofa/testing/BaseSimulationTest.h>

namespace sofa
{

using sofa::defaulttype::Vec1Types;
using sofa::defaulttype::Vec3Types;

struct DiffusionFEMForceField_test : public sofa::testing::BaseSimulationTest
{
    using ForceField = sofa::component::diffusion::DiffusionFEMForceField<Vec1Types, Vec3Types, sofa::geometry::Tetrahedron>;
};

/// Without any diffusion coefficient provided, the quantity diffuses with a coefficient of 1.
TEST_F(DiffusionFEMForceField_test, defaultDiffusionCoefficient)
{
    using sofa::core::objectmodel::New;

    const auto root = sofa::simulation::getSimulation()->createNewGraph("root");

    const auto geometryNode = root->createChild("geometry");
    const auto spatialState = New<sofa::component::statecontainer::MechanicalObject<Vec3Types>>();
    geometryNode->addObject(spatialState);
    spatialState->resize(4);
    spatialState->writeOnlyRestPositions().wref() =
        sofa::VecCoord_t<Vec3Types>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    const auto fieldNode = root->createChild("field");
    const auto topology = New<sofa::component::topology::container::constant::MeshTopology>();
    topology->addTetra(0, 1, 2, 3);
    fieldNode->addObject(topology);
    const auto field = New<sofa::component::statecontainer::MechanicalObject<Vec1Types>>();
    field->resize(4);
    fieldNode->addObject(field);
    const auto diffusion = New<ForceField>();
    diffusion->l_spatialState.set(spatialState.get());
    fieldNode->addObject(diffusion);

    sofa::simulation::node::initRoot(root.get());
    ASSERT_FALSE(diffusion->isComponentStateInvalid());

    const auto& coefficients = diffusion->d_elementDiffusionCoefficient.getValue();
    ASSERT_EQ(coefficients.size(), 1);
    EXPECT_EQ(coefficients[0], ForceField::defaultDiffusionCoefficient);

    // volume = 1/6 and the gradient of the first shape function is (-1, -1, -1)
    const auto& elementStiffness = diffusion->d_elementHessian.getValue();
    ASSERT_EQ(elementStiffness.size(), 1);
    EXPECT_NEAR(elementStiffness[0](0, 0), 0.5, 1e-10);
}

}
