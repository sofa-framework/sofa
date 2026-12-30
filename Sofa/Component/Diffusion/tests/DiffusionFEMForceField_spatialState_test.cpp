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

using sofa::defaulttype::Vec3Types;

/// The diffused quantity has the same type as the positions, so both states match the type of the spatial state.
struct DiffusionFEMForceFieldSpatialState_test : public sofa::testing::BaseSimulationTest
{
    using ForceField = sofa::component::diffusion::DiffusionFEMForceField<Vec3Types, Vec3Types, sofa::geometry::Tetrahedron>;
    using State = sofa::component::statecontainer::MechanicalObject<Vec3Types>;

    sofa::simulation::Node::SPtr root;
    sofa::simulation::Node::SPtr fieldNode;
    State::SPtr field;
    ForceField::SPtr diffusion;

    void doSetUp() override
    {
        using sofa::core::objectmodel::New;

        root = sofa::simulation::getSimulation()->createNewGraph("root");
        fieldNode = root->createChild("field");

        const auto topology = New<sofa::component::topology::container::constant::MeshTopology>();
        topology->addTetra(0, 1, 2, 3);
        fieldNode->addObject(topology);

        field = createState(fieldNode);

        diffusion = New<ForceField>();
        diffusion->d_elementDiffusionCoefficient.setValue({1});
        fieldNode->addObject(diffusion);
    }

    static State::SPtr createState(const sofa::simulation::Node::SPtr& node)
    {
        const auto state = sofa::core::objectmodel::New<State>();
        node->addObject(state);
        state->resize(4);
        state->writeOnlyRestPositions().wref() = sofa::VecCoord_t<Vec3Types>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        return state;
    }
};

TEST_F(DiffusionFEMForceFieldSpatialState_test, stateFoundInParentNode)
{
    const auto spatialState = createState(root);
    sofa::simulation::node::initRoot(root.get());

    EXPECT_FALSE(diffusion->isComponentStateInvalid());
    EXPECT_EQ(diffusion->l_spatialState.get(), spatialState.get());
}

TEST_F(DiffusionFEMForceFieldSpatialState_test, errorIfOnlyTheDiffusedField)
{
    {
        EXPECT_MSG_EMIT(Error);
        sofa::simulation::node::initRoot(root.get());
    }
    EXPECT_TRUE(diffusion->isComponentStateInvalid());
}

/// The diffused field can be the spatial state, if it is explicitly requested.
TEST_F(DiffusionFEMForceFieldSpatialState_test, explicitLinkToTheDiffusedField)
{
    diffusion->l_spatialState.set(field.get());
    sofa::simulation::node::initRoot(root.get());

    EXPECT_FALSE(diffusion->isComponentStateInvalid());
    EXPECT_EQ(diffusion->l_spatialState.get(), field.get());
}

}
