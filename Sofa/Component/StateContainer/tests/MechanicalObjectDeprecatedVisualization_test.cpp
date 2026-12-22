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
#include <sofa/testing/BaseSimulationTest.h>
#include <sofa/simulation/common/SceneLoaderXML.h>
#include <sofa/simulation/Node.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/core/visual/VisualModel.h>

namespace sofa
{

namespace
{

struct MechanicalObjectDeprecatedVisualization_test : public testing::BaseSimulationTest
{
    void doSetUp() override
    {
        simpleapi::importPlugin("Sofa.Component.StateContainer");
        simpleapi::importPlugin("Sofa.Component.Visual");
    }

    static simulation::Node::SPtr loadScene(const std::string& mechanicalObject)
    {
        const std::string scene =
            "<?xml version='1.0'?>"
            "<Node name='root'>"
            "    <Node name='child'>"
            + mechanicalObject +
            "    </Node>"
            "</Node>";

        return simulation::SceneLoaderXML::loadFromMemory("testscene", scene.c_str());
    }

    static std::vector<core::visual::VisualModel*> getVisualModels(simulation::Node* node, const std::string& className)
    {
        std::vector<core::visual::VisualModel*> all;
        node->getTreeObjects<core::visual::VisualModel>(&all);

        std::vector<core::visual::VisualModel*> result;
        for (auto* visualModel : all)
        {
            if (visualModel->getClassName() == className)
            {
                result.push_back(visualModel);
            }
        }
        return result;
    }
};

TEST_F(MechanicalObjectDeprecatedVisualization_test, noDeprecatedData)
{
    EXPECT_MSG_NOEMIT(Deprecated);
    EXPECT_MSG_NOEMIT(Warning, Error);

    const auto root = loadScene("<MechanicalObject name='dofs' position='0 0 0  1 0 0'/>");
    ASSERT_NE(root, nullptr);

    EXPECT_TRUE(getVisualModels(root.get(), "VisualPointCloud").empty());
    EXPECT_TRUE(getVisualModels(root.get(), "VisualVectorField").empty());
}

TEST_F(MechanicalObjectDeprecatedVisualization_test, showObjectCreatesVisualPointCloud)
{
    EXPECT_MSG_EMIT(Deprecated);
    EXPECT_MSG_NOEMIT(Warning, Error);

    const auto root = loadScene("<MechanicalObject name='dofs' position='0 0 0  1 0 0' showObject='1' showObjectScale='0.5' drawMode='1' showColor='1 0 0 1'/>");
    ASSERT_NE(root, nullptr);

    const auto pointClouds = getVisualModels(root.get(), "VisualPointCloud");
    ASSERT_EQ(pointClouds.size(), 1);
    EXPECT_TRUE(getVisualModels(root.get(), "VisualVectorField").empty());

    const auto* pointCloud = pointClouds.front();
    EXPECT_EQ(pointCloud->getTemplateName(), "Vec3d");
    EXPECT_EQ(pointCloud->findData("drawMode")->getValueString(), "Sphere");
    EXPECT_EQ(pointCloud->findData("sphereRadius")->getValueString(), "0.5");
    EXPECT_EQ(pointCloud->findData("color")->getValueString(), "1 0 0 1");

    auto* position = pointCloud->findData("position");
    ASSERT_NE(position->getParent(), nullptr);
    EXPECT_EQ(position->getParent()->getName(), "position");
    EXPECT_EQ(position->getParent()->getOwner()->getName(), "dofs");
    EXPECT_EQ(position->getValueString(), "0 0 0 1 0 0");
}

TEST_F(MechanicalObjectDeprecatedVisualization_test, rigidShowObjectCreatesFrames)
{
    EXPECT_MSG_EMIT(Deprecated);
    EXPECT_MSG_NOEMIT(Warning, Error);

    const auto root = loadScene("<MechanicalObject name='dofs' template='Rigid3' position='0 0 0 0 0 0 1' showObject='1' showObjectScale='2'/>");
    ASSERT_NE(root, nullptr);

    const auto pointClouds = getVisualModels(root.get(), "VisualPointCloud");
    ASSERT_EQ(pointClouds.size(), 1);
    EXPECT_EQ(pointClouds.front()->getTemplateName(), "Rigid3d");
    EXPECT_EQ(pointClouds.front()->findData("drawMode")->getValueString(), "Frame");
    EXPECT_EQ(pointClouds.front()->findData("pointSize")->getValueString(), "2");
}

TEST_F(MechanicalObjectDeprecatedVisualization_test, showVectorsCreatesVisualVectorField)
{
    EXPECT_MSG_EMIT(Deprecated);
    EXPECT_MSG_NOEMIT(Warning, Error);

    const auto root = loadScene("<MechanicalObject name='dofs' position='0 0 0' velocity='1 2 3' showVectors='1' showVectorsScale='0.1' drawMode='2'/>");
    ASSERT_NE(root, nullptr);

    EXPECT_TRUE(getVisualModels(root.get(), "VisualPointCloud").empty());
    const auto vectorFields = getVisualModels(root.get(), "VisualVectorField");
    ASSERT_EQ(vectorFields.size(), 1);

    const auto* vectorField = vectorFields.front();
    EXPECT_EQ(vectorField->findData("drawMode")->getValueString(), "Arrow");
    EXPECT_EQ(vectorField->findData("vectorScale")->getValueString(), "0.1");

    auto* vector = vectorField->findData("vector");
    ASSERT_NE(vector->getParent(), nullptr);
    EXPECT_EQ(vector->getParent()->getName(), "velocity");
    EXPECT_EQ(vector->getValueString(), "1 2 3");
}

TEST_F(MechanicalObjectDeprecatedVisualization_test, deprecatedDataSetToFalse)
{
    EXPECT_MSG_EMIT(Deprecated);
    EXPECT_MSG_NOEMIT(Warning, Error);

    const auto root = loadScene("<MechanicalObject name='dofs' showObject='0' showVectors='0'/>");
    ASSERT_NE(root, nullptr);

    EXPECT_TRUE(getVisualModels(root.get(), "VisualPointCloud").empty());
    EXPECT_TRUE(getVisualModels(root.get(), "VisualVectorField").empty());
}

}

}
