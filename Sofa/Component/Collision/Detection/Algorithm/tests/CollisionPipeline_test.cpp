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
#include <vector>
using std::vector;

#include <string>
using std::string;

#include <sofa/core/fwd.h>
using sofa::core::execparams::defaultInstance;

#include<sofa/core/objectmodel/BaseComponent.h>
using sofa::core::objectmodel::BaseComponent ;

#include <sofa/component/collision/detection/algorithm/CollisionPipeline.h>
using sofa::component::collision::detection::algorithm::CollisionPipeline ;

#include <sofa/simulation/Node.h>
using sofa::simulation::Node ;

#include <sofa/simulation/common/SceneLoaderXML.h>
using sofa::simulation::SceneLoaderXML ;
using sofa::core::ExecParams ;

#include <sofa/helper/BackTrace.h>
using sofa::helper::BackTrace;

#include <sofa/testing/BaseSimulationTest.h>
using sofa::testing::BaseSimulationTest;

#include <sofa/simpleapi/SimpleApi.h>

#include <sofa/component/collision/geometry/RayCollisionModel.h>
using sofa::component::collision::geometry::RayCollisionModel;
#include <sofa/component/collision/response/contact/RayContact.h>

namespace CollisionPipeline_test
{

int initMessage(){
    /// Install the backtrace so that we have more information in case of test segfault.
    BackTrace::autodump() ;
    return 0;
}

int messageInited = initMessage();

class TestCollisionPipeline : public BaseSimulationTest {
public:
    Node::SPtr root;

    void checkCollisionPipelineWithNoAttributes();
    void checkCollisionPipelineWithMissingIntersection();
    void checkCollisionPipelineWithMissingBroadPhase();
    void checkCollisionPipelineWithMissingNarrowPhase();
    void checkCollisionPipelineWithMissingContactManager();
    void checkCollisionPipelineWithMissingCollisionModel();
    int checkCollisionPipelineWithMonkeyValueForDepth(int value);

    /// Load a pipeline and a triangle, then add a ray pointing at the triangle after the scene init
    RayCollisionModel* loadSceneAndAddRayAfterInit();
    sofa::core::collision::Pipeline* getPipeline();

    void doSetUp() override
    {
        this->loadPlugins({
            Sofa.Component.StateContainer,
            Sofa.Component.Collision.Geometry,
            Sofa.Component.Collision.Detection.Algorithm,
            Sofa.Component.Collision.Detection.Intersection,
            Sofa.Component.Collision.Response.Contact,
            Sofa.Component.Topology.Container.Constant
        });
    }

    void doTearDown() override
    {
        if (root)
            sofa::simulation::node::unload(root);
    }
};

void TestCollisionPipeline::checkCollisionPipelineWithNoAttributes()
{
    EXPECT_MSG_NOEMIT(Warning) ;
    EXPECT_MSG_NOEMIT(Error) ;

    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node 	name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline'/>                                         \n"
             "  <BruteForceBroadPhase/>                                                      \n"
             "  <BVHNarrowPhase/>                                                            \n"
             "  <CollisionResponse response='PenalityContactForceField'/>                    \n"
             "  <DiscreteIntersection name='interaction'/>                                   \n"
             "  <Node name='Model'/>                                                         \n"
             "      <MechanicalObject template='Vec3' name='Container' position='0 0 0'/>    \n"
             "      <SphereCollisionModel name='SphereModel'/>                               \n"
             "   </Node>                                                                     \n"
             "</Node>                                                                        \n" ;

    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    
    ASSERT_NE(root.get(), nullptr) ;
    root->init(sofa::core::execparams::defaultInstance()) ;

    sofa::core::objectmodel::BaseComponent* clp = root->getObject("pipeline") ;
    ASSERT_NE(clp, nullptr) ;
}

void TestCollisionPipeline::checkCollisionPipelineWithMissingIntersection()
{
    EXPECT_MSG_EMIT(Warning) ;
    EXPECT_MSG_NOEMIT(Error) ;

    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node 	name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline'/>                                         \n"
             "  <BruteForceBroadPhase/>                                                      \n"
             "  <BVHNarrowPhase/>                                                            \n"
             "  <CollisionResponse response='PenalityContactForceField'/>                    \n"
             "  <Node name='Model'/>                                                         \n"
             "      <MechanicalObject template='Vec3' name='Container' position='0 0 0'/>    \n"
             "      <SphereCollisionModel name='SphereModel'/>                               \n"
             "   </Node>                                                                     \n"
             "</Node>                                                                        \n" ;

    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    ASSERT_NE(root.get(), nullptr) ;
    root->init(sofa::core::execparams::defaultInstance()) ;

    sofa::core::objectmodel::BaseComponent* clp = root->getObject("pipeline") ;
    ASSERT_NE(clp, nullptr) ;
}

void TestCollisionPipeline::checkCollisionPipelineWithMissingBroadPhase()
{
    EXPECT_MSG_EMIT(Warning) ;
    EXPECT_MSG_NOEMIT(Error) ;

    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node 	name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline'/>                                         \n"
             "  <BVHNarrowPhase/>                                                            \n"
             "  <CollisionResponse response='PenalityContactForceField'/>                    \n"
             "  <DiscreteIntersection name='interaction'/>                                   \n"
             "  <Node name='Model'/>                                                         \n"
             "      <MechanicalObject template='Vec3' name='Container' position='0 0 0'/>    \n"
             "      <SphereCollisionModel name='SphereModel'/>                               \n"
             "   </Node>                                                                     \n"
             "</Node>                                                                        \n" ;

    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    ASSERT_NE(root.get(), nullptr) ;
    root->init(sofa::core::execparams::defaultInstance()) ;

    sofa::core::objectmodel::BaseComponent* clp = root->getObject("pipeline") ;
    ASSERT_NE(clp, nullptr) ;
}
void TestCollisionPipeline::checkCollisionPipelineWithMissingNarrowPhase()
{
    EXPECT_MSG_EMIT(Warning) ;
    EXPECT_MSG_NOEMIT(Error) ;

    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node 	name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline'/>                                         \n"
             "  <BruteForceBroadPhase/>                                                      \n"
             "  <CollisionResponse response='PenalityContactForceField'/>                    \n"
             "  <DiscreteIntersection name='interaction'/>                                   \n"
             "  <Node name='Model'/>                                                         \n"
             "      <MechanicalObject template='Vec3' name='Container' position='0 0 0'/>    \n"
             "      <SphereCollisionModel name='SphereModel'/>                               \n"
             "   </Node>                                                                     \n"
             "</Node>                                                                        \n" ;
    
    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    ASSERT_NE(root.get(), nullptr) ;
    root->init(sofa::core::execparams::defaultInstance()) ;

    sofa::core::objectmodel::BaseComponent* clp = root->getObject("pipeline") ;
    ASSERT_NE(clp, nullptr) ;
}
void TestCollisionPipeline::checkCollisionPipelineWithMissingContactManager()
{
    EXPECT_MSG_EMIT(Warning) ;
    EXPECT_MSG_NOEMIT(Error) ;

    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node 	name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline'/>                                           \n"
             "  <BruteForceBroadPhase/>                                                      \n"
             "  <BVHNarrowPhase/>                                                            \n"
             "  <DiscreteIntersection name='interaction'/>                                   \n"
             "  <Node name='Model'/>                                                         \n"
             "      <MechanicalObject template='Vec3' name='Container' position='0 0 0'/>    \n"
             "      <SphereCollisionModel name='SphereModel'/>                               \n"
             "   </Node>                                                                     \n"
             "</Node>                                                                        \n" ;

    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    ASSERT_NE(root.get(), nullptr) ;
    root->init(sofa::core::execparams::defaultInstance()) ;

    BaseComponent* clp = root->getObject("pipeline") ;
    ASSERT_NE(clp, nullptr) ;

}

void TestCollisionPipeline::checkCollisionPipelineWithMissingCollisionModel()
{
    EXPECT_MSG_EMIT(Warning) ;
    EXPECT_MSG_NOEMIT(Error) ;

    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node     name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline'/>                                         \n"
             "  <BruteForceBroadPhase/>                                                      \n"
             "  <BVHNarrowPhase/>                                                            \n"
             "  <CollisionResponse response='PenalityContactForceField'/>                    \n"
             "  <DiscreteIntersection name='interaction'/>                                   \n"
             "</Node>                                                                        \n" ;

    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    ASSERT_NE(root.get(), nullptr) ;
    root->init(sofa::core::execparams::defaultInstance()) ;

    sofa::core::objectmodel::BaseComponent* clp = root->getObject("pipeline") ;
    ASSERT_NE(clp, nullptr) ;

}

int TestCollisionPipeline::checkCollisionPipelineWithMonkeyValueForDepth(int dvalue)
{
    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node 	name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline' depth='"<< dvalue <<"'/>                  \n"
             "  <BruteForceBroadPhase/>                                                      \n"
             "  <BVHNarrowPhase/>                                                            \n"
             "  <CollisionResponse response='PenalityContactForceField'/>                    \n"
             "  <DiscreteIntersection name='interaction'/>                                   \n"
             "  <Node name='Model'/>                                                         \n"
             "      <MechanicalObject template='Vec3' name='Container' position='0 0 0'/>    \n"
             "      <SphereCollisionModel name='SphereModel'/>                               \n"
             "   </Node>                                                                     \n"
             "</Node>                                                                        \n" ;

    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    //EXPECT_NE( (root.get()), nullptr) ;
    root->init(sofa::core::execparams::defaultInstance()) ;

    const CollisionPipeline* clp = dynamic_cast<CollisionPipeline*>(root->getObject("pipeline")) ;
    //ASSERT_NE( (clp), nullptr) ;

    const int rv = clp->d_depth.getValue() ;

    return rv;
}

RayCollisionModel* TestCollisionPipeline::loadSceneAndAddRayAfterInit()
{
    std::stringstream scene ;
    scene << "<?xml version='1.0'?>                                                          \n"
             "<Node     name='Root' gravity='0 -9.81 0' time='0' animate='0' >               \n"
             "  <CollisionPipeline name='pipeline'/>                                         \n"
             "  <BruteForceBroadPhase/>                                                      \n"
             "  <BVHNarrowPhase/>                                                            \n"
             "  <CollisionResponse response='PenalityContactForceField'/>                    \n"
             "  <DiscreteIntersection name='interaction'/>                                   \n"
             "  <Node name='Triangle'>                                                       \n"
             "      <MechanicalObject template='Vec3' position='0 0 0  1 0 0  0 1 0'/>       \n"
             "      <MeshTopology triangles='0 1 2'/>                                        \n"
             "      <TriangleCollisionModel name='TriangleModel'/>                           \n"
             "  </Node>                                                                      \n"
             "</Node>                                                                        \n" ;

    root = SceneLoaderXML::loadFromMemory ("testscene", scene.str().c_str());
    if (!root)
        return nullptr;
    root->init(sofa::core::execparams::defaultInstance()) ;

    // Same situation as the GUI mouse ray: a collision model added once the scene is initialized
    const Node::SPtr mouseNode = root->createChild("Mouse");
    sofa::simpleapi::createObject(mouseNode, "MechanicalObject", {{"template", "Vec3"}, {"position", "0.25 0.25 1"}});
    sofa::simpleapi::createObject(mouseNode, "RayCollisionModel", {{"name", "Ray"}, {"defaultLength", "10"}});
    mouseNode->init(sofa::core::execparams::defaultInstance());

    RayCollisionModel* ray = dynamic_cast<RayCollisionModel*>(mouseNode->getObject("Ray"));
    if (ray)
        ray->getRay(0).setDirection({0, 0, -1});
    return ray;
}

sofa::core::collision::Pipeline* TestCollisionPipeline::getPipeline()
{
    return dynamic_cast<sofa::core::collision::Pipeline*>(root->getObject("pipeline"));
}

TEST_F(TestCollisionPipeline, collisionModelAddedAfterInitIsIgnoredUntilRegistered)
{
    EXPECT_MSG_NOEMIT(Error) ;

    RayCollisionModel* ray = loadSceneAndAddRayAfterInit();
    ASSERT_NE(ray, nullptr);
    sofa::core::collision::Pipeline* pipeline = getPipeline();
    ASSERT_NE(pipeline, nullptr);

    pipeline->computeCollisions();
    EXPECT_TRUE(ray->getContacts().empty());
}

TEST_F(TestCollisionPipeline, addCollisionModelAfterInit)
{
    EXPECT_MSG_NOEMIT(Error) ;

    RayCollisionModel* ray = loadSceneAndAddRayAfterInit();
    ASSERT_NE(ray, nullptr);
    sofa::core::collision::Pipeline* pipeline = getPipeline();
    ASSERT_NE(pipeline, nullptr);

    pipeline->addCollisionModel(ray);
    pipeline->addCollisionModel(ray); // registering twice must not duplicate the model
    pipeline->computeCollisions();
    ASSERT_EQ(ray->getContacts().size(), 1u);
    EXPECT_EQ((*ray->getContacts().begin())->getDetectionOutputs().size(), 1u);
}

TEST_F(TestCollisionPipeline, removeCollisionModel)
{
    EXPECT_MSG_NOEMIT(Error) ;

    RayCollisionModel* ray = loadSceneAndAddRayAfterInit();
    ASSERT_NE(ray, nullptr);
    sofa::core::collision::Pipeline* pipeline = getPipeline();
    ASSERT_NE(pipeline, nullptr);

    pipeline->addCollisionModel(ray);
    pipeline->computeCollisions();
    ASSERT_EQ(ray->getContacts().size(), 1u);

    pipeline->removeCollisionModel(ray);
    pipeline->computeCollisions();
    EXPECT_TRUE(ray->getContacts().empty());
}

TEST_F(TestCollisionPipeline, checkCollisionPipelineWithNoAttributes)
{
    this->checkCollisionPipelineWithNoAttributes();
}

TEST_F(TestCollisionPipeline, checkCollisionPipelineWithMissingIntersection)
{
    this->checkCollisionPipelineWithMissingIntersection();
}

TEST_F(TestCollisionPipeline, checkCollisionPipelineWithMissingBroadPhase)
{
    this->checkCollisionPipelineWithMissingBroadPhase();
}

TEST_F(TestCollisionPipeline, checkCollisionPipelineWithMissingNarrowPhase)
{
    this->checkCollisionPipelineWithMissingNarrowPhase();
}

TEST_F(TestCollisionPipeline, checkCollisionPipelineWithMissingContactManager)
{
    this->checkCollisionPipelineWithMissingContactManager();
}

TEST_F(TestCollisionPipeline, checkCollisionPipelineWithMissingCollisionModel)
{
    this->checkCollisionPipelineWithMissingCollisionModel();
}


TEST_F(TestCollisionPipeline, checkCollisionPipelineWithMonkeyValueForDepth_OpenIssue)
{
    const std::vector<std::pair<int, bool>> testvalues = {
        {-1, false},
        { 0, true},
        { 2, true},
        {10, true},
        {1000, true}
    };

    for(const auto& [depthValue, validValue] : testvalues)
    {
        EXPECT_MSG_NOEMIT(Error) ;

        if (validValue)
        {
            EXPECT_MSG_NOEMIT(Warning) ;

            // Check the returned value.
            if(this->checkCollisionPipelineWithMonkeyValueForDepth(depthValue) != depthValue)
            {
                ADD_FAILURE() << "User provided depth parameter value '" << depthValue << "' has been un-expectedly overridden." ;
            }
        }
        else
        {
            EXPECT_MSG_EMIT(Warning) ;

            // Check the default value.
            if(this->checkCollisionPipelineWithMonkeyValueForDepth(depthValue) != CollisionPipeline::defaultDepthValue)
            {
                ADD_FAILURE() << "User provided invalid depth parameter value '" << depthValue << "' and has not been replaced with the default value = " << CollisionPipeline::defaultDepthValue;
            }
        }
    }
}

} // CollisionPipeline_test
