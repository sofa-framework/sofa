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

#include <sofa/component/visual/InteractiveCamera.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/testing/BaseTest.h>
#include <sofa/type/BoundingBox.h>

#include <algorithm>
#include <cmath>
#include <iterator>

namespace sofa
{

using component::visual::InteractiveCamera;
using core::visual::VisualParams;
using type::Vec3;

namespace
{
/// The corner of a cube centered on the origin, whose bounding sphere has a radius of 1
const Vec3 corner = Vec3(1, 1, 1).normalized();

/// A camera on the z axis, in a scene which has this bounding box. As in the viewers, init() is not called.
InteractiveCamera::SPtr createCamera(const SReal z, const Vec3& minBBox, const Vec3& maxBBox)
{
    auto camera = core::objectmodel::New<InteractiveCamera>();
    camera->setBoundingBox(minBBox, maxBBox);
    camera->setView(Vec3(0, 0, z), type::Quat<SReal>(0, 0, 0, 1));
    return camera;
}

void expectValidPlanes(InteractiveCamera& camera)
{
    EXPECT_GT(camera.getZNear(), 0.);
    EXPECT_GT(camera.getZFar(), camera.getZNear());

    double projection[16];
    camera.getProjectionMatrix(projection);
    EXPECT_TRUE(std::all_of(std::begin(projection), std::end(projection), [](const double v) { return std::isfinite(v); }));
}
}

TEST(BaseCamera_test, planesEncloseTheScene)
{
    // In the scene, on its border, at the default distance of the viewers, and further
    for (const SReal distance : { 0., 0.5, 1., 3., 20. })
    {
        SCOPED_TRACE(distance);
        const auto camera = createCamera(distance, -corner, corner);
        expectValidPlanes(*camera);
        EXPECT_LT(camera->getZNear(), std::max(distance - 1., 0.01));
        EXPECT_GT(camera->getZFar(), distance + 1.);

        // The precision of the depth buffer depends on this ratio
        EXPECT_LE(camera->getZFar() / camera->getZNear(), 1000. * (1. + 1e-10));
    }
}

TEST(BaseCamera_test, largeSceneDoesNotHideCloseObjects)
{
    // A floor of 10 meters: what is 2 centimeters away from the camera is still visible
    const auto camera = createCamera(1., Vec3(-5, 0, -5), Vec3(5, 1, 5));
    EXPECT_LT(camera->getZNear(), 0.02);
}

TEST(BaseCamera_test, nodeFlyingAwayDoesNotHideTheScene)
{
    // The front of the scene is at a distance of 2, one node of it is 100 away
    const auto camera = createCamera(3., -corner, Vec3(100, corner.y(), corner.z()));
    EXPECT_LT(camera->getZNear(), 2.);
}

TEST(BaseCamera_test, emptySceneKeepsThePlanes)
{
    const type::BoundingBox empty;
    ASSERT_FALSE(empty.isValid());

    const auto camera = createCamera(1., empty.minBBox(), empty.maxBBox());
    expectValidPlanes(*camera);

    camera->setBoundingBox(-corner, corner);
    const double zNear = camera->getZNear();
    const double zFar = camera->getZFar();

    camera->setBoundingBox(empty.minBBox(), empty.maxBBox());
    EXPECT_EQ(zNear, camera->getZNear());
    EXPECT_EQ(zFar, camera->getZFar());

    // A single point, at the position of the camera
    camera->setBoundingBox(camera->getPosition(), camera->getPosition());
    expectValidPlanes(*camera);
}

TEST(BaseCamera_test, planesGivenByTheUser)
{
    const auto camera = createCamera(3., -corner, corner);
    camera->d_computeZClip.setValue(false);
    camera->d_zNear.setValue(0.5);
    camera->d_zFar.setValue(7.);
    camera->setBoundingBox(-corner, corner);
    EXPECT_EQ(0.5, camera->getZNear());
    EXPECT_EQ(7., camera->getZFar());
}

TEST(BaseCamera_test, orthographicViewShowsTheWholeScene)
{
    // Far from the scene, on its border, and in it: a part of the scene is then behind the camera
    for (const SReal distance : { 20., 3., 1., 0.5 })
    {
        SCOPED_TRACE(distance);
        const auto camera = createCamera(distance, -corner, corner);
        camera->setCameraType(VisualParams::ORTHOGRAPHIC_TYPE);

        for (const Vec3& p : { -corner, corner })
        {
            // From 0 on the near plane, to 1 on the far plane
            const SReal depth = camera->worldToScreenPoint(p).z();
            EXPECT_GT(depth, 0.);
            EXPECT_LT(depth, 1.);
        }

        camera->setCameraType(VisualParams::PERSPECTIVE_TYPE);
        expectValidPlanes(*camera);
    }
}

struct BaseCameraMessages_test : public testing::BaseTest {};

TEST_F(BaseCameraMessages_test, nearPlaneBehindTheCamera)
{
    EXPECT_MSG_NOEMIT(Error);

    const auto camera = createCamera(3., -corner, corner);
    camera->d_computeZClip.setValue(false);
    camera->d_zNear.setValue(-2.);
    camera->d_zFar.setValue(7.);

    camera->setCameraType(VisualParams::ORTHOGRAPHIC_TYPE);
    EXPECT_EQ(-2., camera->getZNear());
    EXPECT_EQ(7., camera->getZFar());

    // It must be in front of the camera in perspective
    camera->setCameraType(VisualParams::PERSPECTIVE_TYPE);
    expectValidPlanes(*camera);
    EXPECT_EQ(7., camera->getZFar());
}

}
