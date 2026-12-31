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
#include <sofa/component/solidmechanics/spring/FastTriangularBendingSprings.h>

#include <sofa/component/solidmechanics/testing/ForceFieldTestCreation.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyModifier.h>

#include <gtest/gtest.h>
#include <cmath>
#include <sstream>

#include <sofa/defaulttype/VecTypes.h>


namespace sofa::component::solidmechanics::spring
{

using FastTriangularBS = sofa::component::solidmechanics::spring::FastTriangularBendingSprings<defaulttype::Vec3Types>;

class FastTriangularBendingSpringsTest : public FastTriangularBS
{
public:
    using EdgeSpring = FastTriangularBS::EdgeSpring;
};

TEST(FastTriangularBendingSpringsTest, EdgePressureStreamOperators)
{

    FastTriangularBendingSpringsTest::EdgeSpring initialInfo;

    for (int i = 0; i < 4; ++i)
        initialInfo.vid[i] = i;

    for (int i = 0; i < 4; ++i)
        initialInfo.alpha[i] = i;
    initialInfo.lambda = 1;
    initialInfo.is_activated = true;
    initialInfo.is_initialized = true;

    std::stringstream buffer;
    buffer << initialInfo;

    FastTriangularBendingSpringsTest::EdgeSpring loadedInfo;
    buffer >> loadedInfo;

    EXPECT_EQ(initialInfo.vid, loadedInfo.vid);
    EXPECT_EQ(initialInfo.alpha, loadedInfo.alpha);
    EXPECT_EQ(initialInfo.lambda, loadedInfo.lambda);
    EXPECT_EQ(initialInfo.is_activated, loadedInfo.is_activated);
    EXPECT_EQ(initialInfo.is_initialized, loadedInfo.is_initialized);

}

/**
 * Two triangles share the edge 0-1 and lie in the same plane at rest: a single spring links the four vertices.
 * For these triangles, the weights of Volino's paper are -3/4, -1/4, 3/4 and 1/4 for the vertices 0 to 3.
 */
struct FastTriangularBendingSprings_test : public ForceField_test<FastTriangularBS>
{
    topology::container::dynamic::TriangleSetTopologyModifier::SPtr modifier;

    FastTriangularBendingSprings_test()
    {
        // The springs are created from the topology in the init of the force field, so it has to be initialized first
        const auto triangles = core::objectmodel::New<topology::container::dynamic::TriangleSetTopologyContainer>();
        triangles->addTriangle(0, 1, 2);
        triangles->addTriangle(1, 0, 3);
        node->addObject(triangles, core::objectmodel::TypeOfInsertion::AtBegin);
        modifier = modeling::addNew<topology::container::dynamic::TriangleSetTopologyModifier>(node);

        force->d_bendingStiffness.setValue(27. / 8.); // so that the stiffness of the spring is 1

        setupState({ Coord(0, 0, 0), Coord(1, 0, 0), Coord(0.25, 1, 0), Coord(0.25, -3, 0) }, VecDeriv(4));
        simulation::node::initRoot(node.get());

        // The force is linear in the positions, so finite differences are exact whatever the displacement. This one is
        // large enough for a wrong stiffness to stand out from the rounding errors.
        deltaRange = { 1, 1 / std::sqrt(epsilon()) };
    }

    /// Lift the vertex 2 to fold the triangles, then check the force, its energy and its derivatives
    void checkFolded(const VecDeriv& expectedForce)
    {
        run_test({ Coord(0, 0, 0), Coord(1, 0, 0), Coord(0.25, 1, 1), Coord(0.25, -3, 0) }, VecDeriv(4), expectedForce, false);
    }
};

TEST_F(FastTriangularBendingSprings_test, forceAndDerivatives)
{
    checkFolded({ Deriv(0, 0, 9. / 16.), Deriv(0, 0, 3. / 16.), Deriv(0, 0, -9. / 16.), Deriv(0, 0, -3. / 16.) });
}

TEST_F(FastTriangularBendingSprings_test, removedTriangle)
{
    modifier->removeTriangles({ 1 }, true, false);
    checkFolded(VecDeriv(4)); // a single triangle does not bend
}

}
