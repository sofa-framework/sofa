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

#include <sofa/component/topology/testing/fake_TopologyScene.h>
#include <sofa/testing/BaseTest.h>
#include <sofa/helper/system/FileRepository.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/type/vector.h>
#include <sofa/component/topology/container/dynamic/TriangleSubdividers.h>
#include <sofa/testing/TestMessageHandler.h>
#include <map>
#include <set>

using namespace sofa::component::topology::container::dynamic;
using namespace sofa::testing;

using Triangle = sofa::core::topology::BaseMeshTopology::Triangle;
using TriangleID = sofa::core::topology::BaseMeshTopology::TriangleID;

class TriangleSubdividers_test : public BaseTest
{
public:
    /// Internal structure to store Triangle information for the tests (Ids, 3 vertices indices and their coordinates)
    struct triangleData
    {
        TriangleID triId = sofa::InvalidID;
        Triangle tri = Triangle(sofa::InvalidID, sofa::InvalidID, sofa::InvalidID);
        
        sofa::type::fixed_array<sofa::type::Vec3, 3> triCoords;
    };

    /// Will create 3 triangles as the current topology with one square triangle, one equilateral triangle and one triangle nearly flat
    int createTopology();

    /// Will test the creation of 1 point in middle of each triangle. The ouptut should be 3 triangles each time.
    bool testSubdivider_1Node_baryCenter();

    /// Will test the creation of 1 point in middle of the first edge of the triangle. The ouptut should be 2 triangles each time.
    bool testSubdivider_1Edge_baryCenter();

    /// Will test the creation of 2 points in middle of the first 2 edges of the triangle. The ouptut should be 3 triangles each time.
    bool testSubdivider_2Edge_baryCenter();
    
    /// Will test the creation of 3 points in middle of the 3 edges of the triangle. The ouptut should be 4 triangles each time.
    bool testSubdivider_3Edge_baryCenter();
    
    /// Will test the creation of 2 points, one in middle of the first edge of the triangle and one in middle of the triangle. The ouptut should be 4 triangles each time.
    bool testSubdivider_2Node_baryCenter();

    std::vector <triangleData> m_triToTest;

    bool checkTriangleToAdd(TriangleToAdd* refTri, TriangleToAdd* testTri);

};

/***
* Will create 3 triangles as the current topology with one square triangle, one equilateral triangle and one triangle nearly flat
*/
int TriangleSubdividers_test::createTopology()
{
    int nbrP = 0;
    triangleData squareTri;
    squareTri.triId = 0;
    squareTri.tri = { 0, 1, 2 };
    squareTri.triCoords[0] = { 0.0, 0.0, 0.0 };
    squareTri.triCoords[1] = { 1.0, 1.0, 0.0 };
    squareTri.triCoords[2] = { 0.0, 0.0, sqrt(2) };
    nbrP += 3;

    triangleData equiTri;
    equiTri.triId = 1;
    equiTri.tri = { 0, 3, 4 };
    equiTri.triCoords[0] = { 0.0, 0.0, 0.0 };
    equiTri.triCoords[1] = { sqrt(2) / 2._sreal, sqrt(2) / 2._sreal, 0.0 };
    equiTri.triCoords[2] = { sqrt(2) / 4._sreal, sqrt(2) / 4._sreal, sqrt(0.75_sreal)};
    nbrP += 2;

    triangleData flatTri;
    flatTri.triId = 2;
    flatTri.tri = { 0, 5, 6 };
    flatTri.triCoords[0] = { 0.0, 0.0, 0.0 };
    flatTri.triCoords[1] = { 10.0, 10.0, 0.0 };
    flatTri.triCoords[2] = { 0.0, 0.0, 1.0 };
    nbrP += 2;

    m_triToTest.emplace_back(squareTri);
    m_triToTest.emplace_back(equiTri);
    m_triToTest.emplace_back(flatTri);

    return nbrP;
}

bool TriangleSubdividers_test::checkTriangleToAdd(TriangleToAdd* refTri, TriangleToAdd* testTri)
{
    // Check triangle indices
    EXPECT_EQ(refTri->m_uniqueID, testTri->m_uniqueID);
    EXPECT_EQ(refTri->m_triangle[0], testTri->m_triangle[0]);
    EXPECT_EQ(refTri->m_triangle[1], testTri->m_triangle[1]);
    EXPECT_EQ(refTri->m_triangle[2], testTri->m_triangle[2]);

    // check ancestors
    EXPECT_EQ(refTri->m_ancestors[0], testTri->m_ancestors[0]); // check ancestors and barycoefs
    EXPECT_FLOAT_EQ(refTri->m_coefs[0], testTri->m_coefs[0]);

    // check tri coordinates
    for (int vid = 0; vid < 3; vid++)
    {
        EXPECT_FLOAT_EQ(refTri->m_triCoords[vid][0], testTri->m_triCoords[vid][0]);
        EXPECT_FLOAT_EQ(refTri->m_triCoords[vid][1], testTri->m_triCoords[vid][1]);
        EXPECT_FLOAT_EQ(refTri->m_triCoords[vid][2], testTri->m_triCoords[vid][2]);
    }

    return true;
}

/// Will test the creation of 1 point in middle of each triangle. The ouptut should be 3 triangles each time.
bool TriangleSubdividers_test::testSubdivider_1Node_baryCenter()
{
    const int nbrP = createTopology();

    // Test barycenter point for each specific triangle
    for (unsigned int i = 0; i < m_triToTest.size(); i++)
    {
        // Create specific subdivider for 1 Node inside a triangle
        std::unique_ptr<TriangleSubdivider> subdivider0 = std::make_unique<TriangleSubdivider>(m_triToTest[i].triId, m_triToTest[i].tri);
        sofa::type::vector<PointID> ancestors = { m_triToTest[i].tri[0], m_triToTest[i].tri[1], m_triToTest[i].tri[2] };

        // Define the point to be added as the barycenter of the triangle
        SReal tier = 1._sreal / 3._sreal;
        sofa::type::vector<SReal> coefs = { tier, tier, tier };
        sofa::type::Vec3 pG = m_triToTest[i].triCoords[0] * coefs[0] + m_triToTest[i].triCoords[1] * coefs[1] + m_triToTest[i].triCoords[2] * coefs[2];

        // Add new point to the triangle and compute the subdivision
        std::shared_ptr<PointToAdd> newPoint_0 = std::make_shared<PointToAdd>(nbrP, ancestors, coefs);
        subdivider0->addPoint(newPoint_0);
        subdivider0->subdivide(m_triToTest[i].triCoords);

        // Check the structure and position of the 3 triangles created by the subdivision
        auto trisToAdd = subdivider0->getTrianglesToAdd();
        EXPECT_EQ(trisToAdd.size(), 3);

        TriangleToAdd* triRef0 = new TriangleToAdd(1000000 * m_triToTest[i].triId, Triangle(m_triToTest[i].tri[0], m_triToTest[i].tri[1], nbrP), { m_triToTest[i].triId }, { tier });
        triRef0->m_triCoords = { m_triToTest[i].triCoords[0] , m_triToTest[i].triCoords[1] ,pG };
        checkTriangleToAdd(triRef0, trisToAdd[0]);
        delete triRef0;

        TriangleToAdd* triRef1 = new TriangleToAdd(1000000 * m_triToTest[i].triId + 1, Triangle(m_triToTest[i].tri[1], m_triToTest[i].tri[2], nbrP), { m_triToTest[i].triId }, { tier });
        triRef1->m_triCoords = { m_triToTest[i].triCoords[1] , m_triToTest[i].triCoords[2] , pG };
        checkTriangleToAdd(triRef1, trisToAdd[1]);
        delete triRef1;

        TriangleToAdd* triRef2 = new TriangleToAdd(1000000 * m_triToTest[i].triId + 2, Triangle(m_triToTest[i].tri[2], m_triToTest[i].tri[0], nbrP), { m_triToTest[i].triId }, { tier });
        triRef2->m_triCoords = { m_triToTest[i].triCoords[2] , m_triToTest[i].triCoords[0] , pG };
        checkTriangleToAdd(triRef2, trisToAdd[2]);
        delete triRef2;
    }
        
    return true;
}


/// Will test the creation of 1 point in middle of the first edge of the triangle. The ouptut should be 2 triangles each time.
bool TriangleSubdividers_test::testSubdivider_1Edge_baryCenter()
{
    const int nbrP = createTopology();

    // Test barycenter point for each specific triangle
    for (const triangleData& triToTest : m_triToTest)
    {
        // Create specific subdivider for 1 Node inside an edge of the triangle
        std::unique_ptr<TriangleSubdivider> subdivider0 = std::make_unique<TriangleSubdivider>(triToTest.triId, triToTest.tri);
        
        // Define the point to be added in middle of the first edge of a triangle
        sofa::type::vector<PointID> ancestors = { triToTest.tri[0], triToTest.tri[1]};
        sofa::type::vector<SReal> coefs = { 0.5_sreal, 0.5_sreal };
        
        sofa::type::Vec3 pG = triToTest.triCoords[0] * coefs[0] + triToTest.triCoords[1] * coefs[1];

        // Add new point to the triangle and compute the subdivision
        std::shared_ptr<PointToAdd> newPoint_0 = std::make_shared<PointToAdd>(nbrP, ancestors, coefs);
        subdivider0->addPoint(newPoint_0);
        subdivider0->subdivide(triToTest.triCoords);

        // Check the structure and position of the 3 triangles created by the subdivision
        auto trisToAdd = subdivider0->getTrianglesToAdd();
        EXPECT_EQ(trisToAdd.size(), 2);

        TriangleToAdd* triRef0 = new TriangleToAdd(1000000 * triToTest.triId, Triangle(triToTest.tri[0], nbrP, triToTest.tri[2]), { triToTest.triId }, { 0.5_sreal });
        triRef0->m_triCoords = { triToTest.triCoords[0] , pG, triToTest.triCoords[2] };
        checkTriangleToAdd(triRef0, trisToAdd[0]);
        delete triRef0;

        TriangleToAdd* triRef1 = new TriangleToAdd(1000000 * triToTest.triId + 1, Triangle(nbrP, triToTest.tri[1], triToTest.tri[2]), { triToTest.triId }, { 0.5_sreal });
        triRef1->m_triCoords = { pG, triToTest.triCoords[1] , triToTest.triCoords[2] };
        checkTriangleToAdd(triRef1, trisToAdd[1]);
        delete triRef1;
    }

    return true;
}


/// Will test the creation of 2 points in middle of the first 2 edges of the triangle. The ouptut should be 3 triangles each time.
bool TriangleSubdividers_test::testSubdivider_2Edge_baryCenter()
{
    const int nbrP = createTopology();
    sofa::type::fixed_array< bool, 3> directOriented = { true, false, true };

    // Test barycenter point for each specific triangle
    for (unsigned int i = 0; i < m_triToTest.size(); i++)
    {
        const triangleData& triToTest = m_triToTest[i];

        // Create specific subdivider for 1 Node inside an edge of the triangle
        std::unique_ptr<TriangleSubdivider> subdivider0 = std::make_unique<TriangleSubdivider>(triToTest.triId, triToTest.tri);

        // Define the points to be added in middle of the first 2 edges of a triangle
        sofa::type::vector<PointID> ancestors0 = { triToTest.tri[0], triToTest.tri[1] };
        sofa::type::vector<PointID> ancestors1 = { triToTest.tri[1], triToTest.tri[2] };
        sofa::type::vector<SReal> coefs = { 0.5_sreal, 0.5_sreal };

        sofa::type::Vec3 pG0 = triToTest.triCoords[0] * coefs[0] + triToTest.triCoords[1] * coefs[1];
        sofa::type::Vec3 pG1 = triToTest.triCoords[1] * coefs[0] + triToTest.triCoords[2] * coefs[1];

        // Add new points to the triangle and compute the subdivision
        std::shared_ptr<PointToAdd> newPoint_0 = std::make_shared<PointToAdd>(nbrP, ancestors0, coefs);
        std::shared_ptr<PointToAdd> newPoint_1 = std::make_shared<PointToAdd>(nbrP+1, ancestors1, coefs);
        subdivider0->addPoint(newPoint_0);
        subdivider0->addPoint(newPoint_1);
        subdivider0->subdivide(triToTest.triCoords);

        // Check the structure and position of the 3 triangles created by the subdivision
        auto trisToAdd = subdivider0->getTrianglesToAdd();
        EXPECT_EQ(trisToAdd.size(), 3);

        TriangleToAdd* triRef0;
        TriangleToAdd* triRef1;
        TriangleToAdd* triRef2;
        if (directOriented[i])
        {
            triRef0 = new TriangleToAdd(1000000 * triToTest.triId, Triangle(triToTest.tri[1], nbrP + 1, nbrP), { triToTest.triId }, { 0.25_sreal });
            triRef0->m_triCoords = { triToTest.triCoords[1], pG1, pG0 };

            triRef1 = new TriangleToAdd(1000000 * triToTest.triId + 1, Triangle(nbrP + 1, triToTest.tri[2], triToTest.tri[0]), { triToTest.triId }, { 0.5_sreal });
            triRef1->m_triCoords = { pG1, triToTest.triCoords[2], triToTest.triCoords[0] };

            triRef2 = new TriangleToAdd(1000000 * triToTest.triId + 2, Triangle(triToTest.tri[0], nbrP, nbrP + 1), { triToTest.triId }, { 0.25_sreal });
            triRef2->m_triCoords = { triToTest.triCoords[0], pG0, pG1 };
        }
        else
        {
            triRef0 = new TriangleToAdd(1000000 * triToTest.triId, Triangle(triToTest.tri[1], nbrP + 1, nbrP), { triToTest.triId }, { 0.25_sreal });
            triRef0->m_triCoords = { triToTest.triCoords[1] , pG1 ,pG0 };

            triRef1 = new TriangleToAdd(1000000 * triToTest.triId + 1, Triangle(nbrP + 1, triToTest.tri[2], nbrP), { triToTest.triId }, { 0.25_sreal });
            triRef1->m_triCoords = { pG1, triToTest.triCoords[2] , pG0 };

            triRef2 = new TriangleToAdd(1000000 * triToTest.triId + 2, Triangle(triToTest.tri[2], triToTest.tri[0], nbrP), { triToTest.triId }, { 0.5_sreal });
            triRef2->m_triCoords = { triToTest.triCoords[2], triToTest.triCoords[0], pG0 };
        }
        
        checkTriangleToAdd(triRef0, trisToAdd[0]);
        delete triRef0;
        
        checkTriangleToAdd(triRef1, trisToAdd[1]);
        delete triRef1;

        checkTriangleToAdd(triRef2, trisToAdd[2]);
        delete triRef2;
    }

    return true;
}


bool TriangleSubdividers_test::testSubdivider_3Edge_baryCenter()
{
    const int nbrP = createTopology();

    // Test barycenter point for each specific triangle
    for (const triangleData& triToTest : m_triToTest)
    {
        // Create specific subdivider for 1 Node inside each edge of the triangle
        std::unique_ptr<TriangleSubdivider> subdivider0 = std::make_unique<TriangleSubdivider>(triToTest.triId, triToTest.tri);
        sofa::type::fixed_array<sofa::type::Vec3, 3> pGs;
        for (unsigned int i = 0; i < 3; i++)
        {
            sofa::type::vector<SReal> coefs;
            sofa::type::vector<PointID> ancestors;

            ancestors.push_back(triToTest.tri[i]);
            coefs.push_back(0.5_sreal);
            ancestors.push_back(triToTest.tri[(i + 1) % 3]);
            coefs.push_back(0.5_sreal);

            std::shared_ptr<PointToAdd> PTA = std::make_shared<PointToAdd>(nbrP + i, ancestors, coefs);
            subdivider0->addPoint(PTA);
            pGs[i] = triToTest.triCoords[i] * coefs[0] + triToTest.triCoords[(i + 1) % 3] * coefs[1];
        }

        subdivider0->subdivide(triToTest.triCoords);

        // Check the structure and position of the 4 triangles created by the subdivision
        auto trisToAdd = subdivider0->getTrianglesToAdd();
        EXPECT_EQ(trisToAdd.size(), 4);

        TriangleToAdd* triRef0 = new TriangleToAdd(1000000 * triToTest.triId, Triangle(nbrP + 2, nbrP + 1, triToTest.tri[2]), { triToTest.triId }, { 0.25_sreal });
        triRef0->m_triCoords = { pGs[2], pGs[1], triToTest.triCoords[2] };
        checkTriangleToAdd(triRef0, trisToAdd[0]);
        delete triRef0;

        TriangleToAdd* triRef1 = new TriangleToAdd(1000000 * triToTest.triId + 1, Triangle(nbrP, nbrP + 2, triToTest.tri[0]), { triToTest.triId }, { 0.25_sreal });
        triRef1->m_triCoords = { pGs[0], pGs[2], triToTest.triCoords[0] };
        checkTriangleToAdd(triRef1, trisToAdd[1]);
        delete triRef1;

        TriangleToAdd* triRef2 = new TriangleToAdd(1000000 * triToTest.triId + 2, Triangle(nbrP + 1, nbrP, triToTest.tri[1]), { triToTest.triId }, { 0.25_sreal });
        triRef2->m_triCoords = { pGs[1], pGs[0], triToTest.triCoords[1] };
        checkTriangleToAdd(triRef2, trisToAdd[2]);
        delete triRef2;

        TriangleToAdd* triRef3 = new TriangleToAdd(1000000 * triToTest.triId + 3, Triangle(nbrP + 1, nbrP + 2, nbrP), { triToTest.triId }, { 0.25_sreal });
        triRef3->m_triCoords = { pGs[1], pGs[2], pGs[0] };
        checkTriangleToAdd(triRef3, trisToAdd[3]);
        delete triRef3;
    }

    return true;
}

bool TriangleSubdividers_test::testSubdivider_2Node_baryCenter()
{
    const int nbrP = createTopology();

    // Test barycenter point for each specific triangle
    for (const triangleData& triToTest : m_triToTest)
    {
        // Create specific subdivider for 1 Node inside niddle of triang and 1 node on first edge
        std::unique_ptr<TriangleSubdivider> subdivider0 = std::make_unique<TriangleSubdivider>(triToTest.triId, triToTest.tri);
        
        // Define the points to be added in middle of the triangle
        sofa::type::vector<PointID> ancestors0 = { triToTest.tri[0], triToTest.tri[1], triToTest.tri[2] };
        SReal tier = 1._sreal / 3._sreal;
        sofa::type::vector<SReal> coefs0 = { tier, tier, tier };

        // Define the points to be added in middle of the 1st edge of the triangle
        sofa::type::vector<PointID> ancestors1 = { triToTest.tri[0], triToTest.tri[1] };
        sofa::type::vector<SReal> coefs1 = { 0.5_sreal, 0.5_sreal };

        sofa::type::Vec3 pG0 = triToTest.triCoords[0] * coefs0[0] + triToTest.triCoords[1] * coefs0[1] + triToTest.triCoords[2] * coefs0[2];
        sofa::type::Vec3 pG1 = triToTest.triCoords[0] * coefs1[0] + triToTest.triCoords[1] * coefs1[1];

        // Add new points to the triangle and compute the subdivision
        std::shared_ptr<PointToAdd> newPoint_0 = std::make_shared<PointToAdd>(nbrP, ancestors0, coefs0);
        std::shared_ptr<PointToAdd> newPoint_1 = std::make_shared<PointToAdd>(nbrP + 1, ancestors1, coefs1);
        subdivider0->addPoint(newPoint_0);
        subdivider0->addPoint(newPoint_1);
        subdivider0->subdivide(triToTest.triCoords);

        // Check the structure and position of the 4 triangles created by the subdivision
        auto trisToAdd = subdivider0->getTrianglesToAdd();
        EXPECT_EQ(trisToAdd.size(), 4);

        TriangleToAdd* triRef0 = new TriangleToAdd(1000000 * triToTest.triId, Triangle(triToTest.tri[2], triToTest.tri[0], nbrP), { triToTest.triId }, { tier });
        triRef0->m_triCoords = { triToTest.triCoords[2], triToTest.triCoords[0], pG0 };
        checkTriangleToAdd(triRef0, trisToAdd[0]);
        delete triRef0;

        TriangleToAdd* triRef1 = new TriangleToAdd(1000000 * triToTest.triId + 1, Triangle(triToTest.tri[1], triToTest.tri[2], nbrP), { triToTest.triId }, { tier });
        triRef1->m_triCoords = { triToTest.triCoords[1], triToTest.triCoords[2], pG0};
        checkTriangleToAdd(triRef1, trisToAdd[1]);
        delete triRef1;

        TriangleToAdd* triRef2 = new TriangleToAdd(1000000 * triToTest.triId + 2, Triangle(triToTest.tri[0], nbrP + 1, nbrP), { triToTest.triId }, { tier/2 });
        triRef2->m_triCoords = { triToTest.triCoords[0], pG1, pG0 };
        checkTriangleToAdd(triRef2, trisToAdd[2]);
        delete triRef2;

        TriangleToAdd* triRef3 = new TriangleToAdd(1000000 * triToTest.triId + 3, Triangle(nbrP + 1, triToTest.tri[1], nbrP), { triToTest.triId }, { tier/2 });
        triRef3->m_triCoords = { pG1, triToTest.triCoords[1], pG0 };
        checkTriangleToAdd(triRef3, trisToAdd[3]);
        delete triRef3;
    }

    return true;
}



TEST_F(TriangleSubdividers_test, testSubdivider_1Node_baryCenter)
{
    ASSERT_TRUE(testSubdivider_1Node_baryCenter());
}

TEST_F(TriangleSubdividers_test, testSubdivider_1Edge_baryCenter)
{
    ASSERT_TRUE(testSubdivider_1Edge_baryCenter());
}

TEST_F(TriangleSubdividers_test, testSubdivider_2Edge_baryCenter)
{
    ASSERT_TRUE(testSubdivider_2Edge_baryCenter());
}

TEST_F(TriangleSubdividers_test, testSubdivider_3Edge_baryCenter)
{
    ASSERT_TRUE(testSubdivider_3Edge_baryCenter());
}

TEST_F(TriangleSubdividers_test, testSubdivider_2Node_baryCenter)
{
    ASSERT_TRUE(testSubdivider_2Node_baryCenter());
}


namespace
{

using sofa::type::Vec3;
using PTAPtr = std::shared_ptr<PointToAdd>;

struct TriangleCase
{
    TriangleID id;
    Triangle tri;
    sofa::type::fixed_array<Vec3, 3> coords;
};

/// Same triangles as @sa TriangleSubdividers_test::createTopology plus a generic one with unsorted vertex ids
std::vector<TriangleCase> triangleCases()
{
    return {
        { 0, Triangle(0, 1, 2), { Vec3(0, 0, 0), Vec3(1, 1, 0), Vec3(0, 0, sqrt(2.0)) } },
        { 1, Triangle(0, 3, 4), { Vec3(0, 0, 0), Vec3(sqrt(2.0) / 2, sqrt(2.0) / 2, 0), Vec3(sqrt(2.0) / 4, sqrt(2.0) / 4, sqrt(0.75)) } },
        { 2, Triangle(0, 5, 6), { Vec3(0, 0, 0), Vec3(10, 10, 0), Vec3(0, 0, 1) } },
        { 7, Triangle(11, 8, 23), { Vec3(0.1, 0.2, 0.3), Vec3(2.3, 0.4, -0.5), Vec3(0.7, 1.9, 0.8) } },
    };
}

constexpr PointID newPointId = 100;

PTAPtr edgePoint(PointID a, PointID b, SReal coefA, PointID newId)
{
    auto pta = std::make_shared<PointToAdd>(newId, sofa::type::vector<PointID>{ a, b }, sofa::type::vector<SReal>{ coefA, 1 - coefA });
    return pta;
}

PTAPtr trianglePoint(const Triangle& t, const Vec3& bary, PointID newId)
{
    auto pta = std::make_shared<PointToAdd>(newId, sofa::type::vector<PointID>{ t[0], t[1], t[2] }, sofa::type::vector<SReal>{ bary[0], bary[1], bary[2] });
    return pta;
}

/** Subdivide and check the new triangles: expected number, vertex coordinates matching the vertex ids, same orientation
 * as the parent, no degenerated triangle, coefficient equal to the area ratio and areas summing to the parent area.
 * Returns an empty string if all is valid.
 */
std::string subdivideAndCheck(const TriangleCase& T, const std::vector<PTAPtr>& ptas, std::size_t expectedNbrTris)
{
    TriangleSubdivider subdivider(T.id, T.tri);
    for (const auto& pta : ptas)
        subdivider.addPoint(pta);
    if (!subdivider.subdivide(T.coords))
        return "subdivide returned false";

    std::map<PointID, Vec3> positions;
    for (int k = 0; k < 3; ++k)
        positions[T.tri[k]] = T.coords[k];
    for (const auto& pta : ptas)
    {
        Vec3 p;
        for (std::size_t i = 0; i < pta->getAncestors().size(); ++i)
            p += positions[pta->getAncestors()[i]] * pta->getCoefs()[i];
        positions[pta->getIdPoint()] = p;
    }

    const auto& newTris = subdivider.getTrianglesToAdd();
    if (newTris.size() != expectedNbrTris)
        return "nbr of new triangles: " + std::to_string(newTris.size()) + " expected: " + std::to_string(expectedNbrTris);

    const Vec3 parentNormal = sofa::type::cross(T.coords[1] - T.coords[0], T.coords[2] - T.coords[0]);
    const SReal parentArea = parentNormal.norm() / 2;
    SReal sumArea = 0;
    std::set<TriangleID> keys;
    for (const auto* newTri : newTris)
    {
        if (!keys.insert(newTri->m_uniqueID).second) return "duplicated triangle unique id";
        for (int k = 0; k < 3; ++k)
        {
            if (!positions.count(newTri->m_triangle[k])) return "unknown vertex id";
            if ((positions[newTri->m_triangle[k]] - newTri->m_triCoords[k]).norm() > 1e-12) return "m_triCoords does not match m_triangle";
        }
        const Vec3 n = sofa::type::cross(positions[newTri->m_triangle[1]] - positions[newTri->m_triangle[0]], positions[newTri->m_triangle[2]] - positions[newTri->m_triangle[0]]);
        const SReal area = n.norm() / 2;
        if (area < 1e-12) return "degenerated new triangle";
        if (sofa::type::dot(n, parentNormal) <= 0) return "new triangle orientation flipped";
        if (std::abs(newTri->m_coefs[0] - area / parentArea) > 1e-12) return "coefficient != area ratio";
        sumArea += area;
    }
    if (std::abs(sumArea - parentArea) > 1e-12 * parentArea) return "new areas do not sum to the parent area";
    return "";
}

} // namespace


/// Every configuration, on every edge and in every order, with asymmetric coefficients so that a swapped ancestor or vertex is visible
TEST_F(TriangleSubdividers_test, testSubdivider_allConfigurations_asymmetric)
{
    const Vec3 bary(0.2, 0.3, 0.5);
    int nbrCases = 0;
    for (const auto& T : triangleCases())
    {
        // point on edge opposite to local vertex L, ancestors given in both orders
        auto onEdge = [&](int L, bool swap, SReal coef, PointID newId) {
            const PointID a = T.tri[(L + 1) % 3], b = T.tri[(L + 2) % 3];
            return swap ? edgePoint(b, a, coef, newId) : edgePoint(a, b, coef, newId);
        };
        auto check = [&](const std::string& name, const std::vector<PTAPtr>& ptas, std::size_t nbrTris) {
            nbrCases++;
            const std::string err = subdivideAndCheck(T, ptas, nbrTris);
            EXPECT_TRUE(err.empty()) << name << " on triangle " << T.id << ": " << err;
        };

        check("1Node", { trianglePoint(T.tri, bary, newPointId) }, 3);

        for (int L = 0; L < 3; ++L)
            for (const bool swap : { false, true })
            {
                check("1Edge", { onEdge(L, swap, 0.3, newPointId) }, 2);
                check("2Node", { onEdge(L, swap, 0.3, newPointId), trianglePoint(T.tri, bary, newPointId + 1) }, 4);
                check("2Node", { trianglePoint(T.tri, bary, newPointId + 1), onEdge(L, swap, 0.3, newPointId) }, 4);
            }

        for (int L0 = 0; L0 < 3; ++L0)
            for (int L1 = 0; L1 < 3; ++L1)
                for (const bool swap : { false, true })
                    if (L0 != L1)
                        check("2Edge", { onEdge(L0, swap, 0.3, newPointId), onEdge(L1, !swap, 0.8, newPointId + 1) }, 3);

        for (const bool swap : { false, true })
            check("3Edge", { onEdge(0, swap, 0.3, newPointId), onEdge(1, !swap, 0.45, newPointId + 1), onEdge(2, swap, 0.8, newPointId + 2) }, 4);
    }
    EXPECT_EQ(nbrCases, 4 * (1 + 18 + 12 + 2));
}


TEST_F(TriangleSubdividers_test, testSubdivider_invalidInputs)
{
    const auto T = triangleCases()[3];
    auto subdivide = [&](const std::vector<PTAPtr>& ptas, const sofa::type::fixed_array<Vec3, 3>& coords) {
        TriangleSubdivider subdivider(T.id, T.tri);
        for (const auto& pta : ptas)
            subdivider.addPoint(pta);
        return subdivider.subdivide(coords);
    };
    auto snappedPoint = [&](PointID newId) {
        auto snapped = edgePoint(T.tri[0], T.tri[1], 1.0, newId);
        snapped->snapOnVertex(T.tri[0]);
        snapped->updatePointIDForDuplication(true);
        return snapped;
    };

    {
        // point on an edge which is not part of the triangle (used to read out of bounds)
        EXPECT_MSG_EMIT(Error);
        EXPECT_FALSE(subdivide({ edgePoint(T.tri[0], 999, 0.3, newPointId) }, T.coords));
    }
    {
        // point with twice the same ancestor
        EXPECT_MSG_EMIT(Error);
        EXPECT_FALSE(subdivide({ edgePoint(T.tri[0], T.tri[0], 0.3, newPointId) }, T.coords));
    }
    {
        // degenerated triangle
        EXPECT_MSG_EMIT(Error);
        EXPECT_FALSE(subdivide({ edgePoint(T.tri[0], T.tri[1], 0.3, newPointId) }, { T.coords[0], T.coords[0], T.coords[2] }));
    }
    {
        // unsupported configuration (2 edges + 1 inside) is not hidden by a snapped point
        EXPECT_MSG_EMIT(Warning);
        EXPECT_FALSE(subdivide({ edgePoint(T.tri[0], T.tri[1], 0.3, newPointId), edgePoint(T.tri[1], T.tri[2], 0.3, newPointId + 1),
            trianglePoint(T.tri, Vec3(0.2, 0.3, 0.5), newPointId + 2), snappedPoint(newPointId + 3) }, T.coords));
    }

    {
        // snapped on a vertex which is not part of the triangle
        auto snapped = edgePoint(T.tri[0], T.tri[1], 1.0, newPointId);
        snapped->snapOnVertex(999);
        snapped->updatePointIDForDuplication(true);
        EXPECT_MSG_EMIT(Error);
        EXPECT_FALSE(subdivide({ snapped }, T.coords));
    }

    // only snapped points: the triangle is kept as it is, with itself as ancestor
    TriangleSubdivider subdivider(T.id, T.tri);
    subdivider.addPoint(snappedPoint(newPointId));
    ASSERT_TRUE(subdivider.subdivide(T.coords));
    const auto& kept = subdivider.getTrianglesToAdd();
    ASSERT_EQ(kept.size(), 1u);
    for (unsigned int i = 0; i < 3; ++i)
        EXPECT_EQ(kept[0]->m_triangle[i], T.tri[i]);
    ASSERT_EQ(kept[0]->m_ancestors.size(), 1u);
    EXPECT_EQ(kept[0]->m_ancestors[0], T.id);
    EXPECT_EQ(kept[0]->m_coefs[0], 1_sreal);
}


TEST_F(TriangleSubdividers_test, testPointToAddAncestors)
{
    // edge membership does not depend on the ancestors order
    const auto pAB = edgePoint(3, 7, 0.3, newPointId);
    EXPECT_TRUE(pAB->isOnEdge(3, 7));
    EXPECT_TRUE(pAB->isOnEdge(7, 3));
    EXPECT_FALSE(pAB->isOnEdge(3, 8));
    EXPECT_FALSE(pAB->isOnEdge(7, 7));

    // same point computed from the other triangle around the edge
    EXPECT_TRUE(pAB->hasSameAncestors(*edgePoint(7, 3, 0.7, newPointId + 1)));
    EXPECT_FALSE(pAB->hasSameAncestors(*edgePoint(3, 8, 0.3, newPointId)));

    // point inside a triangle: never on an edge, never the same as an edge point sharing 2 ancestors
    const PointToAdd pIn(newPointId, { 1, 2, 3 }, { 0.2, 0.3, 0.5 });
    EXPECT_FALSE(pIn.isOnEdge(1, 2));
    EXPECT_TRUE(pIn.hasSameAncestors(PointToAdd(newPointId, { 3, 1, 2 }, { 0.5, 0.2, 0.3 })));
    EXPECT_FALSE(pIn.hasSameAncestors(PointToAdd(newPointId, { 1, 2, 4 }, { 0.2, 0.3, 0.5 })));
    EXPECT_FALSE(pIn.hasSameAncestors(*edgePoint(1, 2, 0.5, newPointId)));
}


/// Ancestor type deduced from the ancestors, and point ids after duplication or snapping
TEST_F(TriangleSubdividers_test, testPointToAddTypeAndDuplication)
{
    // point on edge 5 = [3, 7]: duplicated by the cut, unless the split is disabled
    PointToAdd onEdge(newPointId, { 3, 7 }, { 0.3, 0.7 }, 5);
    EXPECT_EQ(onEdge.getAncestorType(), sofa::geometry::ElementType::EDGE);
    EXPECT_EQ(onEdge.getOwnerId(), 5u);
    onEdge.updatePointIDForDuplication(true);
    EXPECT_EQ(onEdge.getIdPoint(), newPointId);
    EXPECT_EQ(onEdge.getIdClone(), newPointId + 1);
    EXPECT_FALSE(onEdge.isSnapped());
    EXPECT_EQ(onEdge.getNbrNewPoint(), 2u);

    PointToAdd notSplit(newPointId, { 3, 7 }, { 0.3, 0.7 }, 5);
    notSplit.updatePointIDForDuplication(false);
    EXPECT_EQ(notSplit.getIdClone(), sofa::InvalidID);
    EXPECT_EQ(notSplit.getNbrNewPoint(), 1u);

    // point inside triangle 9: never duplicated
    PointToAdd inTri(newPointId, { 1, 2, 3 }, { 0.2, 0.3, 0.5 }, 9);
    EXPECT_EQ(inTri.getAncestorType(), sofa::geometry::ElementType::TRIANGLE);
    EXPECT_EQ(inTri.getOwnerId(), 9u);
    inTri.updatePointIDForDuplication(true);
    EXPECT_EQ(inTri.getIdClone(), sofa::InvalidID);
    EXPECT_EQ(inTri.getNbrNewPoint(), 1u);

    // point snapped on vertex 7: reuses the vertex, its clone takes the new id
    PointToAdd snapped(newPointId, { 3, 7 }, { 0.0, 1.0 }, 5);
    snapped.snapOnVertex(7);
    EXPECT_EQ(snapped.getAncestorType(), sofa::geometry::ElementType::POINT);
    snapped.updatePointIDForDuplication(true);
    EXPECT_TRUE(snapped.isSnapped());
    EXPECT_EQ(snapped.getIdPoint(), 7u);
    EXPECT_EQ(snapped.getIdClone(), newPointId);
    EXPECT_EQ(snapped.getNbrNewPoint(), 1u);

    // ancestors and coefficients of different sizes
    {
        EXPECT_MSG_EMIT(Error);
        const PointToAdd invalid(newPointId, { 3, 7 }, { 1.0 });
        EXPECT_EQ(invalid.getAncestorType(), sofa::geometry::ElementType::UNKNOWN);
    }
}
