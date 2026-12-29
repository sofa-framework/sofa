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

    /// Will test the 2Edge case with the 2 points added in the reverse order, giving the other orientation of the new triangles. The ouptut should be 3 triangles each time.
    bool testSubdivider_2Edge_reversedOrder();

    /// Will test that invalid inputs are rejected and that a triangle with only snapped points is kept as it is, even if flat.
    bool testSubdivider_invalidInputs();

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



/// Will test the 2Edge case with the 2 points added in the reverse order, giving the other orientation of the new triangles. The ouptut should be 3 triangles each time.
bool TriangleSubdividers_test::testSubdivider_2Edge_reversedOrder()
{
    const int nbrP = createTopology();
    sofa::type::fixed_array< bool, 3> directOriented = { true, false, true };

    // Test barycenter point for each specific triangle
    for (unsigned int i = 0; i < m_triToTest.size(); i++)
    {
        const triangleData& triToTest = m_triToTest[i];
        std::unique_ptr<TriangleSubdivider> subdivider0 = std::make_unique<TriangleSubdivider>(triToTest.triId, triToTest.tri);

        // Define the points to be added in middle of the first 2 edges of a triangle, the second edge first
        sofa::type::vector<PointID> ancestors0 = { triToTest.tri[1], triToTest.tri[2] };
        sofa::type::vector<PointID> ancestors1 = { triToTest.tri[0], triToTest.tri[1] };
        sofa::type::vector<SReal> coefs = { 0.5_sreal, 0.5_sreal };

        sofa::type::Vec3 pG0 = triToTest.triCoords[1] * coefs[0] + triToTest.triCoords[2] * coefs[1];
        sofa::type::Vec3 pG1 = triToTest.triCoords[0] * coefs[0] + triToTest.triCoords[1] * coefs[1];

        // Add new points to the triangle and compute the subdivision
        std::shared_ptr<PointToAdd> newPoint_0 = std::make_shared<PointToAdd>(nbrP, ancestors0, coefs);
        std::shared_ptr<PointToAdd> newPoint_1 = std::make_shared<PointToAdd>(nbrP + 1, ancestors1, coefs);
        subdivider0->addPoint(newPoint_0);
        subdivider0->addPoint(newPoint_1);
        subdivider0->subdivide(triToTest.triCoords);

        // Check the structure and position of the 3 triangles created by the subdivision
        auto trisToAdd = subdivider0->getTrianglesToAdd();
        EXPECT_EQ(trisToAdd.size(), 3);

        TriangleToAdd* triRef0;
        TriangleToAdd* triRef1;
        TriangleToAdd* triRef2;
        triRef0 = new TriangleToAdd(1000000 * triToTest.triId, Triangle(triToTest.tri[1], nbrP, nbrP + 1), { triToTest.triId }, { 0.25_sreal });
        triRef0->m_triCoords = { triToTest.triCoords[1], pG0, pG1 };
        if (directOriented[i])
        {
            triRef1 = new TriangleToAdd(1000000 * triToTest.triId + 1, Triangle(nbrP, triToTest.tri[2], triToTest.tri[0]), { triToTest.triId }, { 0.5_sreal });
            triRef1->m_triCoords = { pG0, triToTest.triCoords[2], triToTest.triCoords[0] };

            triRef2 = new TriangleToAdd(1000000 * triToTest.triId + 2, Triangle(triToTest.tri[0], nbrP + 1, nbrP), { triToTest.triId }, { 0.25_sreal });
            triRef2->m_triCoords = { triToTest.triCoords[0], pG1, pG0 };
        }
        else
        {
            triRef1 = new TriangleToAdd(1000000 * triToTest.triId + 1, Triangle(nbrP, triToTest.tri[2], nbrP + 1), { triToTest.triId }, { 0.25_sreal });
            triRef1->m_triCoords = { pG0, triToTest.triCoords[2], pG1 };

            triRef2 = new TriangleToAdd(1000000 * triToTest.triId + 2, Triangle(triToTest.tri[2], triToTest.tri[0], nbrP + 1), { triToTest.triId }, { 0.5_sreal });
            triRef2->m_triCoords = { triToTest.triCoords[2], triToTest.triCoords[0], pG1 };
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


/// Will test that invalid inputs are rejected and that a triangle with only snapped points is kept as it is, even if flat.
bool TriangleSubdividers_test::testSubdivider_invalidInputs()
{
    const int nbrP = createTopology();
    const triangleData& triToTest = m_triToTest[0];
    sofa::type::vector<SReal> coefs = { 0.5_sreal, 0.5_sreal };

    // Point on an edge which is not part of the triangle
    {
        EXPECT_MSG_EMIT(Error);
        TriangleSubdivider subdivider0(triToTest.triId, triToTest.tri);
        subdivider0.addPoint(std::make_shared<PointToAdd>(nbrP, sofa::type::vector<PointID>{ triToTest.tri[0], 999 }, coefs));
        EXPECT_FALSE(subdivider0.subdivide(triToTest.triCoords));
    }

    // Point with twice the same ancestor
    {
        EXPECT_MSG_EMIT(Error);
        TriangleSubdivider subdivider0(triToTest.triId, triToTest.tri);
        subdivider0.addPoint(std::make_shared<PointToAdd>(nbrP, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[0] }, coefs));
        EXPECT_FALSE(subdivider0.subdivide(triToTest.triCoords));
    }

    // Degenerated triangle
    {
        EXPECT_MSG_EMIT(Error);
        TriangleSubdivider subdivider0(triToTest.triId, triToTest.tri);
        subdivider0.addPoint(std::make_shared<PointToAdd>(nbrP, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[1] }, coefs));
        EXPECT_FALSE(subdivider0.subdivide({ triToTest.triCoords[0], triToTest.triCoords[0], triToTest.triCoords[2] }));
    }

    // Flat triangles away from the origin are degenerated, thin but valid ones are still subdivided
    const sofa::type::Vec3 origins[] = { { 10.3, 9.7, 10.1 }, { 1000.3, 999.1, 1001.7 }, { -523.0, 1234.0, -87.0 } };
    const sofa::type::Vec3 dirs[] = { { 0.3, 0.7, 0.2 }, { 1.1, -0.37, 0.83 }, { -0.61, 0.29, 1.3 } };
    for (const auto& origin : origins)
    {
        for (const auto& dir : dirs)
        {
            for (const SReal t : { 0.1_sreal, 0.3_sreal, 0.37_sreal, 0.5_sreal, 0.61_sreal, 0.9_sreal })
            {
                EXPECT_MSG_EMIT(Error);
                TriangleSubdivider subdivider0(triToTest.triId, triToTest.tri);
                subdivider0.addPoint(std::make_shared<PointToAdd>(nbrP, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[1] }, coefs));
                EXPECT_FALSE(subdivider0.subdivide({ origin, origin + dir, origin + dir * t })) << "origin " << origin << ", dir " << dir << ", t " << t;
            }

            const sofa::type::Vec3 normal = dir.cross(sofa::type::Vec3(0.2, 0.9, -0.4)).normalized();
            TriangleSubdivider subdividerThin(triToTest.triId, triToTest.tri);
            subdividerThin.addPoint(std::make_shared<PointToAdd>(nbrP, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[1] }, coefs));
            EXPECT_TRUE(subdividerThin.subdivide({ origin, origin + dir, origin + dir * 0.37_sreal + normal * (1e-3_sreal * dir.norm()) })) << "origin " << origin << ", dir " << dir;
            EXPECT_EQ(subdividerThin.getTrianglesToAdd().size(), 2);
        }
    }

    // Point snapped on a vertex which is not part of the triangle
    {
        EXPECT_MSG_EMIT(Error);
        TriangleSubdivider subdivider0(triToTest.triId, triToTest.tri);
        std::shared_ptr<PointToAdd> snapped = std::make_shared<PointToAdd>(nbrP, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[1] }, coefs);
        snapped->snapOnVertex(999);
        snapped->updatePointIDForDuplication(true);
        subdivider0.addPoint(snapped);
        EXPECT_FALSE(subdivider0.subdivide(triToTest.triCoords));
    }

    // Snapped point on a vertex of the triangle
    std::shared_ptr<PointToAdd> snapped = std::make_shared<PointToAdd>(nbrP, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[1] }, sofa::type::vector<SReal>{ 1_sreal, 0_sreal });
    snapped->snapOnVertex(triToTest.tri[0]);
    snapped->updatePointIDForDuplication(true);

    // Unsupported configuration (2 edges and 1 inside) is not hidden by the snapped point
    {
        EXPECT_MSG_EMIT(Warning);
        TriangleSubdivider subdivider0(triToTest.triId, triToTest.tri);
        subdivider0.addPoint(std::make_shared<PointToAdd>(nbrP + 1, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[1] }, coefs));
        subdivider0.addPoint(std::make_shared<PointToAdd>(nbrP + 2, sofa::type::vector<PointID>{ triToTest.tri[1], triToTest.tri[2] }, coefs));
        SReal tier = 1._sreal / 3._sreal;
        subdivider0.addPoint(std::make_shared<PointToAdd>(nbrP + 3, sofa::type::vector<PointID>{ triToTest.tri[0], triToTest.tri[1], triToTest.tri[2] }, sofa::type::vector<SReal>{ tier, tier, tier }));
        subdivider0.addPoint(snapped);
        EXPECT_FALSE(subdivider0.subdivide(triToTest.triCoords));
    }

    // Only snapped points: the triangle is kept as it is
    TriangleSubdivider subdivider0(triToTest.triId, triToTest.tri);
    subdivider0.addPoint(snapped);
    EXPECT_TRUE(subdivider0.subdivide(triToTest.triCoords));

    auto trisToAdd = subdivider0.getTrianglesToAdd();
    EXPECT_EQ(trisToAdd.size(), 1);

    TriangleToAdd* triRef0 = new TriangleToAdd(1000000 * triToTest.triId, triToTest.tri, { triToTest.triId }, { 1_sreal });
    triRef0->m_triCoords = triToTest.triCoords;
    checkTriangleToAdd(triRef0, trisToAdd[0]);
    delete triRef0;

    // Only snapped points on a flat triangle: no area needed, the triangle is still kept as it is
    const sofa::type::fixed_array<sofa::type::Vec3, 3> flatCoords = { triToTest.triCoords[0], triToTest.triCoords[1], (triToTest.triCoords[0] + triToTest.triCoords[1]) * 0.5 };
    TriangleSubdivider subdividerFlat(triToTest.triId, triToTest.tri);
    subdividerFlat.addPoint(snapped);
    EXPECT_TRUE(subdividerFlat.subdivide(flatCoords));

    auto trisToAddFlat = subdividerFlat.getTrianglesToAdd();
    EXPECT_EQ(trisToAddFlat.size(), 1);
    if (!trisToAddFlat.empty())
    {
        TriangleToAdd* triRefFlat = new TriangleToAdd(1000000 * triToTest.triId, triToTest.tri, { triToTest.triId }, { 1_sreal });
        triRefFlat->m_triCoords = flatCoords;
        checkTriangleToAdd(triRefFlat, trisToAddFlat[0]);
        delete triRefFlat;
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

TEST_F(TriangleSubdividers_test, testSubdivider_2Edge_reversedOrder)
{
    ASSERT_TRUE(testSubdivider_2Edge_reversedOrder());
}

TEST_F(TriangleSubdividers_test, testSubdivider_invalidInputs)
{
    ASSERT_TRUE(testSubdivider_invalidInputs());
}

namespace
{

using PTAPtr = std::shared_ptr<PointToAdd>;

constexpr PointID newPointId = 100;

PTAPtr edgePoint(PointID a, PointID b, SReal coefA, PointID newId)
{
    auto pta = std::make_shared<PointToAdd>(newId, sofa::type::vector<PointID>{ a, b }, sofa::type::vector<SReal>{ coefA, 1 - coefA });
    return pta;
}

} // namespace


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
