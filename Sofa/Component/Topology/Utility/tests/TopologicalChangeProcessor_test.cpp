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
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic//TetrahedronSetTopologyContainer.h>

#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/Node.h>

#include <filesystem>
#include <fstream>
#include <sstream>

using sofa::testing::BaseSimulationTest;

namespace 
{

using namespace sofa::component::topology::container::dynamic;
using namespace sofa::simulation;

/**  Test TopologicalChangeProcessor incise process
  */

struct TopologicalChangeProcessor_test: public BaseSimulationTest
{
    /// Store SceneInstance 
    BaseSimulationTest::SceneInstance m_instance;

    /// Name of the file to load
    std::string m_fileName = "";

    /// Method use at start to load the scene file    
    void doSetUp() override
    {
        // Load the scene from the xml file
        const std::string filePath = std::string(SOFA_COMPONENT_TOPOLOGY_UTILITY_TEST_SCENES_DIR) + "/" + m_fileName;
        m_instance = BaseSimulationTest::SceneInstance();
        // Load scene
        m_instance.loadSceneFile(filePath);
        // Init scene
        m_instance.initScene();

        // Test if root is not null
        if(!m_instance.root)
        {
            ADD_FAILURE() << "Error while loading the scene: " << m_fileName << std::endl;
            return;
        }
    }

    /// Method to really do the test per type of topology change, to be implemented by child classes
    virtual bool testTopologyChanges() = 0;

    /// Unload the scene
    void doTearDown() override
    {
        if (m_instance.root !=nullptr)
            sofa::simulation::node::unload(m_instance.root);
    }

};


struct InciseProcessor_test : TopologicalChangeProcessor_test
{
    InciseProcessor_test() : TopologicalChangeProcessor_test()
    {
        m_fileName = "/IncisionTrianglesProcess.scn";
    }

    bool testTopologyChanges() override
    {
        const Node::SPtr root = m_instance.root;

        if (!root)
        {
            ADD_FAILURE() << "Error while loading the scene: " << m_fileName << std::endl;
            return false;
        }


        const Node::SPtr nodeTopo = root.get()->getChild("SquareGravity");
        if (!nodeTopo)
        {
            ADD_FAILURE() << "Error 'SquareGravity' Node not found in scene: " << m_fileName << std::endl;
            return false;
        }

        TriangleSetTopologyContainer* topoCon = dynamic_cast<TriangleSetTopologyContainer*>(nodeTopo->getMeshTopology());
        if (topoCon == nullptr)
        {
            ADD_FAILURE() << "Error: TriangleSetTopologyContainer not found in 'SquareGravity' Node, in scene: " << m_fileName << std::endl;
            return false;
        }


        // check topology at start
        EXPECT_EQ(topoCon->getNbTriangles(), 1450);
        EXPECT_EQ(topoCon->getNbEdges(), 2223);
        EXPECT_EQ(topoCon->getNbPoints(), 774);

        // to test incise animates the scene at least 1.2s
        for (int i = 0; i < 50; i++)
        {
            m_instance.simulate(0.05);
        }

        // the 30 incisions from 1 to 2.45 s
        EXPECT_EQ(topoCon->getNbTriangles(), 1654);
        EXPECT_EQ(topoCon->getNbEdges(), 2659);
        EXPECT_EQ(topoCon->getNbPoints(), 1005);

        return true;
    }
};


struct RemoveTriangleProcessor_test : TopologicalChangeProcessor_test
{
    RemoveTriangleProcessor_test() : TopologicalChangeProcessor_test()
    {
        m_fileName = "/RemovingTrianglesProcess.scn";
    }

    bool testTopologyChanges() override
    {
        const Node::SPtr root = m_instance.root;

        if (!root)
        {
            ADD_FAILURE() << "Error while loading the scene: " << m_fileName << std::endl;
            return false;
        }


        const Node::SPtr nodeTopo = root.get()->getChild("SquareGravity");
        if (!nodeTopo)
        {
            ADD_FAILURE() << "Error 'SquareGravity' Node not found in scene: " << m_fileName << std::endl;
            return false;
        }

        TriangleSetTopologyContainer* topoCon = dynamic_cast<TriangleSetTopologyContainer*>(nodeTopo->getMeshTopology());
        if (topoCon == nullptr)
        {
            ADD_FAILURE() << "Error: TriangleSetTopologyContainer not found in 'SquareGravity' Node, in scene: " << m_fileName << std::endl;
            return false;
        }


        // check topology at start
        EXPECT_EQ(topoCon->getNbTriangles(), 1450);
        EXPECT_EQ(topoCon->getNbEdges(), 2223);
        EXPECT_EQ(topoCon->getNbPoints(), 774);

        //// to test incise animates the scene at least 1.2s
        for (int i = 0; i < 20; i++)
        {
            m_instance.simulate(0.01);
        }

        EXPECT_EQ(topoCon->getNbTriangles(), 145);
        EXPECT_EQ(topoCon->getNbEdges(), 384);
        EXPECT_EQ(topoCon->getNbPoints(), 261);

        return true;
    }
};


struct AddTriangleProcessor_test : TopologicalChangeProcessor_test
{
    AddTriangleProcessor_test() : TopologicalChangeProcessor_test()
    {
        m_fileName = "/AddingTrianglesProcess.scn";
    }

    bool testTopologyChanges() override
    {
        const Node::SPtr root = m_instance.root;

        if (!root)
        {
            ADD_FAILURE() << "Error while loading the scene: " << m_fileName << std::endl;
            return false;
        }


        const Node::SPtr nodeTopo = root.get()->getChild("SquareGravity");
        if (!nodeTopo)
        {
            ADD_FAILURE() << "Error 'SquareGravity' Node not found in scene: " << m_fileName << std::endl;
            return false;
        }

        TriangleSetTopologyContainer* topoCon = dynamic_cast<TriangleSetTopologyContainer*>(nodeTopo->getMeshTopology());
        if (topoCon == nullptr)
        {
            ADD_FAILURE() << "Error: TriangleSetTopologyContainer not found in 'SquareGravity' Node, in scene: " << m_fileName << std::endl;
            return false;
        }


        // check topology at start
        EXPECT_EQ(topoCon->getNbTriangles(), 0);
        EXPECT_EQ(topoCon->getNbEdges(), 0);
        EXPECT_EQ(topoCon->getNbPoints(), 27);

        // to test incise animates the scene at least 1.2s
        for (int i = 0; i < 100; i++)
        {
            m_instance.simulate(0.01);
        }

        EXPECT_EQ(topoCon->getNbTriangles(), 24);
        EXPECT_EQ(topoCon->getNbEdges(), 42);
        EXPECT_EQ(topoCon->getNbPoints(), 27);

        return true;
    }
};



struct RemoveTetrahedronProcessor_test : TopologicalChangeProcessor_test
{
    RemoveTetrahedronProcessor_test() : TopologicalChangeProcessor_test()
    {
        m_fileName = "/RemovingTetraProcess.scn";
    }

    bool testTopologyChanges() override
    {
        const Node::SPtr root = m_instance.root;

        if (!root)
        {
            ADD_FAILURE() << "Error while loading the scene: " << m_fileName << std::endl;
            return false;
        }


        const Node::SPtr nodeTopo = root.get()->getChild("TT");
        if (!nodeTopo)
        {
            ADD_FAILURE() << "Error 'TT' Node not found in scene: " << m_fileName << std::endl;
            return false;
        }

        TetrahedronSetTopologyContainer* topoCon = dynamic_cast<TetrahedronSetTopologyContainer*>(nodeTopo->getMeshTopology());
        if (topoCon == nullptr)
        {
            ADD_FAILURE() << "Error: TetrahedronSetTopologyContainer not found in 'TT' Node, in scene: " << m_fileName << std::endl;
            return false;
        }


        // check topology at start
        EXPECT_EQ(topoCon->getNbTetrahedra(), 44);
        EXPECT_EQ(topoCon->getNbTriangles(), 112);
        EXPECT_EQ(topoCon->getNbEdges(), 93);
        EXPECT_EQ(topoCon->getNbPoints(), 26);


        for (int i = 0; i < 20; i++)
        {
            m_instance.simulate(0.01);
        }


        EXPECT_EQ(topoCon->getNbTetrahedra(), 34);
        EXPECT_EQ(topoCon->getNbTriangles(), 97);
        EXPECT_EQ(topoCon->getNbEdges(), 86);
        EXPECT_EQ(topoCon->getNbPoints(), 25);

        return true;
    }
};


struct AddTetrahedronProcessor_test : TopologicalChangeProcessor_test
{
    AddTetrahedronProcessor_test() : TopologicalChangeProcessor_test()
    {
        m_fileName = "/AddingTetraProcess.scn";
    }

    bool testTopologyChanges() override
    {
        const Node::SPtr root = m_instance.root;

        if (!root)
        {
            ADD_FAILURE() << "Error while loading the scene: " << m_fileName << std::endl;
            return false;
        }


        const Node::SPtr nodeTopo = root.get()->getChild("TT");
        if (!nodeTopo)
        {
            ADD_FAILURE() << "Error 'TT' Node not found in scene: " << m_fileName << std::endl;
            return false;
        }

        TetrahedronSetTopologyContainer* topoCon = dynamic_cast<TetrahedronSetTopologyContainer*>(nodeTopo->getMeshTopology());
        if (topoCon == nullptr)
        {
            ADD_FAILURE() << "Error: TetrahedronSetTopologyContainer not found in 'TT' Node, in scene: " << m_fileName << std::endl;
            return false;
        }


        // check topology at start
        EXPECT_EQ(topoCon->getNbTetrahedra(), 0);
        EXPECT_EQ(topoCon->getNbTriangles(), 0);
        EXPECT_EQ(topoCon->getNbEdges(), 0);
        EXPECT_EQ(topoCon->getNbPoints(), 27);

        for (int i = 0; i < 41; i++)
        {
            m_instance.simulate(0.01);
        }

        EXPECT_EQ(topoCon->getNbTetrahedra(), 8);
        EXPECT_EQ(topoCon->getNbTriangles(), 24);
        EXPECT_EQ(topoCon->getNbEdges(), 25);
        EXPECT_EQ(topoCon->getNbPoints(), 27);

        return true;
    }
};


/// Incisions of a flat sheet: 10 x 10 cells of size 1 from the origin, in the plane z = 0
struct InciseSheet_test : public BaseSimulationTest
{
    struct Incision
    {
        SReal time;
        sofa::type::Vec3 begin, end;
    };

    /// An incision through the middle of a row of cells, from the left border of the sheet
    static Incision inciseRow(SReal time, int row, SReal begin = 0.05, SReal end = 3.3)
    {
        return { time, {begin, row + 0.5, 0}, {end, row + 0.5, 0} };
    }

    void loadSheet(const std::vector<Incision>& incisions, bool saveIndicesAtInit)
    {
        m_file = std::filesystem::temp_directory_path() / "TopologicalChangeProcessor_test_incisions.txt";
        std::ofstream file(m_file);
        for (const Incision& incision : incisions)
            file << "T= " << incision.time << "\n  INCISE= 2\n" << incision.begin << "  " << incision.end << "\n\n";
        file.close();

        std::ostringstream positions, triangles;
        for (int j = 0; j <= 10; ++j)
            for (int i = 0; i <= 10; ++i)
                positions << i << " " << j << " 0  ";
        for (int j = 0; j < 10; ++j)
            for (int i = 0; i < 10; ++i)
            {
                const int p = i + 11 * j;
                triangles << p << " " << p + 1 << " " << p + 12 << "  " << p << " " << p + 12 << " " << p + 11 << "  ";
            }

        sofa::simpleapi::importPlugin(Sofa.Component.StateContainer);
        sofa::simpleapi::importPlugin(Sofa.Component.Topology.Container.Dynamic);
        sofa::simpleapi::importPlugin(Sofa.Component.Topology.Utility);

        m_root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root", {{"dt", "0.01"}});
        sofa::simpleapi::createObject(m_root, "DefaultAnimationLoop");
        m_topology = dynamic_cast<TriangleSetTopologyContainer*>(sofa::simpleapi::createObject(m_root, "TriangleSetTopologyContainer",
            {{"position", positions.str()}, {"triangles", triangles.str()}}).get());
        sofa::simpleapi::createObject(m_root, "TriangleSetTopologyModifier");
        sofa::simpleapi::createObject(m_root, "TriangleSetGeometryAlgorithms", {{"template", "Vec3"}});
        sofa::simpleapi::createObject(m_root, "MechanicalObject", {{"template", "Vec3"}});
        sofa::simpleapi::createObject(m_root, "TopologicalChangeProcessor", {{"filename", m_file.generic_string()},
            {"saveIndicesAtInit", saveIndicesAtInit ? "1" : "0"}, {"epsilonSnapBorder", "0.5"}});
        sofa::simulation::node::initRoot(m_root.get());

        ASSERT_NE(m_topology, nullptr);
        ASSERT_EQ(m_topology->getNbPoints(), 121);
    }

    void unloadSheet()
    {
        if (m_root)
            sofa::simulation::node::unload(m_root);
        m_root = nullptr;
        std::error_code error;
        std::filesystem::remove(m_file, error);
    }

    void doTearDown() override { unloadSheet(); }

    /// Number of points of the sheet at a time: each incision duplicates and adds some
    sofa::Size nbPointsAt(SReal time)
    {
        while (m_root->getTime() < time)
            sofa::simulation::node::animate(m_root.get());
        return m_topology->getNbPoints();
    }

    Node::SPtr m_root;
    TriangleSetTopologyContainer* m_topology = nullptr;
    std::filesystem::path m_file;
};


/// Each incision is done at the first step from its time on. The time is a sum of time steps, with rounding errors: it never is exactly
/// 2.1 or 2.2. And 2.305 is between two steps.
TEST_F(InciseSheet_test, InciseAtAnyTime)
{
    for (const bool saveIndicesAtInit : {true, false})
    {
        const std::vector<Incision> incisions { inciseRow(1, 1), inciseRow(2.1, 3), inciseRow(2.2, 5), inciseRow(2.305, 7) };
        loadSheet(incisions, saveIndicesAtInit);

        sofa::Size nbPoints = m_topology->getNbPoints();
        for (const Incision& incision : incisions)
        {
            EXPECT_EQ(nbPointsAt(incision.time - 0.0025), nbPoints) << "before the time " << incision.time << ", saveIndicesAtInit " << saveIndicesAtInit;
            EXPECT_GT(nbPointsAt(incision.time + 0.0075), nbPoints) << "no incision at the time " << incision.time << ", saveIndicesAtInit " << saveIndicesAtInit;
            nbPoints = m_topology->getNbPoints();
        }
        unloadSheet();
    }
}

/// An incision that begins or ends outside of the mesh is ignored, with an error message. The other ones are done.
TEST_F(InciseSheet_test, InciseOutsideOfTheMesh)
{
    for (const bool saveIndicesAtInit : {true, false})
        for (const Incision& outside : {inciseRow(0.1, 1, -0.5), inciseRow(0.1, 1, 0.05, 10.5)})
        {
            EXPECT_MSG_EMIT(Error);
            loadSheet({outside, inciseRow(0.2, 3)}, saveIndicesAtInit);

            EXPECT_EQ(nbPointsAt(0.15), 121) << "from " << outside.begin << " to " << outside.end << ", saveIndicesAtInit " << saveIndicesAtInit;
            EXPECT_GT(nbPointsAt(0.25), 121) << "the next incision is missing, saveIndicesAtInit " << saveIndicesAtInit;
            unloadSheet();
        }
}


TEST_F(RemoveTetrahedronProcessor_test, RemoveTetrahedra)
{
    ASSERT_TRUE(this->testTopologyChanges());
}

TEST_F(AddTetrahedronProcessor_test, AddTetrahedra)
{
    ASSERT_TRUE(this->testTopologyChanges());
}



TEST_F(InciseProcessor_test, InciseTriangles)
{
    ASSERT_TRUE(this->testTopologyChanges());
}

TEST_F(AddTriangleProcessor_test, AddTriangles)
{
    ASSERT_TRUE(this->testTopologyChanges());
}

TEST_F(RemoveTriangleProcessor_test, RemoveTriangles)
{
    ASSERT_TRUE(this->testTopologyChanges());
}




}// namespace 
