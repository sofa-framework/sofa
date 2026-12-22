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

#include <gtest/gtest.h>
#include <sofa/component/topology/container/dynamic/QuadSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/QuadSetTopologyModifier.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyModifier.h>
#include <sofa/component/visual/VisualModelImpl.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/testing/BaseTest.h>

#include <sstream>
#include <thread>

namespace sofa {

template <typename _DataTypes>
struct VisualModelImpl_test : public ::testing::Test
{
    typedef _DataTypes DataTypes;

    VisualModelImpl_test()
	{
		//Init
	}

};

struct StubVisualModelImpl : public component::visual::VisualModelImpl {};

// Define the list of DataTypes to instantiate
using ::testing::Types;
typedef Types<
    defaulttype::Vec3Types
> DataTypes; // the types to instantiate.

// Test suite for all the instantiations
TYPED_TEST_SUITE(VisualModelImpl_test, DataTypes);

template <class T>
bool Vector_Comparison(type::vector< T > expected, type::vector< T > actual)
{
    if (expected.size() != actual.size())
        return false;
    return true;
}

// Ctor test case
TEST( VisualModelImpl_test , checkThatMembersAreCorrectlyConstructed )
{
    StubVisualModelImpl visualModel;

    // crazy way to remove warnings
    bool false_var = false;
    bool true_var  = true;

    ASSERT_EQ(false_var, visualModel.useTopology);
    ASSERT_EQ(-1,        visualModel.lastMeshRev);
    ASSERT_EQ(true_var,  visualModel.castShadow);
    ASSERT_EQ(false_var, visualModel.d_initRestPositions.getValue());
    ASSERT_EQ(true_var,  visualModel.getUseNormals());
    ASSERT_EQ(true_var,  visualModel.d_updateNormals.getValue());
    ASSERT_EQ(false_var, visualModel.d_computeTangents.getValue());
    ASSERT_EQ(true_var,  visualModel.d_updateTangents.getValue());
    ASSERT_EQ(true_var,  visualModel.d_handleDynamicTopology.getValue());
    ASSERT_EQ(true_var,  visualModel.d_fixMergedUVSeams.getValue());

    ASSERT_EQ(true_var, Vector_Comparison(component::visual::VisualModelImpl::VecCoord(), visualModel.d_vertices2.getValue()));
    ASSERT_EQ(true_var, Vector_Comparison(component::visual::VisualModelImpl::VecCoord(), visualModel.d_vtangents.getValue()));
    ASSERT_EQ(true_var, Vector_Comparison(component::visual::VisualModelImpl::VecCoord(), visualModel.d_vbitangents.getValue()));

    ASSERT_EQ(true_var, Vector_Comparison(component::visual::VisualModelImpl::VecVisualEdge(), visualModel.d_edges.getValue()));
    ASSERT_EQ(true_var, Vector_Comparison(component::visual::VisualModelImpl::VecVisualTriangle(), visualModel.d_triangles.getValue()));
    ASSERT_EQ(true_var, Vector_Comparison(component::visual::VisualModelImpl::VecVisualQuad(), visualModel.d_quads.getValue()));
    ASSERT_EQ(true_var, Vector_Comparison(type::vector<component::visual::VisualModelImpl::visual_index_type>(), visualModel.d_vertPosIdx.getValue()));
    ASSERT_EQ(true_var, Vector_Comparison(type::vector<component::visual::VisualModelImpl::visual_index_type>(), visualModel.d_vertNormIdx.getValue()));

    ASSERT_EQ(core::objectmodel::DataFileName().getValue(), visualModel.d_fileMesh.getValue());
    ASSERT_EQ(core::objectmodel::DataFileName().getValue(), visualModel.d_texturename.getValue());
    ASSERT_EQ(component::visual::VisualModelImpl::Vec3Real(), visualModel.d_translation.getValue());
    ASSERT_EQ(component::visual::VisualModelImpl::Vec3Real(), visualModel.d_rotation.getValue());
    ASSERT_EQ(component::visual::VisualModelImpl::Vec3Real(1.0,1.0,1.0), visualModel.d_scale.getValue());
    ASSERT_EQ(component::visual::VisualModelImpl::TexCoord(1.0,1.0), visualModel.d_scaleTex.getValue());
    ASSERT_EQ(component::visual::VisualModelImpl::TexCoord(0.0,0.0), visualModel.d_translationTex.getValue());

    ASSERT_EQ(sofa::type::Material().name, visualModel.d_material.getValue().name);
    ASSERT_EQ(false_var, visualModel.d_putOnlyTexCoords.getValue());
    ASSERT_EQ(false_var, visualModel.d_srgbTexturing.getValue());
    ASSERT_EQ(false_var, visualModel.xformsModified);
    ASSERT_EQ(nullptr, visualModel.m_topology);
    ASSERT_EQ(true_var, visualModel.getDataAliases().find("filename") != visualModel.getDataAliases().end());

    ASSERT_EQ("Vector", std::string(visualModel.d_vertices2.getGroup()));
    ASSERT_EQ("Vector", std::string(visualModel.m_vnormals.getGroup()));
    ASSERT_EQ("Vector", std::string(visualModel.d_vtexcoords.getGroup()));
    ASSERT_EQ("Vector", std::string(visualModel.d_vtangents.getGroup()));
    ASSERT_EQ("Vector", std::string(visualModel.d_vbitangents.getGroup()));
    ASSERT_EQ("Vector", std::string(visualModel.d_edges.getGroup()));
    ASSERT_EQ("Vector", std::string(visualModel.d_triangles.getGroup()));
    ASSERT_EQ("Vector", std::string(visualModel.d_quads.getGroup()));

    ASSERT_EQ("Transformation", std::string(visualModel.d_translation.getGroup()));
    ASSERT_EQ("Transformation", std::string(visualModel.d_rotation.getGroup()));
    ASSERT_EQ("Transformation", std::string(visualModel.d_scale.getGroup()));

    ASSERT_EQ(false_var, visualModel.d_edges.getFlag(core::objectmodel::BaseData::FLAG_AUTOLINK));

    ASSERT_EQ(1u, visualModel.xforms.size());
}

template<class T>
std::string toString(const T& value)
{
    std::ostringstream stream;
    stream << value;
    return stream.str();
}

void updateVisual(component::visual::VisualModelImpl& model)
{
    model.modified = true;
    model.updateVisual(core::visual::VisualParams::defaultInstance());
}

/// Normals and tangents of a visual model whose mesh is given by its Data
struct VisualModelImplGeometry_test : public testing::BaseTest
{
    using VisualModelImpl = component::visual::VisualModelImpl;
    using Vec3 = VisualModelImpl::Coord;
    using VecVec3 = VisualModelImpl::VecCoord;
    using TexCoord = VisualModelImpl::TexCoord;
    using Edge = VisualModelImpl::VisualEdge;
    using Triangle = VisualModelImpl::VisualTriangle;
    using Quad = VisualModelImpl::VisualQuad;

    StubVisualModelImpl model;

    /// A quad which is not planar, and a triangle on its side (1, 2)
    void setFoldedMesh()
    {
        model.m_positions.setValue(VecVec3{{0, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}, {1, 0, -2}});
        model.d_quads.setValue({Quad(0, 1, 2, 3)});
        model.d_triangles.setValue({Triangle(1, 4, 2)});
    }

    /// The same mesh, where the triangle has its own copies (5, 6) of the vertices (1, 2). The
    /// copies share the normals of the original vertices.
    void setSplitFoldedMesh()
    {
        setFoldedMesh();
        auto positions = model.m_positions.getValue();
        positions.push_back(positions[1]);
        positions.push_back(positions[2]);
        model.m_positions.setValue(positions);
        model.d_triangles.setValue({Triangle(5, 4, 6)});
        model.d_vertNormIdx.setValue({0, 1, 2, 3, 4, 1, 2});
    }

    /// The normal of the quad at a corner is the cross product of the sides joining there
    const VecVec3 quadNormals {Vec3(0, 0, 1), Vec3(0, -1, 1), Vec3(-1, -1, 1), Vec3(-1, 0, 1)};
    const Vec3 triangleNormal {2, 0, 0};
    const VecVec3 foldedMeshNormals {
        quadNormals[0].normalized(), (quadNormals[1] + triangleNormal).normalized(),
        (quadNormals[2] + triangleNormal).normalized(), quadNormals[3].normalized(),
        triangleNormal.normalized()};
    const VecVec3 splitFoldedMeshNormals {
        foldedMeshNormals[0], foldedMeshNormals[1], foldedMeshNormals[2], foldedMeshNormals[3],
        foldedMeshNormals[4], foldedMeshNormals[1], foldedMeshNormals[2]};

    void checkNormals(const VecVec3& expectedNormals)
    {
        model.computeNormals();
        EXPECT_EQ(expectedNormals, model.getVnormals());
    }

    /// A square and a triangle on its side (1, 2), in the plane z = 0. The texture follows the axes
    /// on the square, but not on the triangle. The texture coordinates of the vertex 4 are given
    /// one texture further along v, which fixMergedUVSeams compensates.
    void setTexturedMesh()
    {
        model.m_positions.setValue(VecVec3{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {2, 0, 0}});
        model.d_vtexcoords.setValue({TexCoord(0, 0), TexCoord(0.25, 0), TexCoord(0.25, 0.25),
                                     TexCoord(0, 0.25), TexCoord(0.5, 1.25)});
        model.d_quads.setValue({Quad(0, 1, 2, 3)});
        model.d_triangles.setValue({Triangle(1, 4, 2)});
        model.d_computeTangents.setValue(true);
    }

    /// The tangent of a triangle is the direction where v is constant. At a corner of the square,
    /// it is summed over the three triangles having this corner, among the four that split it.
    const Vec3 squareTangent {1, 0, 0};
    const Vec3 triangleTangent = Vec3(1, -1, 0).normalized();
    const Vec3 sharedTangent = (squareTangent * 3 + triangleTangent).normalized();
    const VecVec3 texturedMeshTangents {
        squareTangent, sharedTangent, sharedTangent, squareTangent, triangleTangent};

    void checkTangents(const VecVec3& expectedTangents)
    {
        model.computeTangents();
        EXPECT_EQ(expectedTangents, model.getVtangents());

        VecVec3 expectedBitangents;
        for (const auto& tangent : expectedTangents)
        {
            expectedBitangents.push_back(cross(Vec3(0, 0, 1), tangent));
        }
        EXPECT_EQ(expectedBitangents, model.getVbitangents());
    }

    /// Put edges, triangles and quads before the others, where each corner in turn is out of range
    void addOutOfRangeElements()
    {
        auto edges = model.d_edges.getValue();
        auto triangles = model.d_triangles.getValue();
        auto quads = model.d_quads.getValue();
        const auto nbVertices = static_cast<sofa::Index>(model.getVertices().size());
        for (const sofa::Index outOfRange : {sofa::InvalidID, nbVertices + 3, nbVertices})
        {
            for (sofa::Size corner = 0; corner < Edge::size(); ++corner)
            {
                Edge edge(1, 2);
                edge[corner] = outOfRange;
                edges.insert(edges.begin(), edge);
            }
            for (sofa::Size corner = 0; corner < Triangle::size(); ++corner)
            {
                Triangle triangle(1, 2, 3);
                triangle[corner] = outOfRange;
                triangles.insert(triangles.begin(), triangle);
            }
            for (sofa::Size corner = 0; corner < Quad::size(); ++corner)
            {
                Quad quad(1, 2, 3, 0);
                quad[corner] = outOfRange;
                quads.insert(quads.begin(), quad);
            }
        }
        model.d_edges.setValue(edges);
        model.d_triangles.setValue(triangles);
        model.d_quads.setValue(quads);
    }

    std::string exportOBJ()
    {
        std::ostringstream stream;
        sofa::Index vindex = 0, nindex = 0, tindex = 0;
        int count = 0;
        model.exportOBJ("mesh", &stream, nullptr, vindex, nindex, tindex, count);
        return stream.str();
    }
};

TEST_F(VisualModelImplGeometry_test, normals)
{
    EXPECT_MSG_NOEMIT(Warning);
    setFoldedMesh();
    checkNormals(foldedMeshNormals);
}

TEST_F(VisualModelImplGeometry_test, normalsOfSplitVertices)
{
    EXPECT_MSG_NOEMIT(Warning);
    setSplitFoldedMesh();
    checkNormals(splitFoldedMeshNormals);
}

TEST_F(VisualModelImplGeometry_test, tangents)
{
    EXPECT_MSG_NOEMIT(Warning);
    setTexturedMesh();
    model.computeNormals();
    checkTangents(texturedMeshTangents);
}

TEST_F(VisualModelImplGeometry_test, normalsIgnoreOutOfRangeElements)
{
    setFoldedMesh();
    addOutOfRangeElements();
    checkNormals(foldedMeshNormals);
}

TEST_F(VisualModelImplGeometry_test, normalsOfSplitVerticesIgnoreOutOfRangeElements)
{
    setSplitFoldedMesh();
    addOutOfRangeElements();
    checkNormals(splitFoldedMeshNormals);
}

/// The vertices of the triangle have no normal index: only the quad is left
TEST_F(VisualModelImplGeometry_test, normalsWithoutAllNormalIndices)
{
    setSplitFoldedMesh();
    model.d_vertNormIdx.setValue({0, 1, 2, 3});
    checkNormals({quadNormals[0].normalized(), quadNormals[1].normalized(),
                  quadNormals[2].normalized(), quadNormals[3].normalized(),
                  Vec3(), Vec3(), Vec3()});
}

TEST_F(VisualModelImplGeometry_test, tangentsIgnoreOutOfRangeElements)
{
    setTexturedMesh();
    model.computeNormals();
    addOutOfRangeElements();
    checkTangents(texturedMeshTangents);
}

/// The last vertex has no texture coordinates, or no normal: only the square is left
TEST_F(VisualModelImplGeometry_test, tangentsWithoutAllTexCoordsOrNormals)
{
    const VecVec3 expectedTangents {
        squareTangent, squareTangent, squareTangent, squareTangent, Vec3()};

    setTexturedMesh();
    model.computeNormals();
    auto texCoords = model.d_vtexcoords.getValue();
    texCoords.pop_back();
    model.d_vtexcoords.setValue(texCoords);
    checkTangents(expectedTangents);

    setTexturedMesh();
    auto normals = model.m_vnormals.getValue();
    normals.pop_back();
    model.m_vnormals.setValue(normals);
    checkTangents(expectedTangents);
}

/// The range of the elements is not checked again as long as they do not change
TEST_F(VisualModelImplGeometry_test, outOfRangeElementsAddedLaterAreIgnored)
{
    setFoldedMesh();
    checkNormals(foldedMeshNormals);
    addOutOfRangeElements();
    checkNormals(foldedMeshNormals);

    setTexturedMesh();
    model.computeNormals();
    checkTangents(texturedMeshTangents);
    addOutOfRangeElements();
    checkTangents(texturedMeshTangents);
}

/// A linked Data changes only when its value is read
TEST_F(VisualModelImplGeometry_test, outOfRangeElementsAddedLaterInLinkedDataAreIgnored)
{
    setFoldedMesh();
    Data<VisualModelImpl::VecVisualTriangle> triangles;
    triangles.setValue({Triangle(1, 4, 2)});
    model.d_triangles.setParent(&triangles);
    checkNormals(foldedMeshNormals);

    triangles.setValue({Triangle(1, 4, 2), Triangle(1, 2, 5)});
    checkNormals(foldedMeshNormals);

    model.d_triangles.setParent(nullptr);
}

/// The last vertex disappears, but not the triangle using it: only the quad is left. The triangle
/// is back with its vertex.
TEST_F(VisualModelImplGeometry_test, elementsFollowTheNumberOfVertices)
{
    setFoldedMesh();
    checkNormals(foldedMeshNormals);

    const auto positions = model.m_positions.getValue();
    auto fewerPositions = positions;
    fewerPositions.pop_back();
    model.m_positions.setValue(fewerPositions);
    checkNormals({quadNormals[0].normalized(), quadNormals[1].normalized(),
                  quadNormals[2].normalized(), quadNormals[3].normalized()});

    model.m_positions.setValue(positions);
    checkNormals(foldedMeshNormals);
}

/// What is drawn is the Data itself, not a copy
TEST_F(VisualModelImplGeometry_test, elementsToDrawOfValidMesh)
{
    EXPECT_MSG_NOEMIT(Warning);
    setFoldedMesh();
    model.d_edges.setValue({Edge(1, 4)});
    updateVisual(model);
    EXPECT_EQ(&model.d_edges.getValue(), &model.getEdges());
    EXPECT_EQ(&model.d_triangles.getValue(), &model.getTriangles());
    EXPECT_EQ(&model.d_quads.getValue(), &model.getQuads());
}

/// The elements out of range are replaced in what is drawn, but not in the Data. The others keep
/// their index.
TEST_F(VisualModelImplGeometry_test, outOfRangeElementsAreNotDrawn)
{
    setFoldedMesh();
    model.d_edges.setValue({Edge(5, 0), Edge(1, 4)});
    model.d_triangles.setValue({Triangle(1, 4, 2), Triangle(1, sofa::InvalidID, 2)});
    model.d_quads.setValue({Quad(0, 1, 2, 5), Quad(0, 1, 2, 3)});
    updateVisual(model);
    EXPECT_EQ("0 0 1 4", toString(model.getEdges()));
    EXPECT_EQ("1 4 2 0 0 0", toString(model.getTriangles()));
    EXPECT_EQ("0 0 0 0 0 1 2 3", toString(model.getQuads()));

    EXPECT_EQ("5 0 1 4", toString(model.d_edges.getValue()));
    EXPECT_EQ("0 1 2 5 0 1 2 3", toString(model.d_quads.getValue()));
}

/// The renderers send the elements to the GPU again only if their revision changes. This must
/// happen when the last vertex disappears and when it is back, but not at each visual update.
TEST_F(VisualModelImplGeometry_test, elementsToDrawFollowTheNumberOfVertices)
{
    const auto update = [this]
    {
        const int previousRevision = model.d_triangles.getCounter();
        updateVisual(model);
        return model.d_triangles.getCounter() != previousRevision;
    };

    setFoldedMesh();
    EXPECT_FALSE(update());
    EXPECT_FALSE(update());
    EXPECT_EQ("1 4 2", toString(model.getTriangles()));

    const auto positions = model.m_positions.getValue();
    auto fewerPositions = positions;
    fewerPositions.pop_back();
    model.m_positions.setValue(fewerPositions);
    EXPECT_TRUE(update());
    EXPECT_FALSE(update());
    EXPECT_EQ("0 0 0", toString(model.getTriangles()));
    EXPECT_EQ("0 1 2 3", toString(model.getQuads()));

    model.m_positions.setValue(positions);
    EXPECT_TRUE(update());
    EXPECT_FALSE(update());
    EXPECT_EQ("1 4 2", toString(model.getTriangles()));
}

TEST_F(VisualModelImplGeometry_test, outOfRangeElementsAreNotExported)
{
    setSplitFoldedMesh();
    model.d_edges.setValue({Edge(1, 4)});
    model.computeNormals();
    const std::string validMesh = exportOBJ();
    EXPECT_NE(std::string::npos, validMesh.find("\nf "));

    addOutOfRangeElements();
    model.computeNormals();
    EXPECT_EQ(validMesh, exportOBJ());
}

/// The normals, the tangents and the elements to draw are computed at each visual update
TEST_F(VisualModelImplGeometry_test, outOfRangeElementsAreReportedOnce)
{
    setTexturedMesh();
    addOutOfRangeElements();

    // msg_warning_once knows the emitters by their address, in each thread. In a new thread, it
    // cannot take this model for one of the previous tests, which had the same address.
    std::thread([this]
    {
        for (const auto compute :
             {&VisualModelImpl::computeNormals, &VisualModelImpl::computeTangents})
        {
            {
                EXPECT_MSG_EMIT(Warning);
                (model.*compute)();
            }
            {
                EXPECT_MSG_NOEMIT(Warning);
                (model.*compute)();
            }
        }
        {
            EXPECT_MSG_EMIT(Warning); // for the elements to draw
            updateVisual(model);
        }
        {
            EXPECT_MSG_NOEMIT(Warning);
            updateVisual(model);
        }
    }).join();
}

/// Visual model whose mesh comes from a topology. When an element is removed, the last one takes
/// its index, and the last vertices take the indices of its vertices, as no other element uses them.
struct VisualModelImplTopology_test : public testing::BaseTest
{
    using VisualModelImpl = component::visual::VisualModelImpl;

    const simulation::Node::SPtr root =
        simulation::MainSimulation::getSimulation()->createNewGraph("root");

    void doTearDown() override { simulation::node::unload(root); }

    template<class Component>
    typename Component::SPtr addComponent()
    {
        const auto component = core::objectmodel::New<Component>();
        root->addObject(component);
        return component;
    }

    VisualModelImpl::SPtr addVisualModel(const sofa::Size nbVertices)
    {
        const VisualModelImpl::SPtr model = addComponent<StubVisualModelImpl>();
        model->m_positions.setValue(VisualModelImpl::VecCoord(nbVertices));
        simulation::node::initRoot(root.get());
        updateVisual(*model);
        return model;
    }

    /// First vertex of each element, divided by its number of vertices
    const type::vector<sofa::Index> elements {0, 1, 2, 3, 6, 5, 4};

    /// The first removal changes the vertices of the element 4. It is then the last element, which
    /// takes the index 1. All this happens before the next visual update.
    const type::vector<sofa::Index> removedElements {0, 5, 1};
};

TEST_F(VisualModelImplTopology_test, trianglesRemovedBetweenVisualUpdates)
{
    using namespace component::topology::container::dynamic;
    const auto container = addComponent<TriangleSetTopologyContainer>();
    const auto modifier = addComponent<TriangleSetTopologyModifier>();
    container->setNbPoints(21);
    for (const auto i : elements)
    {
        container->addTriangle(3 * i, 3 * i + 1, 3 * i + 2);
    }
    const auto model = addVisualModel(21);
    EXPECT_EQ(toString(container->getTriangles()), toString(model->d_triangles.getValue()));

    for (const auto i : removedElements)
    {
        modifier->removeTriangles({i}, true, true);
    }
    updateVisual(*model);
    EXPECT_EQ(4, container->getNbTriangles());
    EXPECT_EQ(toString(container->getTriangles()), toString(model->d_triangles.getValue()));
}

TEST_F(VisualModelImplTopology_test, quadsRemovedBetweenVisualUpdates)
{
    using namespace component::topology::container::dynamic;
    const auto container = addComponent<QuadSetTopologyContainer>();
    const auto modifier = addComponent<QuadSetTopologyModifier>();
    container->setNbPoints(28);
    for (const auto i : elements)
    {
        container->addQuad(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3);
    }
    const auto model = addVisualModel(28);
    EXPECT_EQ(toString(container->getQuads()), toString(model->d_quads.getValue()));

    for (const auto i : removedElements)
    {
        modifier->removeQuads({i}, true, true);
    }
    updateVisual(*model);
    EXPECT_EQ(4, container->getNbQuads());
    EXPECT_EQ(toString(container->getQuads()), toString(model->d_quads.getValue()));
}

} //sofa
