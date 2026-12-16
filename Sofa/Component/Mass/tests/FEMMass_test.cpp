/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it     *
* under the terms of the GNU General Public License as published by the Free  *
* Software Foundation; either version 2 of the License, or (at your option)   *
* any later version.                                                          *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT *
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for    *
* more details.                                                               *
*                                                                             *
* You should have received a copy of the GNU General Public License along     *
* with this program. If not, see <http://www.gnu.org/licenses/>.              *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/
#include <gtest/gtest.h>
#include <sofa/component/mass/FEMMass.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/component/topology/container/constant/MeshTopology.h>
#include <sofa/core/behavior/BaseLocalMassMatrix.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/testing/BaseSimulationTest.h>
#include <sofa/testing/LinearCongruentialRandomGenerator.h>

#include <algorithm>
#include <map>
#include <set>

namespace sofa::component::mass::testing
{

using MeshTopology = sofa::component::topology::container::constant::MeshTopology;

namespace
{
struct MatrixDiagonalCheckerAccumulator : public sofa::core::behavior::MassMatrixAccumulator
{
    bool hasOffDiagonalNonZero { false };
    bool hasDiagonalNonZero { false };
    double tolerance { 1e-12 };

    void checkEntry(sofa::SignedIndex row, sofa::SignedIndex col, double value)
    {
        if (std::abs(value) > tolerance)
        {
            if (row == col)
            {
                hasDiagonalNonZero = true;
            }
            else
            {
                hasOffDiagonalNonZero = true;
            }
        }
    }

    void add(sofa::SignedIndex row, sofa::SignedIndex col, float value) override
    {
        checkEntry(row, col, static_cast<double>(value));
    }

    void add(sofa::SignedIndex row, sofa::SignedIndex col, double value) override
    {
        checkEntry(row, col, value);
    }

    void clear() override
    {
        hasOffDiagonalNonZero = false;
        hasDiagonalNonZero = false;
    }
};
} // namespace

template <typename MassParam>
struct FEMMassLumpingTest : public sofa::testing::BaseSimulationTest
{
    using DataTypes = typename MassParam::DataTypes;
    using ElementType = typename MassParam::ElementType;
    using FEMMassType = FEMMass<DataTypes, ElementType>;
    using DOF = sofa::component::statecontainer::MechanicalObject<DataTypes>;

    typename simulation::Node::SPtr m_node;
    typename DOF::SPtr m_dof;
    typename FEMMassType::SPtr m_mass;
    typename MeshTopology::SPtr m_topology;
    typename NodalMassDensity<sofa::Real_t<DataTypes>>::SPtr m_nodalDensity;

    void doSetUp() override
    {
        sofa::simulation::Simulation* simu = sofa::simulation::getSimulation();
        ASSERT_NE(simu, nullptr);

        m_node = simu->createNewGraph("root");
        m_dof = sofa::core::objectmodel::New<DOF>();
        m_node->addObject(m_dof);

        m_topology = sofa::core::objectmodel::New<MeshTopology>();
        m_node->addObject(m_topology);

        // Define a simple mesh element with distinct connected vertices
        m_topology->addEdge(0, 1);
        m_topology->addTriangle(0, 1, 2);
        m_topology->addQuad(0, 1, 2, 3);
        m_topology->addTetra(0, 1, 2, 3);
        m_topology->addHexa(0, 1, 2, 3, 4, 5, 6, 7);

        m_nodalDensity = sofa::core::objectmodel::New<NodalMassDensity<sofa::Real_t<DataTypes>>>();
        m_node->addObject(m_nodalDensity);

        m_mass = sofa::core::objectmodel::New<FEMMassType>();
        m_node->addObject(m_mass);

        m_dof->resize(8);
        typename DOF::WriteVecCoord x = m_dof->writePositions();
        sofa::testing::LinearCongruentialRandomGenerator lcg(96547);
        for (std::size_t i = 0; i < 8; ++i)
        {
            DataTypes::set(x[i],
                           lcg.generateInUnitRange<sofa::Real_t<DataTypes>>(),
                           lcg.generateInUnitRange<sofa::Real_t<DataTypes>>(),
                           lcg.generateInUnitRange<sofa::Real_t<DataTypes>>());
        }
    }
};

template<class TDataTypes, class TElementType>
struct MassParam
{
    using DataTypes = TDataTypes;
    using ElementType = TElementType;
};

using ElementMassTypes = ::testing::Types<
    MassParam<defaulttype::Vec1Types, sofa::geometry::Edge>,
    MassParam<defaulttype::Vec2Types, sofa::geometry::Edge>,
    MassParam<defaulttype::Vec3Types, sofa::geometry::Edge>,
    MassParam<defaulttype::Vec2Types, sofa::geometry::Triangle>,
    MassParam<defaulttype::Vec3Types, sofa::geometry::Triangle>,
    MassParam<defaulttype::Vec2Types, sofa::geometry::Quad>,
    MassParam<defaulttype::Vec3Types, sofa::geometry::Quad>,
    MassParam<defaulttype::Vec3Types, sofa::geometry::Tetrahedron>,
    MassParam<defaulttype::Vec3Types, sofa::geometry::Hexahedron>
    // MassParam<defaulttype::Vec3Types, sofa::geometry::Prism>,
    // MassParam<defaulttype::Vec3Types, sofa::geometry::Pyramid>
>;

TYPED_TEST_SUITE(FEMMassLumpingTest, ElementMassTypes);

TYPED_TEST(FEMMassLumpingTest, ConsistentMassMatrixIsNotDiagonal)
{
    this->m_mass->d_lumping.setValue(false);
    sofa::simulation::node::initRoot(this->m_node.get());

    EXPECT_FALSE(this->m_mass->isDiagonal());

    MatrixDiagonalCheckerAccumulator accumulator;
    this->m_mass->buildMassMatrix(&accumulator);

    EXPECT_TRUE(accumulator.hasDiagonalNonZero) << "Consistent mass matrix should contain diagonal entries.";
    EXPECT_TRUE(accumulator.hasOffDiagonalNonZero) << "Consistent mass matrix must have non-zero off-diagonal entries.";
}

TYPED_TEST(FEMMassLumpingTest, LumpedMassMatrixIsDiagonal)
{
    this->m_mass->d_lumping.setValue(true);
    sofa::simulation::node::initRoot(this->m_node.get());

    EXPECT_TRUE(this->m_mass->isDiagonal());

    MatrixDiagonalCheckerAccumulator accumulator;
    this->m_mass->buildMassMatrix(&accumulator);

    EXPECT_TRUE(accumulator.hasDiagonalNonZero) << "Lumped mass matrix must contain diagonal entries.";
    EXPECT_FALSE(accumulator.hasOffDiagonalNonZero) << "Lumped mass matrix must not contain any off-diagonal entries.";
}

namespace
{
struct DenseMatrixAccumulator : public sofa::core::behavior::MassMatrixAccumulator
{
    std::map<std::pair<sofa::SignedIndex, sofa::SignedIndex>, double> entries;

    void add(sofa::SignedIndex row, sofa::SignedIndex col, float value) override
    {
        add(row, col, static_cast<double>(value));
    }

    void add(sofa::SignedIndex row, sofa::SignedIndex col, double value) override
    {
        entries[{row, col}] += value;
    }

    void clear() override { entries.clear(); }

    double operator()(sofa::SignedIndex row, sofa::SignedIndex col) const
    {
        const auto it = entries.find({row, col});
        return it != entries.end() ? it->second : 0.;
    }
};

/// Checks all the entries of the mass matrix of a single element: the reference element, scaled
/// by a different factor along each axis. `expected(i, j)` is the expected entry for the nodes i
/// and j, in the reference element.
template<class ElementType>
void testElementMassMatrix(const sofa::type::vector<SReal>& nodalMassDensity, const auto& expected,
                           bool lumping = false)
{
    using DataTypes = defaulttype::Vec3Types;
    using FiniteElement = sofa::fem::FiniteElement<ElementType, DataTypes>;
    static constexpr auto nbNodes = ElementType::NumberOfNodes;
    const sofa::type::Vec3 scale { 2, 3, 5 };

    const auto root = sofa::simulation::getSimulation()->createNewGraph("root");

    const auto state = sofa::core::objectmodel::New<sofa::component::statecontainer::MechanicalObject<DataTypes>>();
    root->addObject(state);
    state->resize(nbNodes);

    double jacobian = 1;
    for (sofa::Size d = 0; d < FiniteElement::TopologicalDimension; ++d)
    {
        jacobian *= scale[d];
    }

    sofa::topology::Element<ElementType> element;
    {
        auto x = state->writePositions();
        for (sofa::Size i = 0; i < nbNodes; ++i)
        {
            element[i] = i;
            x[i].clear();
            for (sofa::Size d = 0; d < FiniteElement::TopologicalDimension; ++d)
            {
                x[i][d] = scale[d] * FiniteElement::referenceElementNodes[i][d];
            }
        }
    }

    const auto topology = sofa::core::objectmodel::New<MeshTopology>();
    root->addObject(topology);
    topology->template get<ElementType>()->setValue({element});

    const auto density = sofa::core::objectmodel::New<NodalMassDensity<SReal>>();
    density->d_property.setValue(nodalMassDensity);
    root->addObject(density);

    const auto mass = sofa::core::objectmodel::New<FEMMass<DataTypes, ElementType>>();
    mass->d_lumping.setValue(lumping);
    root->addObject(mass);

    sofa::simulation::node::initRoot(root.get());
    ASSERT_FALSE(mass->isComponentStateInvalid());

    DenseMatrixAccumulator matrix;
    mass->buildMassMatrix(&matrix);

    for (sofa::Size i = 0; i < nbNodes; ++i)
    {
        for (sofa::Size j = 0; j < nbNodes; ++j)
        {
            for (sofa::Size d = 0; d < 3; ++d)
            {
                EXPECT_NEAR(matrix(3 * i + d, 3 * j + d), jacobian * expected(i, j), 1e-11)
                    << "nodes " << i << " and " << j << ", component " << d;
            }
        }
    }
}

template<class ElementType>
constexpr auto referenceNodes = sofa::fem::FiniteElement<ElementType, defaulttype::Vec3Types>::referenceElementNodes;

/// Integral over [-1, 1] of the product of the linear shape functions of the nodes a and b
double linearEdgeEntry(double a, double b)
{
    return a == b ? 2. / 3. : 1. / 3.;
}

/// Integral over [-1, 1] of the product of the quadratic shape functions of the nodes a and b
double quadraticEdgeEntry(double a, double b)
{
    if (a == 0 && b == 0) return 16. / 15.;
    if (a == 0 || b == 0) return 2. / 15.;
    return a == b ? 4. / 15. : -1. / 15.;
}

/// The matrix of an edge, a quad or a hexahedron is the tensor product of matrices of edges
template<class ElementType>
void testTensorProductElement(double (*edgeEntry)(double, double))
{
    testElementMassMatrix<ElementType>({1}, [&](sofa::Size i, sofa::Size j)
    {
        const auto& nodes = referenceNodes<ElementType>;
        double entry = 1;
        for (sofa::Size d = 0; d < nodes[i].size(); ++d)
        {
            entry *= edgeEntry(nodes[i][d], nodes[j][d]);
        }
        return entry;
    });
}

/// The vertices of the simplex defining a node: a single one for a vertex, two for a mid-edge node
template<class ElementType>
std::set<sofa::Size> simplexVertices(sofa::Size node)
{
    const auto& q = referenceNodes<ElementType>[node];
    std::set<sofa::Size> vertices;
    double l0 = 1;
    for (sofa::Size d = 0; d < q.size(); ++d)
    {
        l0 -= q[d];
        if (q[d] > 0) vertices.insert(d + 1);
    }
    if (l0 > 0) vertices.insert(0);
    return vertices;
}

struct QuadraticSimplexEntries
{
    double sameVertex, differentVertices;
    double vertexOnEdge, vertexOutOfEdge;
    double sameEdge, adjacentEdges, oppositeEdges;
};

template<class ElementType>
void testQuadraticSimplex(const QuadraticSimplexEntries& entries)
{
    testElementMassMatrix<ElementType>({1}, [&](sofa::Size i, sofa::Size j)
    {
        const auto a = simplexVertices<ElementType>(i);
        const auto b = simplexVertices<ElementType>(j);
        const auto nbShared = std::ranges::count_if(a, [&b](auto v) { return b.contains(v); });

        if (a.size() == 1 && b.size() == 1)
            return nbShared == 1 ? entries.sameVertex : entries.differentVertices;
        if (a.size() != b.size())
            return nbShared == 1 ? entries.vertexOnEdge : entries.vertexOutOfEdge;
        return nbShared == 2 ? entries.sameEdge
            : nbShared == 1 ? entries.adjacentEdges : entries.oppositeEdges;
    });
}
} // namespace

TEST(FEMMass, edgeEntries)
{
    testTensorProductElement<sofa::geometry::Edge>(linearEdgeEntry);
}

TEST(FEMMass, quadEntries)
{
    testTensorProductElement<sofa::geometry::Quad>(linearEdgeEntry);
}

TEST(FEMMass, hexahedronEntries)
{
    testTensorProductElement<sofa::geometry::Hexahedron>(linearEdgeEntry);
}

TEST(FEMMass, quadraticEdgeEntries)
{
    testTensorProductElement<sofa::geometry::QuadraticEdge>(quadraticEdgeEntry);
}

TEST(FEMMass, quadraticQuadEntries)
{
    testTensorProductElement<sofa::geometry::QuadraticQuad>(quadraticEdgeEntry);
}

TEST(FEMMass, quadraticHexahedronEntries)
{
    testTensorProductElement<sofa::geometry::QuadraticHexahedron>(quadraticEdgeEntry);
}

/// A/6 on the diagonal, A/12 elsewhere
TEST(FEMMass, triangleEntries)
{
    constexpr double area = 1. / 2.;
    testElementMassMatrix<sofa::geometry::Triangle>({1},
        [](sofa::Size i, sofa::Size j) { return i == j ? area / 6. : area / 12.; });
}

/// V/10 on the diagonal, V/20 elsewhere
TEST(FEMMass, tetrahedronEntries)
{
    constexpr double volume = 1. / 6.;
    testElementMassMatrix<sofa::geometry::Tetrahedron>({1},
        [](sofa::Size i, sofa::Size j) { return i == j ? volume / 10. : volume / 20.; });
}

/// With a density interpolated from the nodes, the integrand is a polynomial of degree 3:
/// the integral of N_i * N_j * N_k is V/20 if i=j=k, V/60 if two are equal, V/120 otherwise
TEST(FEMMass, tetrahedronEntriesWithVaryingDensity)
{
    constexpr double volume = 1. / 6.;
    const sofa::type::vector<SReal> density { 1, 2, 4, 8 };
    testElementMassMatrix<sofa::geometry::Tetrahedron>(density,
        [&density](sofa::Size i, sofa::Size j)
        {
            double entry = 0;
            for (sofa::Size k = 0; k < 4; ++k)
            {
                const auto nbDistinct = std::set<sofa::Size>{i, j, k}.size();
                entry += density[k] * volume / (nbDistinct == 1 ? 20. : nbDistinct == 2 ? 60. : 120.);
            }
            return entry;
        });
}

/// The matrix of a prism is the tensor product of the matrices of a triangle and an edge
TEST(FEMMass, prismEntries)
{
    testElementMassMatrix<sofa::geometry::Prism>({1}, [](sofa::Size i, sofa::Size j)
    {
        const double triangle = i % 3 == j % 3 ? 1. / 12. : 1. / 24.;
        const double edge = i / 3 == j / 3 ? 1. / 3. : 1. / 6.;
        return triangle * edge;
    });
}

TEST(FEMMass, pyramidEntries)
{
    constexpr double volume = 8. / 3.;
    testElementMassMatrix<sofa::geometry::Pyramid>({1}, [](sofa::Size i, sofa::Size j)
    {
        if (i == 4 && j == 4) return volume / 10.;
        if (i == 4 || j == 4) return volume * 3. / 80.;
        if (i == j) return volume / 15.;
        const bool isBaseDiagonal = (i + 2) % 4 == j;
        return isBaseDiagonal ? volume / 60. : volume / 30.;
    });
}

TEST(FEMMass, quadraticTriangleEntries)
{
    constexpr double s = (1. / 2.) / 180.;
    testQuadraticSimplex<sofa::geometry::QuadraticTriangle>({
        .sameVertex = 6 * s, .differentVertices = -s,
        .vertexOnEdge = 0, .vertexOutOfEdge = -4 * s,
        .sameEdge = 32 * s, .adjacentEdges = 16 * s, .oppositeEdges = 0 /* not in a triangle */});
}

TEST(FEMMass, quadraticTetrahedronEntries)
{
    constexpr double s = (1. / 6.) / 420.;
    testQuadraticSimplex<sofa::geometry::QuadraticTetrahedron>({
        .sameVertex = 6 * s, .differentVertices = s,
        .vertexOnEdge = -4 * s, .vertexOutOfEdge = -6 * s,
        .sameEdge = 32 * s, .adjacentEdges = 16 * s, .oppositeEdges = 8 * s});
}

namespace
{
/// The matrix must be diagonal. `expected(i)` is the expected entry of the node i.
template<class ElementType>
void testLumpedElement(const auto& expected)
{
    testElementMassMatrix<ElementType>({1},
        [&](sofa::Size i, sofa::Size j) { return i == j ? expected(i) : 0.; }, true);
}

/// The lumped matrix of a quadratic edge, quad or hexahedron corresponds to the Simpson's rule
template<class ElementType>
void testLumpedQuadraticTensorProductElement()
{
    testLumpedElement<ElementType>([](sofa::Size i)
    {
        double entry = 1;
        for (const auto q : referenceNodes<ElementType>[i])
        {
            entry *= q == 0 ? 4. / 3. : 1. / 3.;
        }
        return entry;
    });
}
} // namespace

TEST(FEMMass, lumpedTetrahedronEntries)
{
    constexpr double volume = 1. / 6.;
    testLumpedElement<sofa::geometry::Tetrahedron>([](sofa::Size) { return volume / 4.; });
}

TEST(FEMMass, lumpedQuadraticEdgeEntries)
{
    testLumpedQuadraticTensorProductElement<sofa::geometry::QuadraticEdge>();
}

TEST(FEMMass, lumpedQuadraticQuadEntries)
{
    testLumpedQuadraticTensorProductElement<sofa::geometry::QuadraticQuad>();
}

TEST(FEMMass, lumpedQuadraticHexahedronEntries)
{
    testLumpedQuadraticTensorProductElement<sofa::geometry::QuadraticHexahedron>();
}

/// The sum of the rows would be zero at the vertices
TEST(FEMMass, lumpedQuadraticTriangleEntries)
{
    constexpr double area = 1. / 2.;
    testLumpedElement<sofa::geometry::QuadraticTriangle>(
        [](sofa::Size i) { return i < 3 ? area / 19. : area * 16. / 57.; });
}

/// The sum of the rows would be negative at the vertices
TEST(FEMMass, lumpedQuadraticTetrahedronEntries)
{
    constexpr double volume = 1. / 6.;
    testLumpedElement<sofa::geometry::QuadraticTetrahedron>(
        [](sofa::Size i) { return i < 4 ? volume / 36. : volume * 4. / 27.; });
}

} // namespace sofa::component::mass::testing
