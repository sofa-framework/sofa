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
#include <sofa/testing/TestMessageHandler.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetGeometryAlgorithms.h>
#include <sofa/core/behavior/MechanicalState.h>

#include <random>
#include <set>
#include <sstream>

using namespace sofa::component::topology::container::dynamic;
using namespace sofa::testing;

namespace
{

using sofa::Index;
using sofa::type::Vec3;
using Real = SReal;
using GeoAlgo = TriangleSetGeometryAlgorithms<sofa::defaulttype::Vec3Types>;

/// Result of computeSegmentTriangulationIntersections
struct Path
{
    bool ret = false;
    sofa::type::vector<Index> tris;
    sofa::type::vector<Index> edges;
    sofa::type::vector<Real> coords;
};

/**
 * Tests of the incision path computation (computeSegmentTriangulationIntersections and computeIncisionPath).
 * Instead of hand-copied expected values, every computed path is checked against invariants that any valid path must
 * satisfy, on many segments: all centroid pairs, segments through vertices, scaled and curved meshes.
 */
class TriangleIncisionPath_test : public BaseTest
{
public:
    bool load(const std::string& filename)
    {
        m_scene = std::make_unique<fake_TopologyScene>(filename, sofa::geometry::ElementType::TRIANGLE);
        const auto node = m_scene->getNode();
        m_topo = node->get<TriangleSetTopologyContainer>(sofa::core::objectmodel::BaseContext::SearchDown);
        m_geo = node->get<GeoAlgo>(sofa::core::objectmodel::BaseContext::SearchDown);
        return m_topo != nullptr && m_geo != nullptr;
    }

    /// Multiply all positions by @param s
    void scaleMesh(Real s)
    {
        auto* mstate = m_scene->getNode()->get<sofa::core::behavior::MechanicalState<sofa::defaulttype::Vec3Types>>(sofa::core::objectmodel::BaseContext::SearchDown);
        auto* data = mstate->write(sofa::core::vec_id::write_access::position);
        for (auto& p : *data->beginEdit())
            p *= s;
        data->endEdit();
    }

    Vec3 pos(Index p) const { return Vec3(m_geo->getPointPosition(p)); }
    Vec3 center(Index t) const { return Vec3(m_geo->computeTriangleCenter(t)); }

    /// Triangle containing @param p, brute force. Only for planar meshes.
    Index locate(const Vec3& p) const
    {
        for (Index t = 0; t < m_topo->getNbTriangles(); ++t)
        {
            const auto b = m_geo->computeTriangleBarycentricCoordinates(t, p);
            if (b[0] >= 0 && b[1] >= 0 && b[2] >= 0)
                return t;
        }
        return sofa::InvalidID;
    }

    bool isInteriorVertex(Index v) const
    {
        for (const auto e : m_topo->getEdgesAroundVertex(v))
        {
            if (m_topo->getTrianglesAroundEdge(e).size() != 2)
                return false;
        }
        return true;
    }

    Path computePath(const Vec3& A, const Vec3& B, Index ta, Index tb) const
    {
        Path p;
        p.ret = m_geo->computeSegmentTriangulationIntersections(A, B, ta, tb, p.tris, p.edges, p.coords);
        return p;
    }

    std::vector<std::pair<Index, Index>> allPairs() const
    {
        std::vector<std::pair<Index, Index>> pairs;
        for (Index a = 0; a < m_topo->getNbTriangles(); ++a)
            for (Index b = 0; b < m_topo->getNbTriangles(); ++b)
                if (a != b)
                    pairs.emplace_back(a, b);
        return pairs;
    }

    std::vector<std::pair<Index, Index>> randomPairs(std::size_t n) const
    {
        std::mt19937 gen(42);
        std::uniform_int_distribution<Index> dist(0, Index(m_topo->getNbTriangles() - 1));
        std::vector<std::pair<Index, Index>> pairs;
        while (pairs.size() < n)
        {
            const Index a = dist(gen), b = dist(gen);
            if (a != b)
                pairs.emplace_back(a, b);
        }
        return pairs;
    }

    /** Returns an empty string if the path is valid:
     * it starts in ta, ends in tb, never visits a triangle twice, its intersection points are on [AB] (within @param relTol * |AB|)
     * and ordered from A to B. With @param strict (A and B inside their triangle, no vertex crossed), each edge is shared by
     * the 2 consecutive triangles.
     */
    std::string checkPath(const Vec3& A, const Vec3& B, Index ta, Index tb, const Path& p, bool strict, Real relTol) const
    {
        if (!p.ret) return "returned false";
        if (p.tris.empty() || p.tris.front() != ta) return "does not start in ta";
        if (p.tris.back() != tb) return "does not end in tb";
        if (std::set<Index>(p.tris.begin(), p.tris.end()).size() != p.tris.size()) return "visits a triangle twice";
        if (p.edges.size() != p.coords.size()) return "edges and coords sizes differ";
        if (strict && p.edges.size() + 1 != p.tris.size()) return "nbr edges != nbr triangles - 1";

        const Vec3 AB = B - A;
        const Real L = AB.norm();
        Real lastParam = -1;
        for (std::size_t i = 0; i < p.edges.size(); ++i)
        {
            const auto& e = m_topo->getEdge(p.edges[i]);
            const Vec3 P = pos(e[0]) * p.coords[i] + pos(e[1]) * (1 - p.coords[i]);
            const Real param = sofa::type::dot(P - A, AB) / (L * L);
            if ((A + AB * param - P).norm() > relTol * L) return "intersection point not on [AB]";
            if (param < -relTol || param > 1 + relTol) return "intersection point outside [AB]";
            if (param < lastParam - relTol) return "intersection points not ordered from A to B";
            lastParam = param;

            if (strict)
            {
                const auto& e0 = m_topo->getEdgesInTriangle(p.tris[i]);
                const auto& e1 = m_topo->getEdgesInTriangle(p.tris[i + 1]);
                if (std::find(e0.begin(), e0.end(), p.edges[i]) == e0.end() || std::find(e1.begin(), e1.end(), p.edges[i]) == e1.end())
                    return "edge not shared by consecutive triangles";
            }
        }
        return "";
    }

    /** Returns an empty string if the points to add are valid: unique keys, coefficients summing to 1, positions on [AB],
     * and new point ids used once and contiguous from the current number of points.
     */
    std::string checkPointsToAdd(const Vec3& A, const Vec3& B, const sofa::type::vector<std::shared_ptr<PointToAdd>>& ptas, Real relTol) const
    {
        if (ptas.empty()) return "no point to add";
        std::set<Index> newIds;
        std::size_t nbrNewIds = 0;
        const Vec3 AB = B - A;
        const Real L = AB.norm();
        for (const auto& pta : ptas)
        {
            for (const auto& other : ptas)
                if (other != pta && other->hasSameAncestors(*pta)) return "2 points with the same ancestors";
            Real sum = 0;
            Vec3 P;
            for (std::size_t k = 0; k < pta->getAncestors().size(); ++k)
            {
                sum += pta->getCoefs()[k];
                P += pos(pta->getAncestors()[k]) * pta->getCoefs()[k];
            }
            if (std::abs(sum - 1) > 1e-9) return "coefficients do not sum to 1";
            const Real param = sofa::type::dot(P - A, AB) / (L * L);
            if ((A + AB * param - P).norm() > relTol * L) return "point not on [AB]";

            if (pta->getAncestorType() != sofa::geometry::ElementType::POINT)
            {
                newIds.insert(pta->getIdPoint());
                nbrNewIds++;
            }
            if (pta->getIdClone() != sofa::InvalidID)
            {
                newIds.insert(pta->getIdClone());
                nbrNewIds++;
            }
        }
        const Index nbrPoints = Index(m_topo->getNbPoints());
        if (newIds.size() != nbrNewIds) return "new point id used twice";
        if (!newIds.empty() && (*newIds.begin() != nbrPoints || *newIds.rbegin() != nbrPoints + Index(nbrNewIds) - 1))
            return "new point ids not contiguous";
        return "";
    }

    static std::string describe(Index ta, Index tb, const Path& p)
    {
        std::ostringstream oss;
        oss << "ta: " << ta << " tb: " << tb << " | triangles: " << p.tris << " | edges: " << p.edges;
        return oss.str();
    }

    /// Counts failures, only reports the first ones to keep the output readable
    struct Failures
    {
        int count = 0;
        void add(const std::string& err, const std::string& context)
        {
            if (count++ < 5)
                ADD_FAILURE() << err << " -- " << context;
        }
    };

    std::unique_ptr<fake_TopologyScene> m_scene;
    TriangleSetTopologyContainer* m_topo = nullptr;
    GeoAlgo* m_geo = nullptr;
};


TEST_F(TriangleIncisionPath_test, segmentPath_allCentroidPairs)
{
    ASSERT_TRUE(load("mesh/square1.obj"));
    Failures f;
    const auto pairs = allPairs();
    for (const auto& [ta, tb] : pairs)
    {
        const auto p = computePath(center(ta), center(tb), ta, tb);
        const std::string err = checkPath(center(ta), center(tb), ta, tb, p, true, 1e-9);
        if (!err.empty()) f.add(err, describe(ta, tb, p));
    }
    EXPECT_EQ(f.count, 0) << "over " << pairs.size() << " segments";
}


TEST_F(TriangleIncisionPath_test, segmentPath_randomPairsLargeMesh)
{
    // this mesh is not perfectly flat (z up to 4e-6), hence the tolerance
    ASSERT_TRUE(load("mesh/square_2594_triangles.obj"));
    Failures f;
    for (const auto& [ta, tb] : randomPairs(1000))
    {
        const auto p = computePath(center(ta), center(tb), ta, tb);
        const std::string err = checkPath(center(ta), center(tb), ta, tb, p, true, 1e-5);
        if (!err.empty()) f.add(err, describe(ta, tb, p));
    }
    EXPECT_EQ(f.count, 0);
}


TEST_F(TriangleIncisionPath_test, segmentPath_scaleInvariance)
{
    ASSERT_TRUE(load("mesh/square1.obj"));
    const auto pairs = allPairs();
    std::vector<Path> ref;
    for (const auto& [ta, tb] : pairs)
        ref.push_back(computePath(center(ta), center(tb), ta, tb));

    for (const Real s : { 1e-4, 1e4 })
    {
        ASSERT_TRUE(load("mesh/square1.obj"));
        scaleMesh(s);
        Failures f;
        for (std::size_t i = 0; i < pairs.size(); ++i)
        {
            const auto [ta, tb] = pairs[i];
            const auto p = computePath(center(ta), center(tb), ta, tb);
            bool same = p.ret == ref[i].ret && p.tris == ref[i].tris && p.edges == ref[i].edges;
            for (std::size_t k = 0; same && k < p.coords.size(); ++k)
                same = std::abs(p.coords[k] - ref[i].coords[k]) < 1e-9;
            if (!same) f.add("path differs from the unit scale one", describe(ta, tb, p) + " vs " + describe(ta, tb, ref[i]));
        }
        EXPECT_EQ(f.count, 0) << "mesh scaled by " << s;
    }
}


TEST_F(TriangleIncisionPath_test, segmentPath_throughVertex)
{
    for (const std::string mesh : { "mesh/square1.obj", "mesh/square_2594_triangles.obj" })
    {
        ASSERT_TRUE(load(mesh));
        const Real relTol = (mesh == "mesh/square1.obj") ? 1e-9 : 1e-5;
        const Index step = m_topo->getNbPoints() > 100 ? 37 : 1;
        Failures f;
        int nbrTested = 0;
        for (Index v = 0; v < m_topo->getNbPoints(); v += step)
        {
            if (!isInteriorVertex(v))
                continue;
            const auto& fan = m_topo->getTrianglesAroundVertex(v);
            for (const auto t : fan)
            {
                const Vec3 dir = pos(v) - center(t);
                // A in the fan: the segment leaves its first triangle by v. A before the fan: v is crossed mid-path.
                for (const bool startInFan : { true, false })
                for (const Real factor : { 2.0, 3.0 })
                {
                    const Vec3 A = startInFan ? center(t) : Vec3(pos(v) - dir * factor);
                    const Vec3 B = pos(v) + dir * factor;
                    const Index ta = startInFan ? t : locate(A);
                    const Index tb = locate(B);
                    if (ta == sofa::InvalidID || tb == sofa::InvalidID || ta == tb)
                        continue;
                    if (!startInFan && std::find(fan.begin(), fan.end(), ta) != fan.end())
                        continue;

                    nbrTested++;
                    const auto p = computePath(A, B, ta, tb);
                    const std::string err = checkPath(A, B, ta, tb, p, false, relTol);
                    if (!err.empty()) f.add(err, describe(ta, tb, p) + " vertex: " + std::to_string(v));
                }
            }
        }
        EXPECT_GT(nbrTested, 50) << mesh;
        EXPECT_EQ(f.count, 0) << mesh << " over " << nbrTested << " segments";
    }
}


TEST_F(TriangleIncisionPath_test, segmentPath_closedCurvedMesh)
{
    ASSERT_TRUE(load("mesh/sphere_05.obj"));
    Failures f;
    int nbrTested = 0;
    // segments to triangles at most 2 rings away, as a tearing step would do
    for (Index ta = 0; ta < m_topo->getNbTriangles(); ++ta)
    {
        std::set<Index> rings;
        for (const auto v : m_topo->getTriangle(ta))
            for (const auto e : m_topo->getEdgesAroundVertex(v))
                for (const auto v2 : m_topo->getEdge(e))
                    for (const auto t : m_topo->getTrianglesAroundVertex(v2))
                        rings.insert(t);
        rings.erase(ta);

        for (const auto tb : rings)
        {
            nbrTested++;
            const auto p = computePath(center(ta), center(tb), ta, tb);
            if (!p.ret) f.add("returned false", describe(ta, tb, p));
            else if (p.tris.back() != tb) f.add("does not end in tb", describe(ta, tb, p));
            else if (std::set<Index>(p.tris.begin(), p.tris.end()).size() != p.tris.size()) f.add("visits a triangle twice", describe(ta, tb, p));
        }
    }
    EXPECT_EQ(f.count, 0) << "over " << nbrTested << " segments";
}


TEST_F(TriangleIncisionPath_test, segmentPath_invalidInputs)
{
    ASSERT_TRUE(load("mesh/square1.obj"));

    // same triangle
    EXPECT_FALSE(computePath(center(14), center(14), 14, 14).ret);

    // invalid triangle index
    {
        EXPECT_MSG_EMIT(Error);
        EXPECT_FALSE(computePath(center(14), center(13), 14, 1000).ret);
    }

    // ptB not inside ind_tb: the path from 14 to 10 goes through 13, which must not be accepted as the end
    {
        EXPECT_MSG_EMIT(Warning);
        EXPECT_FALSE(computePath(center(14), center(10), 14, 13).ret);
    }

    // ptB outside of the mesh, path reaching the border
    int nbrAccepted = 0;
    for (Index ta = 0; ta < m_topo->getNbTriangles(); ++ta)
    {
        EXPECT_MSG_EMIT(Warning);
        const Vec3 A = center(ta);
        const auto p = computePath(A, A + Vec3(2, 0, 0), ta, (ta + 1) % m_topo->getNbTriangles());
        if (p.ret) nbrAccepted++;
    }
    EXPECT_EQ(nbrAccepted, 0);
}


TEST_F(TriangleIncisionPath_test, incisionPath_pointInvariants)
{
    for (const std::string mesh : { "mesh/square1.obj", "mesh/square_2594_triangles.obj" })
    {
        ASSERT_TRUE(load(mesh));
        const bool small = (mesh == "mesh/square1.obj");
        const Real relTol = small ? 1e-9 : 1e-5;
        Failures f;
        for (const auto& [ta, tb] : small ? allPairs() : randomPairs(300))
        {
            const Vec3 A = center(ta), B = center(tb);
            const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb);
            const auto p = computePath(A, B, ta, tb);
            std::string err = checkPointsToAdd(A, B, ptas, relTol);
            if (err.empty() && ptas.size() != p.edges.size() + 2)
                err = "nbr points != nbr edges + 2";
            if (err.empty() && (ptas.front()->getAncestorType() != sofa::geometry::ElementType::TRIANGLE || ptas.back()->getAncestorType() != sofa::geometry::ElementType::TRIANGLE))
                err = "first and last points should be inside triangles";
            if (!err.empty()) f.add(err, describe(ta, tb, p));
        }
        EXPECT_EQ(f.count, 0) << mesh;
    }
}


/// A cut starting or ending on a vertex surrounded by triangles must register this vertex once and never split it
TEST_F(TriangleIncisionPath_test, incisionPath_snapOnInteriorVertex)
{
    for (const std::string mesh : { "mesh/square1.obj", "mesh/square_2594_triangles.obj" })
    {
        ASSERT_TRUE(load(mesh));
        const Index step = m_topo->getNbPoints() > 100 ? 37 : 1;
        Failures f;
        int nbrTested = 0;
        for (Index v = 0; v < m_topo->getNbPoints(); v += step)
        {
            if (!isInteriorVertex(v))
                continue;
            const auto& fan = m_topo->getTrianglesAroundVertex(v);
            const Vec3 farPoint = pos(v) + (pos(v) - center(fan[0])) * 1.5;
            const Index farTri = locate(farPoint);
            if (farTri == sofa::InvalidID || std::find(fan.begin(), fan.end(), farTri) != fan.end())
                continue;

            // any triangle around v can be given, the snapping on v (border threshold 0.9) should handle it
            for (const auto t : fan)
            {
                for (const bool endOnVertex : { true, false })
                {
                    nbrTested++;
                    const auto ptas = endOnVertex ? m_geo->computeIncisionPath(farPoint, pos(v), farTri, t, 1.0, 0.9)
                                                  : m_geo->computeIncisionPath(pos(v), farPoint, t, farTri, 1.0, 0.9);
                    std::ostringstream context;
                    context << (endOnVertex ? "end" : "start") << " on vertex " << v << " given triangle " << t;
                    if (ptas.empty()) { f.add("no point to add", context.str()); continue; }

                    int nbrRegistered = 0;
                    bool split = false;
                    for (const auto& pta : ptas)
                    {
                        if (pta->getAncestorType() == sofa::geometry::ElementType::POINT && pta->getOwnerId() == v)
                        {
                            nbrRegistered++;
                            split |= (pta->getIdClone() != sofa::InvalidID);
                        }
                    }
                    if (nbrRegistered != 1) f.add("vertex registered " + std::to_string(nbrRegistered) + " times", context.str());
                    if (split) f.add("vertex would be split", context.str());
                }
            }
        }
        EXPECT_GT(nbrTested, 20) << mesh;
        EXPECT_EQ(f.count, 0) << mesh << " over " << nbrTested << " cuts";
    }
}


TEST_F(TriangleIncisionPath_test, incisionPath_pointOutsideItsTriangle)
{
    ASSERT_TRUE(load("mesh/square1.obj"));
    EXPECT_MSG_EMIT(Warning);
    EXPECT_TRUE(m_geo->computeIncisionPath(center(14), center(10), 14, 13).empty());
}

} // namespace
