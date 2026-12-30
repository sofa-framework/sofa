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
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/Modules.h>

#include <cmath>
#include <iomanip>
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


/// Vertex whose triangles do not form one fan connected through edges, i.e. the 2 sides of a cut still joined by this vertex
Index findPinchedVertex(TriangleSetTopologyContainer* topo)
{
    for (Index v = 0; v < topo->getNbPoints(); ++v)
    {
        const auto& tav = topo->getTrianglesAroundVertex(v);
        if (tav.empty())
            continue;
        std::set<Index> fan = { tav[0] };
        for (bool grown = true; grown;)
        {
            grown = false;
            for (const auto t : tav)
            {
                if (fan.count(t))
                    continue;
                for (const auto e : topo->getEdgesInTriangle(t))
                    for (const auto n : topo->getTrianglesAroundEdge(e))
                        if (n != t && fan.count(n)) { fan.insert(t); grown = true; }
            }
        }
        if (fan.size() != tav.size())
            return v;
    }
    return sofa::InvalidID;
}


/** Returns an empty string if the mesh after the cut [A, B] described by @param ptas is valid: topology consistent, nbr of
 * points matching the PointToAdd, area kept, no flipped or flat triangle, each cloned point and its clone at the same place
 * and used on opposite sides of (AB), and the mesh still in one piece (both ends are inside the mesh).
 */
std::string checkIncision(const TriangleIncisionPath_test& t, const Vec3& A, const Vec3& B,
    const sofa::type::vector<std::shared_ptr<PointToAdd>>& ptas, Index nbrPointsBefore, Real areaBefore, bool checkSides = true)
{
    auto* topo = t.m_topo;
    if (!topo->checkTopology())
        return "checkTopology failed";

    Index nbrNew = 0;
    for (const auto& pta : ptas)
        nbrNew += pta->getNbrNewPoint();
    if (topo->getNbPoints() != nbrPointsBefore + nbrNew)
        return "nbr points " + std::to_string(topo->getNbPoints()) + " != " + std::to_string(nbrPointsBefore + nbrNew);

    Real area = 0;
    for (Index tri = 0; tri < topo->getNbTriangles(); ++tri)
    {
        const Real a = t.m_geo->computeTriangleArea(tri);
        if (t.m_geo->computeTriangleNormal(tri)[2] <= 0 || a <= 1e-12 * areaBefore)
            return "flipped or flat triangle " + std::to_string(tri);
        area += a;
    }
    if (std::abs(area - areaBefore) > 1e-9 * areaBefore)
        return "area changed";

    const Index pinched = findPinchedVertex(topo);
    if (pinched != sofa::InvalidID)
        return "pinched vertex " + std::to_string(pinched);

    const Vec3 AB = B - A;
    for (const auto& pta : ptas)
    {
        const Index id = pta->getIdPoint(), clone = pta->getIdClone();
        if (clone == sofa::InvalidID || !checkSides)
            continue;
        if ((t.pos(id) - t.pos(clone)).norm() > 1e-9 * AB.norm())
            return "clone not at the same position as point " + std::to_string(id);
        int sides[2] = { 0, 0 }; // sign of side of (AB) of the triangles using id, resp. clone
        for (int k = 0; k < 2; ++k)
        {
            for (const auto tri : topo->getTrianglesAroundVertex(k == 0 ? id : clone))
            {
                const Real side = AB.cross(t.center(tri) - A)[2];
                const int s = side > 0 ? 1 : -1;
                if (sides[k] == 0) sides[k] = s;
                else if (sides[k] != s) return "point " + std::to_string(k == 0 ? id : clone) + " used on both sides of the cut";
            }
        }
        if (sides[0] == 0 || sides[1] == 0 || sides[0] == sides[1])
            return "point " + std::to_string(id) + " and its clone not on opposite sides of the cut";
    }

    // connected components through shared edges
    std::vector<bool> seen(topo->getNbTriangles(), false);
    std::vector<Index> stack = { 0 };
    seen[0] = true;
    Index nbrSeen = 1;
    while (!stack.empty())
    {
        const Index tri = stack.back();
        stack.pop_back();
        for (const auto e : topo->getEdgesInTriangle(tri))
            for (const auto n : topo->getTrianglesAroundEdge(e))
                if (!seen[n]) { seen[n] = true; nbrSeen++; stack.push_back(n); }
    }
    if (nbrSeen != topo->getNbTriangles())
        return "mesh split in several pieces";

    return {};
}


/// Cut between all pairs of triangle centers of square1 (each pair once): the cut is applied and the resulting mesh checked
TEST_F(TriangleIncisionPath_test, incision_allCentroidPairs)
{
    ASSERT_TRUE(load("mesh/square1.obj"));
    const Index nbrTris = m_topo->getNbTriangles();
    Failures f;
    for (Index ta = 0; ta < nbrTris; ++ta)
    {
        for (Index tb = ta + 1; tb < nbrTris; ++tb)
        {
            ASSERT_TRUE(load("mesh/square1.obj"));
            m_topo->d_checkTopology.setValue(true);
            const Vec3 A = center(ta), B = center(tb);
            const Index nbrPoints = m_topo->getNbPoints();
            Real area = 0;
            for (Index t = 0; t < nbrTris; ++t)
                area += m_geo->computeTriangleArea(t);

            const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb);
            if (ptas.empty()) { f.add("no point to add", "ta " + std::to_string(ta) + " tb " + std::to_string(tb)); continue; }
            if (!m_geo->InciseAlongPath(A, B, ta, tb, ptas)) { f.add("cut not applied", "ta " + std::to_string(ta) + " tb " + std::to_string(tb)); continue; }

            const std::string err = checkIncision(*this, A, B, ptas, nbrPoints, area);
            if (!err.empty()) f.add(err, "ta " + std::to_string(ta) + " tb " + std::to_string(tb));
        }
    }
    EXPECT_EQ(f.count, 0) << "over " << nbrTris * (nbrTris - 1) / 2 << " cuts";
}


/// Cut going straight through an interior vertex: the vertex is cloned like an edge point
TEST_F(TriangleIncisionPath_test, incision_throughInteriorVertex)
{
    ASSERT_TRUE(load("mesh/square_2594_triangles.obj"));
    const Index nbrVertices = m_topo->getNbPoints();
    Failures f;
    int nbrTested = 0;
    for (Index v = 0; v < nbrVertices; v += 37)
    {
        ASSERT_TRUE(load("mesh/square_2594_triangles.obj"));
        if (!isInteriorVertex(v))
            continue;
        const Index ta = m_topo->getTrianglesAroundVertex(v)[0];
        const Vec3 A = center(ta);
        const Vec3 B = pos(v) + (pos(v) - A) * 3.0;
        const Index tb = locate(B);
        if (tb == sofa::InvalidID)
            continue;

        m_topo->d_checkTopology.setValue(true);
        const Index nbrPoints = m_topo->getNbPoints();
        Real area = 0;
        for (Index t = 0; t < m_topo->getNbTriangles(); ++t)
            area += m_geo->computeTriangleArea(t);

        const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb);
        const std::string context = "vertex " + std::to_string(v);
        bool vertexCloned = false;
        for (const auto& pta : ptas)
            vertexCloned |= (pta->getAncestorType() == sofa::geometry::ElementType::POINT && pta->getIdPoint() == v && pta->getIdClone() != sofa::InvalidID);
        if (!vertexCloned) { f.add("vertex not cloned", context); continue; }

        nbrTested++;
        m_geo->InciseAlongPath(A, B, ta, tb, ptas);
        const std::string err = checkIncision(*this, A, B, ptas, nbrPoints, area);
        if (!err.empty()) f.add(err, context);
    }
    EXPECT_GT(nbrTested, 20);
    EXPECT_EQ(f.count, 0) << "over " << nbrTested << " cuts";
}

/// A triangle of the path which can't be subdivided stops the whole cut, before any change in the mesh
TEST_F(TriangleIncisionPath_test, incision_flatTriangleOnPath)
{
    ASSERT_TRUE(load("mesh/square_2594_triangles.obj"));
    m_topo->d_checkTopology.setValue(true);
    const Vec3 A = center(100), B = center(2000);
    const auto ptas = m_geo->computeIncisionPath(A, B, 100, 2000);
    ASSERT_GT(ptas.size(), 10u);

    // flatten a triangle in the middle of the path: its vertex opposite to the crossed edge is moved on this edge
    const auto& pta = ptas[ptas.size() / 2];
    ASSERT_EQ(pta->getAncestorType(), sofa::geometry::ElementType::EDGE);
    const auto edge = m_topo->getEdge(pta->getOwnerId());
    const Index flatTri = m_topo->getTrianglesAroundEdge(pta->getOwnerId())[0];
    auto* mstate = m_scene->getNode()->get<sofa::core::behavior::MechanicalState<sofa::defaulttype::Vec3Types>>(sofa::core::objectmodel::BaseContext::SearchDown);
    auto* data = mstate->write(sofa::core::vec_id::write_access::position);
    auto& positions = *data->beginEdit();
    for (const Index v : m_topo->getTriangle(flatTri))
    {
        if (v != edge[0] && v != edge[1])
            positions[v] = (pos(edge[0]) + pos(edge[1])) * 0.5;
    }
    data->endEdit();

    const auto trianglesBefore = m_topo->getTriangles();
    const Index nbrPoints = m_topo->getNbPoints(), nbrEdges = m_topo->getNbEdges();
    {
        EXPECT_MSG_EMIT(Error);
        EXPECT_FALSE(m_geo->InciseAlongPath(A, B, 100, 2000, ptas));
    }
    EXPECT_EQ(m_topo->getNbPoints(), nbrPoints);
    EXPECT_EQ(mstate->getSize(), nbrPoints);
    EXPECT_EQ(m_topo->getNbEdges(), nbrEdges);
    ASSERT_EQ(m_topo->getNbTriangles(), trianglesBefore.size());
    for (Index t = 0; t < trianglesBefore.size(); ++t)
    {
        for (int k = 0; k < 3; ++k)
            ASSERT_EQ(m_topo->getTriangle(t)[k], trianglesBefore[t][k]) << "triangle " << t;
    }
    EXPECT_TRUE(m_topo->checkTopology());

    EXPECT_FALSE(m_geo->InciseAlongPath(A, B, 100, 2000, {})) << "empty path";
}

/// Same cut on scaled meshes gives the same mesh
TEST_F(TriangleIncisionPath_test, incision_scaleInvariance)
{
    sofa::type::vector<sofa::core::topology::BaseMeshTopology::Triangle> ref;
    for (const Real s : { 1.0, 1e-4, 1e4 })
    {
        ASSERT_TRUE(load("mesh/square_2594_triangles.obj"));
        scaleMesh(s);
        const Vec3 A = center(100), B = center(2000);
        EXPECT_TRUE(m_geo->ComputeIncision(A, B, 100, 2000));
        const auto& tris = m_topo->getTriangles();
        if (s == 1.0)
        {
            ref = tris;
            EXPECT_GT(ref.size(), 2594u);
        }
        else
        {
            EXPECT_EQ(tris.size(), ref.size()) << "scale " << s;
            for (std::size_t i = 0; i < std::min(tris.size(), ref.size()); ++i)
            {
                if (tris[i][0] != ref[i][0] || tris[i][1] != ref[i][1] || tris[i][2] != ref[i][2])
                {
                    ADD_FAILURE() << "triangle " << i << " differs at scale " << s << ": " << tris[i] << " vs " << ref[i];
                    break;
                }
            }
        }
    }
}

/// Shape quality of triangle @param tri: 4*sqrt(3)*area / sum of squared edge lengths, 1 if equilateral, 0 if flat
Real triangleQuality(const TriangleIncisionPath_test& t, Index tri)
{
    const auto& tr = t.m_topo->getTriangle(tri);
    const Vec3 p0 = t.pos(tr[0]), p1 = t.pos(tr[1]), p2 = t.pos(tr[2]);
    const Real sum2 = (p1 - p0).norm2() + (p2 - p1).norm2() + (p0 - p2).norm2();
    return sum2 > 0 ? 4 * std::sqrt(Real(3)) * t.m_geo->computeTriangleArea(tri) / sum2 : 0;
}

Real minTriangleQuality(const TriangleIncisionPath_test& t)
{
    Real q = 1;
    for (Index tri = 0; tri < t.m_topo->getNbTriangles(); ++tri)
        q = std::min(q, triangleQuality(t, tri));
    return q;
}

/// Cuts with the path snapping on: crossings close to an interior vertex are moved onto it. Same checks as without snapping.
TEST_F(TriangleIncisionPath_test, incision_pathSnapping)
{
    for (const Real snap : { 0.9, 0.75 })
    {
        for (const std::string mesh : { "mesh/square1.obj", "mesh/square_2594_triangles.obj" })
        {
            ASSERT_TRUE(load(mesh));
            const auto pairs = m_topo->getNbTriangles() > 100 ? randomPairs(100) : allPairs();
            Failures f;
            int nbrCuts = 0, nbrSnappedCuts = 0, nbrBetter = 0, nbrWorse = 0;
            Real worstQualityNoSnap = 1, worstQualitySnap = 1;
            for (const auto& [ta, tb] : pairs)
            {
                if (ta > tb && m_topo->getNbTriangles() <= 100)
                    continue; // each pair once on the small mesh
                const std::string context = "snap " + std::to_string(snap) + " " + mesh + " ta " + std::to_string(ta) + " tb " + std::to_string(tb);

                // reference without snapping, for the quality comparison
                ASSERT_TRUE(load(mesh));
                const Vec3 A = center(ta), B = center(tb);
                m_geo->ComputeIncision(A, B, ta, tb);
                const Real qNoSnap = minTriangleQuality(*this);

                ASSERT_TRUE(load(mesh));
                m_topo->d_checkTopology.setValue(true);
                const Index nbrPoints = m_topo->getNbPoints();
                Real area = 0;
                for (Index t = 0; t < m_topo->getNbTriangles(); ++t)
                    area += m_geo->computeTriangleArea(t);

                const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb, snap, 1.0);
                if (ptas.empty()) { f.add("no point to add", context); continue; }
                nbrCuts++;
                bool snapped = false;
                for (const auto& pta : ptas)
                    snapped |= (pta->getAncestorType() == sofa::geometry::ElementType::POINT);
                nbrSnappedCuts += snapped;

                // no side check: the slit bends at the snapped vertices, away from [AB]
                m_geo->InciseAlongPath(A, B, ta, tb, ptas);
                const std::string err = checkIncision(*this, A, B, ptas, nbrPoints, area, false);
                if (!err.empty()) { f.add(err, context); continue; }

                const Real qSnap = minTriangleQuality(*this);
                worstQualityNoSnap = std::min(worstQualityNoSnap, qNoSnap);
                worstQualitySnap = std::min(worstQualitySnap, qSnap);
                nbrBetter += (qSnap > qNoSnap * 1.01);
                nbrWorse += (qSnap < qNoSnap * 0.99);
            }
            std::cout << "path snapping " << snap << " on " << mesh << ": " << nbrCuts << " cuts, " << nbrSnappedCuts
                << " with a snapped vertex; min quality better in " << nbrBetter << ", worse in " << nbrWorse
                << "; worst quality " << worstQualityNoSnap << " without snapping, " << worstQualitySnap << " with" << std::endl;
            EXPECT_EQ(f.count, 0) << mesh << " snap " << snap << " over " << nbrCuts << " cuts";
            EXPECT_GT(nbrSnappedCuts, 0) << mesh << " snap " << snap << ": snapping never happened, the test checks nothing";
        }
    }
}

/// Start or end of the cut close to a vertex or an edge, inside the mesh or on its border: snapped on it, split only on the border
TEST_F(TriangleIncisionPath_test, incision_endSnapping)
{
    const std::string mesh = "mesh/square_2594_triangles.obj";
    ASSERT_TRUE(load(mesh));
    Vec3 meshCenter;
    for (Index p = 0; p < m_topo->getNbPoints(); ++p)
        meshCenter += pos(p);
    meshCenter /= Real(m_topo->getNbPoints());

    enum class Kind { interiorVertex, borderVertex, interiorEdge, borderEdge };
    const char* names[] = { "interior vertex", "border vertex", "interior edge", "border edge" };
    for (const Kind kind : { Kind::interiorVertex, Kind::borderVertex, Kind::interiorEdge, Kind::borderEdge })
    {
        const bool onVertex = (kind == Kind::interiorVertex || kind == Kind::borderVertex);
        const bool onBorder = (kind == Kind::borderVertex || kind == Kind::borderEdge);
        Failures f;
        int nbrTested = 0;
        const Index nbrElems = onVertex ? m_topo->getNbPoints() : m_topo->getNbEdges();
        for (Index elem = 0; elem < nbrElems && nbrTested < 40; elem += 7)
        {
            ASSERT_TRUE(load(mesh));
            Index t = sofa::InvalidID;
            Vec3 snapTarget;
            if (onVertex)
            {
                if (isInteriorVertex(elem) == onBorder)
                    continue;
                t = m_topo->getTrianglesAroundVertex(elem)[0];
                snapTarget = pos(elem);
            }
            else
            {
                const auto& tae = m_topo->getTrianglesAroundEdge(elem);
                if ((tae.size() == 1) != onBorder)
                    continue;
                t = tae[0];
                const auto& e = m_topo->getEdge(elem);
                snapTarget = (pos(e[0]) + pos(e[1])) * 0.5;
            }
            // 10% of the way from the target to the triangle center: snapped with a border threshold of 0.75
            const Vec3 nearPoint = snapTarget * 0.9 + center(t) * 0.1;
            const Vec3 farPoint = snapTarget + (meshCenter - snapTarget) * 0.5;
            const Index farTri = locate(farPoint);
            if (farTri == sofa::InvalidID || farTri == t)
                continue;

            for (const bool atStart : { true, false })
            {
                ASSERT_TRUE(load(mesh));
                m_topo->d_checkTopology.setValue(true);
                const Index nbrPoints = m_topo->getNbPoints();
                Real area = 0;
                for (Index tri = 0; tri < m_topo->getNbTriangles(); ++tri)
                    area += m_geo->computeTriangleArea(tri);

                const Vec3 A = atStart ? nearPoint : farPoint, B = atStart ? farPoint : nearPoint;
                const Index ta = atStart ? t : farTri, tb = atStart ? farTri : t;
                const std::string context = std::string(names[int(kind)]) + " " + std::to_string(elem) + (atStart ? " at start" : " at end");
                const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb, 1.0, 0.75);
                if (ptas.empty()) { f.add("no point to add", context); continue; }
                nbrTested++;

                const auto expectedType = onVertex ? sofa::geometry::ElementType::POINT : sofa::geometry::ElementType::EDGE;
                const auto& end = atStart ? ptas.front() : ptas.back();
                if (end->getAncestorType() != expectedType || end->getOwnerId() != elem) { f.add("end point not snapped on the element", context); continue; }
                if ((end->getIdClone() != sofa::InvalidID) != onBorder) { f.add(onBorder ? "border element not split" : "interior element split", context); continue; }

                m_geo->InciseAlongPath(A, B, ta, tb, ptas);
                const std::string err = checkIncision(*this, A, B, ptas, nbrPoints, area, false);
                if (!err.empty()) f.add(err, context);
            }
        }
        EXPECT_GT(nbrTested, 10) << names[int(kind)];
        EXPECT_EQ(f.count, 0) << names[int(kind)] << " over " << nbrTested << " cuts";
    }
}

/// Cut close to a column of vertices, snapped on it: it runs along the mesh edges and must stop at its start and end points,
/// snapped in the middle of the first and last edges
TEST_F(TriangleIncisionPath_test, incision_snappedAlongEdges)
{
    Failures f;
    for (const Real offset : { 0.03, -0.03 })
    {
        for (const bool reversed : { false, true })
        {
            ASSERT_TRUE(load("mesh/plane_128_triangles.obj"));
            m_topo->d_checkTopology.setValue(true);
            // the mesh is a grid of step 0.5 in the plane y=0, moved to z=0
            auto* mstate = m_scene->getNode()->get<sofa::core::behavior::MechanicalState<sofa::defaulttype::Vec3Types>>(sofa::core::objectmodel::BaseContext::SearchDown);
            auto* data = mstate->write(sofa::core::vec_id::write_access::position);
            for (auto& p : *data->beginEdit())
                p = Vec3(p[2], p[0], p[1]);
            data->endEdit();

            const Vec3 A(reversed ? 1.83 : -1.66, offset, 0), B(reversed ? -1.66 : 1.83, offset, 0);
            const Index ta = locate(A), tb = locate(B);
            ASSERT_NE(ta, sofa::InvalidID);
            ASSERT_NE(tb, sofa::InvalidID);
            const Index nbrPoints = m_topo->getNbPoints();
            Real area = 0;
            for (Index t = 0; t < m_topo->getNbTriangles(); ++t)
                area += m_geo->computeTriangleArea(t);

            const std::string context = "offset " + std::to_string(offset) + (reversed ? ", reversed" : "");
            const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb, 0.9, 0.75);
            // start, 7 vertices, end
            if (ptas.size() != 9) { f.add("nbr path points " + std::to_string(ptas.size()), context); continue; }

            std::string err;
            for (std::size_t i = 0; i < ptas.size(); ++i)
            {
                const bool isEnd = (i == 0 || i + 1 == ptas.size());
                if ((ptas[i]->getIdClone() == sofa::InvalidID) != isEnd)
                    err = "path point " + std::to_string(i) + (isEnd ? " split" : " not split");
            }
            for (const bool start : { true, false })
            {
                const auto& pta = start ? ptas.front() : ptas.back();
                Vec3 P;
                for (std::size_t k = 0; k < pta->getAncestors().size(); ++k)
                    P += pos(pta->getAncestors()[k]) * pta->getCoefs()[k];
                // on the edge y=0, moved by the snapping by less than the offset along it
                if (std::abs(P[1]) > 1e-9 || std::abs(P[0] - (start ? A : B)[0]) > std::abs(offset))
                    err = std::string(start ? "start" : "end") + " point at the wrong place";
            }
            if (!err.empty()) { f.add(err, context); continue; }

            m_geo->InciseAlongPath(A, B, ta, tb, ptas);
            err = checkIncision(*this, A, B, ptas, nbrPoints, area, false);
            if (!err.empty()) f.add(err, context);
            EXPECT_EQ(m_topo->getNbPoints(), 90u) << context;
            EXPECT_EQ(m_topo->getNbTriangles(), 132u) << context;
        }
    }
    EXPECT_EQ(f.count, 0) << "over 4 cuts";
}

/// Cuts almost along a column of vertices, on the plane then on the plane bent into a dome or a saddle (a sheet held on 2 sides).
/// On the saddle, each triangle next to the column sees the path going to the other one: the path has to follow their edge.
TEST_F(TriangleIncisionPath_test, incision_alongEdgesOnCurvedSurface)
{
    struct Shape { std::string name; Real bendX, bendY; }; // z = bendX * x^2 + bendY * y^2, the cuts are along x
    struct Cut { std::string name; Real yA, yB; bool snapped; Real xA = -1.66, xB = 1.83; bool onDome = true; };

    std::vector<Cut> cuts;
    for (const Real y : { 0.03, 0.01, 3e-3, 1e-3, 1e-4, -1e-3, -0.03 }) // parallel to the column, on both sides
    {
        cuts.push_back({ "parallel", y, y, false });
        cuts.push_back({ "parallel snapped", y, y, true });
    }
    std::mt19937 gen(42);
    std::uniform_real_distribution<Real> dist(0.001, 0.1);
    for (int i = 0; i < 20; ++i) // crossing the column in the middle, at a small angle
    {
        const Real side = (i % 2) ? 1 : -1;
        const Real yA = side * dist(gen), yB = -side * dist(gen);
        cuts.push_back({ "crossing", yA, yB, false });
        cuts.push_back({ "crossing snapped", yA, yB, true });
    }

    // Known issue: on the dome, a cut starting or ending on some vertices leaves a pinched vertex
    cuts.push_back({ "from vertex to vertex", 0.01, 0.01, true, -1.48, 1.52, false });
    cuts.push_back({ "from vertex to edge", 0.01, 0.01, true, -1.48, 1.83, false });
    cuts.push_back({ "from edge to vertex", -0.01, 0.01, true, -1.66, 1.02 });

    for (const Shape& shape : { Shape{ "flat", 0, 0 }, Shape{ "dome", -0.05, -0.05 }, Shape{ "small saddle", -0.01, 0.01 }, Shape{ "saddle", -0.05, 0.05 }, Shape{ "reversed saddle", 0.05, -0.05 } })
    {
        Failures f;
        int nbrCuts = 0, nbrRefused = 0;
        for (const Cut& cut : cuts)
        {
            if (!cut.onDome && shape.name == "dome")
                continue;
            for (const bool reversed : { false, true })
            {
                nbrCuts++;
                ASSERT_TRUE(load("mesh/plane_128_triangles.obj"));
                // plane of 4x4 with a grid step of 0.5, moved from y=0 to z=0
                auto* mstate = m_scene->getNode()->get<sofa::core::behavior::MechanicalState<sofa::defaulttype::Vec3Types>>(sofa::core::objectmodel::BaseContext::SearchDown);
                auto* data = mstate->write(sofa::core::vec_id::write_access::position);
                auto& positions = *data->beginEdit();
                for (auto& p : positions)
                    p = Vec3(p[2], p[0], p[1]);

                // cut points defined on the flat plane, then moved with their triangle
                const Vec3 left(cut.xA, cut.yA, 0), right(cut.xB, cut.yB, 0);
                const Vec3 flatA = reversed ? right : left, flatB = reversed ? left : right;
                const Index ta = locate(flatA), tb = locate(flatB);
                ASSERT_NE(ta, sofa::InvalidID);
                ASSERT_NE(tb, sofa::InvalidID);
                const auto baryA = m_geo->computeTriangleBarycentricCoordinates(ta, flatA);
                const auto baryB = m_geo->computeTriangleBarycentricCoordinates(tb, flatB);
                for (auto& p : positions)
                    p[2] = shape.bendX * p[0] * p[0] + shape.bendY * p[1] * p[1];
                data->endEdit();
                Vec3 A, B;
                for (int k = 0; k < 3; ++k)
                {
                    A += pos(m_topo->getTriangle(ta)[k]) * baryA[k];
                    B += pos(m_topo->getTriangle(tb)[k]) * baryB[k];
                }

                std::ostringstream context;
                context << shape.name << ", " << cut.name << (reversed ? " reversed" : "") << ", yA " << cut.yA << " yB " << cut.yB;
                const auto ptas = cut.snapped ? m_geo->computeIncisionPath(A, B, ta, tb, 0.9, 0.75) : m_geo->computeIncisionPath(A, B, ta, tb);
                if (ptas.empty()) { nbrRefused++; f.add("no path found", context.str()); continue; }

                // the path stays next to [AB], seen from above, and always goes forward
                Real lastX = 0;
                std::string err;
                for (std::size_t i = 0; i < ptas.size(); ++i)
                {
                    Vec3 P;
                    for (std::size_t k = 0; k < ptas[i]->getAncestors().size(); ++k)
                        P += pos(ptas[i]->getAncestors()[k]) * ptas[i]->getCoefs()[k];
                    const Real yAB = A[1] + (B[1] - A[1]) * (P[0] - A[0]) / (B[0] - A[0]);
                    if (std::abs(P[1] - yAB) > (cut.snapped ? 0.11 : 0.05))
                        err = "path point " + std::to_string(i) + " away from [AB]: " + std::to_string(P[1] - yAB);
                    if (i > 0 && (P[0] - lastX) * (B[0] - A[0]) <= 0)
                        err = "path point " + std::to_string(i) + " goes backward";
                    lastX = P[0];
                }
                if (!err.empty()) { f.add(err, context.str()); continue; }

                Index nbrBorderBefore = 0, nbrBorderAfter = 0, nbrCloned = 0;
                for (Index e = 0; e < m_topo->getNbEdges(); ++e)
                    nbrBorderBefore += (m_topo->getTrianglesAroundEdge(e).size() == 1);
                m_topo->d_checkTopology.setValue(true);
                if (!m_geo->InciseAlongPath(A, B, ta, tb, ptas)) { f.add("cut not applied", context.str()); continue; }
                for (Index e = 0; e < m_topo->getNbEdges(); ++e)
                    nbrBorderAfter += (m_topo->getTrianglesAroundEdge(e).size() == 1);
                for (const auto& pta : ptas)
                    nbrCloned += (pta->getIdClone() != sofa::InvalidID);

                if (!m_topo->checkTopology())
                    f.add("checkTopology failed", context.str());
                else if (findPinchedVertex(m_topo) != sofa::InvalidID)
                    f.add("pinched vertex", context.str());
                else if (nbrBorderAfter != nbrBorderBefore + 2 * (nbrCloned + 1))
                    f.add("the slit is not a closed border", context.str());
            }
        }
        std::cout << shape.name << ": " << nbrCuts << " cuts, " << nbrRefused << " refused, " << f.count << " failures" << std::endl;
        EXPECT_EQ(f.count, 0) << shape.name;
    }
}

/// Cuts starting or ending on a vertex: the slit should be open at the border, and stop at its end vertices inside the mesh.
/// Otherwise its 2 sides stay attached by a single vertex.
TEST_F(TriangleIncisionPath_test, incision_attachedVertex)
{
    struct Cut { std::string name; Vec3 flatA, flatB; bool isStartOpen, isEndOpen; }; // open: snapped on a border vertex, to be split
    struct Shape { std::string name; Real bendX, bendY; }; // z = bendX * x^2 + bendY * y^2
    const std::vector<Cut> cuts = {
        { "start on a border vertex", Vec3(-1.92, 0.11, 0), Vec3(-0.08, -0.19, 0), true, false },
        { "both ends on vertices inside the mesh", Vec3(-1.48, -0.09, 0), Vec3(1.02, -0.09, 0), false, false },
        { "end on a border vertex", Vec3(-1.3, -0.014, 0), Vec3(1.94, 0.01, 0), false, true },
        { "ends snapped left then right", Vec3(-0.96, 0.47, 0), Vec3(-1.04, -0.47, 0), false, false },
        { "ends snapped right then left", Vec3(-1.04, 0.47, 0), Vec3(-0.96, -0.47, 0), false, false } };

    for (const Cut& cut : cuts)
    {
        for (const Shape& shape : { Shape{ "flat", 0, 0 }, Shape{ "dome", -0.05, -0.05 }, Shape{ "saddle", -0.05, 0.05 } })
        {
            const std::string name = cut.name + ", " + shape.name;
            SCOPED_TRACE(name);
            ASSERT_TRUE(load("mesh/plane_128_triangles.obj"));
            // plane of 4x4 with a grid step of 0.5, moved from y=0 to z=0
            auto* mstate = m_scene->getNode()->get<sofa::core::behavior::MechanicalState<sofa::defaulttype::Vec3Types>>(sofa::core::objectmodel::BaseContext::SearchDown);
            auto* data = mstate->write(sofa::core::vec_id::write_access::position);
            auto& positions = *data->beginEdit();
            for (auto& p : positions)
                p = Vec3(p[2], p[0], p[1]);
            const Index ta = locate(cut.flatA), tb = locate(cut.flatB);
            ASSERT_NE(ta, sofa::InvalidID);
            ASSERT_NE(tb, sofa::InvalidID);
            const auto baryA = m_geo->computeTriangleBarycentricCoordinates(ta, cut.flatA);
            const auto baryB = m_geo->computeTriangleBarycentricCoordinates(tb, cut.flatB);
            for (auto& p : positions)
                p[2] = shape.bendX * p[0] * p[0] + shape.bendY * p[1] * p[1];
            data->endEdit();
            Vec3 A, B;
            for (int k = 0; k < 3; ++k)
            {
                A += pos(m_topo->getTriangle(ta)[k]) * baryA[k];
                B += pos(m_topo->getTriangle(tb)[k]) * baryB[k];
            }

            const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb, 0.9, 0.75);
            ASSERT_FALSE(ptas.empty());

            // the path should go from the vertex closest to A to the one closest to B
            const auto position = [&](const std::shared_ptr<PointToAdd>& pta)
            {
                Vec3 p;
                for (std::size_t k = 0; k < pta->getAncestors().size(); ++k)
                    p += pos(pta->getAncestors()[k]) * pta->getCoefs()[k];
                return p;
            };
            EXPECT_LT((position(ptas.front()) - A).norm(), 0.25) << "the path starts at " << position(ptas.front()) << ", far from A " << A;
            EXPECT_LT((position(ptas.back()) - B).norm(), 0.25) << "the path ends at " << position(ptas.back()) << ", far from B " << B;

            // only the ends on the border are split
            EXPECT_EQ(ptas.front()->getIdClone() != sofa::InvalidID, cut.isStartOpen) << "start of the cut";
            EXPECT_EQ(ptas.back()->getIdClone() != sofa::InvalidID, cut.isEndOpen) << "end of the cut";

            ASSERT_TRUE(m_geo->InciseAlongPath(A, B, ta, tb, ptas));
            const Index attached = findPinchedVertex(m_topo);
            std::cout << name << ": ";
            if (attached == sofa::InvalidID)
                std::cout << "ok" << std::endl;
            else
                std::cout << "ATTACHED at vertex " << attached << " (" << pos(attached) << ")" << std::endl;
            EXPECT_EQ(attached, sofa::InvalidID) << "the 2 sides of the cut are attached at vertex " << attached;
        }
    }
}

/// One benchmark cut between 2 triangles of plane_128_triangles, and the mesh expected after the cut
struct CutScenario
{
    std::string name;
    Index triA, triB;
    Index nbrPointsFlat, nbrTrianglesFlat; ///< expected when cutting the flat plane
    Index nbrPointsFallen, nbrTrianglesFallen; ///< expected when cutting after the plane has fallen
    Index nbrPointsFlatSnapped, nbrTrianglesFlatSnapped; ///< same with snapping
    Index nbrPointsFallenSnapped, nbrTrianglesFallenSnapped;
    Vec3 restPointA {}, restPointB {}; ///< cut points in rest position, moved with triA and triB. Triangle centers if equal
};

/// Name only, instead of the raw bytes gtest prints for an unknown parameter type
void PrintTo(const CutScenario& s, std::ostream* os) { *os << s.name; }

/**
 * Benchmark cuts with and without snapping on a square plane fixed on its left and right sides and falling under gravity:
 * the scene and the cases of the Tearing TriangleCut_benchmark-XX and TriangleCut_benchmark-XX-snap scenes. Each cut is
 * done on the flat plane and after the fall, then the simulation continues. Checked: topology, nbr of points and
 * triangles, border of the slit, no pinched vertex, and finite positions after the simulation.
 */
class TriangleIncisionScenario_test : public BaseTest, public ::testing::WithParamInterface<CutScenario>
{
public:
    static constexpr int s_nbrStepsFall = 40; ///< steps before the cut in the fallen case
    static constexpr int s_nbrStepsAfterCut = 100;

    void doSetUp() override
    {
        loadPlugins({ Sofa.Component.IntegrationScheme.Backward, Sofa.Component.LinearSolver.Iterative, Sofa.Component.IO.Mesh,
            Sofa.Component.StateContainer, Sofa.Component.Topology.Container.Dynamic, Sofa.Component.Mass,
            Sofa.Component.SolidMechanics.FEM.Elastic, Sofa.Component.Engine.Select, Sofa.Component.Constraint.Projective });
    }

    /// Plane of 40x40 in y=0, fixed on its sides x=-20 and x=20, gravity along -y
    void createScene()
    {
        m_root = sofa::simpleapi::createRootNode(sofa::simulation::getSimulation(), "root");
        m_root->setGravity({ 0, -9, 0 });
        m_root->setDt(0.03);
        sofa::simpleapi::createObject(m_root, "DefaultAnimationLoop");
        sofa::simpleapi::createObject(m_root, "EulerImplicitIntegrationScheme");
        sofa::simpleapi::createObject(m_root, "CGLinearSolver", { {"iterations", "40"}, {"tolerance", "1e-9"}, {"threshold", "1e-9"} });
        sofa::simpleapi::createObject(m_root, "MeshOBJLoader", { {"name", "loader"}, {"filename", "mesh/plane_128_triangles.obj"}, {"scale3d", "10 10 10"} });
        sofa::simpleapi::createObject(m_root, "MechanicalObject", { {"name", "dofs"}, {"position", "@loader.position"} });
        sofa::simpleapi::createObject(m_root, "TriangleSetTopologyContainer", { {"name", "topo"}, {"triangles", "@loader.triangles"}, {"checkTopology", "1"} });
        sofa::simpleapi::createObject(m_root, "TriangleSetTopologyModifier");
        sofa::simpleapi::createObject(m_root, "TriangleSetGeometryAlgorithms", { {"template", "Vec3"} });
        sofa::simpleapi::createObject(m_root, "DiagonalMass", { {"massDensity", "0.1"} });
        sofa::simpleapi::createObject(m_root, "TriangularFEMForceField", { {"method", "large"}, {"poissonRatio", "0.45"}, {"youngModulus", "600"} });
        sofa::simpleapi::createObject(m_root, "BoxROI", { {"name", "sides"}, {"box", "-20.1 -1 -20.1  -19.9 1 20.1  19.9 -1 -20.1  20.1 1 20.1"} });
        sofa::simpleapi::createObject(m_root, "FixedProjectiveConstraint", { {"indices", "@sides.indices"} });
        sofa::simulation::node::initRoot(m_root.get());

        m_topo = m_root->get<TriangleSetTopologyContainer>();
        m_geo = m_root->get<GeoAlgo>();
        m_state = m_root->get<sofa::core::behavior::MechanicalState<sofa::defaulttype::Vec3Types>>();
        ASSERT_NE(m_topo, nullptr);
        ASSERT_NE(m_geo, nullptr);
        ASSERT_NE(m_state, nullptr);
    }

    void animate(int nbrSteps)
    {
        for (int i = 0; i < nbrSteps; ++i)
            sofa::simulation::node::animate(m_root.get());
    }

    Index nbrBorderEdges() const
    {
        Index n = 0;
        for (Index e = 0; e < m_topo->getNbEdges(); ++e)
            n += (m_topo->getTrianglesAroundEdge(e).size() == 1);
        return n;
    }

    /// Current position of @param restPoint, given in rest position in triangle @param t
    Vec3 restToCurrentPosition(Index t, const Vec3& restPoint) const
    {
        const auto& tri = m_topo->getTriangle(t);
        const auto x0 = m_state->readRestPositions();
        const Vec3 a = x0[tri[0]], b = x0[tri[1]], c = x0[tri[2]];
        const Vec3 n = (b - a).cross(c - a);
        const Real v = sofa::type::dot((restPoint - a).cross(c - a), n) / n.norm2();
        const Real w = sofa::type::dot((b - a).cross(restPoint - a), n) / n.norm2();
        return Vec3(m_geo->getPointPosition(tri[0])) * (1 - v - w) + Vec3(m_geo->getPointPosition(tri[1])) * v + Vec3(m_geo->getPointPosition(tri[2])) * w;
    }

    /// Cuts between the current cut points of the scenario and checks the resulting topology
    void cutAndCheck(const CutScenario& s, Index expectedNbrPoints, Index expectedNbrTriangles, Real snap = 1, Real snapBorder = 1)
    {
        const Index ta = s.triA, tb = s.triB;
        const bool useCenters = (s.restPointA == s.restPointB);
        const Vec3 A = useCenters ? Vec3(m_geo->computeTriangleCenter(ta)) : restToCurrentPosition(ta, s.restPointA);
        const Vec3 B = useCenters ? Vec3(m_geo->computeTriangleCenter(tb)) : restToCurrentPosition(tb, s.restPointB);
        const Index nbrBorderBefore = nbrBorderEdges();

        const auto ptas = m_geo->computeIncisionPath(A, B, ta, tb, snap, snapBorder);
        ASSERT_FALSE(ptas.empty());

        // Ends snapped on a border vertex, checked on the mesh before the cut
        Index nbrEndsOnBorder = 0;
        for (const auto& pta : { ptas.front(), ptas.back() })
        {
            if (pta->getAncestorType() != sofa::geometry::ElementType::POINT)
                continue;
            for (const auto e : m_topo->getEdgesAroundVertex(pta->getOwnerId()))
            {
                if (m_topo->getTrianglesAroundEdge(e).size() == 1)
                {
                    nbrEndsOnBorder++;
                    break;
                }
            }
        }
        ASSERT_TRUE(m_geo->InciseAlongPath(A, B, ta, tb, ptas));

        Index nbrCloned = 0, nbrOnVertex = 0;
        for (const auto& pta : ptas)
        {
            nbrCloned += (pta->getIdClone() != sofa::InvalidID);
            nbrOnVertex += (pta->getAncestorType() == sofa::geometry::ElementType::POINT);
        }
        Real sag = 0;
        for (const auto& p : m_state->readPositions())
            sag = std::max(sag, -p[1]);
        std::cout << s.name << ": " << m_topo->getNbPoints() << ", " << m_topo->getNbTriangles() << "  // " << ptas.size()
            << " path points, " << nbrOnVertex << " on a vertex, sag " << sag << std::endl;

        EXPECT_TRUE(m_topo->checkTopology());
        EXPECT_EQ(m_topo->getNbPoints(), expectedNbrPoints);
        EXPECT_EQ(m_topo->getNbTriangles(), expectedNbrTriangles);
        // the slit is open: each segment of the path becomes 2 border edges
        EXPECT_EQ(nbrBorderEdges(), nbrBorderBefore + 2 * (ptas.size() - 1));
        // all the path points are split, except the ends inside the mesh
        EXPECT_EQ(nbrCloned, ptas.size() - 2 + nbrEndsOnBorder);
        EXPECT_EQ(findPinchedVertex(m_topo), sofa::InvalidID);
    }

    void checkFinitePositions() const
    {
        const auto x = m_state->readPositions();
        for (Index i = 0; i < x.size(); ++i)
        {
            if (!std::isfinite(x[i][0]) || !std::isfinite(x[i][1]) || !std::isfinite(x[i][2]))
            {
                ADD_FAILURE() << "position of point " << i << " is not finite after the simulation";
                return;
            }
        }
    }

    sofa::simulation::Node::SPtr m_root;
    TriangleSetTopologyContainer* m_topo = nullptr;
    GeoAlgo* m_geo = nullptr;
    sofa::core::behavior::MechanicalState<sofa::defaulttype::Vec3Types>* m_state = nullptr;
};

/// Cut of the flat plane, then simulation
TEST_P(TriangleIncisionScenario_test, cutFlat)
{
    const CutScenario& s = GetParam();
    createScene();
    cutAndCheck(s, s.nbrPointsFlat, s.nbrTrianglesFlat);
    animate(s_nbrStepsAfterCut);
    checkFinitePositions();
    m_root.reset();
}

/// Cut after the plane has fallen, on the deformed surface, then simulation
TEST_P(TriangleIncisionScenario_test, cutAfterFall)
{
    const CutScenario& s = GetParam();
    createScene();
    animate(s_nbrStepsFall);
    cutAndCheck(s, s.nbrPointsFallen, s.nbrTrianglesFallen);
    animate(s_nbrStepsAfterCut);
    checkFinitePositions();
    m_root.reset();
}

/// Same cuts with the default snapping of TopologicalChangeProcessor (epsilonSnapPath 0.1, epsilonSnapBorder 0.25)
TEST_P(TriangleIncisionScenario_test, cutFlatSnapped)
{
    const CutScenario& s = GetParam();
    createScene();
    cutAndCheck(s, s.nbrPointsFlatSnapped, s.nbrTrianglesFlatSnapped, 0.9, 0.75);
    animate(s_nbrStepsAfterCut);
    checkFinitePositions();
    m_root.reset();
}

TEST_P(TriangleIncisionScenario_test, cutAfterFallSnapped)
{
    const CutScenario& s = GetParam();
    createScene();
    animate(s_nbrStepsFall);
    cutAndCheck(s, s.nbrPointsFallenSnapped, s.nbrTrianglesFallenSnapped, 0.9, 0.75);
    animate(s_nbrStepsAfterCut);
    checkFinitePositions();
    m_root.reset();
}

/// 06 goes through 6 grid vertices, 07 through 1 vertex, the others through no vertex. After the fall the surface is
/// curved and 06 and 07 no longer go through vertices, unless snapped. 04 is close to 7 vertices: when snapped, it follows
/// the mesh edges between them and its ends are on the first and last edges. 08 is the same cut with its ends close to the border:
/// when snapped, it cuts the plane in 2 parts. Columns: flat, fallen, flat snapped, fallen snapped.
INSTANTIATE_TEST_SUITE_P(BenchmarkCuts, TriangleIncisionScenario_test, ::testing::Values(
    CutScenario{ "01_twoTriangles", 113, 49, 85, 134, 85, 134, 85, 134, 85, 134 },
    CutScenario{ "02_shortHorizontal", 119, 68, 95, 144, 95, 144, 95, 144, 95, 144 },
    CutScenario{ "03_longHorizontal", 104, 67, 111, 160, 111, 160, 111, 160, 111, 160 },
    CutScenario{ "04_longVertical", 22, 47, 111, 160, 111, 160, 90, 132, 90, 132, { 0.3, 0, -16.6667 }, { 0.3, 0, 18.3333 } },
    CutScenario{ "05_longOblique", 40, 70, 113, 162, 113, 162, 103, 150, 108, 156 },
    CutScenario{ "06_diagonalThroughVertices", 37, 61, 101, 144, 131, 180, 101, 144, 101, 144 },
    CutScenario{ "07_obliqueThroughOneVertex", 96, 6, 104, 152, 109, 158, 104, 152, 104, 152 },
    CutScenario{ "08_fullVertical", 22, 47, 111, 160, 111, 160, 90, 128, 90, 128, { 0.3, 0, -19.3333 }, { 0.3, 0, 19.3333 } }),
    [](const ::testing::TestParamInfo<CutScenario>& info) { return info.param.name; });

} // namespace

