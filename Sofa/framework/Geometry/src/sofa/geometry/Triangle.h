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
#pragma once

#include <sofa/geometry/config.h>
#include <sofa/geometry/ElementType.h>
#include <sofa/geometry/Edge.h>
#include <sofa/type/fixed_array.h>
#include <algorithm>
#include <limits>

namespace sofa::geometry
{

struct Triangle
{
    static constexpr sofa::Size NumberOfNodes = 3;
    static constexpr sofa::Size PolynomialOrder = 1;
    static constexpr ElementType Element_type = ElementType::TRIANGLE;

    Triangle() = delete;

    /**
    * @brief	Compute the area of a triangle
    * @remark   Depending of the type of Node, it will either use a optimized version or a generic one
    * @remark   Optimizations are enabled for sofa::type::Vec and the dimension (2D or 3D)
    * @tparam   Node iterable container (or sofa::type::Vec with cross() and norm())
    * @tparam   T scalar
    * @param	n0,n1,n2 nodes of the triangle
    * @return	Area of the triangle (a T scalar)
    */
    template<typename Node,
             typename T = std::decay_t<decltype(*std::begin(std::declval<Node>()))>,
             typename = std::enable_if_t<std::is_scalar_v<T>>
    >
    [[nodiscard]]
    static constexpr auto area(const Node& n0, const Node& n1, const Node& n2)
    {
        if constexpr (std::is_same_v < Node, sofa::type::Vec<3, T> >)
        {
            // half the area of a quadrilateral
            const auto a = n1 - n0;
            const auto b = n2 - n0;
            return static_cast<T>(0.5) * sofa::type::cross(a, b).norm();
        }
        else if constexpr (std::is_same_v< Node, sofa::type::Vec<2, T> >)
        {
            // shoelace formula
            return static_cast<T>(0.5) * (n0[0] * n1[1] + n1[0] * n2[1] + n2[0] * n0[1] - n1[0] * n0[1] - n2[0] * n1[1] - n0[0] * n2[1]);
        }
        else // generic without cross or diff
        {
            const auto a = sofa::geometry::Edge::length(n0, n1);
            const auto b = sofa::geometry::Edge::length(n0, n2);
            const auto c = sofa::geometry::Edge::length(n1, n2);
            return static_cast<T>(0.25) * std::sqrt((a + b + c) * (-a + b + c) * (a - b + c) * (a + b - c));
        }
    }


    /**
    * @brief	Compute the barycentric coordinates of the input point in the Triangle. It can be interpreted as masses placed at the vertices of Triangle (n0, n1, n2), such that the point is the center of mass of these masses.
    * @tparam   Node iterable container
    * @tparam   T scalar
    * @param	p0: position of the input point to compute the coefficients
    * @param	n0, n1, n2: nodes of the triangle
    * @return	sofa::type::Vec<3, T> barycentric coefficients of each vertex of the Triangle. These masses can be zero or negative; they are all positive if and only if the point is inside the Triangle. 
    */
    template<typename Node,
        typename T = std::decay_t<decltype(*std::begin(std::declval<Node>()))>,
        typename = std::enable_if_t<std::is_scalar_v<T>>
    >
        static constexpr auto getBarycentricCoordinates(const Node& p0, const Node& n0, const Node& n1, const Node& n2)
    {
        // Point can be written: p0 = a*n0 + b*n1 + c*n2
        // with a = area(n1n2p0)/area(n0n1n2), b = area(n0n2p0)/area(n0n1n2) and c = area(n0n1p0)/area(n0n1n2)
        if constexpr (std::is_same_v<Node, sofa::type::Vec<3, T>>)
        {
            // In 3D, use signed areas via dot product with triangle normal
            // to get correct sign for outside-triangle points
            const auto N = sofa::type::cross(n1 - n0, n2 - n0);
            const auto NdotN = sofa::type::dot(N, N);

            if (NdotN < std::numeric_limits<T>::epsilon() * std::numeric_limits<T>::epsilon()) // triangle is flat
            {
                return sofa::type::Vec<3, T>(-1, -1, -1);
            }

            sofa::type::Vec<3, T> baryCoefs(type::NOINIT);
            baryCoefs[0] = sofa::type::dot(N, sofa::type::cross(n2 - n1, p0 - n1)) / NdotN;
            baryCoefs[1] = sofa::type::dot(N, sofa::type::cross(n0 - n2, p0 - n2)) / NdotN;
            baryCoefs[2] = 1 - baryCoefs[0] - baryCoefs[1];

            if (fabs(baryCoefs[2]) <= std::numeric_limits<T>::epsilon()){
                baryCoefs[2] = 0;
            }

            return baryCoefs;
        }
        else
        {
            // In 2D, Triangle::area() returns a signed value (shoelace formula),
            // so the ratio of sub-areas to total area preserves correct signs
            const auto area = Triangle::area(n0, n1, n2);
            if (fabs(area) < std::numeric_limits<T>::epsilon()) // triangle is flat
            {
                return sofa::type::Vec<3, T>(-1, -1, -1);
            }

            const auto A0 = Triangle::area(n1, n2, p0);
            const auto A1 = Triangle::area(n0, p0, n2);

            sofa::type::Vec<3, T> baryCoefs(type::NOINIT);
            baryCoefs[0] = A0 / area;
            baryCoefs[1] = A1 / area;
            baryCoefs[2] = 1 - baryCoefs[0] - baryCoefs[1];

            if (fabs(baryCoefs[2]) <= std::numeric_limits<T>::epsilon()){
                baryCoefs[2] = 0;
            }

            return baryCoefs;
        }
    }


    /**
    * @brief	Compute the normal of a triangle
    * @remark   triangle normal computation is only possible in 3D
    * @remark   normal returned is not normalized
    * @tparam   Node iterable container (or sofa::type::Vec with cross() and norm())
    * @tparam   T scalar
    * @param	n0,n1,n2 nodes of the triangle
    * @return	Vec3 normal of this triangle
    */
    template<typename Node,
        typename T = std::decay_t<decltype(*std::begin(std::declval<Node>()))>,
        typename = std::enable_if_t<std::is_scalar_v<T>>
    >
    [[nodiscard]]
    static constexpr auto normal(const Node& n0, const Node& n1, const Node& n2)
    {
        constexpr Node n{};
        static_assert(std::distance(std::begin(n), std::end(n)) == 3, "Triangle normal can only be computed in 3 dimensions.");

        // Vec gives access to cross() and operator-
        if constexpr (std::is_same_v < Node, sofa::type::Vec<3, T> >)
        {
            const auto a = n1 - n0;
            const auto b = n2 - n0;

            return a.cross(b);
        }
        else
        {
            Node a{}, b{};
            std::transform(n1.cbegin(), n1.cend(), n0.cbegin(), a.begin(), std::minus<T>());
            std::transform(n2.cbegin(), n2.cend(), n0.cbegin(), b.begin(), std::minus<T>());

            return Node{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2] , a[0] * b[1] - a[1] * b[0] };
        }

    }

    /**
    * @brief    Test if a direction starting from node n0 points inside the corner of Triangle (n0, n1, n2) at n0.
    * @remark   Implementation for 3D only. The component of dir along the triangle normal is ignored.
    * @remark   The corner includes its edge (n0, n1) and excludes its edge (n0, n2), so a direction along an edge shared by
    *           2 triangles around n0 is found in exactly one of them when they have the same orientation.
    * @param    n0, n1, n2 nodes of the triangle, n0 being the corner
    * @param    dir direction to test
    * @return   true if dir points inside the corner, false also if the triangle is degenerated
    */
    template<typename TReal>
    [[nodiscard]]
    static constexpr bool isDirectionInCorner(const sofa::type::Vec<3, TReal>& n0, const sofa::type::Vec<3, TReal>& n1, const sofa::type::Vec<3, TReal>& n2, const sofa::type::Vec<3, TReal>& dir)
    {
        const auto u = n1 - n0;
        const auto w = n2 - n0;
        const auto normal = sofa::type::cross(u, w);

        // |normal|^2 = |u|^2 |w|^2 sin^2(angle): relative test, no sqrt
        if (sofa::type::dot(normal, normal) <= std::numeric_limits<TReal>::epsilon() * sofa::type::dot(u, u) * sofa::type::dot(w, w))
            return false;

        // dir is on the same side of u as w (or along u), and on the same side of w as u
        return sofa::type::dot(sofa::type::cross(u, dir), normal) >= 0 && sofa::type::dot(sofa::type::cross(dir, w), normal) > 0;
    }
    
    /**
    * @brief    Test if input point is on the plane defined by the Triangle (n0, n1, n2)
    * @tparam   Node iterable container
    * @tparam   T scalar
    * @param    p0: position of the point to test
    * @param    n0, n1, n2: nodes of the triangle
    * @return    bool result if point is on the plane of the triangle.
    */
    template<typename Node,
        typename T = std::decay_t<decltype(*std::begin(std::declval<Node>()))>,
        typename = std::enable_if_t<std::is_scalar_v<T>>
    >
    [[nodiscard]]
    static constexpr bool isPointOnPlane(const Node& p0, const Node& n0, const Node& n1, const Node& n2)
    {
        if constexpr (std::is_same_v<Node, sofa::type::Vec<3, T>>)
        {
            const auto normal = Triangle::normal(n0, n1, n2);
            const auto normalNorm2 = sofa::type::dot(normal, normal);
            if (normalNorm2 > std::numeric_limits<T>::epsilon())
            {
                const auto d = sofa::type::dot(p0 - n0, normal);
                if (d * d / normalNorm2 > std::numeric_limits<T>::epsilon())
                    return false;
            }
            
            return true;
        }
        else
        {
            // all points are trivially in the same plane
            return true;
        }
    }
    
    /**
    * @brief	Test if input point is inside Triangle (n0, n1, n2) using Triangle @sa getBarycentricCoordinates . The point is inside the Triangle if and only if Those coordinates are all positive.
    * @tparam   Node iterable container
    * @tparam   T scalar
    * @param	p0: position of the point to test
    * @param	n0, n1, n2: nodes of the triangle
    * @param	output parameter: sofa::type::Vec<3, T> barycentric coordinates of the input point in Triangle
    * @param assumePointIsOnPlane: optional bool to avoid testing if the point is on the plane defined by the triangle
    * @param tolerance: optional tolerance on the barycentric coordinates, relative to the triangle size, to accept points on or just outside its edges
    * @return	bool result if point is inside Triangle.
    */
    template<typename Node,
        typename T = std::decay_t<decltype(*std::begin(std::declval<Node>()))>,
        typename = std::enable_if_t<std::is_scalar_v<T>>
    >
    [[nodiscard]]
    static constexpr bool isPointInTriangle(const Node& p0, const Node& n0, const Node& n1, const Node& n2, sofa::type::Vec<3, T>& baryCoefs, bool assumePointIsOnPlane = true, const T tolerance = 0)
    {
        // In 3D, check if the point is in the plane of the triangle
        if constexpr (std::is_same_v<Node, sofa::type::Vec<3, T>>)
        {
            if(!assumePointIsOnPlane)
            {
                if(!isPointOnPlane(p0, n0, n1, n2))
                {
                    baryCoefs = {static_cast<T>(-1), static_cast<T>(-1), static_cast<T>(-1)};
                    return false;
                }
            }
        }
        else
        {
            SOFA_UNUSED(assumePointIsOnPlane);
        }
        
        baryCoefs = Triangle::getBarycentricCoordinates(p0, n0, n1, n2);

        for (int i = 0; i < 3; ++i)
        {
            if (baryCoefs[i] < -tolerance || baryCoefs[i] > 1 + tolerance)
                return false;
        }

        return true;
    }


    /**
    * @brief    Compute where the segment [pA, pB], projected on the plane of Triangle (n0, n1, n2), crosses the edges of the triangle.
    * @remark   Implementation for 3D only. Edge i is the edge opposite to node i: (n[i+1], n[i+2]).
    * @remark   Each node is classified once by side of line (AB), with a tolerance relative to the triangle size: edges sharing
    *           a node always agree on whether the line goes through it, and the result does not depend on the mesh scale.
    * @param    n0, n1, n2 nodes of the triangle
    * @param    pA, pB extremities of the segment
    * @param    crossedEdges output: true for each edge crossed by the segment
    * @param    edgeCoefs output: for each crossed edge i, barycentric coefficient of its first node n[i+1] at the intersection
    * @return   true if at least one edge is crossed, false also if the triangle is degenerated or the projected segment too short
    */
    template<typename TReal>
    [[nodiscard]]
    static constexpr bool segmentIntersectionInPlane(const sofa::type::Vec<3, TReal>& n0, const sofa::type::Vec<3, TReal>& n1, const sofa::type::Vec<3, TReal>& n2,
        const sofa::type::Vec<3, TReal>& pA, const sofa::type::Vec<3, TReal>& pB,
        sofa::type::fixed_array<bool, 3>& crossedEdges, sofa::type::Vec<3, TReal>& edgeCoefs)
    {
        using Vec3 = sofa::type::Vec<3, TReal>;
        constexpr TReal tol = static_cast<TReal>(EQUALITY_THRESHOLD);
        constexpr TReal tol2 = tol * tol;

        crossedEdges = { false, false, false };
        edgeCoefs = { 0, 0, 0 };

        // Work in triangle size unit (the only sqrt): all tolerances below are then relative and compared squared
        const TReal size2 = std::max({ (n1 - n0).norm2(), (n2 - n1).norm2(), (n0 - n2).norm2() });
        if (size2 <= 0) // all nodes at the same position: no triangle
            return false;

        const TReal invSize = static_cast<TReal>(1) / std::sqrt(size2);
        const sofa::type::fixed_array<Vec3, 3> p = { Vec3(0, 0, 0), (n1 - n0) * invSize, (n2 - n0) * invSize };
        const Vec3 a = (pA - n0) * invSize;

        const Vec3 normal = sofa::type::cross(p[1], p[2]);
        const TReal normal2 = sofa::type::dot(normal, normal);
        if (normal2 <= tol2) // flat triangle (height < tol * longest edge): no reliable normal, so no plane to cut in
            return false; 

        // [AB] projected on the triangle plane
        Vec3 ab = (pB - pA) * invSize;
        ab -= normal * (sofa::type::dot(ab, normal) / normal2);
        const TReal ab2 = sofa::type::dot(ab, ab);
        if (ab2 <= tol2) // AB too short or perpendicular to the plane once projected: no cut direction in the triangle
            return false;

        // Side of each node regarding line (AB): triple product = signed distance * |normal| * |AB|, A does not need to be projected.
        // Nodes closer than tol are set on the line, so an edge is crossed iff its nodes are on different sides or one is on the line.
        const TReal sideTol2 = tol2 * normal2 * ab2;
        sofa::type::fixed_array<TReal, 3> side;
        for (unsigned int i = 0; i < 3; ++i)
        {
            side[i] = sofa::type::dot(normal, sofa::type::cross(ab, p[i] - a));
            if (side[i] * side[i] < sideTol2)
                side[i] = 0;
        }

        bool crossed = false;
        for (unsigned int i = 0; i < 3; ++i)
        {
            const unsigned int i0 = (i + 1) % 3;
            const unsigned int i1 = (i + 2) % 3;
            const TReal s0 = side[i0];
            const TReal s1 = side[i1];

            TReal coef0 = 0;
            if (s0 == 0 && s1 == 0) // edge on line (AB), not considered
                continue;
            else if (s0 == 0)
                coef0 = 1;
            else if (s1 == 0)
                coef0 = 0;
            else if ((s0 > 0) == (s1 > 0)) // both nodes on the same side
                continue;
            else
                coef0 = s1 / (s1 - s0);

            // Intersection parameter on [AB] should be in [-tol / |AB|, 1 + tol / |AB|], tested on d = parameter * |AB|^2
            const Vec3 inter = p[i0] * coef0 + p[i1] * (1 - coef0);
            const TReal d = sofa::type::dot(inter - a, ab);
            const TReal dEnd = d - ab2;
            if ((d < 0 && d * d > tol2 * ab2) || (dEnd > 0 && dEnd * dEnd > tol2 * ab2))
                continue;

            crossedEdges[i] = true;
            edgeCoefs[i] = coef0;
            crossed = true;
        }

        return crossed;
    }

    /**
    * @brief	Test if a ray intersects a triangle, and gives barycentric coordinates of the intersection if applicable
    * @remark   Implementation for 3D only
    * @tparam   Node iterable container (or sofa::type::Vec with cross() and norm())
    * @tparam   T scalar
    * @param	n0,n1,n2 nodes of the triangle
    * @param	t, u, v barycentric coefficients of the potential intersection in the triangle
    * @return	either if the given ray intersects the given triangle or not
    */
    template<typename TReal>
    [[nodiscard]]
    static constexpr bool rayIntersection(const sofa::type::Vec<3, TReal>& n0, const sofa::type::Vec<3, TReal>& n1, const sofa::type::Vec<3, TReal>& n2, const sofa::type::Vec<3, TReal>& origin, const sofa::type::Vec<3, TReal>& direction, TReal& t, TReal& u, TReal& v)
    {

        constexpr TReal epsilon = std::numeric_limits<TReal>::epsilon();
        constexpr TReal zero = static_cast<TReal>(0);
        constexpr TReal one = static_cast<TReal>(1);

        t = 0; u = 0; v = 0;

        const auto e0 = n1 - n0;
        const auto e1 = n2 - n0;

        sofa::type::Vec<3, TReal> tvec(type::NOINIT);
        sofa::type::Vec<3, TReal> pvec(type::NOINIT);
        sofa::type::Vec<3, TReal> qvec(type::NOINIT);
        TReal det;
        TReal inv_det;

        pvec = sofa::type::cross(direction, e1);

        det = sofa::type::dot(e0, pvec);

        if (std::fabs(det) <= epsilon)
        {
            return false;
        }

        inv_det = one / det;

        tvec = origin - n0;

        u = sofa::type::dot(tvec, pvec) * inv_det;
        if (u < zero - epsilon || u > one + epsilon)
            return false;

        qvec = sofa::type::cross(tvec, e0);

        v = sofa::type::dot(direction, qvec) * inv_det;
        if (v < zero - epsilon || (u + v) > one + epsilon)
            return false;

        t = sofa::type::dot(e1, qvec) * inv_det;

        if (t < epsilon || t != t || v != v || u != u)
            return false;

        return true;
    }

   /**
   * @brief	Test if a ray intersects a triangle
   * @remark   Implementation for 3D only
   * @tparam   Node iterable container (or sofa::type::Vec with cross() and norm())
   * @tparam   T scalar
   * @param	n0,n1,n2 nodes of the triangle
   * @return	either if the given ray intersects the given triangle or not
   */
    template<typename TReal>
    [[nodiscard]]
    static constexpr bool rayIntersection(const sofa::type::Vec<3, TReal>& n0, const sofa::type::Vec<3, TReal>& n1, const sofa::type::Vec<3, TReal>& n2, const sofa::type::Vec<3, TReal>& origin, const sofa::type::Vec<3, TReal>& direction)
    {
        TReal t, u, v;
        return rayIntersection(n0, n1, n2, origin, direction, t, u, v);
    }

};

} // namespace sofa::geometry
