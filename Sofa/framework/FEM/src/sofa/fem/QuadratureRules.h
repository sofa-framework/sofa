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
#include <sofa/fem/config.h>
#include <sofa/type/trait/FloatingPoint.h>

#include <sofa/geometry/Edge.h>
#include <sofa/geometry/Triangle.h>
#include <sofa/geometry/Quad.h>
#include <sofa/geometry/Tetrahedron.h>
#include <sofa/geometry/Hexahedron.h>
#include <sofa/geometry/Prism.h>
#include <sofa/geometry/Pyramid.h>
#include <sofa/geometry/QuadraticElements.h>
#include <sofa/type/Vec.h>

#include <array>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace sofa::fem
{

/// Mapping element types to their integration reference domain. 
/// This domain is the same irrespective of the order of the element.
template <class ElementType>
struct ReferenceDomain
{
    using type = ElementType;
};

template <> struct ReferenceDomain<sofa::geometry::QuadraticEdge>        { using type = sofa::geometry::Edge; };
template <> struct ReferenceDomain<sofa::geometry::QuadraticTriangle>    { using type = sofa::geometry::Triangle; };
template <> struct ReferenceDomain<sofa::geometry::QuadraticQuad>        { using type = sofa::geometry::Quad; };
template <> struct ReferenceDomain<sofa::geometry::QuadraticTetrahedron> { using type = sofa::geometry::Tetrahedron; };
template <> struct ReferenceDomain<sofa::geometry::QuadraticHexahedron>  { using type = sofa::geometry::Hexahedron; };

template <class ElementType>
using ReferenceDomain_t = typename ReferenceDomain<ElementType>::type;

/// Always false, but dependent on its argument: will trigger compilation failure in case no rule
/// has been tabulated for the requested degree.
template <sofa::Size>
inline constexpr bool degreeIsNotTabulated = false;

/**
 * Quadrature rules over the reference domain of a topological element.
 *
 * An incomplete type, followed by specializations. Each specialization exposes:
 *  - TopologicalDimension, the dimension of the reference domain;
 *  - tabulatedDegrees, the polynomial degrees for which a table is provided, ascending;
 *  - points<Degree, Real>(), the table for one of those degrees.
 *
 * A request for a degree that is not tabulated is served by the smallest tabulated
 * degree above it; see QuadratureDispatch.
 *
 * A rule of degree d integrates exactly all the polynomials of total degree d. From degree 3, the
 * rules of the quad and the hexahedron are tensor products, hence they are also exact for the
 * polynomials of degree d in each variable separately, which is the space spanned by the products
 * of their shape functions. This is not the case of the rule of degree 2 of the quad.
 */
template <class Domain>
struct QuadratureRules;

template <class Domain, class Real>
using QuadraturePointAndWeight_t =
    std::pair<sofa::type::Vec<QuadratureRules<Domain>::TopologicalDimension, Real>, Real>;

/// Reference domain: the segment [-1, 1].
template <>
struct QuadratureRules<sofa::geometry::Edge>
{
    static constexpr sofa::Size TopologicalDimension = 1;
    static constexpr std::array<sofa::Size, 3> tabulatedDegrees { 1, 3, 7 };

    template <sofa::Size Degree, class Real>
    static constexpr auto points()
    {
        using Point = sofa::type::Vec<TopologicalDimension, Real>;
        using PointAndWeight = std::pair<Point, Real>;

        if constexpr (Degree == 1)
        {
            // 1-point midpoint rule
            return std::array<PointAndWeight, 1>{
                std::make_pair(Point(static_cast<Real>(0)), static_cast<Real>(2))
            };
        }
        else if constexpr (Degree == 3)
        {
            // 2-point Gauss-Legendre rule
            constexpr Real g = std::numbers::inv_sqrt3_v<Real>; // 1/sqrt(3)
            return std::array<PointAndWeight, 2>{
                std::make_pair(Point(-g), static_cast<Real>(1)),
                std::make_pair(Point( g), static_cast<Real>(1))
            };
        }
        else if constexpr (Degree == 7)
        {
            // 4-point Gauss-Legendre rule
            constexpr Real g0 = static_cast<Real>(0.861136311594052575223946488893); // sqrt(3/7 + 2/7*sqrt(6/5))
            constexpr Real g1 = static_cast<Real>(0.339981043584856264802665759103); // sqrt(3/7 - 2/7*sqrt(6/5))
            constexpr Real w0 = static_cast<Real>(0.347854845137453857373063949222); // (18 - sqrt(30))/36
            constexpr Real w1 = static_cast<Real>(0.652145154862546142626936050778); // (18 + sqrt(30))/36
            return std::array<PointAndWeight, 4>{
                std::make_pair(Point(-g0), w0),
                std::make_pair(Point(-g1), w1),
                std::make_pair(Point( g1), w1),
                std::make_pair(Point( g0), w0)
            };
        }
        else
        {
            static_assert(degreeIsNotTabulated<Degree>, "QuadratureRules<Edge>: degree is not tabulated");
        }
    }
};

/// Reference domain: the unit triangle (0,0), (1,0), (0,1).
template <>
struct QuadratureRules<sofa::geometry::Triangle>
{
    static constexpr sofa::Size TopologicalDimension = 2;
    static constexpr std::array<sofa::Size, 4> tabulatedDegrees { 1, 2, 4, 6 };

    template <sofa::Size Degree, class Real>
    static constexpr auto points()
    {
        using Point = sofa::type::Vec<TopologicalDimension, Real>;
        using PointAndWeight = std::pair<Point, Real>;

        constexpr Real third = static_cast<Real>(1) / static_cast<Real>(3); // 1/3
        constexpr Real sixth = static_cast<Real>(1) / static_cast<Real>(6); // 1/6

        if constexpr (Degree == 1)
        {
            // 1-point centroid rule
            return std::array<PointAndWeight, 1>{
                std::make_pair(Point(third, third), static_cast<Real>(0.5)) // area of the reference triangle
            };
        }
        else if constexpr (Degree == 2)
        {
            // 3-point interior rule
            constexpr Real a = static_cast<Real>(2) / static_cast<Real>(3); // 2/3
            return std::array<PointAndWeight, 3>{
                std::make_pair(Point(sixth, sixth), sixth),
                std::make_pair(Point(a,     sixth), sixth),
                std::make_pair(Point(sixth, a),     sixth)
            };
        }
        else if constexpr (Degree == 4)
        {
            // 6-point rule (Dunavant, 1985): two orbits (a, a, 1-2a) in barycentric coordinates
            constexpr Real a0 = static_cast<Real>(0.445948490915964886318329253883);
            constexpr Real b0 = static_cast<Real>(1) - static_cast<Real>(2) * a0;
            constexpr Real w0 = static_cast<Real>(0.223381589678011465695007008433) / static_cast<Real>(2);
            constexpr Real a1 = static_cast<Real>(0.0915762135097707434595714634022);
            constexpr Real b1 = static_cast<Real>(1) - static_cast<Real>(2) * a1;
            constexpr Real w1 = static_cast<Real>(0.1099517436553218676383263249) / static_cast<Real>(2);
            return std::array<PointAndWeight, 6>{
                std::make_pair(Point(a0, a0), w0),
                std::make_pair(Point(b0, a0), w0),
                std::make_pair(Point(a0, b0), w0),
                std::make_pair(Point(a1, a1), w1),
                std::make_pair(Point(b1, a1), w1),
                std::make_pair(Point(a1, b1), w1)
            };
        }
        else if constexpr (Degree == 6)
        {
            // 12-point rule (Dunavant, 1985): two orbits (a, a, 1-2a) and one orbit (c, d, 1-c-d)
            // in barycentric coordinates
            constexpr Real a0 = static_cast<Real>(0.249286745170910421291638553107);
            constexpr Real b0 = static_cast<Real>(1) - static_cast<Real>(2) * a0;
            constexpr Real w0 = static_cast<Real>(0.116786275726379366025289611386) / static_cast<Real>(2);
            constexpr Real a1 = static_cast<Real>(0.0630890144915022283403316028708);
            constexpr Real b1 = static_cast<Real>(1) - static_cast<Real>(2) * a1;
            constexpr Real w1 = static_cast<Real>(0.0508449063702068169209368091069) / static_cast<Real>(2);
            constexpr Real c = static_cast<Real>(0.0531450498448169473532496716314);
            constexpr Real d = static_cast<Real>(0.310352451033784405416607733957);
            constexpr Real e = static_cast<Real>(1) - c - d;
            constexpr Real w2 = static_cast<Real>(0.0828510756183735751935534564204) / static_cast<Real>(2);
            return std::array<PointAndWeight, 12>{
                std::make_pair(Point(a0, a0), w0),
                std::make_pair(Point(b0, a0), w0),
                std::make_pair(Point(a0, b0), w0),
                std::make_pair(Point(a1, a1), w1),
                std::make_pair(Point(b1, a1), w1),
                std::make_pair(Point(a1, b1), w1),
                std::make_pair(Point(c, d), w2),
                std::make_pair(Point(d, c), w2),
                std::make_pair(Point(c, e), w2),
                std::make_pair(Point(e, c), w2),
                std::make_pair(Point(d, e), w2),
                std::make_pair(Point(e, d), w2)
            };
        }
        else
        {
            static_assert(degreeIsNotTabulated<Degree>, "QuadratureRules<Triangle>: degree is not tabulated");
        }
    }
};

/// Reference domain: the square [-1, 1]^2.
template <>
struct QuadratureRules<sofa::geometry::Quad>
{
    static constexpr sofa::Size TopologicalDimension = 2;
    static constexpr std::array<sofa::Size, 4> tabulatedDegrees { 1, 2, 3, 7 };

    template <sofa::Size Degree, class Real>
    static constexpr auto points()
    {
        using Point = sofa::type::Vec<TopologicalDimension, Real>;
        using PointAndWeight = std::pair<Point, Real>;

        if constexpr (Degree == 1)
        {
            // 1-point centroid rule
            return std::array<PointAndWeight, 1>{
                std::make_pair(Point(static_cast<Real>(0), static_cast<Real>(0)), static_cast<Real>(4))
            };
        }
        else if constexpr (Degree == 2)
        {
            // 3-point rule
            constexpr Real sqrt2_3 = std::numbers::sqrt2_v<Real> * std::numbers::inv_sqrt3_v<Real>; // sqrt(2/3)
            constexpr Real inv_sqrt6 = std::numbers::inv_sqrt3_v<Real> / std::numbers::sqrt2_v<Real>; // 1/sqrt(6)
            constexpr Real inv_sqrt2 = std::numbers::sqrt2_v<Real> / static_cast<Real>(2); // 1/sqrt(2)
            constexpr Real w = static_cast<Real>(4) / static_cast<Real>(3); // 4/3

            return std::array<PointAndWeight, 3>{
                std::make_pair(Point( sqrt2_3,    static_cast<Real>(0)), w),
                std::make_pair(Point(-inv_sqrt6, -inv_sqrt2),            w),
                std::make_pair(Point(-inv_sqrt6,  inv_sqrt2),            w)
            };
        }
        else if constexpr (Degree == 3)
        {
            // 2x2 Gauss-Legendre rule
            constexpr Real g = std::numbers::inv_sqrt3_v<Real>; // 1/sqrt(3)
            constexpr Real one = static_cast<Real>(1);
            return std::array<PointAndWeight, 4>{
                std::make_pair(Point(-g, -g), one),
                std::make_pair(Point( g, -g), one),
                std::make_pair(Point( g,  g), one),
                std::make_pair(Point(-g,  g), one)
            };
        }
        else if constexpr (Degree == 7)
        {
            // 4x4 Gauss-Legendre rule
            constexpr auto gauss = QuadratureRules<sofa::geometry::Edge>::points<7, Real>();

            std::array<PointAndWeight, gauss.size() * gauss.size()> q {};
            sofa::Size k = 0;
            for (const auto& [x, wx] : gauss)
                for (const auto& [y, wy] : gauss)
                    q[k++] = std::make_pair(Point(x[0], y[0]), wx * wy);
            return q;
        }
        else
        {
            static_assert(degreeIsNotTabulated<Degree>, "QuadratureRules<Quad>: degree is not tabulated");
        }
    }
};

/// Reference domain: the unit tetrahedron (0,0,0), (1,0,0), (0,1,0), (0,0,1).
template <>
struct QuadratureRules<sofa::geometry::Tetrahedron>
{
    static constexpr sofa::Size TopologicalDimension = 3;
    static constexpr std::array<sofa::Size, 4> tabulatedDegrees { 1, 2, 3, 6 };

    template <sofa::Size Degree, class Real>
    static constexpr auto points()
    {
        using Point = sofa::type::Vec<TopologicalDimension, Real>;
        using PointAndWeight = std::pair<Point, Real>;

        if constexpr (Degree == 1)
        {
            // 1-point centroid rule
            constexpr Real quarter = static_cast<Real>(0.25); // 1/4
            return std::array<PointAndWeight, 1>{
                std::make_pair(Point(quarter, quarter, quarter),
                               static_cast<Real>(1) / static_cast<Real>(6)) // volume of the reference tetrahedron
            };
        }
        else if constexpr (Degree == 2)
        {
            // 4-point rule
            constexpr Real sqrt5 = static_cast<Real>(2.23606797749978969640917366873); // sqrt(5)
            constexpr Real a = (static_cast<Real>(5) - sqrt5) / static_cast<Real>(20);
            constexpr Real b = (static_cast<Real>(5) + static_cast<Real>(3) * sqrt5) / static_cast<Real>(20);
            constexpr Real w = static_cast<Real>(1) / static_cast<Real>(24); // 1/24

            return std::array<PointAndWeight, 4>{
                std::make_pair(Point(a, a, a), w),
                std::make_pair(Point(b, a, a), w),
                std::make_pair(Point(a, b, a), w),
                std::make_pair(Point(a, a, b), w)
            };
        }
        else if constexpr (Degree == 3)
        {
            // 8-point rule: the vertices and the centroids of the faces
            constexpr Real zero = static_cast<Real>(0);
            constexpr Real one = static_cast<Real>(1);
            constexpr Real third = static_cast<Real>(1) / static_cast<Real>(3); // 1/3
            constexpr Real wVertex = static_cast<Real>(1) / static_cast<Real>(240); // 1/40 of the volume
            constexpr Real wFace = static_cast<Real>(9) / static_cast<Real>(240); // 9/40 of the volume

            return std::array<PointAndWeight, 8>{
                std::make_pair(Point(zero, zero, zero), wVertex),
                std::make_pair(Point(one,  zero, zero), wVertex),
                std::make_pair(Point(zero, one,  zero), wVertex),
                std::make_pair(Point(zero, zero, one),  wVertex),
                std::make_pair(Point(third, third, third), wFace),
                std::make_pair(Point(zero,  third, third), wFace),
                std::make_pair(Point(third, zero,  third), wFace),
                std::make_pair(Point(third, third, zero),  wFace)
            };
        }
        else if constexpr (Degree == 6)
        {
            // 24-point rule (Keast, 1986): three orbits (a, a, a, 1-3a) and one orbit
            // (c, c, d, 1-2c-d) in barycentric coordinates
            constexpr Real volume = static_cast<Real>(1) / static_cast<Real>(6);
            constexpr std::array<Real, 3> a {
                static_cast<Real>(0.214602871259152029288839219386),
                static_cast<Real>(0.0406739585346113531155794489564),
                static_cast<Real>(0.322337890142275510343994470762)
            };
            constexpr std::array<Real, 3> w {
                static_cast<Real>(0.0399227502581674920996906275575) * volume,
                static_cast<Real>(0.0100772110553206429480132374459) * volume,
                static_cast<Real>(0.0553571815436547220951532778537) * volume
            };
            constexpr Real c = static_cast<Real>(0.0636610018750175252992355276057);
            constexpr Real d = static_cast<Real>(0.269672331458315808034097805728);
            constexpr Real e = static_cast<Real>(1) - static_cast<Real>(2) * c - d;
            constexpr Real wc = static_cast<Real>(27) / static_cast<Real>(560) * volume;

            std::array<PointAndWeight, 24> q {};
            sofa::Size k = 0;
            for (sofa::Size orbit = 0; orbit < 3; ++orbit)
            {
                const Real b = static_cast<Real>(1) - static_cast<Real>(3) * a[orbit];
                q[k++] = std::make_pair(Point(a[orbit], a[orbit], a[orbit]), w[orbit]);
                q[k++] = std::make_pair(Point(b,        a[orbit], a[orbit]), w[orbit]);
                q[k++] = std::make_pair(Point(a[orbit], b,        a[orbit]), w[orbit]);
                q[k++] = std::make_pair(Point(a[orbit], a[orbit], b),        w[orbit]);
            }
            // all the ways to place d and e among the four barycentric coordinates
            for (sofa::Size i = 0; i < 4; ++i)
            {
                for (sofa::Size j = 0; j < 4; ++j)
                {
                    if (i != j)
                    {
                        std::array<Real, 4> l { c, c, c, c };
                        l[i] = d;
                        l[j] = e;
                        q[k++] = std::make_pair(Point(l[1], l[2], l[3]), wc);
                    }
                }
            }
            return q;
        }
        else
        {
            static_assert(degreeIsNotTabulated<Degree>, "QuadratureRules<Tetrahedron>: degree is not tabulated");
        }
    }
};

/// Reference domain: the cube [-1, 1]^3.
template <>
struct QuadratureRules<sofa::geometry::Hexahedron>
{
    static constexpr sofa::Size TopologicalDimension = 3;
    static constexpr std::array<sofa::Size, 4> tabulatedDegrees { 1, 3, 5, 7 };

    template <sofa::Size Degree, class Real>
    static constexpr auto points()
    {
        using Point = sofa::type::Vec<TopologicalDimension, Real>;
        using PointAndWeight = std::pair<Point, Real>;

        if constexpr (Degree == 1)
        {
            // 1-point centroid rule
            constexpr Real zero = static_cast<Real>(0);
            return std::array<PointAndWeight, 1>{
                std::make_pair(Point(zero, zero, zero), static_cast<Real>(8))
            };
        }
        else if constexpr (Degree == 3)
        {
            // 2x2x2 Gauss-Legendre rule, in the node order of sofa::geometry::Hexahedron
            constexpr Real g = std::numbers::inv_sqrt3_v<Real>; // 1/sqrt(3)
            constexpr Real one = static_cast<Real>(1);
            return std::array<PointAndWeight, 8>{
                std::make_pair(Point(-g, -g, -g), one),
                std::make_pair(Point( g, -g, -g), one),
                std::make_pair(Point( g,  g, -g), one),
                std::make_pair(Point(-g,  g, -g), one),
                std::make_pair(Point(-g, -g,  g), one),
                std::make_pair(Point( g, -g,  g), one),
                std::make_pair(Point( g,  g,  g), one),
                std::make_pair(Point(-g,  g,  g), one)
            };
        }
        else if constexpr (Degree == 5)
        {
            // 3x3x3 Gauss-Legendre rule
            constexpr Real g = static_cast<Real>(0.774596669241483377035853079956); // sqrt(3/5)
            constexpr std::array<Real, 3> node { -g, static_cast<Real>(0), g };
            constexpr std::array<Real, 3> weight {
                static_cast<Real>(5) / static_cast<Real>(9), // 5/9
                static_cast<Real>(8) / static_cast<Real>(9), // 8/9
                static_cast<Real>(5) / static_cast<Real>(9)  // 5/9
            };

            std::array<PointAndWeight, 27> q {};
            sofa::Size k = 0;
            for (sofa::Size i = 0; i < 3; ++i)
                for (sofa::Size j = 0; j < 3; ++j)
                    for (sofa::Size l = 0; l < 3; ++l)
                        q[k++] = std::make_pair(Point(node[i], node[j], node[l]),
                                                weight[i] * weight[j] * weight[l]);
            return q;
        }
        else if constexpr (Degree == 7)
        {
            // 4x4x4 Gauss-Legendre rule
            constexpr auto gauss = QuadratureRules<sofa::geometry::Edge>::points<7, Real>();

            std::array<PointAndWeight, gauss.size() * gauss.size() * gauss.size()> q {};
            sofa::Size k = 0;
            for (const auto& [x, wx] : gauss)
                for (const auto& [y, wy] : gauss)
                    for (const auto& [z, wz] : gauss)
                        q[k++] = std::make_pair(Point(x[0], y[0], z[0]), wx * wy * wz);
            return q;
        }
        else
        {
            static_assert(degreeIsNotTabulated<Degree>, "QuadratureRules<Hexahedron>: degree is not tabulated");
        }
    }
};

/// Reference domain: the unit triangle extruded along z over [0, 1].
template <>
struct QuadratureRules<sofa::geometry::Prism>
{
    static constexpr sofa::Size TopologicalDimension = 3;
    static constexpr std::array<sofa::Size, 2> tabulatedDegrees { 1, 3 };

    template <sofa::Size Degree, class Real>
    static constexpr auto points()
    {
        using Point = sofa::type::Vec<TopologicalDimension, Real>;
        using PointAndWeight = std::pair<Point, Real>;

        if constexpr (Degree == 1)
        {
            // centroid of the triangle x 2-point Gauss-Legendre along the extrusion
            constexpr Real third = static_cast<Real>(1) / static_cast<Real>(3); // 1/3
            constexpr Real g = std::numbers::inv_sqrt3_v<Real>; // 1/sqrt(3)
            constexpr Real half = static_cast<Real>(0.5);
            constexpr Real one = static_cast<Real>(1);
            constexpr Real w = static_cast<Real>(0.25); // 1/4

            return std::array<PointAndWeight, 2>{
                std::make_pair(Point(third, third, half * (one - g)), w),
                std::make_pair(Point(third, third, half * (one + g)), w)
            };
        }
        else if constexpr (Degree == 3)
        {
            // 6-point rule of the triangle x 2-point Gauss-Legendre along the extrusion: exact for
            // the products of a polynomial of degree 3 in (x, y) and a polynomial of degree 3 in z
            constexpr auto triangle = QuadratureRules<sofa::geometry::Triangle>::points<4, Real>();
            constexpr auto gauss = QuadratureRules<sofa::geometry::Edge>::points<3, Real>();
            constexpr Real half = static_cast<Real>(0.5);

            std::array<PointAndWeight, triangle.size() * gauss.size()> q {};
            sofa::Size k = 0;
            for (const auto& [z, wz] : gauss)
                for (const auto& [xy, wxy] : triangle)
                    // the extrusion is over [0, 1], the Gauss-Legendre rule over [-1, 1]
                    q[k++] = std::make_pair(
                        Point(xy[0], xy[1], half * (static_cast<Real>(1) + z[0])), half * wz * wxy);
            return q;
        }
        else
        {
            static_assert(degreeIsNotTabulated<Degree>, "QuadratureRules<Prism>: degree is not tabulated");
        }
    }
};

/// Reference domain: the cube [-1, 1]^3 collapsed onto the pyramid apex.
/// The Jacobian of the collapse is proportional to (1-z)^2. It is part of any integrand, so it is
/// not counted in the degree of a rule: a rule of degree d is exact up to the degree d+2 in z.
template <>
struct QuadratureRules<sofa::geometry::Pyramid>
{
    static constexpr sofa::Size TopologicalDimension = 3;
    static constexpr std::array<sofa::Size, 2> tabulatedDegrees { 1, 3 };

    template <sofa::Size Degree, class Real>
    static constexpr auto points()
    {
        using Point = sofa::type::Vec<TopologicalDimension, Real>;
        using PointAndWeight = std::pair<Point, Real>;

        if constexpr (Degree == 1)
        {
            // 2x2x2 Gauss-Legendre rule
            constexpr Real g = std::numbers::inv_sqrt3_v<Real>; // 1/sqrt(3)
            constexpr Real one = static_cast<Real>(1);
            return std::array<PointAndWeight, 8>{
                std::make_pair(Point(-g, -g, -g), one),
                std::make_pair(Point( g, -g, -g), one),
                std::make_pair(Point( g,  g, -g), one),
                std::make_pair(Point(-g,  g, -g), one),
                std::make_pair(Point(-g, -g,  g), one),
                std::make_pair(Point( g, -g,  g), one),
                std::make_pair(Point( g,  g,  g), one),
                std::make_pair(Point(-g,  g,  g), one)
            };
        }
        else if constexpr (Degree == 3)
        {
            // 3x3x3 Gauss-Legendre rule
            return QuadratureRules<sofa::geometry::Hexahedron>::points<5, Real>();
        }
        else
        {
            static_assert(degreeIsNotTabulated<Degree>, "QuadratureRules<Pyramid>: degree is not tabulated");
        }
    }
};

/**
 * Selects a quadrature rule out of QuadratureRules<Domain>, at compile time or at runtime.
 *
 * A requested degree that is not tabulated is served by the smallest tabulated degree
 * above it, so a caller states the accuracy it needs and never a table size. The
 * selection is derived from Rules::tabulatedDegrees, which stays the single place where
 * the available rules of a domain are listed.
 */
template <class Domain>
struct QuadratureDispatch
{
    using Rules = QuadratureRules<Domain>;
    static constexpr sofa::Size TopologicalDimension = Rules::TopologicalDimension;

    template <class Real>
    using PointAndWeight = QuadraturePointAndWeight_t<Domain, Real>;

    /// Smallest tabulated degree integrating a polynomial of the requested degree
    /// exactly, or 0 when the request exceeds every table of this domain.
    static constexpr sofa::Size smallestSufficientDegree(sofa::Size requestedDegree)
    {
        for (const sofa::Size degree : Rules::tabulatedDegrees)
        {
            if (degree >= requestedDegree)
            {
                return degree;
            }
        }
        return 0;
    }

    /// The table itself, selected at compile time.
    template <sofa::Size RequestedDegree, class Real>
    static constexpr auto points()
    {
        constexpr sofa::Size degree = smallestSufficientDegree(RequestedDegree);
        static_assert(degree != 0,
            "QuadratureDispatch: no quadrature rule is tabulated for the requested degree");
        return tabulatedPoints<degree, Real>();
    }

    /// View of the table matching a degree known only at runtime.
    template <class Real>
    static std::span<const PointAndWeight<Real>> rule(sofa::Size requestedDegree)
    {
        return select<Real>(requestedDegree,
            std::make_index_sequence<Rules::tabulatedDegrees.size()>{});
    }

private:
    /**
     * The rule of one tabulated degree, in Real.
     *
     * The tables are computed at compile time. A Real which is not a floating-point type may not
     * support constant evaluation: the table is then computed in its floating-point type (see
     * sofa::type::FloatingPoint), and converted explicitly.
     */
    template <sofa::Size Degree, class Real>
    static constexpr auto tabulatedPoints()
    {
        using FloatingPoint = sofa::type::FloatingPoint_t<Real>;
        if constexpr (std::is_same_v<Real, FloatingPoint>)
        {
            return Rules::template points<Degree, Real>();
        }
        else
        {
            constexpr auto tabulated = Rules::template points<Degree, FloatingPoint>();
            std::array<PointAndWeight<Real>, tabulated.size()> converted;
            for (std::size_t i = 0; i < tabulated.size(); ++i)
            {
                converted[i] = PointAndWeight<Real>(
                    sofa::type::Vec<TopologicalDimension, Real>(tabulated[i].first),
                    static_cast<Real>(tabulated[i].second));
            }
            return converted;
        }
    }

    /// The table of one tabulated degree.
    template <sofa::Size Degree, class Real>
    static std::span<const PointAndWeight<Real>> table()
    {
        static constexpr auto tabulated = tabulatedPoints<Degree, Real>();
        return tabulated;
    }

    /**
     * Runtime counterpart of smallestSufficientDegree: keeps the table of the first
     * tabulated degree that covers the request.
     *
     * Index is the pack 0, 1, ... over Rules::tabulatedDegrees, so the fold below expands
     * to one test per tabulated degree. For a domain tabulating {1, 3, 5} it reads:
     *
     *     (requestedDegree <= 1 ? (selected = table<1, Real>(), true) : false) ||
     *     (requestedDegree <= 3 ? (selected = table<3, Real>(), true) : false) ||
     *     (requestedDegree <= 5 ? (selected = table<5, Real>(), true) : false)
     *
     * tabulatedDegrees is ascending and || short-circuits, so the first sufficient table
     * is the one kept and the smaller ones are never evaluated. Each term yields a bool
     * because a fold over || demands one; the comma operator performs the assignment and
     * then reports true. The fold is false only when no degree matched, hence the throw.
     */
    template <class Real, std::size_t... Index>
    static std::span<const PointAndWeight<Real>> select(
        sofa::Size requestedDegree, std::index_sequence<Index...>)
    {
        std::span<const PointAndWeight<Real>> selected;

        const bool isTabulated = ((requestedDegree <= Rules::tabulatedDegrees[Index]
            ? (selected = table<Rules::tabulatedDegrees[Index], Real>(), true)
            : false) || ...);

        if (!isTabulated)
        {
            throw std::invalid_argument(
                std::string("QuadratureDispatch<")
                + sofa::geometry::elementTypeToString(Domain::Element_type)
                + ">: no quadrature rule is tabulated for degree "
                + std::to_string(requestedDegree));
        }

        return selected;
    }
};

/**
 * Quadrature interface of a finite element: the rules of its reference domain, restricted
 * to the degrees its interpolation order admits.
 *
 * ElementType supplies the domain (through ReferenceDomain) and the interpolation order
 * (through sofa::geometry), so an element only states the degree it wants by default.
 * DefaultDegree is given explicitly rather than derived, because the accuracy an element
 * ships with is a choice, not a consequence of its order.
 */
template <class ElementType, class Real, sofa::Size DefaultDegree>
struct FiniteElementQuadrature
{
    using Domain = ReferenceDomain_t<ElementType>;
    using Dispatch = QuadratureDispatch<Domain>;
    using QuadraturePointAndWeight = QuadraturePointAndWeight_t<Domain, Real>;

    static constexpr sofa::Size InterpolationOrder = ElementType::PolynomialOrder;

    /// Lowest degree integrating the stiffness integrand of an order-p element exactly on
    /// an affine mapping: the product of two shape function gradients is of degree 2(p-1).
    /// Clamped to 1, since no degree-0 rule is tabulated.
    static constexpr sofa::Size MinimumQuadratureDegree =
        InterpolationOrder > 1 ? 2 * (InterpolationOrder - 1) : 1;

    static constexpr sofa::Size DefaultQuadratureDegree = DefaultDegree;
    static_assert(DefaultQuadratureDegree >= MinimumQuadratureDegree,
        "the default quadrature degree is too low for the order of this element");

    /// Quadrature points and weights of the given degree, resolved at compile time.
    template <sofa::Size Degree = DefaultQuadratureDegree>
    static constexpr auto quadraturePoints()
    {
        static_assert(Degree >= MinimumQuadratureDegree,
            "quadrature degree too low for the interpolation order of this element");
        return Dispatch::template points<Degree, Real>();
    }

    /// Quadrature points and weights of a degree known only at runtime; view of the
    /// compile-time table.
    static std::span<const QuadraturePointAndWeight> quadratureRule(sofa::Size degree)
    {
        if (degree < MinimumQuadratureDegree)
        {
            throw std::invalid_argument(
                std::string("FiniteElement<")
                + sofa::geometry::elementTypeToString(ElementType::Element_type)
                + ">::quadratureRule: degree " + std::to_string(degree)
                + " is too low for an element of interpolation order "
                + std::to_string(InterpolationOrder));
        }
        return Dispatch::template rule<Real>(degree);
    }
};

}
