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

#include <sofa/geometry/Triangle.h>

#include <sofa/type/fixed_array.h>
#include <sofa/type/Vec.h>
#include <array>

#include <gtest/gtest.h>

namespace sofa
{
template <typename VecType>
class Geometry2DTriangle_test : public ::testing::Test
{
};
template <typename VecType>
class Geometry3DTriangle_test : public ::testing::Test
{
};

template <typename VecType>
class GeometryVec2DTriangle_test : public ::testing::Test
{
};
template <typename VecType>
class GeometryVec3DTriangle_test : public ::testing::Test
{
};

using Vec2Types = ::testing::Types <
    std::array<float, 2>, sofa::type::fixed_array<float, 2>, sofa::type::Vec < 2, float >,
    std::array<double, 2>, sofa::type::fixed_array<double, 2>, sofa::type::Vec < 2, double >>;
TYPED_TEST_SUITE(Geometry2DTriangle_test, Vec2Types);

using Vec3Types = ::testing::Types <
    std::array<float, 3>, sofa::type::fixed_array<float, 3>, sofa::type::Vec < 3, float >,
    std::array<double, 3>, sofa::type::fixed_array<double, 3>, sofa::type::Vec < 3, double >>;
TYPED_TEST_SUITE(Geometry3DTriangle_test, Vec3Types);

using SofaVec2Types = ::testing::Types <sofa::type::Vec < 2, float >, sofa::type::Vec < 2, double > >;
TYPED_TEST_SUITE(GeometryVec2DTriangle_test, SofaVec2Types);

using SofaVec3Types = ::testing::Types <sofa::type::Vec < 3, float >, sofa::type::Vec < 3, double > >;
TYPED_TEST_SUITE(GeometryVec3DTriangle_test, SofaVec3Types);



TYPED_TEST(Geometry2DTriangle_test, area)
{
    const TypeParam a{ -2.f, 3.f };
    const TypeParam b{ -3.f, -1.f };
    const TypeParam c{ 3.f, -2.f };

    const auto testArea = sofa::geometry::Triangle::area(a, b, c);

    EXPECT_FLOAT_EQ(float(testArea), 12.5f);
}

TYPED_TEST(Geometry3DTriangle_test, area)
{
    const TypeParam a{ -5.f, 5.f, -5.f };
    const TypeParam b{ 1.f, -6.f, 6.f };
    const TypeParam c{ 2.f, -3.f, 4.f };

    const auto testArea = sofa::geometry::Triangle::area(a, b, c);
    EXPECT_FLOAT_EQ(float(testArea), 19.306734f);
}

TYPED_TEST(Geometry2DTriangle_test, flat_area)
{
    const TypeParam a{ 0.f, 0.f };
    const TypeParam b{ 0.f, 2.f };
    const TypeParam c{ 0.f, 1.f };

    const auto testArea = sofa::geometry::Triangle::area(a, b, c);
    EXPECT_FLOAT_EQ(testArea, 0);
}

TYPED_TEST(Geometry3DTriangle_test, flat_area)
{
    const TypeParam a{ 0.f, 0.f, 0.f };
    const TypeParam b{ 0.f, 2.f, 0.f };
    const TypeParam c{ 0.f, 1.f, 0.f };

    const auto testArea = sofa::geometry::Triangle::area(a, b, c);
    EXPECT_EQ(testArea, 0);
}


TYPED_TEST(Geometry3DTriangle_test, normal)
{
    // normal case
    const TypeParam a{ 0.f, 0.f, 0.f };
    const TypeParam b{ 0.f, 2.f, 0.f };
    const TypeParam c{ 0.f, 0.f, 2.f };
    
    auto normal = sofa::geometry::Triangle::normal(a, b, c);
    EXPECT_FLOAT_EQ(float(normal[0]), 4.f);
    EXPECT_FLOAT_EQ(float(normal[1]), 0.f);
    EXPECT_FLOAT_EQ(float(normal[2]), 0.f);

    // flat triangle case
    const TypeParam a2{ 0.f, 0.f, 0.f };
    const TypeParam b2{ 0.f, 2.f, 0.f };
    const TypeParam c2{ 0.f, 1.f, 0.f };
    
    normal = sofa::geometry::Triangle::normal(a2, b2, c2);
    EXPECT_FLOAT_EQ(float(normal[0]), 0.f);
    EXPECT_FLOAT_EQ(float(normal[1]), 0.f);
    EXPECT_FLOAT_EQ(float(normal[2]), 0.f);
}


TYPED_TEST(GeometryVec2DTriangle_test, isPointInTriangle)
{
    using Scalar = typename TypeParam::value_type;

    const TypeParam a{ 0., 0. };
    const TypeParam b{ 2., 0. };
    const TypeParam c{ 2., 2. };
    sofa::type::Vec<3, Scalar> bary;

    //// point inside
    TypeParam p0{ 1.5, 0.5 };
    auto res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_FLOAT_EQ(float(bary[0]), 0.25f);
    EXPECT_FLOAT_EQ(float(bary[1]), 0.5f);
    EXPECT_FLOAT_EQ(float(bary[2]), 0.25f);

    // barycenter
    p0 = { 4./3., 2./3. };
    const auto bVal = float(1.f / 3.f);
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_NEAR(bary[0], bVal, 1e-4);
    EXPECT_NEAR(bary[1], bVal, 1e-4);
    EXPECT_NEAR(bary[2], bVal, 1e-4);

    // on edge
    p0 = { 1., 0. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_NEAR(bary[0], 0.5f, 1e-4);
    EXPECT_NEAR(bary[1], 0.5f, 1e-4);
    EXPECT_NEAR(bary[2], 0.0f, 1e-4);

    // on corner
    p0 = { 2., 0. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_FLOAT_EQ(float(bary[0]), 0.0f);
    EXPECT_FLOAT_EQ(float(bary[1]), 1.0f);
    EXPECT_FLOAT_EQ(float(bary[2]), 0.0f);

    // False case
    p0 = { 4., 10. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_FALSE(res);
    EXPECT_NEAR(bary[0], -1.0f, 1e-4);
    EXPECT_NEAR(bary[1], -3.0f, 1e-4);
    EXPECT_NEAR(bary[2], 5.0f, 1e-4);


    // Special cases
    // flat triangle
    const TypeParam d{ 1., 0. };
    p0 = { 0.5, 0. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, d, bary);
    EXPECT_FALSE(res);
    EXPECT_EQ(bary[0], -1);
    EXPECT_EQ(bary[1], -1);
    EXPECT_EQ(bary[2], -1);

    //special False cases along edge
    p0 = { 3., 3. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_FALSE(res);
    EXPECT_NEAR(bary[0], -0.5f, 1e-4);
    EXPECT_NEAR(bary[1], 0.f, 1e-4);
    EXPECT_NEAR(bary[2], 1.5f, 1e-4);
}


TYPED_TEST(GeometryVec3DTriangle_test, isPointInTriangle)
{
    using Scalar = typename TypeParam::value_type;

    const TypeParam a{ 0., 0., 0. };
    const TypeParam b{ 2., 0., 2. };
    const TypeParam c{ 0., 2., 0. };

    sofa::type::Vec<3, Scalar> bary;

    // point inside
    TypeParam p0{ 0.5, 0.5, 0.5 };
    auto res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_NEAR(bary[0], 0.5f, 1e-4);
    EXPECT_NEAR(bary[1], 0.25f, 1e-4);
    EXPECT_NEAR(bary[2], 0.25f, 1e-4);

    // barycenter
    p0 = { 2. / 3., 2. / 3. , 2. / 3. };
    const auto bVal = float(1.f / 3.f);
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_NEAR(bary[0], bVal, 1e-4);
    EXPECT_NEAR(bary[1], bVal, 1e-4);
    EXPECT_NEAR(bary[2], bVal, 1e-4);

    // on edge
    p0 = { 1., 1., 1. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_NEAR(bary[0], 0.f, 1e-4);
    EXPECT_NEAR(bary[1], 0.5f, 1e-4);
    EXPECT_NEAR(bary[2], 0.5f, 1e-4);

    // on corner
    p0 = { 0., 2., 0. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_EQ(bary[0], 0);
    EXPECT_EQ(bary[1], 0);
    EXPECT_EQ(bary[2], 1);

    // False cases
    // out of plan with assumePointIsInPlane=false
    p0 = { 1., 0.2, 0.2 };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary, false);
    EXPECT_FALSE(res);
    EXPECT_NEAR(bary[0], -1, 1e-4);
    EXPECT_NEAR(bary[1], -1, 1e-4);
    EXPECT_NEAR(bary[2], -1, 1e-4);

    // out of plan with assumePointIsInPlane=true (default): bary coords are all positive
    // so the function returns true even though the point is not in the triangle plane
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_TRUE(res);
    EXPECT_NEAR(bary[0], 0.6, 1e-4);
    EXPECT_NEAR(bary[1], 0.3, 1e-4);
    EXPECT_NEAR(bary[2], 0.1, 1e-4);

    // in plan but out of triangle
    p0 = { 2., 2., 2. };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary);
    EXPECT_FALSE(res);
    EXPECT_EQ(bary[0], -1);
    EXPECT_EQ(bary[1], 1);
    EXPECT_EQ(bary[2], 1);


    // Special cases
    // flat triangle
    const TypeParam d{ 1., 0., 1. };
    p0 = { 0.5, 0., 0.5 };
    res = sofa::geometry::Triangle::isPointInTriangle(p0, a, b, d, bary);
    EXPECT_FALSE(res);
    EXPECT_EQ(bary[0], -1);
    EXPECT_EQ(bary[1], -1);
    EXPECT_EQ(bary[2], -1);
}


TYPED_TEST(GeometryVec3DTriangle_test, isPointInTriangle_tolerance)
{
    using Scalar = typename TypeParam::value_type;

    const TypeParam a{ 0., 0., 0. };
    const TypeParam b{ 2., 0., 2. };
    const TypeParam c{ 0., 2., 0. };

    sofa::type::Vec<3, Scalar> bary;

    // point just outside edge (a, c): barycentric coordinates (0.5, -1e-4, 0.5 + 1e-4)
    const TypeParam p0{ -2e-4, 1. + 2e-4, -2e-4 };
    EXPECT_FALSE(sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary));
    EXPECT_NEAR(bary[1], -1e-4, 1e-5);
    EXPECT_FALSE(sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary, true, Scalar(1e-5)));
    EXPECT_TRUE(sofa::geometry::Triangle::isPointInTriangle(p0, a, b, c, bary, true, Scalar(1e-3)));
}

TYPED_TEST(GeometryVec2DTriangle_test, getBarycentricCoordinates)
{

    const TypeParam a{ 0., 0. };
    const TypeParam b{ 2., 0. };
    const TypeParam c{ 2., 2. };

    // point inside
    TypeParam p0{ 1.5, 0.5 };
    auto bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_FLOAT_EQ(float(bary[0]), 0.25f);
    EXPECT_FLOAT_EQ(float(bary[1]), 0.5f);
    EXPECT_FLOAT_EQ(float(bary[2]), 0.25f);

    // on vertex n0
    p0 = { 0., 0. };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_FLOAT_EQ(float(bary[0]), 1.0f);
    EXPECT_FLOAT_EQ(float(bary[1]), 0.0f);
    EXPECT_FLOAT_EQ(float(bary[2]), 0.0f);

    // on edge n0-n1
    p0 = { 1., 0. };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_NEAR(bary[0], 0.5f, 1e-4);
    EXPECT_NEAR(bary[1], 0.5f, 1e-4);
    EXPECT_NEAR(bary[2], 0.0f, 1e-4);

    // outside triangle
    p0 = { 4., 10. };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_NEAR(bary[0], -1.0f, 1e-4);
    EXPECT_NEAR(bary[1], -3.0f, 1e-4);
    EXPECT_NEAR(bary[2], 5.0f, 1e-4);

    // degenerate (flat) triangle
    const TypeParam d{ 1., 0. };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, d);
    EXPECT_EQ(bary[0], -1);
    EXPECT_EQ(bary[1], -1);
    EXPECT_EQ(bary[2], -1);
}


TYPED_TEST(GeometryVec3DTriangle_test, getBarycentricCoordinates)
{

    const TypeParam a{ 0., 0., 0. };
    const TypeParam b{ 2., 0., 2. };
    const TypeParam c{ 0., 2., 0. };

    // point inside (in-plane)
    TypeParam p0{ 0.5, 0.5, 0.5 };
    auto bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_NEAR(bary[0], 0.5f, 1e-4);
    EXPECT_NEAR(bary[1], 0.25f, 1e-4);
    EXPECT_NEAR(bary[2], 0.25f, 1e-4);

    // on vertex n2
    p0 = { 0., 2., 0. };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_EQ(bary[0], 0);
    EXPECT_EQ(bary[1], 0);
    EXPECT_EQ(bary[2], 1);

    // outside but in-plane
    p0 = { 2., 2., 2. };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_NEAR(bary[0], -1.0f, 1e-4);
    EXPECT_NEAR(bary[1], 1.0f, 1e-4);
    EXPECT_NEAR(bary[2], 1.0f, 1e-4);

    // out-of-plane point (projects inside)
    p0 = { 1., 0.2, 0.2 };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, c);
    EXPECT_NEAR(bary[0], 0.6f, 1e-4);
    EXPECT_NEAR(bary[1], 0.3f, 1e-4);
    EXPECT_NEAR(bary[2], 0.1f, 1e-4);

    // degenerate (flat) triangle
    const TypeParam d{ 1., 0., 1. };
    bary = sofa::geometry::Triangle::getBarycentricCoordinates(p0, a, b, d);
    EXPECT_EQ(bary[0], -1);
    EXPECT_EQ(bary[1], -1);
    EXPECT_EQ(bary[2], -1);
}


TYPED_TEST(GeometryVec3DTriangle_test, isPointOnPlane)
{
    // Triangle in the plane z = x (normal is proportional to (-1, 0, 1))
    const TypeParam a{ 0., 0., 0. };
    const TypeParam b{ 2., 0., 2. };
    const TypeParam c{ 0., 2., 0. };

    // point on the plane, inside the triangle
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 0.5, 0.5, 0.5 }, a, b, c));

    // point on vertex
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(a, a, b, c));
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(b, a, b, c));
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(c, a, b, c));

    // point on edge
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 1., 0., 1. }, a, b, c));

    // point on the plane but outside the triangle
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 3., 0., 3. }, a, b, c));
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ -5., 10., -5. }, a, b, c));

    // point off the plane
    EXPECT_FALSE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 1., 0.2, 0.2 }, a, b, c));
    EXPECT_FALSE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 0., 0., 5. }, a, b, c));
    EXPECT_FALSE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 1., 1., 0. }, a, b, c));

    // degenerate (collinear) triangle: always returns true
    const TypeParam d{ 1., 0., 1. };
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 99., 99., 99. }, a, b, d));
}


TYPED_TEST(GeometryVec2DTriangle_test, isPointOnPlane)
{
    // In 2D, all points are trivially on the same plane
    const TypeParam a{ 0., 0. };
    const TypeParam b{ 2., 0. };
    const TypeParam c{ 2., 2. };

    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 1., 1. }, a, b, c));
    EXPECT_TRUE(sofa::geometry::Triangle::isPointOnPlane(TypeParam{ 99., 99. }, a, b, c));
}


TEST(GeometryTriangle_test, isDirectionInCorner)
{
    // Corner at a between edges (a, b) and (a, c). Same results expected at any scale.
    for (const SReal scale : { 1e-9, 1e-4, 1., 1e4 })
    {
        const sofa::type::Vec3 a = sofa::type::Vec3(1., 2., 3.) * scale;
        const sofa::type::Vec3 b = a + sofa::type::Vec3(1., 0., 0.) * scale;
        const sofa::type::Vec3 c = a + sofa::type::Vec3(0., 1., 0.) * scale;

        EXPECT_TRUE(sofa::geometry::Triangle::isDirectionInCorner(a, b, c, sofa::type::Vec3(1., 1., 0.)));
        EXPECT_TRUE(sofa::geometry::Triangle::isDirectionInCorner(a, b, c, sofa::type::Vec3(1., 1., 5.))); // normal component ignored
        EXPECT_FALSE(sofa::geometry::Triangle::isDirectionInCorner(a, b, c, sofa::type::Vec3(-1., -1., 0.)));
        EXPECT_FALSE(sofa::geometry::Triangle::isDirectionInCorner(a, b, c, sofa::type::Vec3(-1., 1., 0.)));

        // along an edge: (a, b) included, (a, c) excluded, so the shared edge belongs to one triangle only
        EXPECT_TRUE(sofa::geometry::Triangle::isDirectionInCorner(a, b, c, sofa::type::Vec3(1., 0., 0.)));
        EXPECT_FALSE(sofa::geometry::Triangle::isDirectionInCorner(a, b, c, sofa::type::Vec3(0., 1., 0.)));
        const sofa::type::Vec3 d = a + sofa::type::Vec3(-1., 1., 0.) * scale;
        EXPECT_TRUE(sofa::geometry::Triangle::isDirectionInCorner(a, c, d, sofa::type::Vec3(0., 1., 0.)));

        // degenerated triangle
        EXPECT_FALSE(sofa::geometry::Triangle::isDirectionInCorner(a, b, a + (b - a) * 2., sofa::type::Vec3(1., 0., 0.)));
    }
}

TEST(GeometryTriangle_test, rayIntersectionVec3)
{
    const sofa::type::Vec3 a{ 0., 3., 0. };
    const sofa::type::Vec3 b{ -0.5, 3., -1. };
    const sofa::type::Vec3 c{ 0.5, 3., -1. };
    const sofa::type::Vec3 origin{ 0. , 2., -1. };
    sofa::type::Vec3 direction{ 0., 1., 0. };

    SReal t{}, u{}, v{};
    EXPECT_TRUE(sofa::geometry::Triangle::rayIntersection(a, b, c, origin, direction, t, u, v));
    EXPECT_FLOAT_EQ(t, 1.0f);
    EXPECT_FLOAT_EQ(u, 0.5f);
    EXPECT_FLOAT_EQ(v, 0.5f);

    direction = { 0., 1., 2. };
    EXPECT_FALSE(sofa::geometry::Triangle::rayIntersection(a, b, c, origin, direction));
}

TEST(GeometryTriangle_test, segmentIntersectionInPlane)
{
    // Edge i is opposite to node i: edge 0 = (b, c), edge 1 = (c, a), edge 2 = (a, b). Same results expected at any scale.
    for (const SReal scale : { 1e-9, 1e-4, 1., 1e4 })
    {
        const sofa::type::Vec3 a = sofa::type::Vec3(0., 0., 0.) * scale;
        const sofa::type::Vec3 b = sofa::type::Vec3(1., 0., 0.) * scale;
        const sofa::type::Vec3 c = sofa::type::Vec3(0., 1., 0.) * scale;
        sofa::type::fixed_array<bool, 3> crossed;
        sofa::type::Vec3 coefs;

        // crossing edges 0 and 1, segment out of the triangle plane
        EXPECT_TRUE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, c, sofa::type::Vec3(-1., 0.25, 2.) * scale, sofa::type::Vec3(2., 0.25, -1.) * scale, crossed, coefs));
        EXPECT_TRUE(crossed[0]);
        EXPECT_TRUE(crossed[1]);
        EXPECT_FALSE(crossed[2]);
        EXPECT_NEAR(coefs[0], 0.75, 1e-9);
        EXPECT_NEAR(coefs[1], 0.25, 1e-9);

        // going through node c: edges 0 and 1 both give c
        EXPECT_TRUE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, c, sofa::type::Vec3(-1., 1., 0.) * scale, sofa::type::Vec3(2., 1., 0.) * scale, crossed, coefs));
        EXPECT_TRUE(crossed[0]);
        EXPECT_TRUE(crossed[1]);
        EXPECT_FALSE(crossed[2]);
        EXPECT_EQ(coefs[0], 0.);
        EXPECT_EQ(coefs[1], 1.);

        // starting inside the triangle: only edge 0
        EXPECT_TRUE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, c, sofa::type::Vec3(0.2, 0.2, 0.) * scale, sofa::type::Vec3(2., 0.2, 0.) * scale, crossed, coefs));
        EXPECT_TRUE(crossed[0]);
        EXPECT_FALSE(crossed[1]);
        EXPECT_FALSE(crossed[2]);
        EXPECT_NEAR(coefs[0], 0.8, 1e-9);

        // along edge 2: not considered as crossing it, only its nodes on edges 0 and 1
        EXPECT_TRUE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, c, sofa::type::Vec3(-1., 0., 0.) * scale, sofa::type::Vec3(2., 0., 0.) * scale, crossed, coefs));
        EXPECT_TRUE(crossed[0]);
        EXPECT_TRUE(crossed[1]);
        EXPECT_FALSE(crossed[2]);
        EXPECT_EQ(coefs[0], 1.); // node b
        EXPECT_EQ(coefs[1], 0.); // node a
        EXPECT_EQ(coefs[2], 0.); // default value

        // segment not reaching the triangle
        EXPECT_FALSE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, c, sofa::type::Vec3(2., 2., 0.) * scale, sofa::type::Vec3(3., 3., 0.) * scale, crossed, coefs));

        // degenerated triangle
        EXPECT_FALSE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, b * 2., sofa::type::Vec3(-1., 0.25, 0.) * scale, sofa::type::Vec3(2., 0.25, 0.) * scale, crossed, coefs));
    }
}

TEST(GeometryTriangle_test, segmentIntersectionInPlane_degeneratedAwayFromOrigin)
{
    // Collinear nodes in a general direction away from the origin: rounding makes the triangle look slightly thick
    const sofa::type::Vec3 d(0.3, -0.7, 0.5);
    const sofa::type::Vec3 side = sofa::type::cross(d, sofa::type::Vec3(0., 0., 1.)).normalized(); // in a plane containing d
    sofa::type::fixed_array<bool, 3> crossed;
    sofa::type::Vec3 coefs;

    for (const sofa::type::Vec3& origin : { sofa::type::Vec3(10.3, -7.1, 4.9), sofa::type::Vec3(1000.3, -701.7, 433.9), sofa::type::Vec3(-523.1, 1234.5, -87.3) })
    {
        for (const SReal t : { 0.1, 0.3, 0.37, 0.5, 0.61, 0.9 })
        {
            SCOPED_TRACE(::testing::Message() << "origin " << origin << ", t " << t);
            const sofa::type::Vec3 a = origin;
            const sofa::type::Vec3 b = origin + d;
            const sofa::type::Vec3 mid = (a + b) * 0.5;

            // flat: rejected
            EXPECT_FALSE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, origin + d * t, mid - side, mid + side, crossed, coefs));

            // thin but real, height 1e-3 of the size: still accepted
            EXPECT_TRUE(sofa::geometry::Triangle::segmentIntersectionInPlane(a, b, origin + d * t + side * (1e-3 * d.norm()), mid - side, mid + side, crossed, coefs));
        }
    }
}

}// namespace sofa
