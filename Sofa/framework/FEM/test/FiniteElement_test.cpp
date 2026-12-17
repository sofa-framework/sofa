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
#include <sofa/fem/FiniteElement[all].h>

#include <cmath>

namespace sofa
{

/**
 * For each quadrature degree the element admits, computes the sum of the quadrature weights
 * and compares it to an expected value. Degrees below MinimumQuadratureDegree are rejected
 * by the element, so the sweep starts there rather than at 1.
 */
template <class ElementType, class DataTypes, sofa::Size MaxDegree>
void testSumWeights(const sofa::Real_t<DataTypes> expected)
{
    using FE = sofa::fem::FiniteElement<ElementType, DataTypes>;
    static_assert(MaxDegree >= FE::MinimumQuadratureDegree);

    for (sofa::Size degree = FE::MinimumQuadratureDegree; degree <= MaxDegree; ++degree)
    {
        SReal weightSum = 0;
        for (const auto& [q, w] : FE::quadratureRule(degree))
        {
            weightSum += w;
        }
        EXPECT_NEAR(weightSum, expected, 1e-13) << "degree " << degree;
    }
}

TEST(FiniteElement, edge1dWeights)
{
    testSumWeights<sofa::geometry::Edge, sofa::defaulttype::Vec1Types, 7>(2);
}
TEST(FiniteElement, edge2dWeights)
{
    testSumWeights<sofa::geometry::Edge, sofa::defaulttype::Vec2Types, 7>(2);
}
TEST(FiniteElement, edge3dWeights)
{
    testSumWeights<sofa::geometry::Edge, sofa::defaulttype::Vec3Types, 7>(2);
}

TEST(FiniteElement, triangle2dWeights)
{
    testSumWeights<sofa::geometry::Triangle, sofa::defaulttype::Vec2Types, 6>(0.5);
}
TEST(FiniteElement, triangle3dWeights)
{
    testSumWeights<sofa::geometry::Triangle, sofa::defaulttype::Vec3Types, 6>(0.5);
}

TEST(FiniteElement, quad2dWeights)
{
    testSumWeights<sofa::geometry::Quad, sofa::defaulttype::Vec2Types, 7>(4);
}
TEST(FiniteElement, quad3dWeights)
{
    testSumWeights<sofa::geometry::Quad, sofa::defaulttype::Vec3Types, 7>(4);
}

TEST(FiniteElement, tetra3dWeights)
{
    testSumWeights<sofa::geometry::Tetrahedron, sofa::defaulttype::Vec3Types, 6>(1 / 6.);
}

TEST(FiniteElement, hexa3dWeights)
{
    testSumWeights<sofa::geometry::Hexahedron, sofa::defaulttype::Vec3Types, 7>(8);
}

TEST(FiniteElement, prism3dWeights)
{
    testSumWeights<sofa::geometry::Prism, sofa::defaulttype::Vec3Types, 3>(1 / 2.);
}

TEST(FiniteElement, pyramid3dWeights)
{
    testSumWeights<sofa::geometry::Pyramid, sofa::defaulttype::Vec3Types, 3>(8);
}

TEST(FiniteElement, quadraticHexa3dWeights)
{
    testSumWeights<sofa::geometry::QuadraticHexahedron, sofa::defaulttype::Vec3Types, 7>(8);
}

/**
 * Checks that each tabulated rule of a domain integrates exactly all the monomials x^a y^b z^c it
 * is supposed to.
 * - isCovered(degree, {a, b, c}) tells if the rule of this degree must be exact for the monomial
 * - exactIntegral({a, b, c}) is the integral of the monomial over the reference domain
 */
template <class Domain>
void testMonomials(const auto& isCovered, const auto& exactIntegral)
{
    using Rules = sofa::fem::QuadratureRules<Domain>;
    static constexpr sofa::Size dimension = Rules::TopologicalDimension;

    for (const auto degree : Rules::tabulatedDegrees)
    {
        const auto rule = sofa::fem::QuadratureDispatch<Domain>::template rule<double>(degree);
        const int max = static_cast<int>(degree) + 2;

        for (int a = 0; a <= max; ++a)
        {
            for (int b = 0; b <= (dimension > 1 ? max : 0); ++b)
            {
                for (int c = 0; c <= (dimension > 2 ? max : 0); ++c)
                {
                    const std::array<int, 3> exponents { a, b, c };
                    if (!isCovered(static_cast<int>(degree), exponents))
                        continue;

                    double integral = 0;
                    for (const auto& [q, w] : rule)
                    {
                        double monomial = 1;
                        for (sofa::Size d = 0; d < dimension; ++d)
                            monomial *= std::pow(q[d], exponents[d]);
                        integral += w * monomial;
                    }
                    EXPECT_NEAR(integral, exactIntegral(exponents), 1e-13)
                        << "degree " << degree << ", monomial x^" << a << " y^" << b << " z^" << c;
                }
            }
        }
    }
}

namespace
{
using Exponents = std::array<int, 3>;

double factorial(int n) { return std::tgamma(n + 1.); }

/// integral over the unit simplex
template<int Dimension>
double integralOverSimplex(const Exponents& e)
{
    return factorial(e[0]) * factorial(e[1]) * factorial(e[2])
        / factorial(e[0] + e[1] + e[2] + Dimension);
}

/// integral over [-1, 1]^Dimension
template<int Dimension>
double integralOverCube(const Exponents& e)
{
    double integral = 1;
    for (int d = 0; d < Dimension; ++d)
        integral *= e[d] % 2 == 0 ? 2. / (e[d] + 1) : 0.;
    return integral;
}

bool totalDegree(int degree, const Exponents& e)
{
    return e[0] + e[1] + e[2] <= degree;
}

/// The rules of the quad and the hexahedron are tensor products from degree 3
bool degreePerVariable(int degree, const Exponents& e)
{
    return degree < 3 ? totalDegree(degree, e) : std::ranges::max(e) <= degree;
}
}

TEST(QuadratureRules, edgeMonomials)
{
    testMonomials<sofa::geometry::Edge>(totalDegree, integralOverCube<1>);
}

TEST(QuadratureRules, triangleMonomials)
{
    testMonomials<sofa::geometry::Triangle>(totalDegree, integralOverSimplex<2>);
}

TEST(QuadratureRules, quadMonomials)
{
    testMonomials<sofa::geometry::Quad>(degreePerVariable, integralOverCube<2>);
}

TEST(QuadratureRules, tetrahedronMonomials)
{
    testMonomials<sofa::geometry::Tetrahedron>(totalDegree, integralOverSimplex<3>);
}

TEST(QuadratureRules, hexahedronMonomials)
{
    testMonomials<sofa::geometry::Hexahedron>(degreePerVariable, integralOverCube<3>);
}

TEST(QuadratureRules, prismMonomials)
{
    testMonomials<sofa::geometry::Prism>(
        [](int degree, const Exponents& e) { return e[0] + e[1] <= degree && e[2] <= degree; },
        [](const Exponents& e) { return integralOverSimplex<2>({e[0], e[1], 0}) / (e[2] + 1); });
}

/// The degree in z is increased by 2 because of the Jacobian of the collapsed cube
TEST(QuadratureRules, pyramidMonomials)
{
    testMonomials<sofa::geometry::Pyramid>(
        [](int degree, const Exponents& e) { return e[0] <= degree && e[1] <= degree && e[2] <= degree + 2; },
        integralOverCube<3>);
}

/**
 * Checks that the shape function i at the node j is equal to delta_ij
 */
template <class ElementType, class DataTypes>
void testShapeFunctionsAtNodes()
{
    using FE = sofa::fem::FiniteElement<ElementType, DataTypes>;

    for (unsigned int j = 0; j < FE::NumberOfNodesInElement; ++j)
    {
        const auto& node_j = FE::referenceElementNodes[j];
        const auto N = FE::shapeFunctions(node_j);

        for (unsigned int i = 0; i < FE::NumberOfNodesInElement; ++i)
        {
            if (i == j)
                EXPECT_NEAR(N[i], 1.0, 1e-12) << "Shape function " << i << " should be 1 at node " << j;
            else
                EXPECT_NEAR(N[i], 0.0, 1e-12) << "Shape function " << i << " should be 0 at node " << j;
        }
    }
}

TEST(FiniteElement, edge1dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>();
}

TEST(FiniteElement, triangle2dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::Triangle, sofa::defaulttype::Vec2Types>();
}

TEST(FiniteElement, quad2dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::Quad, sofa::defaulttype::Vec2Types>();
}

TEST(FiniteElement, tetra3dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::Tetrahedron, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, hexa3dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::Hexahedron, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, prism3dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::Prism, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, pyramid3dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::Pyramid, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, quadraticHexa3dShapeFunctionsAtNodes)
{
    testShapeFunctionsAtNodes<sofa::geometry::QuadraticHexahedron, sofa::defaulttype::Vec3Types>();
}

/**
 * Checks that the sum of the gradients of shape functions is zero at the evaluation point.
 */
template <class ElementType, class DataTypes>
void testGradientShapeFunctions(const sofa::type::Vec<sofa::fem::FiniteElement<ElementType, DataTypes>::TopologicalDimension, sofa::Real_t<DataTypes>>& evaluationPoint)
{
    using FE = sofa::fem::FiniteElement<ElementType, DataTypes>;
    static constexpr sofa::type::Vec<FE::TopologicalDimension, sofa::Real_t<DataTypes>> zero;

    const auto N = FE::gradientShapeFunctions(evaluationPoint);

    sofa::type::Vec<FE::NumberOfNodesInElement, SReal> ones;
    std::fill(ones.begin(), ones.end(), 1);

    const auto sum = N.transposed() * ones; //compute the sum of the gradients of all shape functions
    EXPECT_EQ(sum, zero);
}

TEST(FiniteElement, edge1dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>(sofa::type::Vec1(0.));
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>(sofa::type::Vec1(1.));
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>(sofa::type::Vec1(-1.));
}

TEST(FiniteElement, edge2dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec2Types>(sofa::type::Vec1(0.));
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec2Types>(sofa::type::Vec1(1.));
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec2Types>(sofa::type::Vec1(-1.));
}

TEST(FiniteElement, edge3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec3Types>(sofa::type::Vec1(0.));
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec3Types>(sofa::type::Vec1(1.));
    testGradientShapeFunctions<sofa::geometry::Edge, sofa::defaulttype::Vec3Types>(sofa::type::Vec1(-1.));
}

TEST(FiniteElement, triangle2dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Triangle, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(0., 0.));
    testGradientShapeFunctions<sofa::geometry::Triangle, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, triangle3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Triangle, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(0., 0.));
    testGradientShapeFunctions<sofa::geometry::Triangle, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, quad2dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Quad, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(0., 0.));
    testGradientShapeFunctions<sofa::geometry::Quad, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, quad3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Quad, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(0., 0.));
    testGradientShapeFunctions<sofa::geometry::Quad, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, tetra3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Tetrahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientShapeFunctions<sofa::geometry::Tetrahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1., 1., 1.));
}

TEST(FiniteElement, hexa3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Hexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientShapeFunctions<sofa::geometry::Hexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1., 1., 1.));
}

TEST(FiniteElement, prism3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Prism, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientShapeFunctions<sofa::geometry::Prism, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1., 1., 1.));
}

TEST(FiniteElement, pyramid3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::Pyramid, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientShapeFunctions<sofa::geometry::Pyramid, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0.5, 0.5, 0.5));
}

TEST(FiniteElement, quadraticHexa3dGradientShapeFunctions)
{
    testGradientShapeFunctions<sofa::geometry::QuadraticHexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientShapeFunctions<sofa::geometry::QuadraticHexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1,1,1));
}

// Partition of unity at arbitrary (non-node) points, not just at nodes
template <class ElementType, class DataTypes>
void testPartitionOfUnity()
{
    using FE = sofa::fem::FiniteElement<ElementType, DataTypes>;
    using Real = sofa::Real_t<DataTypes>;

    for (const auto& [q, w] : FE::quadraturePoints())
    {
        const auto N = FE::shapeFunctions(q);
        Real sum = 0;
        for (unsigned int i = 0; i < FE::NumberOfNodesInElement; ++i)
            sum += N[i];
        EXPECT_NEAR(sum, Real(1), 1e-10) << "Shape functions must sum to 1 everywhere";
    }
}

TEST(FiniteElement, edge1dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>();
}

TEST(FiniteElement, triangle2dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::Triangle, sofa::defaulttype::Vec2Types>();
}

TEST(FiniteElement, quad2dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::Quad, sofa::defaulttype::Vec2Types>();
}

TEST(FiniteElement, tetra3dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::Tetrahedron, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, hexa3dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::Hexahedron, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, prism3dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::Prism, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, pyramid3dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::Pyramid, sofa::defaulttype::Vec3Types>();
}

TEST(FiniteElement, quadraticHexa3dPartitionOfUnity)
{
    testPartitionOfUnity<sofa::geometry::QuadraticHexahedron, sofa::defaulttype::Vec3Types>();
}

// Finite-difference cross-check: analytical gradient vs numerical gradient
//    Catches algebra/sign errors without needing hand-derived expected values.
template <class ElementType, class DataTypes>
void testGradientMatchesFiniteDifference(
   const sofa::type::Vec<sofa::fem::FiniteElement<ElementType, DataTypes>::TopologicalDimension, sofa::Real_t<DataTypes>>& q)
{
    using FE = sofa::fem::FiniteElement<ElementType, DataTypes>;
    using Real = sofa::Real_t<DataTypes>;
    constexpr Real h = 1e-6;

    const auto analyticalGrad = FE::gradientShapeFunctions(q);

    for (unsigned int d = 0; d < FE::TopologicalDimension; ++d)
    {
        auto qPlus = q, qMinus = q;
        qPlus[d]  += h;
        qMinus[d] -= h;

        const auto Nplus  = FE::shapeFunctions(qPlus);
        const auto Nminus = FE::shapeFunctions(qMinus);

        for (unsigned int i = 0; i < FE::NumberOfNodesInElement; ++i)
        {
            const Real fd = (Nplus[i] - Nminus[i]) / (2 * h);
            EXPECT_NEAR(analyticalGrad[i][d], fd, 1e-5)
                << "Gradient mismatch for node " << i << ", direction " << d;
        }
    }
}


TEST(FiniteElement, edge1dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>(sofa::type::Vec1(0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>(sofa::type::Vec1(1.));
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec1Types>(sofa::type::Vec1(-1.));
}

TEST(FiniteElement, edge2dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec2Types>(sofa::type::Vec1(0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec2Types>(sofa::type::Vec1(1.));
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec2Types>(sofa::type::Vec1(-1.));
}

TEST(FiniteElement, edge3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec3Types>(sofa::type::Vec1(0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec3Types>(sofa::type::Vec1(1.));
    testGradientMatchesFiniteDifference<sofa::geometry::Edge, sofa::defaulttype::Vec3Types>(sofa::type::Vec1(-1.));
}

TEST(FiniteElement, triangle2dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Triangle, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Triangle, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, triangle3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Triangle, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Triangle, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, quad2dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Quad, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Quad, sofa::defaulttype::Vec2Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, quad3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Quad, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Quad, sofa::defaulttype::Vec3Types>(sofa::type::Vec2(1., 1.));
}

TEST(FiniteElement, tetra3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Tetrahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Tetrahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1., 1., 1.));
}

TEST(FiniteElement, hexa3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Hexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Hexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1., 1., 1.));
}

TEST(FiniteElement, prism3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Prism, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Prism, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1., 1., 1.));
}

TEST(FiniteElement, pyramid3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::Pyramid, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::Pyramid, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0.5, 0.5, 0.5));
}

TEST(FiniteElement, quadraticHexa3dGradientMatchesFiniteDifference)
{
    testGradientMatchesFiniteDifference<sofa::geometry::QuadraticHexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(0., 0., 0.));
    testGradientMatchesFiniteDifference<sofa::geometry::QuadraticHexahedron, sofa::defaulttype::Vec3Types>(sofa::type::Vec3(1, 1, 1));
}

}
