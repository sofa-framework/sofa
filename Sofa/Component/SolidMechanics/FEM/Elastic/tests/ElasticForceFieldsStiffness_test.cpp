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
#include <sofa/component/solidmechanics/testing/ForceFieldTestCreation.h>

#include <sofa/component/solidmechanics/fem/elastic/CorotationalFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/FastTetrahedralCorotationalForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/HexahedralFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/HexahedralFEMForceFieldAndMass.h>
#include <sofa/component/solidmechanics/fem/elastic/HexahedronFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/LinearSmallStrainFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TetrahedralCorotationalFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TetrahedronFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TriangleFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TriangularFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TriangularFEMForceFieldOptim.h>
#include <sofa/fem/FiniteElement[all].h>

#include <limits>
#include <sstream>

/**
 * Check that the derivative APIs of the elastic force fields (addDForce, addKToMatrix, buildStiffnessMatrix) are
 * consistent with each other. When the derivatives are the exact tangent of the forces (e.g. linear models), they are
 * also checked using finite differences. It is not possible when the derivatives are only an approximation of the exact
 * tangent (e.g. corotational models).
 *
 * No expected forces are required: the scene is made of a single element, built from the nodes of the reference
 * element. To avoid testing only particular configurations, the rest shape is randomly perturbed, and the current
 * configuration is randomly deformed and rotated compared to the rest configuration.
 */

namespace sofa
{

using namespace sofa::component::solidmechanics::fem::elastic;

namespace
{

/// Name of the element types in the scenes, and the corresponding attribute in the topology containers
template<class ElementType> struct ElementTraits;

#define ELEMENT_TRAITS(Type, attribute) \
    template<> struct ElementTraits<geometry::Type> \
    { \
        static constexpr const char* name = #Type; \
        static constexpr const char* topologyAttribute = attribute; \
    }

ELEMENT_TRAITS(Edge, "edges");
ELEMENT_TRAITS(Triangle, "triangles");
ELEMENT_TRAITS(Quad, "quads");
ELEMENT_TRAITS(Tetrahedron, "tetrahedra");
ELEMENT_TRAITS(Hexahedron, "hexahedra");
ELEMENT_TRAITS(Prism, "prisms");
ELEMENT_TRAITS(Pyramid, "pyramids");
ELEMENT_TRAITS(QuadraticEdge, "quadratic_edges");
ELEMENT_TRAITS(QuadraticTriangle, "quadratic_triangles");
ELEMENT_TRAITS(QuadraticQuad, "quadratic_quads");
ELEMENT_TRAITS(QuadraticTetrahedron, "quadratic_tetrahedra");
ELEMENT_TRAITS(QuadraticHexahedron, "quadratic_hexahedra");

#undef ELEMENT_TRAITS

template<class DataTypes>
std::string dataTypesName()
{
    return "Vec" + std::to_string(DataTypes::spatial_dimensions);
}

/// Template of a force field templated on the DataTypes and the element type, e.g. "Vec3,Tetrahedron"
template<class DataTypes, class ElementType>
std::string templateName()
{
    return dataTypesName<DataTypes>() + "," + ElementTraits<ElementType>::name;
}

/**
 * A MechanicalObject and a topology container describing a single element, whose nodes are the nodes of the reference
 * element. If the spatial dimension is larger than the topological dimension (e.g. a triangle in 3D), the additional
 * coordinates are zero.
 */
template<class DataTypes, class ElementType>
std::string singleElement(const std::string& topologyContainer = "MeshTopology")
{
    using FiniteElement = sofa::fem::FiniteElement<ElementType, DataTypes>;

    std::ostringstream positions, indices;
    for (sofa::Size i = 0; i < FiniteElement::NumberOfNodesInElement; ++i)
    {
        const auto& referenceNode = FiniteElement::referenceElementNodes[i];
        for (sofa::Size d = 0; d < DataTypes::spatial_dimensions; ++d)
        {
            positions << (d < FiniteElement::TopologicalDimension ? referenceNode[d] : 0) << ' ';
        }
        positions << ' ';
        indices << i << ' ';
    }

    return "<MechanicalObject template=\"" + dataTypesName<DataTypes>() + "\" position=\"" + positions.str() + "\"/>\n"
         + "<" + topologyContainer + " position=\"" + positions.str() + "\" "
             + ElementTraits<ElementType>::topologyAttribute + "=\"" + indices.str() + "\"/>\n";
}

/// Minimal distance between two nodes of the reference element
template<class DataTypes, class ElementType>
SReal minimalNodeDistance()
{
    using FiniteElement = sofa::fem::FiniteElement<ElementType, DataTypes>;
    SReal minDistance = std::numeric_limits<SReal>::max();
    for (sofa::Size i = 0; i < FiniteElement::NumberOfNodesInElement; ++i)
    {
        for (sofa::Size j = i + 1; j < FiniteElement::NumberOfNodesInElement; ++j)
        {
            minDistance = std::min(minDistance, static_cast<SReal>(
                (FiniteElement::referenceElementNodes[i] - FiniteElement::referenceElementNodes[j]).norm()));
        }
    }
    return minDistance;
}

std::string makeScene(const std::string& meshAndState, const std::string& forceField)
{
    return R"(
<Node name="root">
    <RequiredPlugin name="Sofa.Component.AnimationLoop"/>
    <RequiredPlugin name="Sofa.Component.StateContainer"/>
    <RequiredPlugin name="Sofa.Component.Topology.Container.Constant"/>
    <RequiredPlugin name="Sofa.Component.Topology.Container.Dynamic"/>
    <RequiredPlugin name="Sofa.Component.SolidMechanics.FEM.Elastic"/>
    <DefaultAnimationLoop/>
)" + meshAndState + forceField + R"(
</Node>)";
}

/// Random rest shape, random deformation and random rigid motion of the current configuration.
/// The perturbations are relative to the minimal distance between the nodes of the element (see check), so that the
/// element is irregular but never degenerated.
constexpr SReal restShapePerturbation = 0.2;
constexpr SReal initialPerturbation = 0.1;

/// The derivatives are the exact tangent of the forces: they can also be checked using finite differences.
/// The tolerance of the finite differences check is absolute: the change of positions must be large enough compared to
/// the rounding errors on the forces. The Young modulus of the scenes is small for the same reason.
const ForceFieldDerivativesTestOptions exactTangent {
    .restShapePerturbation = restShapePerturbation,
    .initialPerturbation = initialPerturbation,
    .randomRigidMotion = true,
    .testFiniteDifferences = true,
    .testPotentialEnergy = false, // the purpose of this test is the stiffness, not the energy
    .deltaRange = {5e5, 5e6}
};

/// The derivatives are an approximation of the exact tangent (e.g. corotational models): only the consistency between
/// addDForce, addKToMatrix and buildStiffnessMatrix is checked.
const ForceFieldDerivativesTestOptions approximatedTangent {
    .restShapePerturbation = restShapePerturbation,
    .initialPerturbation = initialPerturbation,
    .randomRigidMotion = true,
    .testFiniteDifferences = false,
    .testPotentialEnergy = false
};

/// Same as above, for force fields that do not implement addKToMatrix
const ForceFieldDerivativesTestOptions exactTangentWithoutAddKToMatrix {
    .restShapePerturbation = restShapePerturbation,
    .initialPerturbation = initialPerturbation,
    .randomRigidMotion = true,
    .testFiniteDifferences = true,
    .testPotentialEnergy = false,
    .testAddKToMatrix = false,
    .deltaRange = {5e5, 5e6}
};
const ForceFieldDerivativesTestOptions approximatedTangentWithoutAddKToMatrix {
    .restShapePerturbation = restShapePerturbation,
    .initialPerturbation = initialPerturbation,
    .randomRigidMotion = true,
    .testFiniteDifferences = false,
    .testPotentialEnergy = false,
    .testAddKToMatrix = false
};

/// The perturbations of the options are scaled by the minimal distance between the nodes of the element
template<class TForceField, class ElementType>
void check(const std::string& meshAndState, const std::string& forceField, ForceFieldDerivativesTestOptions options)
{
    const SReal scale = minimalNodeDistance<typename TForceField::DataTypes, ElementType>();
    options.restShapePerturbation *= scale;
    options.initialPerturbation *= scale;
    checkForceFieldDerivatives<TForceField>(makeScene(meshAndState, forceField), options);
}

/// A combination of DataTypes and element type, for typed tests
template<class TDataTypes, class TElementType>
struct Combination
{
    using DataTypes = TDataTypes;
    using ElementType = TElementType;
};

/// Readable names of the typed tests, e.g. "Vec3_Tetrahedron"
struct CombinationName
{
    template<class T>
    static std::string GetName(int)
    {
        return dataTypesName<typename T::DataTypes>() + "_" + ElementTraits<typename T::ElementType>::name;
    }
};

using defaulttype::Vec1Types;
using defaulttype::Vec2Types;
using defaulttype::Vec3Types;

} // namespace

/***********************************************************************************************************************
 * Force fields templated on the element type: all the instantiated combinations of DataTypes and element types
 **********************************************************************************************************************/

using LinearSmallStrainCombinations = ::testing::Types<
    Combination<Vec1Types, geometry::Edge>,
    Combination<Vec2Types, geometry::Edge>,
    Combination<Vec3Types, geometry::Edge>,
    Combination<Vec2Types, geometry::Triangle>,
    Combination<Vec3Types, geometry::Triangle>,
    Combination<Vec2Types, geometry::Quad>,
    Combination<Vec3Types, geometry::Quad>,
    Combination<Vec3Types, geometry::Tetrahedron>,
    Combination<Vec3Types, geometry::Hexahedron>,
    Combination<Vec3Types, geometry::Prism>,
    Combination<Vec3Types, geometry::Pyramid>,
    Combination<Vec1Types, geometry::QuadraticEdge>,
    Combination<Vec2Types, geometry::QuadraticEdge>,
    Combination<Vec3Types, geometry::QuadraticEdge>,
    Combination<Vec2Types, geometry::QuadraticTriangle>,
    Combination<Vec3Types, geometry::QuadraticTriangle>,
    Combination<Vec2Types, geometry::QuadraticQuad>,
    Combination<Vec3Types, geometry::QuadraticQuad>,
    Combination<Vec3Types, geometry::QuadraticTetrahedron>,
    Combination<Vec3Types, geometry::QuadraticHexahedron>
>;

using CorotationalCombinations = ::testing::Types<
    Combination<Vec2Types, geometry::Edge>,
    Combination<Vec3Types, geometry::Edge>,
    Combination<Vec2Types, geometry::Triangle>,
    Combination<Vec3Types, geometry::Triangle>,
    Combination<Vec2Types, geometry::Quad>,
    Combination<Vec3Types, geometry::Quad>,
    Combination<Vec3Types, geometry::Tetrahedron>,
    Combination<Vec3Types, geometry::Hexahedron>,
    Combination<Vec3Types, geometry::Prism>,
    Combination<Vec3Types, geometry::Pyramid>,
    Combination<Vec2Types, geometry::QuadraticEdge>,
    Combination<Vec3Types, geometry::QuadraticEdge>,
    Combination<Vec2Types, geometry::QuadraticTriangle>,
    Combination<Vec3Types, geometry::QuadraticTriangle>,
    Combination<Vec2Types, geometry::QuadraticQuad>,
    Combination<Vec3Types, geometry::QuadraticQuad>,
    Combination<Vec3Types, geometry::QuadraticTetrahedron>,
    Combination<Vec3Types, geometry::QuadraticHexahedron>
>;

template<class T> struct LinearSmallStrainFEMForceField_stiffness : public ::testing::Test {};
TYPED_TEST_SUITE(LinearSmallStrainFEMForceField_stiffness, LinearSmallStrainCombinations, CombinationName);

// linear model: the derivatives are exact
TYPED_TEST(LinearSmallStrainFEMForceField_stiffness, exactTangent)
{
    using DataTypes = typename TypeParam::DataTypes;
    using ElementType = typename TypeParam::ElementType;
    check<LinearSmallStrainFEMForceField<DataTypes, ElementType>, ElementType>(
        singleElement<DataTypes, ElementType>(),
        "<LinearSmallStrainFEMForceField template=\"" + templateName<DataTypes, ElementType>() + "\" youngModulus=\"1\" poissonRatio=\"0.3\"/>",
        exactTangent);
}

template<class T> struct CorotationalFEMForceField_stiffness : public ::testing::Test {};
TYPED_TEST_SUITE(CorotationalFEMForceField_stiffness, CorotationalCombinations, CombinationName);

// CorotationalFEMForceField does not implement addKToMatrix.
// With consistentTangent and without symmetrization, the derivatives are exact, except for elements embedded in a space
// of higher dimension (e.g. edges in 2D/3D, quads in 3D), apart from the linear triangle in 3D: for those elements, the
// derivative of the rotation is not exact, so the finite differences check is not possible.
TYPED_TEST(CorotationalFEMForceField_stiffness, consistentTangent)
{
    using DataTypes = typename TypeParam::DataTypes;
    using ElementType = typename TypeParam::ElementType;

    constexpr bool isEmbeddedElement =
        sofa::fem::FiniteElement<ElementType, DataTypes>::TopologicalDimension < DataTypes::spatial_dimensions;
    constexpr bool isExactTangent = !isEmbeddedElement || std::is_same_v<ElementType, geometry::Triangle>;

    check<CorotationalFEMForceField<DataTypes, ElementType>, ElementType>(
        singleElement<DataTypes, ElementType>(),
        "<CorotationalFEMForceField template=\"" + templateName<DataTypes, ElementType>() + "\" youngModulus=\"1\" poissonRatio=\"0.3\" consistentTangent=\"true\" symmetrizeTangent=\"false\"/>",
        isExactTangent ? exactTangentWithoutAddKToMatrix : approximatedTangentWithoutAddKToMatrix);
}

// Without consistentTangent, the derivatives are an approximation.
TYPED_TEST(CorotationalFEMForceField_stiffness, approximatedTangent)
{
    using DataTypes = typename TypeParam::DataTypes;
    using ElementType = typename TypeParam::ElementType;
    check<CorotationalFEMForceField<DataTypes, ElementType>, ElementType>(
        singleElement<DataTypes, ElementType>(),
        "<CorotationalFEMForceField template=\"" + templateName<DataTypes, ElementType>() + "\" youngModulus=\"1\" poissonRatio=\"0.3\" consistentTangent=\"false\"/>",
        approximatedTangentWithoutAddKToMatrix);
}

/***********************************************************************************************************************
 * Other force fields: they rely on dynamic topology containers
 **********************************************************************************************************************/

namespace
{
const std::string tetrahedron = singleElement<Vec3Types, geometry::Tetrahedron>("TetrahedronSetTopologyContainer");
const std::string hexahedron = singleElement<Vec3Types, geometry::Hexahedron>("HexahedronSetTopologyContainer");
const std::string triangle = singleElement<Vec3Types, geometry::Triangle>("TriangleSetTopologyContainer");
}

TEST(TetrahedronFEMForceField_stiffness, small) { check<TetrahedronFEMForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<TetrahedronFEMForceField youngModulus="1" poissonRatio="0.3" method="small"/>)", exactTangent); }
TEST(TetrahedronFEMForceField_stiffness, large) { check<TetrahedronFEMForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<TetrahedronFEMForceField youngModulus="1" poissonRatio="0.3" method="large"/>)", approximatedTangent); }
TEST(TetrahedronFEMForceField_stiffness, polar) { check<TetrahedronFEMForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<TetrahedronFEMForceField youngModulus="1" poissonRatio="0.3" method="polar"/>)", approximatedTangent); }
TEST(TetrahedronFEMForceField_stiffness, svd)   { check<TetrahedronFEMForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<TetrahedronFEMForceField youngModulus="1" poissonRatio="0.3" method="svd"/>)", approximatedTangent); }

TEST(TetrahedralCorotationalFEMForceField_stiffness, small) { check<TetrahedralCorotationalFEMForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<TetrahedralCorotationalFEMForceField youngModulus="1" poissonRatio="0.3" method="small"/>)", exactTangent); }
TEST(TetrahedralCorotationalFEMForceField_stiffness, large) { check<TetrahedralCorotationalFEMForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<TetrahedralCorotationalFEMForceField youngModulus="1" poissonRatio="0.3" method="large"/>)", approximatedTangent); }
TEST(TetrahedralCorotationalFEMForceField_stiffness, polar) { check<TetrahedralCorotationalFEMForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<TetrahedralCorotationalFEMForceField youngModulus="1" poissonRatio="0.3" method="polar"/>)", approximatedTangent); }

TEST(FastTetrahedralCorotationalForceField_stiffness, polar2) { check<FastTetrahedralCorotationalForceField<Vec3Types>, geometry::Tetrahedron>(tetrahedron, R"(<FastTetrahedralCorotationalForceField youngModulus="1" poissonRatio="0.3" method="polar2"/>)", approximatedTangent); }

TEST(HexahedronFEMForceField_stiffness, large) { check<HexahedronFEMForceField<Vec3Types>, geometry::Hexahedron>(hexahedron, R"(<HexahedronFEMForceField youngModulus="1" poissonRatio="0.3" method="large"/>)", approximatedTangent); }
TEST(HexahedronFEMForceField_stiffness, polar) { check<HexahedronFEMForceField<Vec3Types>, geometry::Hexahedron>(hexahedron, R"(<HexahedronFEMForceField youngModulus="1" poissonRatio="0.3" method="polar"/>)", approximatedTangent); }

TEST(HexahedralFEMForceField_stiffness, large) { check<HexahedralFEMForceField<Vec3Types>, geometry::Hexahedron>(hexahedron, R"(<HexahedralFEMForceField youngModulus="1" poissonRatio="0.3" method="large"/>)", approximatedTangent); }

// addKToMatrix of HexahedralFEMForceFieldAndMass adds only the diagonal blocks: it is not tested
TEST(HexahedralFEMForceFieldAndMass_stiffness, large) { check<HexahedralFEMForceFieldAndMass<Vec3Types>, geometry::Hexahedron>(hexahedron, R"(<HexahedralFEMForceFieldAndMass youngModulus="1" poissonRatio="0.3" method="large"/>)", approximatedTangentWithoutAddKToMatrix); }

TEST(TriangleFEMForceField_stiffness, large) { check<TriangleFEMForceField<Vec3Types>, geometry::Triangle>(triangle, R"(<TriangleFEMForceField youngModulus="1" poissonRatio="0.3" method="large"/>)", approximatedTangent); }

TEST(TriangularFEMForceField_stiffness, large) { check<TriangularFEMForceField<Vec3Types>, geometry::Triangle>(triangle, R"(<TriangularFEMForceField youngModulus="1" poissonRatio="0.3" method="large"/>)", approximatedTangent); }

TEST(TriangularFEMForceFieldOptim_stiffness, default) { check<TriangularFEMForceFieldOptim<Vec3Types>, geometry::Triangle>(triangle, R"(<TriangularFEMForceFieldOptim youngModulus="1" poissonRatio="0.3"/>)", approximatedTangent); }

} // namespace sofa
