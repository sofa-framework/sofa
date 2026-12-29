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
#include <sofa/component/solidmechanics/fem/elastic/CorotationalFEMForceField.h>
#include <sofa/component/solidmechanics/testing/ForceFieldTestCreation.h>
#include <sofa/component/topology/container/constant/MeshTopology.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/simulation/Node.h>
#include <sofa/testing/BaseSimulationTest.h>
#include <sofa/type/Quat.h>

#include <cmath>
#include <numbers>
#include <sstream>
#include <type_traits>

namespace sofa
{

using namespace sofa::component::solidmechanics::fem::elastic;

namespace
{

using sofa::defaulttype::Vec2Types;
using sofa::defaulttype::Vec3Types;

template <class DataTypes>
using Matrix = sofa::type::Mat<DataTypes::spatial_dimensions, DataTypes::spatial_dimensions, SReal>;

constexpr SReal degreeToRadian = std::numbers::pi_v<SReal> / 180;

/// Helpers for computing rotation matrices in 2D and 3D
Matrix<Vec2Types> rotationMatrix2D(SReal angle)
{
    return {{std::cos(angle), -std::sin(angle)}, {std::sin(angle), std::cos(angle)}};
}

Matrix<Vec3Types> rotationMatrix3D(const sofa::type::Vec3& axis, SReal angle)
{
    const auto K = sofa::type::crossProductMatrix(axis.normalized());
    return Matrix<Vec3Types>::Identity() + K * std::sin(angle) + K * K * (1 - std::cos(angle));
}

// The matrix for the applied rotation in 2D and 3D
const Matrix<Vec2Types> prescribedRotationMatrix2D = rotationMatrix2D(30 * degreeToRadian);
const Matrix<Vec3Types> prescribedRotationMatrix3D = rotationMatrix3D(sofa::type::Vec3(1.0, 2.0, 3.0), 30 * degreeToRadian);

// Stretches by 50% along the axes 
// (0.866, 0.5) in 2D and
// (0.876, 0.420, -0.239) in 3D
// This axis was chosen so that it does not align with any edge of the test elements. If placed
// along an edge, the "triangle" and "hexahedron" rotation methods can extract the exact rotation
// by coincidence.
const Matrix<Vec2Types> prescribedStretchMatrix2D =
    prescribedRotationMatrix2D * Matrix<Vec2Types>{{1.5, 0.0}, {0.0, 1.0}} * prescribedRotationMatrix2D.transposed();
const Matrix<Vec3Types> prescribedStretchMatrix3D =
    prescribedRotationMatrix3D * Matrix<Vec3Types>{{1.5, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}} * prescribedRotationMatrix3D.transposed();

/// prescribedStretchMatrix2D within the plane z = 0, for the triangles in 3D.
const Matrix<Vec3Types> prescribedFlatStretchMatrix3D {
    {prescribedStretchMatrix2D(0, 0), prescribedStretchMatrix2D(0, 1), 0.0},
    {prescribedStretchMatrix2D(1, 0), prescribedStretchMatrix2D(1, 1), 0.0},
    {0.0, 0.0, 1.0}};

struct PolarMethod { static constexpr const char* key = "polar"; };
struct PolarAffineMethod { static constexpr const char* key = "polar_affine"; };
struct StablePolarMethod { static constexpr const char* key = "stable_polar"; };
struct StablePolarAffineMethod { static constexpr const char* key = "stable_polar_affine"; };
struct TriangleMethod { static constexpr const char* key = "triangle"; };
struct HexahedronMethod { static constexpr const char* key = "hexahedron"; };

using Quad2D = CorotationalFEMForceField<Vec2Types, sofa::geometry::Quad>;
using Triangle2D = CorotationalFEMForceField<Vec2Types, sofa::geometry::Triangle>;
using Triangle3D = CorotationalFEMForceField<Vec3Types, sofa::geometry::Triangle>;
using Hexahedron3D = CorotationalFEMForceField<Vec3Types, sofa::geometry::Hexahedron>;
using Tetrahedron3D = CorotationalFEMForceField<Vec3Types, sofa::geometry::Tetrahedron>;

template <class ForceFieldType, class MethodType>
struct TestCase
{
    using ForceField = ForceFieldType;
    using Method = MethodType;
};

}

/// Checks the force derivatives against a finite difference of the force, on a single element.
template <class TestCase>
struct CorotationalFEMForceFieldTangent_test : public sofa::ForceField_test<typename TestCase::ForceField>
{
    using ForceField = typename TestCase::ForceField;
    using DataTypes = typename ForceField::DataTypes;
    using VecCoord = sofa::VecCoord_t<DataTypes>;
    using VecDeriv = sofa::VecDeriv_t<DataTypes>;
    using Coord = sofa::Coord_t<DataTypes>;

    /// Rest positions of the element. 
    VecCoord restPositions;

    Matrix<DataTypes> rotation;
    Matrix<DataTypes> stretch;

    CorotationalFEMForceFieldTangent_test()
    {
        const auto topology = sofa::core::objectmodel::New<sofa::component::topology::container::constant::MeshTopology>();
        this->node->addObject(topology);

        /// An irregular shape is chosen for all elements that follow. This skews the rigid fit of
        /// the polar decomposition methods. Rigid and affine fits extract different rotations and
        /// the tangent of each must follow how its own rotation changes.
        if constexpr (std::is_same_v<ForceField, Quad2D>)
        {
            topology->addQuad(0, 1, 2, 3);
            restPositions = VecCoord{Coord(0.0, 0.0), Coord(3.0, 0.0), Coord(3.0, 1.0), Coord(0.0, 1.0)};
            rotation = prescribedRotationMatrix2D;
            stretch = prescribedStretchMatrix2D;
        }
        else if constexpr (std::is_same_v<ForceField, Triangle2D>)
        {
            topology->addTriangle(0, 1, 2);
            restPositions = VecCoord{Coord(0.0, 0.0), Coord(1.0, 0.0), Coord(0.0, 1.0)};
            rotation = prescribedRotationMatrix2D;
            stretch = prescribedStretchMatrix2D;
        }
        else if constexpr (std::is_same_v<ForceField, Triangle3D>)
        {
            topology->addTriangle(0, 1, 2);
            restPositions = VecCoord{Coord(0.0, 0.0, 0.0), Coord(1.0, 0.0, 0.0), Coord(0.0, 1.0, 0.0)};
            rotation = prescribedRotationMatrix3D;
            stretch = prescribedFlatStretchMatrix3D;
        }
        else if constexpr (std::is_same_v<ForceField, Hexahedron3D>)
        {
            topology->addHexa(0, 1, 2, 3, 4, 5, 6, 7);
            restPositions = VecCoord{Coord(0.0, 0.0, 0.0), Coord(3.0, 0.0, 0.0), Coord(3.0, 2.0, 0.0), Coord(0.0, 2.0, 0.0),
                                     Coord(0.0, 0.0, 1.0), Coord(3.0, 0.0, 1.0), Coord(3.0, 2.0, 1.0), Coord(0.0, 2.0, 1.0)};
            rotation = prescribedRotationMatrix3D;
            stretch = prescribedStretchMatrix3D;
        }
        else if constexpr (std::is_same_v<ForceField, Tetrahedron3D>)
        {
            topology->addTetra(0, 1, 2, 3);
            restPositions = VecCoord{Coord(0.0, 0.0, 0.0), Coord(1.0, 0.0, 0.0), Coord(0.0, 1.0, 0.0), Coord(0.0, 0.0, 1.0)};
            rotation = prescribedRotationMatrix3D;
            stretch = prescribedStretchMatrix3D;
        }
        else
        {
            static_assert(sizeof(ForceField) == 0, "No element defined for this force field");
        }

        this->dof->writeOnlyRestPositions().wref() = restPositions;

        this->force->d_youngModulus.setValue({1});
        this->force->d_poissonRatio.setValue({0});
        this->force->d_symmetrizeTangent.setValue(false);

        this->deltaRange = {5e5, 5e6};
        this->flags &= ~sofa::ForceField_test<ForceField>::TEST_ADD_K_TO_MATRIX;
    }

    /// The forces of the force field at the positions x.
    VecDeriv computeForcesAt(const VecCoord& x, const VecDeriv& v)
    {
        this->setupState(x, v);
        sofa::simulation::node::initRoot(this->node.get());
        core::MechanicalParams mparams;
        this->computeForce(&mparams);
        VecDeriv forces;
        sofa::testing::copyFromData(forces, this->dof->readForces());
        return forces;
    }

    /// Moves the nodes by the deformation gradient F = R U and runs the ForceField test there.
    /// The consistency of the tangent stiffness is checked therein.
    void runTest(const Matrix<DataTypes>& R, const Matrix<DataTypes>& U)
    {
        // The element at rest, stretched by U, then rotated by R.
        VecCoord stretchedPositions(restPositions.size());
        VecCoord x(restPositions.size());
        VecDeriv v(restPositions.size());
        for (std::size_t j = 0; j < restPositions.size(); ++j)
        {
            stretchedPositions[j] = U * restPositions[j];
            x[j] = R * stretchedPositions[j];
        }

        // The expected forces: the linear elastic forces of the stretch, computed by the identity
        // method, rotated by R.
        this->force->findData("rotationMethod")->read("identity");
        VecDeriv expectedForces = computeForcesAt(stretchedPositions, v);
        for (auto& force : expectedForces)
        {
            force = R * force;
        }

        using Method = typename TestCase::Method;
        this->force->findData("rotationMethod")->read(Method::key);

        // For irregular elements, only the polar decomposition of the affine fit extracts the
        // rotation that produces the correct forces. 
        if constexpr (std::is_same_v<Method, PolarAffineMethod> || std::is_same_v<Method, StablePolarAffineMethod>)
        {
            // Therefore the expected force is used as reference.
            this->run_test(x, v, expectedForces);
        }
        else
        {
            // The rest of the methods produce incorrect forces on irregular shapes. So the check is
            // implicitly bypassed by using the force they compute themselves as reference. These
            // methods are also expected to miscompute the potential energy on irregular shapes.
            this->flags &= ~sofa::ForceField_test<ForceField>::TEST_POTENTIAL_ENERGY;
            this->run_test(x, v, computeForcesAt(x, v));
        }
    }
};

using CorotationalFEMForceFieldInvalid_test = sofa::ForceField_test<Tetrahedron3D>;

/// The stiffness matrix assembly calls the force field even if it is invalid.
TEST_F(CorotationalFEMForceFieldInvalid_test, buildStiffnessMatrixWithoutTopology)
{
    {
        EXPECT_MSG_EMIT(Error);
        sofa::simulation::node::initRoot(this->node.get());
    }
    ASSERT_TRUE(this->force->isComponentStateInvalid());

    sofa::core::behavior::StiffnessMatrix stiffnessMatrix;
    this->force->buildStiffnessMatrix(&stiffnessMatrix);
}

using TestTypes = ::testing::Types<
    TestCase<Quad2D, PolarMethod>,
    TestCase<Quad2D, PolarAffineMethod>,
    TestCase<Quad2D, StablePolarMethod>,
    TestCase<Quad2D, StablePolarAffineMethod>,
    TestCase<Triangle2D, PolarMethod>,
    TestCase<Triangle2D, PolarAffineMethod>,
    TestCase<Triangle2D, StablePolarMethod>,
    TestCase<Triangle2D, StablePolarAffineMethod>,
    TestCase<Triangle3D, TriangleMethod>,
    TestCase<Hexahedron3D, PolarMethod>,
    TestCase<Hexahedron3D, PolarAffineMethod>,
    TestCase<Hexahedron3D, StablePolarMethod>,
    TestCase<Hexahedron3D, StablePolarAffineMethod>,
    TestCase<Hexahedron3D, HexahedronMethod>,
    TestCase<Tetrahedron3D, PolarMethod>,
    TestCase<Tetrahedron3D, PolarAffineMethod>,
    TestCase<Tetrahedron3D, StablePolarMethod>,
    TestCase<Tetrahedron3D, StablePolarAffineMethod>,
    TestCase<Tetrahedron3D, TriangleMethod>>;

TYPED_TEST_SUITE(CorotationalFEMForceFieldTangent_test, TestTypes);

TYPED_TEST(CorotationalFEMForceFieldTangent_test, rotated)
{
    using Matrix = Matrix<typename TestFixture::DataTypes>;
    this->runTest(this->rotation, Matrix::Identity());
}

TYPED_TEST(CorotationalFEMForceFieldTangent_test, stretched)
{
    using Matrix = Matrix<typename TestFixture::DataTypes>;
    this->runTest(Matrix::Identity(), this->stretch);
}

TYPED_TEST(CorotationalFEMForceFieldTangent_test, stretchedRotated)
{
    this->runTest(this->rotation, this->stretch);
}

using sofa::testing::BaseSimulationTest;
using TetrahedronCorotationalFEM = component::solidmechanics::fem::elastic::CorotationalFEMForceField<Vec3Types, geometry::Tetrahedron>;

/**
 * Consistency between the forces and the potential energy of CorotationalFEMForceField on one
 * tetrahedron: f = -dE/dx, checked with central finite differences of the energy.
 *
 * The rest tetrahedron is not regular, and the deformation combines a large rotation with a
 * stretch, so that the rotation methods differ from the polar decomposition of the deformation
 * gradient.
 */
struct CorotationalFEMForceField_test : public BaseSimulationTest
{
    /// Largest |f + dE/dx| over the degrees of freedom, relative to the largest force
    SReal relativeGradientError(const std::string& rotationMethod)
    {
        const Vec3Types::VecCoord rest {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0.3, 0.4, 1.5}};

        // Deformed configuration: x = R F0 X + t
        const type::Mat3x3 F0 {{1.2, 0.1, 0.0}, {0.0, 0.9, 0.15}, {0.05, 0.0, 1.1}};
        type::Mat3x3 R;
        type::Quat<SReal>(type::Vec3(1, 2, 3).normalized(), 0.7).toMatrix(R);
        Vec3Types::VecCoord deformed(rest.size());
        for (std::size_t i = 0; i < rest.size(); ++i)
            deformed[i] = R * (F0 * rest[i]) + type::Vec3(0.5, -0.2, 0.1);

        std::ostringstream positions, restPositions;
        positions.precision(17);
        restPositions.precision(17);
        for (std::size_t i = 0; i < rest.size(); ++i)
        {
            positions << deformed[i] << " ";
            restPositions << rest[i] << " ";
        }

        const std::string scene = R"(
<Node name="root" gravity="0 0 0" dt="0.01">
    <RequiredPlugin pluginName="Sofa.Component.SolidMechanics.FEM.Elastic"/>
    <RequiredPlugin pluginName="Sofa.Component.StateContainer"/>
    <RequiredPlugin pluginName="Sofa.Component.Topology.Container.Dynamic"/>
    <DefaultAnimationLoop/>
    <MechanicalObject name="dofs" template="Vec3" position=")" + positions.str() + R"(" rest_position=")" + restPositions.str() + R"("/>
    <TetrahedronSetTopologyContainer name="topology" tetrahedra="0 1 2 3"/>
    <CorotationalFEMForceField name="fem" template="Vec3,Tetrahedron" youngModulus="1000" poissonRatio="0.3" rotationMethod=")" + rotationMethod + R"("/>
</Node>)";

        SceneInstance instance("xml", scene);
        instance.initScene();
        auto* fem = dynamic_cast<TetrahedronCorotationalFEM*>(instance.root->getObject("fem"));
        EXPECT_NE(fem, nullptr);
        if (!fem)
            return std::numeric_limits<SReal>::max();

        core::MechanicalParams mparams;
        Data<Vec3Types::VecCoord> x;
        Data<Vec3Types::VecDeriv> f, v;
        x.setValue(deformed);
        f.setValue(Vec3Types::VecDeriv(deformed.size()));
        v.setValue(Vec3Types::VecDeriv(deformed.size()));
        fem->addForce(&mparams, f, x, v);

        SReal maxForce = 0, maxError = 0;
        const SReal h = 1e-6_sreal;
        const auto& forces = f.getValue();
        for (std::size_t i = 0; i < deformed.size(); ++i)
        {
            for (int c = 0; c < 3; ++c)
            {
                auto xp = deformed, xm = deformed;
                xp[i][c] += h;
                xm[i][c] -= h;
                x.setValue(xp);
                const auto ep = fem->getPotentialEnergy(&mparams, x);
                x.setValue(xm);
                const auto em = fem->getPotentialEnergy(&mparams, x);
                const auto force = forces[i][c];
                maxForce = std::max(maxForce, std::abs(force));
                maxError = std::max(maxError, std::abs(force + (ep - em) / (2 * h)));
            }
        }
        EXPECT_GT(maxForce, 1.0_sreal); // the tetrahedron is deformed
        return maxError / maxForce;
    }
};

/// With the polar decomposition of the deformation gradient, R^T F is symmetric, so the derivative
/// of the energy with respect to the rotation vanishes: the forces are exactly -dE/dx.
TEST_F(CorotationalFEMForceField_test, deformationGradientPolarForcesAreTheGradientOfTheEnergy)
{
    EXPECT_LT(relativeGradientError("stable_polar_affine"), 1e-6_sreal);
}

/// The polar decomposition of P^T Q (shape matching) is not the rotation of the deformation
/// gradient for a non-regular tetrahedron: the forces are not the gradient of the energy. This
/// also checks that the test above is able to detect an inconsistency.
TEST_F(CorotationalFEMForceField_test, shapeMatchingPolarForcesAreNotTheGradientOfTheEnergy)
{
    EXPECT_GT(relativeGradientError("polar"), 1e-3_sreal);
}

} // namespace sofa
