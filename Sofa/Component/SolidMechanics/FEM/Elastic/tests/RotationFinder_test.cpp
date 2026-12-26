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
#include <sofa/component/solidmechanics/fem/elastic/HexahedronFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TetrahedronFEMForceField.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/component/topology/container/constant/MeshTopology.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/behavior/BaseRotationFinder.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/linearalgebra/RotationMatrix.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/testing/BaseTest.h>
#include <sofa/type/Quat.h>

namespace
{

using namespace sofa;
using namespace sofa::component::solidmechanics::fem::elastic;
using defaulttype::Vec2Types;
using defaulttype::Vec3Types;

template<class ForceFieldType, int MethodId = 0>
struct TestCase
{
    using ForceField = ForceFieldType;
    static constexpr int method = MethodId;
};

/// Apply a rigid motion to a mesh. All the nodes must have the rotation of the motion.
template<class T>
struct RotationFinder_test : public sofa::testing::BaseTest
{
    using ForceField = typename T::ForceField;
    using DataTypes = typename ForceField::DataTypes;
    using Coord = Coord_t<DataTypes>;
    static constexpr auto N = DataTypes::spatial_dimensions;
    using Mat = type::Mat<N, N, SReal>;

    static Mat rotationMatrix(const type::Vec3& axis, const SReal angle)
    {
        type::Mat<3, 3, SReal> R;
        type::Quat<SReal>(N == 2 ? type::Vec3(0, 0, 1) : axis.normalized(), angle).toMatrix(R);
        Mat result;
        R.getsub(0, 0, result);
        return result;
    }

    void setMethod(ForceField& forceField)
    {
        if constexpr (std::is_same_v<ForceField, HexahedronFEMForceField<Vec3Types>>)
        {
            forceField.setMethod(T::method);
        }
        else if constexpr (std::is_same_v<ForceField, TetrahedronFEMForceField<Vec3Types>>)
        {
            forceField.setMethod(T::method);
        }
    }

    void run()
    {
        const auto root = simulation::MainSimulation::getSimulation()->createNewGraph("root");
        const auto topology = core::objectmodel::New<component::topology::container::constant::MeshTopology>();
        root->addObject(topology);

        // Two elements. The last node does not belong to any element.
        type::vector<type::Vec3> nodes;
        if constexpr (N == 2)
        {
            nodes = type::vector<type::Vec3>{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {2, 0, 0}, {2, 1, 0}, {5, 5, 0}};
            topology->addQuad(0, 1, 2, 3);
            topology->addQuad(1, 4, 5, 2);
        }
        else
        {
            nodes = type::vector<type::Vec3>{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
                     {0, 0, 2}, {1, 0, 2}, {1, 1, 2}, {0, 1, 2}, {5, 5, 5}};
            topology->addHexa(0, 1, 2, 3, 4, 5, 6, 7);
            topology->addHexa(4, 5, 6, 7, 8, 9, 10, 11);
            for (const auto h : {0, 4})
            {
                topology->addTetra(h + 0, h + 1, h + 3, h + 4);
                topology->addTetra(h + 1, h + 2, h + 3, h + 6);
                topology->addTetra(h + 1, h + 3, h + 4, h + 6);
                topology->addTetra(h + 1, h + 4, h + 5, h + 6);
                topology->addTetra(h + 3, h + 4, h + 6, h + 7);
            }
        }

        // the elements are not aligned with the axes at rest
        const Mat restRotation = rotationMatrix({1, 2, 3}, 0.7);
        const Mat rotation = rotationMatrix({3, -1, 1}, 0.9);

        const auto state = core::objectmodel::New<component::statecontainer::MechanicalObject<DataTypes>>();
        root->addObject(state);
        state->resize(nodes.size());
        {
            auto x0 = state->writeOnlyRestPositions();
            auto x = state->writeOnlyPositions();
            x0.resize(nodes.size());
            x.resize(nodes.size());
            for (sofa::Size i = 0; i < nodes.size(); ++i)
            {
                x0[i] = restRotation * Coord(nodes[i]);
                x[i] = x0[i];
            }
        }

        const auto forceField = core::objectmodel::New<ForceField>();
        forceField->d_youngModulus.setValue({100});
        forceField->d_poissonRatio.setValue({0.3});
        setMethod(*forceField);
        root->addObject(forceField);
        simulation::node::initRoot(root.get());

        {
            auto x0 = state->readRestPositions();
            auto x = state->writeOnlyPositions();
            for (sofa::Size i = 0; i < nodes.size(); ++i)
            {
                x[i] = rotation * x0[i];
            }
        }
        core::MechanicalParams mparams;
        static_cast<core::behavior::BaseForceField*>(forceField.get())->addForce(&mparams, core::vec_id::write_access::force);

        // Same results in any type of matrix, and from any offset
        auto* finder = dynamic_cast<core::behavior::BaseRotationFinder*>(forceField.get());
        ASSERT_NE(finder, nullptr);
        for (const sofa::SignedIndex offset : {0, 3, 6})
        {
            const sofa::SignedIndex size = offset + nodes.size() * N + 3;
            const auto check = [&](linearalgebra::BaseMatrix& m)
            {
                m.resize(size, size);
                m.clear();
                for (sofa::SignedIndex i = 0; i < size; ++i)
                {
                    m.set(i, i, 10);
                }
                finder->getRotations(&m, static_cast<int>(offset));

                for (sofa::SignedIndex i = 0; i < size; ++i)
                {
                    const auto node = (i - offset) / N;
                    const bool isNode = i >= offset && node < sofa::SignedIndex(nodes.size());
                    if (std::is_same_v<ForceField, TetrahedronFEMForceField<Vec3Types>> && isNode && node == sofa::SignedIndex(nodes.size()) - 1)
                    {
                        // TetrahedronFEMForceField uses the rotation of an arbitrary element
                        continue;
                    }
                    for (sofa::SignedIndex j = 0; j < size; ++j)
                    {
                        SReal expected = i == j ? (isNode ? 1 : 10) : 0;
                        if (isNode && node < sofa::SignedIndex(nodes.size()) - 1 && j >= offset && (j - offset) / N == node)
                        {
                            expected = rotation((i - offset) % N, (j - offset) % N);
                        }
                        ASSERT_NEAR(m.element(i, j), expected, 1e-6) << "offset " << offset << ", node " << node << ", row " << i << ", col " << j;
                    }
                }
            };

            linearalgebra::FullMatrix<SReal> fullMatrix;
            check(fullMatrix);
            if constexpr (N == 3)
            {
                linearalgebra::RotationMatrix<double> rotationMatrixd;
                check(rotationMatrixd);
                linearalgebra::RotationMatrix<float> rotationMatrixf;
                check(rotationMatrixf);
            }
        }
        simulation::node::unload(root);
    }
};

using TestCases = ::testing::Types<
    TestCase<HexahedronFEMForceField<Vec3Types>, HexahedronFEMForceField<Vec3Types>::LARGE>,
    TestCase<HexahedronFEMForceField<Vec3Types>, HexahedronFEMForceField<Vec3Types>::POLAR>,
    TestCase<TetrahedronFEMForceField<Vec3Types>, TetrahedronFEMForceField<Vec3Types>::LARGE>,
    TestCase<TetrahedronFEMForceField<Vec3Types>, TetrahedronFEMForceField<Vec3Types>::POLAR>,
    TestCase<TetrahedronFEMForceField<Vec3Types>, TetrahedronFEMForceField<Vec3Types>::SVD>,
    TestCase<CorotationalFEMForceField<Vec3Types, geometry::Hexahedron>>,
    TestCase<CorotationalFEMForceField<Vec3Types, geometry::Tetrahedron>>,
    TestCase<CorotationalFEMForceField<Vec2Types, geometry::Quad>>
>;
TYPED_TEST_SUITE(RotationFinder_test, TestCases);

TYPED_TEST(RotationFinder_test, rigidMotion)
{
    this->run();
}

}
