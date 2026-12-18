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
#include <sofa/component/mapping/linear/SkinningMapping.h>
#include <sofa/component/mapping/testing/MappingTestCreation.h>
#include <sofa/defaulttype/RigidTypes.h>
#include <sofa/defaulttype/VecTypes.h>
#include <gtest/gtest.h>

namespace sofa
{

using component::mapping::linear::SkinningMapping;

struct SkinningMappingTest : public mapping_test::Mapping_test<SkinningMapping<defaulttype::Rigid3Types, defaulttype::Vec3Types>>
{
    using Mapping = SkinningMapping<defaulttype::Rigid3Types, defaulttype::Vec3Types>;
    using In = defaulttype::Rigid3Types;
    using Out = defaulttype::Vec3Types;
    using Weights = type::vector<type::SVector<SReal>>;
    using Indices = type::vector<type::SVector<unsigned int>>;

    Mapping* skinningMapping() const { return static_cast<Mapping*>(this->mapping); }

    template<class T>
    static type::SVector<T> pair(T a, T b)
    {
        type::SVector<T> v(2);
        v[0] = a;
        v[1] = b;
        return v;
    }

    /// two frames, in their initial and in their new configurations
    static void twoFrames(VecCoord_t<In>& initial, VecCoord_t<In>& moved)
    {
        initial.resize(2);
        In::set(initial[0], 0., 0., 0.);
        In::set(initial[1], 2., 0., 0.);

        moved.resize(2);
        In::set(moved[0], 0.1, -0.2, 0.3);
        In::setCRot(moved[0], In::rotationEuler(0.3, -0.5, 0.7));
        In::set(moved[1], 2.4, 0.5, -0.1);
        In::setCRot(moved[1], In::rotationEuler(-0.8, 0.2, 0.4));
    }

    static VecCoord_t<Out> childInitialPositions()
    {
        return { {0.5, 0.3, 0.1}, {1.0, -0.4, 0.2}, {1.5, 0.2, -0.3}, {0.2, 0.6, 0.6} };
    }

    /// linear blend skinning: sum_j w_j (t_j + R_j R0_j^T (p0 - t0_j)), with normalized weights
    static VecCoord_t<Out> skin(const VecCoord_t<In>& initial, const VecCoord_t<In>& moved,
                                const VecCoord_t<Out>& childInitial, const Weights& weights, const Indices& indices)
    {
        VecCoord_t<Out> result(childInitial.size());
        for (std::size_t i = 0; i < childInitial.size(); ++i)
        {
            SReal sum = 0;
            for (const auto w : weights[i])
            {
                sum += w;
            }

            for (std::size_t j = 0; j < weights[i].size(); ++j)
            {
                const auto& x0 = initial[indices[i][j]];
                const auto& x = moved[indices[i][j]];
                result[i] += (x.getCenter() + x.rotate(x0.unprojectPoint(childInitial[i]))) * (weights[i][j] / sum);
            }
        }
        return result;
    }

    bool testUserWeights(const Weights& weights, const Indices& indices)
    {
        VecCoord_t<In> initial, moved;
        twoFrames(initial, moved);
        const VecCoord_t<Out> childInitial = childInitialPositions();

        skinningMapping()->setWeights(weights, indices, type::vector<unsigned int>(childInitial.size(), 2));
        helper::getWriteAccessor(skinningMapping()->d_geometricStiffness)->setSelectedItem(1); // exact

        return this->runTest(initial, childInitial, moved, skin(initial, moved, childInitial, weights, indices));
    }
};

TEST_F(SkinningMappingTest, twoFrames)
{
    const Weights weights { pair<SReal>(0.7, 0.3), pair<SReal>(0.5, 0.5), pair<SReal>(0.4, 0.6), pair<SReal>(0.9, 0.1) };
    const Indices indices { pair(0u, 1u), pair(1u, 0u), pair(1u, 0u), pair(0u, 1u) };
    EXPECT_TRUE(this->testUserWeights(weights, indices));
}

TEST_F(SkinningMappingTest, unnormalizedWeights)
{
    const Weights weights { pair<SReal>(2., 1.), pair<SReal>(3., 3.), pair<SReal>(0.1, 0.3), pair<SReal>(5., 0.5) };
    const Indices indices { pair(0u, 1u), pair(1u, 0u), pair(1u, 0u), pair(0u, 1u) };
    EXPECT_TRUE(this->testUserWeights(weights, indices));
}

TEST_F(SkinningMappingTest, zeroWeightBeforeNonZeroWeight)
{
    const Weights weights { pair<SReal>(0., 1.), pair<SReal>(0.5, 0.5), pair<SReal>(0., 0.6), pair<SReal>(0.9, 0.1) };
    const Indices indices { pair(0u, 1u), pair(1u, 0u), pair(1u, 0u), pair(0u, 1u) };
    EXPECT_TRUE(this->testUserWeights(weights, indices));
}

/// With a single frame, the weights computed by the component (nbRef=4 by default, padded with
/// zeros) are all 1 on this frame: the children follow the rigid motion of the frame.
TEST_F(SkinningMappingTest, oneFrameComputedWeights)
{
    VecCoord_t<In> initial(1), moved(1);
    In::set(initial[0], 0.5, -1., 2.);
    In::setCRot(initial[0], In::rotationEuler(0.1, 0.2, -0.3));
    In::set(moved[0], -1., 0.5, 0.2);
    In::setCRot(moved[0], In::rotationEuler(-0.6, 0.4, 0.9));

    const VecCoord_t<Out> childInitial = childInitialPositions();
    VecCoord_t<Out> expected(childInitial.size());
    for (std::size_t i = 0; i < childInitial.size(); ++i)
    {
        expected[i] = moved[0].mult(initial[0].unprojectPoint(childInitial[i]));
    }

    helper::getWriteAccessor(skinningMapping()->d_geometricStiffness)->setSelectedItem(1); // exact
    EXPECT_TRUE(this->runTest(initial, childInitial, moved, expected));
}

TEST_F(SkinningMappingTest, isNotLinear)
{
    // the Jacobian depends on the orientation of the frames
    EXPECT_FALSE(this->mapping->isLinear());
}

/// The solvers call applyDJT with the force change as both the parent and the child vector ids: the
/// geometric stiffness must be computed from the child force (mparams->readF), not from the child
/// vector given as argument.
TEST_F(SkinningMappingTest, applyDJTReadsTheChildForce)
{
    VecCoord_t<In> initial, moved;
    twoFrames(initial, moved);
    const VecCoord_t<Out> childInitial = childInitialPositions();
    const Weights weights { pair<SReal>(0.7, 0.3), pair<SReal>(0.5, 0.5), pair<SReal>(0.4, 0.6), pair<SReal>(0.9, 0.1) };
    const Indices indices { pair(0u, 1u), pair(1u, 0u), pair(1u, 0u), pair(0u, 1u) };

    this->inDofs->resize(initial.size());
    this->inDofs->writePositions().wref() = initial;
    this->outDofs->resize(childInitial.size());
    this->outDofs->writePositions().wref() = childInitial;
    skinningMapping()->setWeights(weights, indices, type::vector<unsigned int>(childInitial.size(), 2));
    helper::getWriteAccessor(skinningMapping()->d_geometricStiffness)->setSelectedItem(1); // exact
    sofa::simulation::node::initRoot(this->root.get());

    core::MechanicalParams mparams;
    mparams.setKFactor(1);
    this->inDofs->writePositions().wref() = moved;
    this->mapping->apply(&mparams, core::vec_id::write_access::position, core::vec_id::read_access::position);

    // child force, and parent displacement
    this->outDofs->writeForces().wref() = VecDeriv_t<Out>{ {1., -2., 0.5}, {0.3, 0.8, -1.}, {-0.6, 0.2, 0.9}, {2., 1., -0.4} };
    {
        auto dx = helper::getWriteOnlyAccessor(*this->inDofs->write(core::vec_id::write_access::dx));
        dx.resize(initial.size());
        In::setDPos(dx[0], {0.01, -0.02, 0.03});
        In::setDRot(dx[0], {0.02, 0.01, -0.03});
        In::setDPos(dx[1], {-0.01, 0.01, 0.02});
        In::setDRot(dx[1], {-0.01, 0.03, 0.02});
    }

    // reference: the child force given as the child vector
    this->inDofs->writeForces()->fill(Deriv_t<In>());
    this->mapping->applyDJT(&mparams, core::vec_id::write_access::force, core::vec_id::read_access::force);
    const VecDeriv_t<In> expected = this->inDofs->readForces().ref();
    ASSERT_GT(this->vectorMaxAbs(expected), 0.);

    // as the solvers call it: the force change as both parent and child vectors, the child one being zero
    {
        auto parentForceChange = helper::getWriteOnlyAccessor(*this->inDofs->write(core::vec_id::write_access::dforce));
        parentForceChange.resize(initial.size());
        for (auto& f : parentForceChange) f = Deriv_t<In>();
        auto childForceChange = helper::getWriteOnlyAccessor(*this->outDofs->write(core::vec_id::write_access::dforce));
        childForceChange.resize(childInitial.size());
        for (auto& f : childForceChange) f = Deriv_t<Out>();
    }
    this->mapping->applyDJT(&mparams, core::vec_id::write_access::dforce, core::vec_id::read_access::dforce);
    const VecDeriv_t<In> actual = this->inDofs->read(core::vec_id::read_access::dforce)->getValue();

    EXPECT_LT(this->vectorMaxDiff(actual, expected), 1e-12);
}

TEST_F(SkinningMappingTest, getJsReturnsTheSameVector)
{
    const auto* js = this->mapping->getJs();
    ASSERT_NE(js, nullptr);
    EXPECT_EQ(js->size(), 1);
    EXPECT_EQ(js, this->mapping->getJs());
}

}
