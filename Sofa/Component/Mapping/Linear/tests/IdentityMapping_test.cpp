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
#include <sofa/component/mapping/linear/IdentityMapping.h>
#include <gtest/gtest.h>
#include <sofa/component/mapping/testing/MappingTestCreation.h>
#include <sofa/testing/LinearCongruentialRandomGenerator.h>
#include <sofa/component/statecontainer/MappedObject.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/testing/TestMessageHandler.h>


namespace sofa
{

using component::mapping::linear::IdentityMapping;

template <typename IdentityMapping>
struct IdentityMappingTest : public sofa::mapping_test::Mapping_test<IdentityMapping>
{
    using In = typename IdentityMapping::In;
    using Out = typename IdentityMapping::Out;

    void generatePositions(VecCoord_t<In>& inCoord)
    {
        sofa::testing::LinearCongruentialRandomGenerator lcg(96547);
        for (auto& x : inCoord)
        {
            for (std::size_t i = 0; i < Coord_t<In>::total_size; ++i)
            {
                using Real = Real_t<In>;
                x[i] = lcg.generateInRange(static_cast<Real>(-1e2), static_cast<Real>(1e2));
            }
        }
    }

    bool test()
    {
        // parent positions
        VecCoord_t<In> inCoord(150);
        generatePositions(inCoord);

        // expected child positions
        VecCoord_t<Out> expectedOutCoord;
        expectedOutCoord.reserve(inCoord.size());
        for (const auto& x : inCoord)
        {
            Coord_t<Out> y;
            for (std::size_t i = 0; i < Coord_t<Out>::total_size; ++i)
            {
                y[i] = x[i];
            }
            expectedOutCoord.emplace_back(y);
        }

        return this->runTest( inCoord, expectedOutCoord );
    }

};

using ::testing::Types;
typedef Types<
    IdentityMapping<sofa::defaulttype::Vec3Types, sofa::defaulttype::Vec3Types>,
    IdentityMapping<sofa::defaulttype::Vec2Types, sofa::defaulttype::Vec2Types>,
    IdentityMapping<sofa::defaulttype::Vec1Types, sofa::defaulttype::Vec1Types>,
    IdentityMapping<sofa::defaulttype::Vec6Types, sofa::defaulttype::Vec3Types>,
    IdentityMapping<sofa::defaulttype::Vec6Types, sofa::defaulttype::Vec6Types>,
    IdentityMapping<sofa::defaulttype::Rigid3Types, sofa::defaulttype::Rigid3Types>,
    IdentityMapping<sofa::defaulttype::Rigid2Types, sofa::defaulttype::Rigid2Types>,
    IdentityMapping<sofa::defaulttype::Rigid3Types, sofa::defaulttype::Vec3Types>,
    IdentityMapping<sofa::defaulttype::Rigid2Types, sofa::defaulttype::Vec2Types>
> DataTypes;

TYPED_TEST_SUITE( IdentityMappingTest, DataTypes );

// test case
TYPED_TEST( IdentityMappingTest , test )
{
    this->flags |= TestFixture::TEST_applyJT_matrix;
    this->errorMax = 1e2;
    ASSERT_TRUE(this->test());
}

namespace
{

using Vec3Mapping = IdentityMapping<defaulttype::Vec3Types, defaulttype::Vec3Types>;

struct MappingFromMappedObject
{
    MappingFromMappedObject()
    {
        from->resize(2);
        to->resize(2);
        mapping->setModels(from.get(), to.get());

        auto velocity = sofa::helper::getWriteOnlyAccessor(*from->write(core::vec_id::write_access::velocity));
        velocity[0] = {1, 2, 3};
        velocity[1] = {4, 5, 6};
    }

    void applyJacobianVectorProduct(core::ConstMultiVecDerivId tangentInId,
                                    core::ConstMultiVecCoordId positionInId) const
    {
        mapping->applyJacobianVectorProduct(core::mechanicalparams::defaultInstance(),
                                            core::vec_id::write_access::velocity, tangentInId,
                                            positionInId);
    }

    void expectUnchangedOutputVelocity() const
    {
        const auto& out = to->read(core::vec_id::read_access::velocity)->getValue();
        ASSERT_EQ(out.size(), 2);
        EXPECT_EQ(out[0], defaulttype::Vec3Types::Deriv());
        EXPECT_EQ(out[1], defaulttype::Vec3Types::Deriv());
    }

    // a MappedObject holds only the positions and velocities
    component::statecontainer::MappedObject<defaulttype::Vec3Types>::SPtr from =
        core::objectmodel::New<component::statecontainer::MappedObject<defaulttype::Vec3Types>>();
    component::statecontainer::MechanicalObject<defaulttype::Vec3Types>::SPtr to =
        core::objectmodel::New<component::statecontainer::MechanicalObject<defaulttype::Vec3Types>>();
    Vec3Mapping::SPtr mapping = core::objectmodel::New<Vec3Mapping>();
};

}

/// The input state does not hold the requested positions: an error is emitted, once, even if the
/// Jacobian of the mapping does not depend on the positions, and the output is left unchanged
TEST(IdentityMapping, applyJacobianVectorProductWithMissingInputPositions)
{
    helper::logging::MessageDispatcher::addHandler(testing::MainGtestMessageHandler::getInstance());

    const MappingFromMappedObject fixture;

    {
        EXPECT_MSG_EMIT(Error);
        fixture.applyJacobianVectorProduct(core::vec_id::read_access::velocity,
                                           core::vec_id::read_access::freePosition);
    }
    {
        EXPECT_MSG_NOEMIT(Error);
        fixture.applyJacobianVectorProduct(core::vec_id::read_access::velocity,
                                           core::vec_id::read_access::freePosition);
    }

    fixture.expectUnchangedOutputVelocity();
}

/// The input state does not hold the requested tangent vector: it does not track this quantity, so
/// there is nothing to propagate. No error is emitted, and the output is left unchanged
TEST(IdentityMapping, applyJacobianVectorProductWithMissingInputTangent)
{
    helper::logging::MessageDispatcher::addHandler(testing::MainGtestMessageHandler::getInstance());

    const MappingFromMappedObject fixture;

    {
        EXPECT_MSG_NOEMIT(Error);
        fixture.applyJacobianVectorProduct(core::vec_id::read_access::freeVelocity,
                                           core::vec_id::read_access::position);
    }

    fixture.expectUnchangedOutputVelocity();
}

/// The deprecated Data-level applyJ, made final in IdentityMapping, is not supported anymore: it
/// emits an error and leaves the output unchanged
TEST(IdentityMapping, deprecatedApplyJ)
{
    helper::logging::MessageDispatcher::addHandler(testing::MainGtestMessageHandler::getInstance());

    const MappingFromMappedObject fixture;

    {
        EXPECT_MSG_EMIT(Error);
        SOFA_CORE_BEGIN_IGNORE_DEPRECATION_WARNINGS
        fixture.mapping->applyJ(core::mechanicalparams::defaultInstance(),
                                *fixture.to->write(core::vec_id::write_access::velocity),
                                *fixture.from->read(core::vec_id::read_access::velocity));
        SOFA_CORE_END_IGNORE_DEPRECATION_WARNINGS
    }

    fixture.expectUnchangedOutputVelocity();
}

}
