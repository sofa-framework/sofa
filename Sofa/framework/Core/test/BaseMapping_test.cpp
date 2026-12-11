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
#include <sofa/core/BaseMapping.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/objectmodel/SPtr.h>

#include <gtest/gtest.h>
#include <sofa/testing/TestMessageHandler.h>
#include <sofa/helper/logging/Message.h>

namespace sofa
{

namespace
{

/// Mapping deriving directly from BaseMapping, and implementing none of the Jacobian methods
class BaseMappingWithoutJacobian : public core::BaseMapping
{
public:
    SOFA_CLASS(BaseMappingWithoutJacobian, core::BaseMapping);

    void apply(const core::MechanicalParams*, core::MultiVecCoordId, core::ConstMultiVecCoordId) override {}
    type::vector<core::BaseState*> getFrom() override { return {}; }
    type::vector<core::BaseState*> getTo() override { return {}; }
    void applyJT(const core::MechanicalParams*, core::MultiVecDerivId, core::ConstMultiVecDerivId) override {}
    void applyDJT(const core::MechanicalParams*, core::MultiVecDerivId, core::ConstMultiVecDerivId) override {}
    void applyJT(const core::ConstraintParams*, core::MultiMatrixDerivId, core::ConstMultiMatrixDerivId) override {}
    void computeAccFromMapping(const core::MechanicalParams*, core::MultiVecDerivId, core::ConstMultiVecDerivId, core::ConstMultiVecDerivId) override {}
    type::vector<core::behavior::BaseMechanicalState*> getMechFrom() override { return {}; }
    type::vector<core::behavior::BaseMechanicalState*> getMechTo() override { return {}; }
    void disable() override {}
};

/// Mapping which has not been updated: it implements the deprecated applyJ. It may call the
/// Jacobian-vector product of another mapping from its applyJ.
class LegacyMapping : public BaseMappingWithoutJacobian
{
public:
    SOFA_CLASS(LegacyMapping, BaseMappingWithoutJacobian);

    SOFA_CORE_BEGIN_IGNORE_DEPRECATION_WARNINGS
    void applyJ(const core::MechanicalParams* mparams, core::MultiVecDerivId outVel, core::ConstMultiVecDerivId inVel) override
    {
        ++m_nbApplyJCalls;
        if (m_subMapping)
        {
            m_subMapping->applyJacobianVectorProduct(mparams, outVel, inVel, core::vec_id::read_access::position);
        }
    }
    SOFA_CORE_END_IGNORE_DEPRECATION_WARNINGS

    int m_nbApplyJCalls { 0 };
    core::BaseMapping* m_subMapping { nullptr };
};

void applyJacobianVectorProduct(core::BaseMapping* mapping)
{
    mapping->applyJacobianVectorProduct(core::mechanicalparams::defaultInstance(),
                                        core::vec_id::write_access::velocity,
                                        core::vec_id::read_access::velocity,
                                        core::vec_id::read_access::position);
}

}

TEST(BaseMapping, applyJacobianVectorProductCallsLegacyApplyJ)
{
    helper::logging::MessageDispatcher::addHandler(testing::MainGtestMessageHandler::getInstance());

    const auto mapping = core::objectmodel::New<LegacyMapping>();

    {
        EXPECT_MSG_NOEMIT(Error);
        applyJacobianVectorProduct(mapping.get());
    }
    EXPECT_EQ(mapping->m_nbApplyJCalls, 1);

    {
        // the deprecation warning is emitted only once per mapping
        EXPECT_MSG_NOEMIT(Error, Warning);
        applyJacobianVectorProduct(mapping.get());
    }
    EXPECT_EQ(mapping->m_nbApplyJCalls, 2);
}

TEST(BaseMapping, legacyApplyJCallingAnotherLegacyMapping)
{
    helper::logging::MessageDispatcher::addHandler(testing::MainGtestMessageHandler::getInstance());

    const auto subMapping = core::objectmodel::New<LegacyMapping>();
    const auto mapping = core::objectmodel::New<LegacyMapping>();
    mapping->m_subMapping = subMapping.get();

    {
        // the forwarding of a mapping to its applyJ must not be considered as an infinite
        // recursion in the other mapping
        EXPECT_MSG_NOEMIT(Error);
        applyJacobianVectorProduct(mapping.get());
    }
    EXPECT_EQ(mapping->m_nbApplyJCalls, 1);
    EXPECT_EQ(subMapping->m_nbApplyJCalls, 1);

    // the state of the forwarding is restored after the calls
    {
        EXPECT_MSG_NOEMIT(Error);
        applyJacobianVectorProduct(subMapping.get());
    }
    EXPECT_EQ(subMapping->m_nbApplyJCalls, 2);
}

TEST(BaseMapping, noJacobianImplemented)
{
    helper::logging::MessageDispatcher::addHandler(testing::MainGtestMessageHandler::getInstance());

    const auto mapping = core::objectmodel::New<BaseMappingWithoutJacobian>();

    // no infinite recursion between applyJ and applyJacobianVectorProduct
    EXPECT_MSG_EMIT(Error);
    applyJacobianVectorProduct(mapping.get());
}

}
