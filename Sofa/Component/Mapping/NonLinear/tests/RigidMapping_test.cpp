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
#include <sofa/testing/BaseSimulationTest.h>
using sofa::testing::BaseSimulationTest;

#include <sofa/defaulttype/VecTypes.h>
#include <sofa/defaulttype/RigidTypes.h>
#include <sofa/component/mapping/nonlinear/RigidMapping.h>
#include <sofa/component/statecontainer/MechanicalObject.h>

#include <sofa/component/mapping/testing/MappingTestCreation.h>
#include <sofa/simulation/common/SceneLoaderXML.h>
#include <sofa/simulation/Node.h>
#include <sofa/testing/TestMessageHandler.h>

namespace sofa {
  namespace {
using namespace core;
using namespace component;
using type::Vec;
using type::Mat;


/**  Test suite for RigidMapping.
The test cases are defined in the #Test_Cases member group.
  */
template <typename _RigidMapping>
struct RigidMappingTest : public sofa::mapping_test::Mapping_test<_RigidMapping>
{

    typedef _RigidMapping RigidMapping;
    typedef sofa::mapping_test::Mapping_test<RigidMapping> Inherit;

    typedef typename RigidMapping::In InDataTypes;
    typedef typename InDataTypes::VecCoord InVecCoord;
    typedef typename InDataTypes::VecDeriv InVecDeriv;
    typedef typename InDataTypes::Coord InCoord;
    typedef typename InDataTypes::Deriv InDeriv;
    typedef statecontainer::MechanicalObject<InDataTypes> InMechanicalObject;
    typedef typename InMechanicalObject::ReadVecCoord  ReadInVecCoord;
    typedef typename InMechanicalObject::WriteVecCoord WriteInVecCoord;
    typedef typename InMechanicalObject::WriteVecDeriv WriteInVecDeriv;
    typedef typename InCoord::Pos Translation;
    typedef typename InCoord::Rot Rotation;
    typedef typename InDataTypes::Real InReal;
    typedef Mat<InDataTypes::spatial_dimensions,InDataTypes::spatial_dimensions,InReal> RotationMatrix;


    typedef typename RigidMapping::Out OutDataTypes;
    typedef typename OutDataTypes::VecCoord OutVecCoord;
    typedef typename OutDataTypes::VecDeriv OutVecDeriv;
    typedef typename OutDataTypes::Coord OutCoord;
    typedef typename OutDataTypes::Deriv OutDeriv;
    typedef statecontainer::MechanicalObject<OutDataTypes> OutMechanicalObject;
    typedef typename OutMechanicalObject::WriteVecCoord WriteOutVecCoord;
    typedef typename OutMechanicalObject::WriteVecDeriv WriteOutVecDeriv;
    typedef typename OutMechanicalObject::ReadVecCoord ReadOutVecCoord;
    typedef typename OutMechanicalObject::ReadVecDeriv ReadOutVecDeriv;

    void doSetUp() override
    {
    }


    RigidMapping* rigidMapping;

    RigidMappingTest()
    {
        this->errorFactorDJ = 200;

        rigidMapping = static_cast<RigidMapping*>( this->mapping );

        if constexpr ( InDataTypes::spatial_dimensions != 3 )
        {
            // RigidMapping::getK is not yet implemented for 2D rigids
            this->setTestExecution(Inherit::TEST_getK, false);
        }
    }


    /** @name Test_Cases
      For each of these cases, we can test if the mapping work
      */
    ///@{
    /** One frame, with particles given in local coordinates.
     * This tests the mapping from local to world coordinates.
    */
    bool test_oneRigid_fourParticles_localCoords()
    {
        const int Nin=1, Nout=4;
        this->inDofs->resize(Nin);
        this->outDofs->resize(Nout);

        // child positions
        rigidMapping->d_globalToLocalCoords.setValue(false); // initial child positions are given in local coordinates
        sofa::helper::getWriteAccessor(rigidMapping->d_geometricStiffness)->setSelectedItem(1); // full unsymmetrized geometric stiffness

        OutVecCoord xout(Nout);
        // vertices of the unit tetrahedron
        OutDataTypes::set( xout[0] ,0.,0.,0.);
        OutDataTypes::set( xout[1] ,1.,0.,0.);
        OutDataTypes::set( xout[2] ,0.,1.,0.);
        OutDataTypes::set( xout[3] ,0.,0.,1.);

        // parent position
        InVecCoord xin(Nin);
        InDataTypes::set( xin[0], 1.,-2.,3. );
        Rotation rot = InDataTypes::rotationEuler(-1.,2.,-3.);
        InDataTypes::setCRot( xin[0], rot );


        // expected mapped values
        OutVecCoord expectedChildCoords(Nout);
        for(unsigned i=0; i<xout.size(); i++ )
        {
            // note that before init, xout is still in relative coordinates
            expectedChildCoords[i] = xin[0].mult(xout[i]);
        }

        // The same xin is used twice since xout is given in local coordinates while expectedChildCoords is given in world coordinates
        // Here we simply test the mapping from local to world coordinates
        return this->runTest(xin,xout,xin,expectedChildCoords);
    }

    /** One frame, with particles given in world coordinates.
     * This requires the mapping from world to local coordinates.
    */
    bool test_oneRigid_fourParticles_worldCoords()
    {
        const int Nin=1, Nout=4;
        this->inDofs->resize(Nin);
        this->outDofs->resize(Nout);

        // child positions
        rigidMapping->d_globalToLocalCoords.setValue(true); // initial child positions are given in world coordinates
        sofa::helper::getWriteAccessor(rigidMapping->d_geometricStiffness)->setSelectedItem(1); // full unsymmetrized geometric stiffness

        OutVecCoord xout(Nout);
        // vertices of the unit tetrahedron
        OutDataTypes::set( xout[0] ,0.,0.,0.);
        OutDataTypes::set( xout[1] ,1.,0.,0.);
        OutDataTypes::set( xout[2] ,0.,1.,0.);
        OutDataTypes::set( xout[3] ,0.,0.,1.);

        // initial parent position
        InVecCoord xin_init(Nin);
        InDataTypes::set( xin_init[0], -3.,1.,-2. );
        Rotation rot_init = InDataTypes::rotationEuler(3.,-1.,2.);
        InDataTypes::setCRot( xin_init[0], rot_init );

        // final parent position
        InVecCoord xin(Nin);
        InDataTypes::set( xin[0], 1.,-2.,3. );
        Rotation rot = InDataTypes::rotationEuler(-1.,2.,-3.);
        InDataTypes::setCRot( xin[0], rot );

        // expected mapped values
        OutVecCoord expectedChildCoords(Nout);
        OutCoord localCoord;
        for(unsigned i=0; i<xout.size(); i++ )
        {
            globalToLocalCoords(localCoord, xin_init[0], xout[i]);
            expectedChildCoords[i] = xin[0].mult(localCoord);
        }

        return this->runTest(xin_init,xout,xin,expectedChildCoords);
    }

    /** The solvers call applyDJT(mparams, res, res): the child vector is the force change being
     * accumulated, not the child force. The geometric stiffness must be built from the child force,
     * read from mparams->f(), so the result must not depend on the child vector given as argument.
    */
    void test_applyDJTReadsTheChildForce(unsigned geometricStiffness)
    {
        const int Nin=1, Nout=4;
        this->inDofs->resize(Nin);
        this->outDofs->resize(Nout);

        rigidMapping->d_globalToLocalCoords.setValue(false);
        sofa::helper::getWriteAccessor(rigidMapping->d_geometricStiffness)->setSelectedItem(geometricStiffness);

        {
            WriteOutVecCoord xout = this->outDofs->writePositions();
            OutDataTypes::set( xout[0] ,0.,0.,0.);
            OutDataTypes::set( xout[1] ,1.,0.,0.);
            OutDataTypes::set( xout[2] ,0.,1.,0.);
            OutDataTypes::set( xout[3] ,0.,0.,1.);
        }
        {
            WriteInVecCoord xin = this->inDofs->writePositions();
            InDataTypes::set( xin[0], 1.,-2.,3. );
            InDataTypes::setCRot( xin[0], InDataTypes::rotationEuler(-1.,2.,-3.) );
        }
        sofa::simulation::node::initRoot(this->root.get());

        core::MechanicalParams mparams;
        mparams.setKFactor(1);
        this->mapping->apply(&mparams, core::vec_id::write_access::position, core::vec_id::read_access::position);

        // child force, and parent displacement
        {
            WriteOutVecDeriv f = this->outDofs->writeForces();
            OutDataTypes::set( f[0], 1.,-2.,0.5 );
            OutDataTypes::set( f[1], 0.3,0.8,-1. );
            OutDataTypes::set( f[2], -0.6,0.2,0.9 );
            OutDataTypes::set( f[3], 2.,1.,-0.4 );
        }
        {
            auto dx = sofa::helper::getWriteOnlyAccessor(*this->inDofs->write(core::vec_id::write_access::dx));
            dx.resize(Nin);
            InDataTypes::set( dx[0], 0.01,-0.02,0.03, 0.02,0.01,-0.03 );
        }

        // reference: the child force given as the child vector
        this->inDofs->writeForces()->fill(InDeriv());
        this->mapping->applyDJT(&mparams, core::vec_id::write_access::force, core::vec_id::read_access::force);
        const InVecDeriv expected = this->inDofs->readForces().ref();
        ASSERT_GT(this->vectorMaxAbs(expected), 0.);

        // as the solvers call it: the force change as both parent and child vectors, the child one being zero
        {
            auto parentForceChange = sofa::helper::getWriteOnlyAccessor(*this->inDofs->write(core::vec_id::write_access::dforce));
            parentForceChange.resize(Nin);
            for (auto& f : parentForceChange) f = InDeriv();
            auto childForceChange = sofa::helper::getWriteOnlyAccessor(*this->outDofs->write(core::vec_id::write_access::dforce));
            childForceChange.resize(Nout);
            for (auto& f : childForceChange) f = OutDeriv();
        }
        this->mapping->applyDJT(&mparams, core::vec_id::write_access::dforce, core::vec_id::read_access::dforce);
        const InVecDeriv actual = this->inDofs->read(core::vec_id::read_access::dforce)->getValue();

        EXPECT_LT(this->vectorMaxDiff(actual, expected), 1e-12);
    }

    void globalToLocalCoords(OutCoord& result, const InCoord& xFrom, const OutCoord& xTo)
    {
        result = xFrom.inverseRotate(OutDataTypes::getCPos(xTo) - InDataTypes::getCPos(xFrom));
    }

    /// @todo test with several frames
    ///@}
};

template <>
void RigidMappingTest<mapping::nonlinear::RigidMapping<defaulttype::Rigid3Types,defaulttype::Rigid3Types>>::globalToLocalCoords(OutCoord& result, const InCoord& xFrom, const OutCoord& xTo)
{
    result.getCenter() = xFrom.getOrientation().inverse().rotate( xTo.getCenter() - xFrom.getCenter() ) ;
    result.getOrientation() = xFrom.getOrientation().inverse() * xTo.getOrientation() ;
}


// Define the list of types to instantiate. We do not necessarily need to test all combinations.
using ::testing::Types;
typedef Types<
mapping::nonlinear::RigidMapping<defaulttype::Rigid2Types,defaulttype::Vec2Types>,
mapping::nonlinear::RigidMapping<defaulttype::Rigid3Types,defaulttype::Vec3Types>,
mapping::nonlinear::RigidMapping<defaulttype::Rigid3Types,defaulttype::Rigid3Types>
> DataTypes; // the types to instantiate.

// Test suite for all the instantiations
TYPED_TEST_SUITE(RigidMappingTest, DataTypes);
// first test case
TYPED_TEST( RigidMappingTest , oneRigid_fourParticles_localCoords )
{
    // child coordinates given directly in parent frame
    ASSERT_TRUE(this->test_oneRigid_fourParticles_localCoords());
}
TYPED_TEST( RigidMappingTest , oneRigid_fourParticles_worldCoords )
{
    // child coordinates given in word frame
    this->errorMax = 100.; // a larger error occurs, probably due to the world to local mapping at init:
    ASSERT_TRUE(this->test_oneRigid_fourParticles_worldCoords());
}
TYPED_TEST( RigidMappingTest , applyDJTReadsTheChildForce_exact )
{
    this->test_applyDJTReadsTheChildForce(1);
}
TYPED_TEST( RigidMappingTest , applyDJTReadsTheChildForce_stabilized )
{
    if constexpr ( TestFixture::InDataTypes::spatial_dimensions != 3 )
    {
        GTEST_SKIP() << "RigidMapping::updateK is not implemented for 2D rigids";
    }
    this->test_applyDJTReadsTheChildForce(2);
}

/// Scene with two rigid frames and mapped points, to test how the rigid frame of each point is defined
struct RigidMappingRigidIndexTest : public BaseSimulationTest
{
    using Mapping = mapping::nonlinear::RigidMapping<defaulttype::Rigid3Types, defaulttype::Vec3Types>;

    simulation::Node::SPtr m_root;

    Mapping* load(const std::string& points, const std::string& mappingAttributes)
    {
        const std::string scene =
            "<?xml version='1.0'?>"
            "<Node name='root' gravity='0 0 0'>"
            "  <RequiredPlugin pluginName='Sofa.Component.StateContainer'/>"
            "  <RequiredPlugin pluginName='Sofa.Component.Mapping.NonLinear'/>"
            "  <DefaultAnimationLoop/>"
            "  <MechanicalObject name='frames' template='Rigid3' position='0 0 0 0 0 0 1  2 0 0 0 0 0 1'/>"
            "  <Node name='child'>"
            "    <MechanicalObject name='points' template='Vec3' position='" + points + "'/>"
            "    <RigidMapping name='mapping' template='Rigid3,Vec3' input='@../frames' output='@points' " + mappingAttributes + "/>"
            "  </Node>"
            "</Node>";

        m_root = simulation::SceneLoaderXML::loadFromMemory("testscene", scene.c_str());
        if (!m_root)
            return nullptr;
        sofa::simulation::node::initRoot(m_root.get());

        Mapping* mapping = nullptr;
        m_root->getTreeObject(mapping);
        return mapping;
    }

    void doTearDown() override
    {
        if (m_root)
            sofa::simulation::node::unload(m_root);
    }
};

TEST_F(RigidMappingRigidIndexTest, rigidIndexPerPoint)
{
    EXPECT_MSG_NOEMIT(Warning, Error);
    const Mapping* mapping = this->load("1 0 0  0 1 0  0 0 1", "rigidIndexPerPoint='0 1 1'");
    ASSERT_NE(mapping, nullptr);
    EXPECT_EQ(mapping->d_rigidIndexPerPoint.getValue(), type::vector<unsigned int>({0, 1, 1}));
}

TEST_F(RigidMappingRigidIndexTest, rigidIndexPerPointWithWrongSize)
{
    // a number of points per rigid frame given instead of one rigid frame index per point
    EXPECT_MSG_EMIT(Warning);
    const Mapping* mapping = this->load("1 0 0  0 1 0  0 0 1", "rigidIndexPerPoint='1 2'");
    ASSERT_NE(mapping, nullptr);
}

}//anonymous namespace
} // namespace sofa
