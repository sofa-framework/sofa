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

#include <sofa/testing/NumericTest.h>
using sofa::testing::NumericTest;

#include <sofa/component/engine/transform/TransformEngine.h>
#include <sofa/type/Quat.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/defaulttype/RigidTypes.h>

using sofa::component::engine::transform::TransformEngine;

sofa::type::Vec3		nullptr_VEC(0,0,0);
sofa::type::Vec3		nullptr_SCALE(1,1,1);

sofa::type::Vec3		INPUT_POS(1,0,0);
sofa::type::Quat<SReal>		INPUT_QUAT(0,0,0,1);

sofa::type::Vec3		TRANSLATION(1,2,3);
sofa::type::Vec3		OUTPUT_TRANSLATION_POS(2,2,3);

sofa::type::Vec3		ROTATION(0,0,90);
sofa::type::Vec3		OUTPUT_ROTATION_POS(0,1,0);
sofa::type::Quat<SReal>		OUTPUT_ROTATION_QUAT(0,0,0.7071,0.7071);

sofa::type::Vec3		SCALE(5,10,20);
sofa::type::Vec3		OUTPUT_SCALE_POS(5,0,0);

sofa::type::Vec3		OUTPUT_ROTATION_SCALE_POS(0,5,0);


namespace sofa 
{

using type::Vec3;

template <typename _DataTypes>
class TransformEngine_test : public ::testing::Test, public TransformEngine<_DataTypes>
{
public:
    typedef _DataTypes DataTypes;
	typedef typename DataTypes::VecCoord VecCoord;
	typedef typename DataTypes::Coord Coord;
	typedef typename DataTypes::Real Real;
	typedef sofa::type::Quat<SReal> Quat;


	TransformEngine_test(bool init = true)
	{
		if (init)
			TransformEngine<DataTypes>::init();
		this->f_outputX.cleanDirty();
		this->f_inputX.cleanDirty();
		this->cleanDirty();
	}

	/*****
	 * Helpers
	 */
	VecCoord initInputVecCoord()
	{
		VecCoord testVec;
		testVec.push_back(sofa::testing::createCoord<DataTypes>(INPUT_POS, INPUT_QUAT));
	
		return testVec;
	}

	void setInputTransformation(Vec3 translation, Vec3 rotation, Vec3 scale)
	{
		this->f_inputX.setValue(initInputVecCoord()); 

		this->translation.setValue( translation );
		this->rotation.setValue( rotation );
		this->scale.setValue( scale );
	}

	void testOutput(Vec3 pos, Quat quat = Quat())
	{
		Coord output = this->f_outputX.getValue()[0];
		Coord referenceCoord = sofa::testing::createCoord<DataTypes>(pos, quat);

		const Real diff			= (referenceCoord - output).norm();
		const Real abs_error	= 1e-5;
		if (diff > abs_error) 
			ADD_FAILURE() << "There is a difference between the output:\n" << output << "\nand the expected value:\n" << referenceCoord;
	}

	void testInput(core::objectmodel::BaseData* data)
	{
		data->setDirtyValue();
		ASSERT_TRUE( this->f_outputX.isDirty() );
		this->f_outputX.cleanDirty();
		this->cleanDirty();
	}


};

template <typename _DataTypes>
class TransformEngine_test_uninitialized : public TransformEngine_test < _DataTypes >
{
public:
	TransformEngine_test_uninitialized()
        : TransformEngine_test<_DataTypes>(false)
	{
	}
};

namespace
{

// Define the list of DataTypes to instantiate
using ::testing::Types;
typedef Types<
    defaulttype::Vec1Types,
    defaulttype::Vec2Types,
    defaulttype::Vec3Types,
    defaulttype::Rigid2Types,
    defaulttype::Rigid3Types
> DataTypes; // the types to instantiate.

// Test suite for all the instantiations
TYPED_TEST_SUITE(TransformEngine_test, DataTypes);
TYPED_TEST_SUITE(TransformEngine_test_uninitialized, DataTypes);

// test dirty flag on inputs, uninitialized
TYPED_TEST( TransformEngine_test_uninitialized , uninitialized )
{
	this->testInput(&this->f_inputX);
	this->testInput(&this->translation);
	this->testInput(&this->rotation);
	this->testInput(&this->scale);
}

// test dirty flag on inputs
TYPED_TEST( TransformEngine_test , input )
{
    this->testInput(&this->f_inputX);
	this->testInput(&this->translation);
	this->testInput(&this->rotation);
	this->testInput(&this->scale);
}

// test translation
TYPED_TEST( TransformEngine_test , translation )
{
    this->setInputTransformation(TRANSLATION, nullptr_VEC, nullptr_SCALE);
    this->testOutput(OUTPUT_TRANSLATION_POS);
}

// test rotation
TYPED_TEST( TransformEngine_test , rotation )
{
    this->setInputTransformation(nullptr_VEC, ROTATION, nullptr_SCALE);
    this->testOutput(OUTPUT_ROTATION_POS, OUTPUT_ROTATION_QUAT);
}

// test scale
TYPED_TEST( TransformEngine_test , scale )
{
    this->setInputTransformation(nullptr_VEC, nullptr_VEC, SCALE);
    this->testOutput(OUTPUT_SCALE_POS);
}

// test translation-rotation composite
TYPED_TEST( TransformEngine_test , translationRotation )
{
    this->setInputTransformation(TRANSLATION, ROTATION, nullptr_SCALE);
    this->testOutput(OUTPUT_ROTATION_POS + TRANSLATION, OUTPUT_ROTATION_QUAT);
}

// test translation-scale composite
TYPED_TEST( TransformEngine_test , translationScale )
{
    this->setInputTransformation( TRANSLATION, nullptr_VEC, SCALE );
    this->testOutput(OUTPUT_SCALE_POS + TRANSLATION);
}

// test rotation-scale composite
TYPED_TEST( TransformEngine_test , rotationScale )
{
    this->setInputTransformation( nullptr_VEC, ROTATION, SCALE );
    this->testOutput(OUTPUT_ROTATION_SCALE_POS, OUTPUT_ROTATION_QUAT);
}

// test translation-rotation-scale composite
TYPED_TEST( TransformEngine_test , translationRotationScale )
{
    this->setInputTransformation( TRANSLATION, ROTATION, SCALE );
    this->testOutput(OUTPUT_ROTATION_SCALE_POS + TRANSLATION, OUTPUT_ROTATION_QUAT);
}

/**
 * Rigid3 specific tests of the rotation frame. The inputs of the generic tests above all have an identity
 * orientation, which cannot tell the world frame from the local one: these tests start from a rigid whose
 * orientation is not the identity.
 */
class TransformEngine_Rigid3_test : public TransformEngine_test<defaulttype::Rigid3Types>
{
public:
    static constexpr SReal s = 0.70710678118654752440;

    /// Rotation of 90 degrees around Y, expressed as euler angles in degrees and as a quaternion
    sofa::type::Vec3 rotY90 { 0, 90, 0 };
    sofa::type::Quat<SReal> quatY90 { 0, s, 0, s };

    /// Input rigid: not at the origin, rotated by 90 degrees around Z
    sofa::type::Vec3 inputPos { 1, 0, 0 };
    sofa::type::Quat<SReal> inputQuat { 0, 0, s, s };

    void setInput(const sofa::type::Vec3& pos, const sofa::type::Quat<SReal>& quat)
    {
        VecCoord in;
        in.push_back(Coord(pos, quat));
        this->f_inputX.setValue(in);
    }

    Coord getOutput()
    {
        return this->f_outputX.getValue()[0];
    }

    /// Compare two rotations by their action on the axes: q and -q are the same rotation
    static void expectSameRotation(const Quat& expected, const Quat& actual)
    {
        for (const auto& axis : { Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1) })
        {
            const Vec3 e = expected.rotate(axis);
            const Vec3 a = actual.rotate(axis);
            EXPECT_NEAR(e[0], a[0], 1e-5) << "axis " << axis << " expected " << expected << " actual " << actual;
            EXPECT_NEAR(e[1], a[1], 1e-5) << "axis " << axis << " expected " << expected << " actual " << actual;
            EXPECT_NEAR(e[2], a[2], 1e-5) << "axis " << axis << " expected " << expected << " actual " << actual;
        }
    }

    static void expectSamePosition(const Vec3& expected, const Vec3& actual)
    {
        EXPECT_NEAR(expected[0], actual[0], 1e-5) << "expected " << expected << " actual " << actual;
        EXPECT_NEAR(expected[1], actual[1], 1e-5) << "expected " << expected << " actual " << actual;
        EXPECT_NEAR(expected[2], actual[2], 1e-5) << "expected " << expected << " actual " << actual;
    }
};

// Default behavior, unchanged: the position is rotated around the world origin, the rotation is applied in the world frame
TEST_F(TransformEngine_Rigid3_test, rotationWorldFrameByDefault)
{
    setInput(inputPos, inputQuat);
    this->rotation.setValue(rotY90);

    const Coord out = getOutput();
    // (1,0,0) rotated by 90 degrees around world Y
    expectSamePosition(Vec3(0, 0, -1), out.getCenter());
    // Qy90 * Qz90
    expectSameRotation(Quat(0.5, 0.5, 0.5, 0.5), out.getOrientation());
}

// Local frame: the position does not move and the rotation is composed after the orientation (orientation * q)
TEST_F(TransformEngine_Rigid3_test, rotationLocalFrame)
{
    setInput(inputPos, inputQuat);
    this->rotation.setValue(rotY90);
    this->d_localFrame.setValue(true);

    const Coord out = getOutput();
    expectSamePosition(inputPos, out.getCenter());
    // Qz90 * Qy90
    expectSameRotation(Quat(-0.5, 0.5, 0.5, 0.5), out.getOrientation());

    // The rigid turned around its own Y axis: that axis is unchanged in the world frame
    const Vec3 localY = inputQuat.rotate(Vec3(0, 1, 0));
    expectSamePosition(localY, out.getOrientation().rotate(Vec3(0, 1, 0)));
}

// The local frame also applies to the quaternion Data
TEST_F(TransformEngine_Rigid3_test, quaternionLocalFrame)
{
    setInput(inputPos, inputQuat);
    this->quaternion.setValue(quatY90);
    this->d_localFrame.setValue(true);

    const Coord out = getOutput();
    expectSamePosition(inputPos, out.getCenter());
    expectSameRotation(Quat(-0.5, 0.5, 0.5, 0.5), out.getOrientation());
}

// The local frame only concerns the rotation: translation and scale still apply to the position
TEST_F(TransformEngine_Rigid3_test, localFrameWithTranslationAndScale)
{
    setInput(inputPos, inputQuat);
    this->rotation.setValue(rotY90);
    this->translation.setValue(Vec3(1, 2, 3));
    this->scale.setValue(Vec3(5, 10, 20));
    this->d_localFrame.setValue(true);

    const Coord out = getOutput();
    expectSamePosition(Vec3(5, 0, 0) + Vec3(1, 2, 3), out.getCenter());
    expectSameRotation(Quat(-0.5, 0.5, 0.5, 0.5), out.getOrientation());
}

// The inverse of a local rotation gives the original rigid back
TEST_F(TransformEngine_Rigid3_test, localFrameInverse)
{
    // input: the rigid already rotated locally by the forward test
    setInput(inputPos, Quat(-0.5, 0.5, 0.5, 0.5));
    this->rotation.setValue(rotY90);
    this->d_localFrame.setValue(true);
    this->inverse.setValue(true);

    const Coord out = getOutput();
    expectSamePosition(inputPos, out.getCenter());
    expectSameRotation(inputQuat, out.getOrientation());
}

/**
 * Rigid2 specific tests of the rotation frame: with a rotation around Z, the angle is the same in both frames,
 * only the position differs.
 */
class TransformEngine_Rigid2_test : public TransformEngine_test<defaulttype::Rigid2Types>
{
public:
    static constexpr SReal halfPi = 1.57079632679489661923;

    void setInput(const sofa::type::Vec2& pos, SReal angle)
    {
        VecCoord in;
        in.push_back(Coord(pos, angle));
        this->f_inputX.setValue(in);
    }
};

// Default behavior: the position is rotated around the world origin
TEST_F(TransformEngine_Rigid2_test, rotationWorldFrameByDefault)
{
    setInput(sofa::type::Vec2(1, 0), 0.5);
    this->rotation.setValue(Vec3(0, 0, 90));

    const Coord out = this->f_outputX.getValue()[0];
    EXPECT_NEAR(0, out.getCenter()[0], 1e-5);
    EXPECT_NEAR(1, out.getCenter()[1], 1e-5);
    EXPECT_NEAR(0.5 + halfPi, out.getOrientation(), 1e-5);
}

// Local frame: the position does not move, the angle still changes
TEST_F(TransformEngine_Rigid2_test, rotationLocalFrame)
{
    setInput(sofa::type::Vec2(1, 0), 0.5);
    this->rotation.setValue(Vec3(0, 0, 90));
    this->d_localFrame.setValue(true);

    const Coord out = this->f_outputX.getValue()[0];
    EXPECT_NEAR(1, out.getCenter()[0], 1e-5);
    EXPECT_NEAR(0, out.getCenter()[1], 1e-5);
    EXPECT_NEAR(0.5 + halfPi, out.getOrientation(), 1e-5);
}

}// namespace

}// namespace sofa
