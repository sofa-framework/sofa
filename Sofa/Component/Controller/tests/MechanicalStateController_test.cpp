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
#include <sofa/Modules.h>
#include <sofa/component/controller/MechanicalStateController.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/objectmodel/MouseEvent.h>
#include <sofa/simulation/DefaultAnimationLoop.h>
#include <sofa/testing/BaseSimulationTest.h>

namespace sofa
{

using component::controller::MechanicalStateController;
using defaulttype::Rigid3Types;
using defaulttype::Vec1Types;

/**
 * Controller created in memory which is not zero, as when something else used it before. The integers left there are
 * 1, 2, 3, 1, 2, 3...: read as the state of the mouse, they mean that a button is pressed and that the mouse moved.
 */
template<class DataTypes>
class ControllerInUsedMemory : public MechanicalStateController<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(ControllerInUsedMemory, DataTypes), SOFA_TEMPLATE(MechanicalStateController, DataTypes));

    using Inherit1::d_onlyTranslation;

    /// Shift of this sequence: with 0, 1 and 2, the three buttons are tried
    inline static std::size_t shift = 0;

    static void* operator new(const std::size_t size)
    {
        void* memory = ::operator new(size);
        // volatile, as a compiler can remove what is written in the memory of an object before its construction
        auto* integers = static_cast<volatile int*>(memory);
        for (std::size_t i = 0; i < size / sizeof(int); ++i)
        {
            integers[i] = static_cast<int>(1 + (i + shift) % 3);
        }
        return memory;
    }

    static void operator delete(void* memory) { ::operator delete(memory); }

    /// Must not be defaulted: `new ControllerInUsedMemory()` would then set the memory to zero before the construction
    ControllerInUsedMemory() {}

    /// Never called here. Defined because the specializations of the base class are not exported by its library.
    void onMouseEvent(core::objectmodel::MouseEvent*) override {}
};

struct MechanicalStateController_test : public testing::BaseSimulationTest
{
    /// Run the first time step of a controller which never received a mouse event, and return the controlled state
    template<class DataTypes>
    auto stepWithoutMouseEvent(const typename DataTypes::VecCoord& position, const std::size_t shift,
                               const bool onlyTranslation = false)
    {
        using core::objectmodel::New;
        using State = component::statecontainer::MechanicalObject<DataTypes>;
        using Controller = ControllerInUsedMemory<DataTypes>;

        SceneInstance scene;
        scene.root->addObject(New<simulation::DefaultAnimationLoop>());

        const typename State::SPtr state = New<State>();
        state->resize(position.size());
        state->writePositions().wref() = position;
        scene.root->addObject(state);

        Controller::shift = shift;
        const typename Controller::SPtr controller = New<Controller>();
        controller->f_listening.setValue(true);
        controller->d_onlyTranslation.setValue(onlyTranslation);
        scene.root->addObject(controller);

        scene.initScene();
        scene.simulate(0.01);

        return state;
    }
};

TEST_F(MechanicalStateController_test, rigidBodyDoesNotMoveWithoutMouseEvent)
{
    const Rigid3Types::VecCoord position { Rigid3Types::Coord({1, 2, 3}, type::Quat<SReal>()) };

    for (const bool onlyTranslation : {false, true})
    {
        for (std::size_t shift = 0; shift < 3; ++shift)
        {
            const auto state = this->stepWithoutMouseEvent<Rigid3Types>(position, shift, onlyTranslation);
            EXPECT_EQ(state->readPositions().ref(), position)
                << "onlyTranslation = " << onlyTranslation << ", shift = " << shift;
        }
    }
}

TEST_F(MechanicalStateController_test, restPositionIsZeroWithoutMouseEvent)
{
    const Vec1Types::VecCoord position { Vec1Types::Coord(1), Vec1Types::Coord(1) };
    const Vec1Types::VecCoord zero { Vec1Types::Coord(0), Vec1Types::Coord(0) };

    for (std::size_t shift = 0; shift < 3; ++shift)
    {
        const auto state = this->stepWithoutMouseEvent<Vec1Types>(position, shift);
        EXPECT_EQ(state->readRestPositions().ref(), zero) << "shift = " << shift;
    }
}

TEST_F(MechanicalStateController_test, noMechanicalStateBeforeInit)
{
    const auto controller = core::objectmodel::New<ControllerInUsedMemory<Rigid3Types> >();
    EXPECT_EQ(controller->getMechanicalState(), nullptr);
}

/// The link refers to the state of another node, which is created after the controller
TEST_F(MechanicalStateController_test, linkToTheControlledMechanicalState)
{
    using core::objectmodel::MouseEvent;

    this->loadPlugins({Sofa.Component.Controller, Sofa.Component.StateContainer, Sofa.Component.Mapping.NonLinear});

    SceneInstance scene("xml", R"(
        <Node name="root">
            <DefaultAnimationLoop/>
            <Node name="local">
                <MechanicalObject name="dofs" template="Rigid3"/>
                <MechanicalStateController name="withoutLink" template="Rigid3"/>
                <MechanicalStateController name="withLink" template="Rigid3" mstate="@../other/dofs"
                    onlyTranslation="true" listening="true" handleEventTriggersUpdate="true"/>
            </Node>
            <Node name="other">
                <MechanicalObject name="dofs" template="Rigid3"/>
                <Node name="mapped">
                    <MechanicalObject name="points" template="Vec3" position="1 2 3"/>
                    <RigidMapping input="@../dofs" output="@points"/>
                </Node>
            </Node>
        </Node>)");
    ASSERT_NE(scene.root, nullptr);
    scene.initScene();

    const auto* local = scene.root->getChild("local");
    const auto* other = scene.root->getChild("other");

    const auto* withoutLink = dynamic_cast<MechanicalStateController<Rigid3Types>*>(local->getObject("withoutLink"));
    const auto* withLink = dynamic_cast<MechanicalStateController<Rigid3Types>*>(local->getObject("withLink"));
    ASSERT_NE(withoutLink, nullptr);
    ASSERT_NE(withLink, nullptr);
    EXPECT_EQ(withoutLink->getMechanicalState(), local->getMechanicalState());
    EXPECT_EQ(withLink->getMechanicalState(), other->getMechanicalState());

    // the mouse is dragged by 5 pixels: the linked body and what is mapped on it move, not the body of the context
    MouseEvent press(MouseEvent::LeftPressed, 10, 20);
    MouseEvent drag(MouseEvent::Move, 15, 20);
    scene.root->propagateEvent(core::execparams::defaultInstance(), &press);
    scene.root->propagateEvent(core::execparams::defaultInstance(), &drag);

    EXPECT_EQ(local->getMechanicalState()->getPX(0), 0);
    EXPECT_EQ(other->getMechanicalState()->getPX(0), 5);
    EXPECT_EQ(other->getChild("mapped")->getMechanicalState()->getPX(0), 6);
}

} // namespace sofa
