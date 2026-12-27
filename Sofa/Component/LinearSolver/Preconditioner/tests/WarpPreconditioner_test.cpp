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
#include <sofa/testing/BaseTest.h>

#include <sofa/component/linearsolver/direct/AsyncSparseLDLSolver.h>
#include <sofa/component/linearsolver/direct/SparseLDLSolver.h>
#include <sofa/component/linearsolver/iterative/PreconditionedMatrixFreeSystem.h>
#include <sofa/component/linearsolver/ordering/NaturalOrderingMethod.h>
#include <sofa/component/linearsolver/preconditioner/RotationMatrixSystem.h>
#include <sofa/component/linearsolver/preconditioner/WarpPreconditioner.h>
#include <sofa/component/linearsystem/TypedMatrixLinearSystem.inl>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/ExecParams.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/behavior/BaseRotationFinder.h>
#include <sofa/core/behavior/StateAccessor.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/linearalgebra/FullVector.h>
#include <sofa/linearalgebra/RotationMatrix.h>
#include <sofa/linearalgebra/SparseMatrix.h>
#include <sofa/simulation/DefaultAnimationLoop.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/PropagateEventVisitor.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/simulation/events/AnimateBeginEvent.h>
#include <sofa/type/Quat.h>

#include <cmath>

namespace
{

using namespace sofa;
using namespace sofa::component::linearsolver;

using MatrixType = linearalgebra::CompressedRowSparseMatrix<SReal>;
using VectorType = linearalgebra::FullVector<SReal>;
using RotationMatrixType = linearalgebra::RotationMatrix<SReal>;
using RotationSystem = preconditioner::RotationMatrixSystem<RotationMatrixType, VectorType>;
using Warp = preconditioner::WarpPreconditioner<RotationMatrixType, VectorType>;
using SyncSolver = direct::SparseLDLSolver<MatrixType, VectorType>;
using AsyncSolver = direct::AsyncSparseLDLSolver<MatrixType, VectorType>;
using State = component::statecontainer::MechanicalObject<defaulttype::Vec3Types>;
using State1 = component::statecontainer::MechanicalObject<defaulttype::Vec1Types>;

/// The rotations of the nodes are functions of a "time"
class TestRotationFinder : public core::behavior::BaseRotationFinder, public core::behavior::StateAccessor
{
public:
    SOFA_CLASS2(TestRotationFinder, core::behavior::BaseRotationFinder, core::behavior::StateAccessor);

    State* state { nullptr };
    int time { 0 };

    void setState(State* s)
    {
        state = s;
        l_mechanicalStates.clear();
        l_mechanicalStates.add(s);
    }

    /// The first rotations are not the identity
    type::Mat<3, 3, SReal> getRotation(const sofa::Size node) const
    {
        type::Mat<3, 3, SReal> R;
        const type::Vec3 axis(1, std::sin(node + 1.), std::cos(2. * time + node));
        type::Quat<SReal>(axis.normalized(), 0.4 * (time + 1) + 0.1 * node).toMatrix(R);
        return R;
    }

    void getRotations(linearalgebra::BaseMatrix* m, int offset) override
    {
        for (sofa::Size node = 0; node < state->getSize(); ++node)
        {
            const auto R = getRotation(node);
            for (sofa::Size i = 0; i < 3; ++i)
            {
                for (sofa::Size j = 0; j < 3; ++j)
                {
                    m->set(offset + node * 3 + i, offset + node * 3 + j, R(i, j));
                }
            }
        }
    }
};

/// The matrix is exactly R * K0 * R^T, where K0 is constant and R are the current rotations
class RotatingSystem : public component::linearsystem::TypedMatrixLinearSystem<MatrixType, VectorType>
{
public:
    SOFA_CLASS(RotatingSystem, SOFA_TEMPLATE2(component::linearsystem::TypedMatrixLinearSystem, MatrixType, VectorType));

    TestRotationFinder* rotationFinder { nullptr };
    int nbAssemblies { 0 };

    linearalgebra::FullMatrix<SReal> computeCurrentMatrix()
    {
        const simulation::MappingGraph graph(this->getContext());
        const sofa::Size n = graph.getTotalNbMainDofs();

        linearalgebra::FullMatrix<SReal> R(n, n), RK(n, n), K(n, n);
        R.clear();
        RK.clear();
        K.clear();
        for (sofa::Size i = 0; i < n; ++i)
        {
            R.set(i, i, 1);
        }
        rotationFinder->getRotations(&R, graph.getPositionInGlobalMatrix(rotationFinder->state)[0]);

        const auto K0 = [](const int i, const int j)
        {
            return i == j ? 20. + i % 5 : (std::abs(i - j) <= 5 ? std::sin(i + j + 1. * i * j) : 0.);
        };
        for (sofa::Size i = 0; i < n; ++i)
        {
            for (sofa::Size j = 0; j < n; ++j)
            {
                for (sofa::Size k = 0; k < n; ++k)
                {
                    RK.add(i, j, R.element(i, k) * K0(k, j));
                }
            }
        }
        for (sofa::Size i = 0; i < n; ++i)
        {
            for (sofa::Size j = 0; j < n; ++j)
            {
                for (sofa::Size k = 0; k < n; ++k)
                {
                    K.add(i, j, RK.element(i, k) * R.element(j, k));
                }
            }
        }
        return K;
    }

protected:
    void assembleSystem(const core::MechanicalParams*) override
    {
        ++nbAssemblies;
        const auto K = computeCurrentMatrix();
        this->resizeSystem(K.rowSize());
        this->clearSystem();
        for (sofa::SignedIndex i = 0; i < K.rowSize(); ++i)
        {
            for (sofa::SignedIndex j = 0; j < K.colSize(); ++j)
            {
                if (K.element(i, j) != 0)
                {
                    this->getSystemMatrix()->add(i, j, K.element(i, j));
                }
            }
        }
        this->getSystemMatrix()->compress();
    }
};

struct Config
{
    bool async { false };
    unsigned int assemblingRate { 1 };
};

/// The matrix of the system is always a rotation of the same matrix: the warped factorization must
/// give the exact solution, regardless of when the matrix has been factorized.
class WarpPreconditioner_test : public sofa::testing::BaseTest
{
public:
    simulation::Node::SPtr root;
    State::SPtr state;
    TestRotationFinder::SPtr rotationFinder;
    RotatingSystem::SPtr mainSystem;
    RotationSystem::SPtr rotationSystem;
    Warp::SPtr warp;
    core::behavior::LinearSolver::SPtr solver;

    void createScene(const Config& config, const bool explicitLinks = true, const bool hasUnrelatedSystem = false)
    {
        root = simulation::MainSimulation::getSimulation()->createNewGraph("root");
        root->addObject(core::objectmodel::New<simulation::DefaultAnimationLoop>());

        state = core::objectmodel::New<State>();
        state->resize(4);

        rotationFinder = core::objectmodel::New<TestRotationFinder>();
        rotationFinder->setState(state.get());

        const auto ordering = core::objectmodel::New<ordering::NaturalOrderingMethod>();
        mainSystem = core::objectmodel::New<RotatingSystem>();
        mainSystem->rotationFinder = rotationFinder.get();

        rotationSystem = core::objectmodel::New<RotationSystem>();
        rotationSystem->d_assemblingRate.setValue(config.assemblingRate);

        warp = core::objectmodel::New<Warp>();

        // the preconditioner is before the solver it wraps
        root->addObject(warp);
        root->addObject(rotationSystem);
        root->addObject(rotationFinder);
        root->addObject(ordering);
        if (hasUnrelatedSystem)
        {
            const auto unrelatedSystem = core::objectmodel::New<RotatingSystem>();
            unrelatedSystem->rotationFinder = rotationFinder.get();
            root->addObject(unrelatedSystem);
        }
        root->addObject(mainSystem);

        const auto addSolver = [&](auto newSolver)
        {
            newSolver->l_orderingMethod.set(ordering.get());
            newSolver->l_linearSystem.set(mainSystem.get());
            root->addObject(newSolver);
            solver = newSolver;
        };
        if (config.async)
        {
            addSolver(core::objectmodel::New<AsyncSolver>());
        }
        else
        {
            addSolver(core::objectmodel::New<SyncSolver>());
        }

        if (explicitLinks)
        {
            warp->l_linearSolver.set(solver.get());
            warp->l_linearSystem.set(rotationSystem.get());
            rotationSystem->l_mainAssembledSystem.set(mainSystem.get());
            rotationSystem->l_rotationFinder.set(rotationFinder.get());
        }
    }

    void initScene()
    {
        root->addObject(state);
        simulation::node::initRoot(root.get());
        ASSERT_TRUE(warp->isComponentStateValid());
        ASSERT_TRUE(warp->l_linearSystem.get() == rotationSystem.get());
        ASSERT_TRUE(rotationSystem->isComponentStateValid());
    }

    void doTearDown() override
    {
        if (root)
        {
            simulation::node::unload(root);
        }
    }

    void assemble()
    {
        simulation::AnimateBeginEvent event(0.01);
        simulation::PropagateEventVisitor visitor(core::execparams::defaultInstance(), &event);
        root->execute(visitor);

        core::MechanicalParams mparams;
        rotationSystem->buildSystemMatrix(&mparams);
        // it initializes the vectors
        rotationSystem->setRHS(core::vec_id::write_access::force);
    }

    void checkSolve()
    {
        const auto K = mainSystem->computeCurrentMatrix();
        const auto n = K.rowSize();
        ASSERT_EQ(rotationSystem->getSystemMatrix()->rowSize(), n);
        ASSERT_EQ(rotationSystem->getRHSVector()->size(), n);
        for (sofa::SignedIndex i = 0; i < n; ++i)
        {
            rotationSystem->getRHSVector()->set(i, 1. + i % 4);
        }

        warp->solveSystem();

        for (sofa::SignedIndex i = 0; i < n; ++i)
        {
            SReal Kx = 0;
            for (sofa::SignedIndex j = 0; j < n; ++j)
            {
                Kx += K.element(i, j) * rotationSystem->getSolutionVector()->element(j);
            }
            ASSERT_NEAR(Kx, 1. + i % 4, 1e-9) << "time " << rotationFinder->time << ", row " << i;
        }
    }

    /// Column j of the result is K^-1 * the row j of J, computed with the solver itself
    void checkCompliance()
    {
        const auto K = mainSystem->computeCurrentMatrix();
        const auto n = K.rowSize();

        // some entries are missing
        linearalgebra::SparseMatrix<SReal> J;
        J.resize(2, n);
        J.set(0, 1, 1.);
        J.set(0, n - 1, -2.);
        J.set(1, 3, 1.5);
        J.set(1, 4, 0.5);

        // M = K^-1 * J^T, one row per constraint
        linearalgebra::FullMatrix<SReal> M(2, n), W(2, 2);
        M.clear();
        W.clear();
        ASSERT_TRUE(warp->addJMInvJt(&W, &J, 1));
        ASSERT_TRUE(warp->addMInvJt(&M, &J, 1));

        for (sofa::SignedIndex c = 0; c < 2; ++c)
        {
            for (sofa::SignedIndex i = 0; i < n; ++i)
            {
                SReal KM = 0;
                for (sofa::SignedIndex j = 0; j < n; ++j)
                {
                    KM += K.element(i, j) * M.element(c, j);
                }
                ASSERT_NEAR(KM, J.element(c, i), 1e-9) << "time " << rotationFinder->time << ", constraint " << c << ", dof " << i;
            }
            for (sofa::SignedIndex d = 0; d < 2; ++d)
            {
                SReal expected = 0;
                for (sofa::SignedIndex j = 0; j < n; ++j)
                {
                    expected += M.element(c, j) * J.element(d, j);
                }
                ASSERT_NEAR(W.element(d, c), expected, 1e-9) << "time " << rotationFinder->time;
            }
        }
    }

    void nextTime() { ++rotationFinder->time; }

    void runSteps(const int nbSteps)
    {
        for (int i = 0; i < nbSteps; ++i)
        {
            assemble();
            // the compliance can be computed before or after the first solve
            if (i % 2 == 0)
            {
                checkCompliance();
            }
            checkSolve();
            checkSolve();
            checkCompliance();
            if (HasFatalFailure())
            {
                return;
            }
            nextTime();
        }
    }
};

class WarpPreconditionerConfig_test : public WarpPreconditioner_test, public ::testing::WithParamInterface<Config> {};

TEST_P(WarpPreconditionerConfig_test, solutionIsExact)
{
    createScene(GetParam());
    initScene();
    if (HasFatalFailure()) return;
    runSteps(20);
    if (!GetParam().async)
    {
        EXPECT_EQ(mainSystem->nbAssemblies, (20 + GetParam().assemblingRate - 1) / GetParam().assemblingRate);
    }
}

/// Several matrices can be assembled in a time step, and some of them may never be used
TEST_P(WarpPreconditionerConfig_test, unusedAssemblies)
{
    createScene(GetParam());
    initScene();
    if (HasFatalFailure()) return;
    core::MechanicalParams mparams;
    for (int i = 0; i < 10; ++i)
    {
        assemble();
        nextTime();
        rotationSystem->buildSystemMatrix(&mparams);
        checkSolve();
        nextTime();
        rotationSystem->buildSystemMatrix(&mparams);
        checkSolve();
        nextTime();
    }
}

TEST_P(WarpPreconditionerConfig_test, sizeOfTheSystemChanges)
{
    createScene(GetParam());
    initScene();
    if (HasFatalFailure()) return;
    for (const sofa::Size size : {4, 9, 2, 3, 60})
    {
        state->resize(size);
        runSteps(3);
        if (HasFatalFailure()) return;
    }
}

TEST_P(WarpPreconditionerConfig_test, reset)
{
    createScene(GetParam());
    initScene();
    if (HasFatalFailure()) return;
    runSteps(5);
    simulation::node::reset(root.get());
    rotationFinder->time = 0;
    runSteps(5);
}

/// The rotating mechanical state is not the first one of the system, nor the only one
TEST_P(WarpPreconditionerConfig_test, severalMechanicalStates)
{
    createScene(GetParam());
    for (const auto* name : {"a", "b"})
    {
        const auto other = core::objectmodel::New<State>();
        other->resize(2);
        const auto child = root->createChild(name);
        child->addObject(other);
        if (std::string(name) == "a")
        {
            const auto rotatingState = core::objectmodel::New<State>();
            rotatingState->resize(3);
            child->createChild("rotating")->addObject(rotatingState);
            rotationFinder->setState(rotatingState.get());
        }
    }
    initScene();
    if (HasFatalFailure()) return;
    runSteps(6);
}

/// The size of the system is not a multiple of 3
TEST_P(WarpPreconditionerConfig_test, incompleteBlock)
{
    createScene(GetParam());
    const auto other = core::objectmodel::New<State1>();
    other->resize(2);
    root->createChild("other")->addObject(other);
    initScene();
    if (HasFatalFailure()) return;
    runSteps(6);
}

INSTANTIATE_TEST_SUITE_P(WarpPreconditioner, WarpPreconditionerConfig_test, ::testing::Values(
    Config{false, 1}, Config{false, 3}, Config{true, 1}, Config{true, 3}),
    [](const auto& info)
    {
        return std::string(info.param.async ? "async" : "sync") + std::to_string(info.param.assemblingRate);
    });

/// The links are deduced from the components in the node, whatever their order
TEST_F(WarpPreconditioner_test, defaultLinks)
{
    createScene({false, 3}, false);
    initScene();
    if (HasFatalFailure()) return;
    EXPECT_EQ(warp->l_linearSolver.get(), solver.get());
    EXPECT_EQ(rotationSystem->l_mainAssembledSystem.get(), mainSystem.get());
    runSteps(6);
}

/// The system to warp is the one of the wrapped solver, even if there are others in the node
TEST_F(WarpPreconditioner_test, severalAssembledSystems)
{
    createScene({false, 3}, false, true);
    initScene();
    if (HasFatalFailure()) return;
    EXPECT_EQ(rotationSystem->l_mainAssembledSystem.get(), mainSystem.get());
    runSteps(6);
}

/// If the matrix of the preconditioner cannot be assembled when it is due, it is tried again the next
/// time instead of waiting for assemblingRate steps
TEST_F(WarpPreconditioner_test, assemblyOfThePreconditionerIsDisabledWhenItIsDue)
{
    createScene({false, 1});
    using MatrixFreeSystem = iterative::PreconditionedMatrixFreeSystem<GraphScatteredMatrix, GraphScatteredVector>;
    const auto matrixFreeSystem = core::objectmodel::New<MatrixFreeSystem>();
    matrixFreeSystem->d_assemblingRate.setValue(3);
    root->addObject(matrixFreeSystem);
    initScene();
    if (HasFatalFailure()) return;
    matrixFreeSystem->l_preconditionerSystem.set(mainSystem.get());

    core::MechanicalParams mparams;
    const auto runSteps = [&](const int nbSteps)
    {
        for (int i = 0; i < nbSteps; ++i)
        {
            matrixFreeSystem->buildSystemMatrix(&mparams);
        }
        return mainSystem->nbAssemblies;
    };
    EXPECT_EQ(runSteps(3), 1);
    mainSystem->d_enableAssembly.setValue(false);
    EXPECT_EQ(runSteps(1), 1);
    mainSystem->d_enableAssembly.setValue(true);
    EXPECT_EQ(runSteps(1), 2);
    EXPECT_EQ(runSteps(2), 2);
    EXPECT_EQ(runSteps(1), 3);
}

/// The preconditioner matrix is not assembled at each time step, but it must follow the size of the
/// system
TEST_F(WarpPreconditioner_test, dofsChangeBetweenAssembliesOfThePreconditioner)
{
    createScene({false, 1});
    using MatrixFreeSystem = iterative::PreconditionedMatrixFreeSystem<GraphScatteredMatrix, GraphScatteredVector>;
    const auto matrixFreeSystem = core::objectmodel::New<MatrixFreeSystem>();
    matrixFreeSystem->d_assemblingRate.setValue(100);
    root->addObject(matrixFreeSystem);
    initScene();
    if (HasFatalFailure()) return;
    matrixFreeSystem->l_preconditionerSystem.set(rotationSystem.get());

    core::MechanicalParams mparams;
    for (const sofa::Size size : {4, 4, 20, 20, 3})
    {
        state->resize(size);
        matrixFreeSystem->buildSystemMatrix(&mparams);
        ASSERT_EQ(mainSystem->getRHSVector()->size(), size * 3);
        ASSERT_EQ(rotationSystem->getRHSVector()->size(), size * 3);
        rotationSystem->setRHS(core::vec_id::write_access::force);
        checkSolve();
        if (HasFatalFailure()) return;
    }
    // the size changed twice
    EXPECT_EQ(mainSystem->nbAssemblies, 3);
}

} // namespace
