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
#include <sofa/component/linearsolver/ordering/NaturalOrderingMethod.h>
#include <sofa/component/linearsystem/CompositeLinearSystem.h>
#include <sofa/component/linearsystem/MatrixLinearSystem.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/ExecParams.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/objectmodel/DataCallback.h>
#include <sofa/helper/logging/Message.h>
#include <sofa/helper/logging/MessageDispatcher.h>
#include <sofa/helper/logging/MessageHandler.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/linearalgebra/FullVector.h>
#include <sofa/simulation/DefaultAnimationLoop.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/PropagateEventVisitor.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/simulation/events/AnimateBeginEvent.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <thread>
#include <vector>

namespace
{

using namespace sofa;

using MatrixType = linearalgebra::CompressedRowSparseMatrix<SReal>;
using VectorType = linearalgebra::FullVector<SReal>;
using LinearSystem = component::linearsystem::MatrixLinearSystem<MatrixType, VectorType>;
using NaturalOrdering = component::linearsolver::ordering::NaturalOrderingMethod;

/// Gives access to the state of the solver, and allows to control the duration of the factorization
class ControlledAsyncSolver : public component::linearsolver::direct::AsyncSparseLDLSolver<MatrixType, VectorType>
{
public:
    SOFA_CLASS(ControlledAsyncSolver, SOFA_TEMPLATE2(component::linearsolver::direct::AsyncSparseLDLSolver, MatrixType, VectorType));

    void invert(MatrixType& M) override
    {
        if (m_gate.valid())
        {
            m_gate.wait();
        }
        Inherit1::invert(M);
    }

    /// The next factorizations do not start until the gate is open
    void closeGate()
    {
        m_openGate = std::promise<void>();
        m_gate = m_openGate.get_future().share();
    }

    void openGate() { m_openGate.set_value(); }

    void waitForFactorization() const
    {
        if (m_asyncResult.valid())
        {
            m_asyncResult.wait();
        }
    }

    using Inherit1::d_enableAssembly;
    using Inherit1::d_factorizationInvalidation;
    using Inherit1::d_L_nnz;

private:
    std::promise<void> m_openGate;
    std::shared_future<void> m_gate;
};

/// The system matrix is a multiple of the identity: the solution tells which matrix has been
/// factorized.
class AsyncSparseLDLSolver_test : public sofa::testing::BaseTest
{
public:
    static constexpr sofa::Index defaultSize = 4;

    simulation::Node::SPtr root;
    LinearSystem::SPtr linearSystem;
    ControlledAsyncSolver::SPtr solver;

    void doSetUp() override
    {
        root = simulation::MainSimulation::getSimulation()->createNewGraph("root");
        root->addObject(core::objectmodel::New<simulation::DefaultAnimationLoop>());

        const auto ordering = core::objectmodel::New<NaturalOrdering>();
        root->addObject(ordering);

        linearSystem = core::objectmodel::New<LinearSystem>();
        root->addObject(linearSystem);

        solver = core::objectmodel::New<ControlledAsyncSolver>();
        solver->l_orderingMethod.set(ordering.get());
        solver->l_linearSystem.set(linearSystem.get());
        root->addObject(solver);

        simulation::node::initRoot(root.get());
        ASSERT_TRUE(solver->isComponentStateValid());
    }

    void doTearDown() override
    {
        if (root)
        {
            simulation::node::unload(root);
        }
    }

    /// Same condition as BaseMatrixLinearSystem::buildSystemMatrix
    bool isAssemblyEnabled() const { return linearSystem->d_enableAssembly.getValue(); }

    void beginTimeStep() const
    {
        simulation::AnimateBeginEvent event(0.01);
        simulation::PropagateEventVisitor visitor(core::execparams::defaultInstance(), &event);
        root->execute(visitor);
    }

    /// Write the matrix diagonal * I in the linear system. It invalidates the factorization.
    void assemble(const SReal diagonal, const sofa::Index systemSize = defaultSize) const
    {
        linearSystem->resizeSystem(systemSize);
        auto* A = linearSystem->getSystemMatrix();
        for (sofa::Index i = 0; i < systemSize; ++i)
        {
            A->add(i, i, diagonal);
        }
        A->compress();
    }

    /// Solve the system for a right-hand side of 1, and return the coefficient of the diagonal
    /// matrix which has been used
    SReal solveAndGetDiagonal() const
    {
        auto* b = linearSystem->getRHSVector();
        for (sofa::Index i = 0; i < b->size(); ++i)
        {
            b->set(i, 1);
        }
        solver->solveSystem();
        return 1 / linearSystem->getSolutionVector()->element(0);
    }

    /// Same as solveAndGetDiagonal, but through the computation of J * A^-1 * J^T
    SReal getDiagonalFromCompliance() const
    {
        ControlledAsyncSolver::JMatrixType J;
        J.resize(1, linearSystem->getSystemMatrix()->colSize());
        J.set(0, 0, 1);

        linearalgebra::FullMatrix<SReal> W(1, 1);
        W.clear();
        EXPECT_TRUE(solver->addJMInvJt(&W, &J, 1));
        return 1 / W.element(0, 0);
    }
};

/// The very first solve waits for the factorization
TEST_F(AsyncSparseLDLSolver_test, firstSolveUsesTheCurrentMatrix)
{
    assemble(2);
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);
}

/// The factorization may finish before solveSystem continues after having launched it. The
/// assembly must not remain disabled in this case: the matrix would never be updated again.
TEST_F(AsyncSparseLDLSolver_test, assemblyIsNotDisabledForeverIfTheFactorizationIsFast)
{
    assemble(2);
    solveAndGetDiagonal();
    beginTimeStep();
    ASSERT_TRUE(isAssemblyEnabled());

    // d_factorizationInvalidation is reset by solveSystem just after the factorization is
    // launched: waiting here simulates a factorization faster than the main thread.
    core::objectmodel::DataCallback waitForFactorization;
    waitForFactorization.addInputs({&solver->d_factorizationInvalidation});
    waitForFactorization.addCallback([this]()
    {
        if (!solver->d_factorizationInvalidation.getValue())
        {
            solver->waitForFactorization();
        }
    });

    assemble(4);
    solveAndGetDiagonal();
    beginTimeStep();

    EXPECT_TRUE(isAssemblyEnabled());
}

/// Data are not thread-safe: they must be modified only from the main thread. The messages of a
/// component are counted in a Data: they are also concerned, in particular when the factorization fails.
TEST_F(AsyncSparseLDLSolver_test, noDataNorMessageInAnotherThread)
{
    struct ThreadHandler : helper::logging::MessageHandler
    {
        std::thread::id mainThread { std::this_thread::get_id() };
        std::atomic<int> nbMessages { 0 }, nbMessagesInAnotherThread { 0 };
        std::string getName() const override { return "ThreadHandler"; }
        void doProcess(helper::logging::Message& m) override
        {
            if (m.type() == helper::logging::Message::Error || m.type() == helper::logging::Message::Warning)
            {
                ++nbMessages;
                nbMessagesInAnotherThread += std::this_thread::get_id() != mainThread;
            }
        }
    } handler;
    helper::logging::MessageDispatcher::addHandler(&handler);

    std::atomic<int> nbChanges { 0 }, nbChangesInAnotherThread { 0 };
    core::objectmodel::DataCallback callback;
    callback.addInputs({&solver->d_enableAssembly, &solver->d_L_nnz});
    callback.addCallback([&, mainThread = std::this_thread::get_id()]()
    {
        ++nbChanges;
        nbChangesInAnotherThread += std::this_thread::get_id() != mainThread;
        // the callback is notified again only if the Data are up to date
        solver->d_enableAssembly.getValue();
        solver->d_L_nnz.getValue();
    });

    const auto runStep = [this](const SReal diagonal, const SReal offDiagonal)
    {
        beginTimeStep();
        assemble(diagonal);
        linearSystem->getSystemMatrix()->add(0, 1, offDiagonal);
        linearSystem->getSystemMatrix()->add(1, 0, offDiagonal);
        linearSystem->getSystemMatrix()->compress();
        solveAndGetDiagonal();
        solver->waitForFactorization();
    };
    runStep(2, 0);
    runStep(4, 0);
    EXPECT_EQ(handler.nbMessages.load(), 0);

    EXPECT_MSG_EMIT(Error, Warning);
    runStep(0, 0); // empty rows
    runStep(1, 1); // singular pivot
    beginTimeStep();

    helper::logging::MessageDispatcher::rmHandler(&handler);

    EXPECT_GT(nbChanges.load(), 0);
    EXPECT_EQ(nbChangesInAnotherThread.load(), 0);
    // a warning for each failure, and an error for the singular pivot
    EXPECT_EQ(handler.nbMessages.load(), 3);
    EXPECT_EQ(handler.nbMessagesInAnotherThread.load(), 0);
}

/// The matrix is read by the asynchronous factorization: it must not be assembled meanwhile
TEST_F(AsyncSparseLDLSolver_test, assemblyIsDisabledDuringTheFactorization)
{
    assemble(2);
    solveAndGetDiagonal();
    beginTimeStep();

    solver->closeGate();
    assemble(4);
    solveAndGetDiagonal();
    EXPECT_FALSE(isAssemblyEnabled());

    // the factorization is not finished at the beginning of the time step
    beginTimeStep();
    EXPECT_FALSE(isAssemblyEnabled());

    solver->openGate();
    solver->waitForFactorization();
    beginTimeStep();
    EXPECT_TRUE(isAssemblyEnabled());
}

/// After a reset, the simulation must not depend on a factorization launched before the reset
TEST_F(AsyncSparseLDLSolver_test, resetDuringTheFactorization)
{
    assemble(2);
    solveAndGetDiagonal();
    beginTimeStep();

    solver->closeGate();
    assemble(4);
    solveAndGetDiagonal();

    std::atomic<bool> isGateOpen { false };
    auto opener = std::async(std::launch::async, [this, &isGateOpen]()
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        isGateOpen = true;
        solver->openGate();
    });
    solver->reset();
    // reset waited for the factorization: the matrix is no longer used, it can be assembled
    EXPECT_TRUE(isGateOpen);
    opener.get();
    EXPECT_TRUE(isAssemblyEnabled());

    assemble(8);
    EXPECT_NEAR(solveAndGetDiagonal(), 8, 1e-12);
}

/// Several matrices can be assembled during a time step (Newton iterations): each new system can
/// use the factorization of a previous one
TEST_F(AsyncSparseLDLSolver_test, factorizationIsUpdatedWhenANewMatrixIsAssembled)
{
    beginTimeStep();
    assemble(2);
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);

    assemble(4);
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);
    solver->waitForFactorization();
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);
    ASSERT_TRUE(isAssemblyEnabled());

    assemble(8);
    EXPECT_NEAR(solveAndGetDiagonal(), 4, 1e-12);
}

/// All the solves of a time step (iterations of a preconditioned conjugate gradient, free motion,
/// compliance, constraint correction) must be based on the same factorization
TEST_F(AsyncSparseLDLSolver_test, factorizationDoesNotChangeDuringATimeStep)
{
    beginTimeStep();
    assemble(2);
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);

    beginTimeStep();
    solver->closeGate();
    assemble(4);
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);

    // the factorization finishes in the middle of the time step
    solver->openGate();
    solver->waitForFactorization();
    EXPECT_NEAR(getDiagonalFromCompliance(), 2, 1e-12);
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);

    // it is available from the next time step
    beginTimeStep();
    EXPECT_NEAR(solveAndGetDiagonal(), 4, 1e-12);
    EXPECT_NEAR(getDiagonalFromCompliance(), 4, 1e-12);
}

/// A factorization cannot be used to solve a system of another size (e.g. topological changes)
TEST_F(AsyncSparseLDLSolver_test, sizeOfTheSystemChanges)
{
    for (const sofa::Index size : {4, 8, 2})
    {
        beginTimeStep();
        assemble(size, size);
        EXPECT_NEAR(solveAndGetDiagonal(), size, 1e-12);

        const auto* x = linearSystem->getSolutionVector();
        ASSERT_EQ(x->size(), size);
        for (sofa::Index i = 0; i < size; ++i)
        {
            EXPECT_NEAR(x->element(i), 1. / size, 1e-12) << "size " << size << ", index " << i;
        }
    }
}

/// The compliance can be computed before the first solve
TEST_F(AsyncSparseLDLSolver_test, complianceBeforeTheFirstSolve)
{
    assemble(2);
    EXPECT_NEAR(getDiagonalFromCompliance(), 2, 1e-12);
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);
}

/// invertSystem launches the factorization, which must be used afterwards
TEST_F(AsyncSparseLDLSolver_test, invertSystem)
{
    beginTimeStep();
    assemble(2);
    solver->invertSystem();
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);

    beginTimeStep();
    assemble(4);
    solver->invertSystem();
    EXPECT_NEAR(solveAndGetDiagonal(), 2, 1e-12);
    solver->waitForFactorization();

    beginTimeStep();
    EXPECT_NEAR(solveAndGetDiagonal(), 4, 1e-12);
}

/// The matrix must not be assembled during its factorization, even if it is assembled through a
/// CompositeLinearSystem. The other linear systems of the list are not concerned.
TEST_F(AsyncSparseLDLSolver_test, compositeLinearSystem)
{
    using CompositeSystem = component::linearsystem::CompositeLinearSystem<MatrixType, VectorType>;

    const auto node = root->createChild("composite");
    node->addObject(core::objectmodel::New<component::statecontainer::MechanicalObject<defaulttype::Vec3Types> >());

    const auto ordering = core::objectmodel::New<NaturalOrdering>();
    node->addObject(ordering);

    const auto solverSystem = core::objectmodel::New<LinearSystem>();
    solverSystem->setName("solverSystem");
    node->addObject(solverSystem);

    const auto otherSystem = core::objectmodel::New<LinearSystem>();
    otherSystem->setName("otherSystem");
    node->addObject(otherSystem);

    const auto compositeSystem = core::objectmodel::New<CompositeSystem>();
    node->addObject(compositeSystem);
    ASSERT_TRUE(compositeSystem->findLink("linearSystems")->read("@solverSystem @otherSystem"));
    ASSERT_TRUE(compositeSystem->findLink("solverLinearSystem")->read("@solverSystem"));

    const auto asyncSolver = core::objectmodel::New<ControlledAsyncSolver>();
    asyncSolver->l_orderingMethod.set(ordering.get());
    asyncSolver->l_linearSystem.set(compositeSystem.get());
    node->addObject(asyncSolver);

    simulation::node::initRoot(root.get());
    ASSERT_TRUE(asyncSolver->isComponentStateValid());

    core::MechanicalParams mparams;
    const auto assembleAndCount = [&]()
    {
        solverSystem->d_matrixChanged.setValue(false);
        otherSystem->d_matrixChanged.setValue(false);
        compositeSystem->buildSystemMatrix(&mparams);
        return std::make_pair(solverSystem->d_matrixChanged.getValue(), otherSystem->d_matrixChanged.getValue());
    };

    // there is no force field nor mass in the scene: make the matrix invertible
    const auto fillMatrix = [&]()
    {
        auto* A = solverSystem->getSystemMatrix();
        for (sofa::Index i = 0; i < A->rowSize(); ++i)
        {
            A->add(i, i, 1);
        }
        A->compress();
    };

    EXPECT_EQ(assembleAndCount(), std::make_pair(true, true));
    fillMatrix();
    asyncSolver->solveSystem();

    EXPECT_EQ(assembleAndCount(), std::make_pair(true, true));
    fillMatrix();
    asyncSolver->closeGate();
    asyncSolver->solveSystem();

    // the factorization is in progress
    EXPECT_EQ(assembleAndCount(), std::make_pair(false, true));

    asyncSolver->openGate();
    asyncSolver->waitForFactorization();
    beginTimeStep();
    EXPECT_EQ(assembleAndCount(), std::make_pair(true, true));
}

/// The degrees of freedom change while the matrix is factorized, i.e. while its assembly is disabled.
/// The parameter tells if the matrix is assembled through a CompositeLinearSystem.
class AsyncSparseLDLSolverDofChange_test : public AsyncSparseLDLSolver_test, public ::testing::WithParamInterface<bool>
{
public:
    using State = component::statecontainer::MechanicalObject<defaulttype::Vec3Types>;

    simulation::Node::SPtr node;
    State::SPtr state;

    void doSetUp() override
    {
        AsyncSparseLDLSolver_test::doSetUp();

        node = root->createChild("dofs");
        state = core::objectmodel::New<State>();
        node->addObject(state);

        const auto ordering = core::objectmodel::New<NaturalOrdering>();
        node->addObject(ordering);

        linearSystem = core::objectmodel::New<LinearSystem>();
        linearSystem->setName("solverSystem");
        node->addObject(linearSystem);

        assembledSystem = linearSystem;
        if (GetParam())
        {
            const auto compositeSystem = core::objectmodel::New<component::linearsystem::CompositeLinearSystem<MatrixType, VectorType> >();
            node->addObject(compositeSystem);
            ASSERT_TRUE(compositeSystem->findLink("solverLinearSystem")->read("@solverSystem"));
            assembledSystem = compositeSystem;
        }

        solver = core::objectmodel::New<ControlledAsyncSolver>();
        solver->l_orderingMethod.set(ordering.get());
        solver->l_linearSystem.set(assembledSystem.get());
        node->addObject(solver);

        simulation::node::initRoot(root.get());
        ASSERT_TRUE(solver->isComponentStateValid());
    }

    /// Assemble the matrix diagonal * I, and solve the system for a right-hand side of 1
    void solveTimeStep(const SReal diagonal, const sofa::Size expectedSize)
    {
        beginTimeStep();

        core::MechanicalParams mparams;
        assembledSystem->buildSystemMatrix(&mparams);

        // The size must be checked first: a wrong size leads to memory corruptions in setRHS
        ASSERT_EQ(linearSystem->getSystemMatrix()->rowSize(), expectedSize);
        ASSERT_EQ(linearSystem->getRHSVector()->size(), expectedSize);
        ASSERT_EQ(linearSystem->getSolutionVector()->size(), expectedSize);

        // there is no force field nor mass in the scene: make the matrix invertible
        if (isMatrixAssembled())
        {
            auto* A = linearSystem->getSystemMatrix();
            for (sofa::Size i = 0; i < expectedSize; ++i)
            {
                A->add(i, i, diagonal);
            }
            A->compress();
        }

        assembledSystem->setRHS(core::vec_id::write_access::force);
        solveAndGetDiagonal();
    }

    /// Launch a factorization which does not finish, change the DOFs, and solve the new system
    void changeDofsDuringTheFactorization(const std::function<void()>& changeDofs, const sofa::Size newSize)
    {
        state->resize(2);
        solveTimeStep(2, 6);
        solver->closeGate();
        solveTimeStep(4, 6);
        ASSERT_FALSE(assembledSystem->d_enableAssembly.getValue());

        changeDofs();

        const auto opener = std::async(std::launch::async, [this]()
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            solver->openGate();
        });
        solveTimeStep(8, newSize);
        if (HasFatalFailure())
        {
            return;
        }

        const auto* x = linearSystem->getSolutionVector();
        for (sofa::Size i = 0; i < newSize; ++i)
        {
            EXPECT_NEAR(x->element(i), 1. / 8, 1e-12) << "index " << i;
        }
    }

private:
    component::linearsystem::TypedMatrixLinearSystem<MatrixType, VectorType>::SPtr assembledSystem;

    bool isMatrixAssembled() const { return solver->d_factorizationInvalidation.getValue(); }
};

TEST_P(AsyncSparseLDLSolverDofChange_test, addDofs)
{
    changeDofsDuringTheFactorization([this]() { state->resize(100); }, 300);
}

TEST_P(AsyncSparseLDLSolverDofChange_test, removeDofs)
{
    changeDofsDuringTheFactorization([this]() { state->resize(1); }, 3);
}

TEST_P(AsyncSparseLDLSolverDofChange_test, addMechanicalState)
{
    changeDofsDuringTheFactorization([this]()
    {
        const auto otherState = core::objectmodel::New<State>();
        node->createChild("other")->addObject(otherState);
        otherState->resize(3);
    }, 15);
}

/// The number of DOFs is the same, but the previous factorization has nothing to do with them,
/// whether the new factorization is finished or not
TEST_P(AsyncSparseLDLSolverDofChange_test, replaceMechanicalState)
{
    changeDofsDuringTheFactorization([this]()
    {
        const auto otherState = core::objectmodel::New<State>();
        node->createChild("other")->addObject(otherState);
        otherState->resize(1);
        state->resize(1);
    }, 6);
    if (HasFatalFailure()) return;

    // the assembly is enabled
    beginTimeStep();
    ASSERT_TRUE(solver->d_enableAssembly.getValue());
    node->removeChild(node->getChild("other"));
    state->resize(2);
    solveTimeStep(16, 6);
    EXPECT_NEAR(linearSystem->getSolutionVector()->element(0), 1. / 16, 1e-12);
}

/// The matrix is still not assembled during its factorization if the DOFs do not change
TEST_P(AsyncSparseLDLSolverDofChange_test, sameDofs)
{
    state->resize(2);
    solveTimeStep(2, 6);
    solver->closeGate();
    solveTimeStep(4, 6);
    solveTimeStep(8, 6);
    EXPECT_NEAR(linearSystem->getSolutionVector()->element(0), 1. / 2, 1e-12);
    solver->openGate();
}

INSTANTIATE_TEST_SUITE_P(LinearSystem, AsyncSparseLDLSolverDofChange_test, ::testing::Bool(),
    [](const auto& info) { return info.param ? "composite" : "single"; });

} // namespace
