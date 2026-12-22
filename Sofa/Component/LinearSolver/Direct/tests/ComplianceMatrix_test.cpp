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

#include <sofa/component/linearsolver/direct/SparseLDLSolver.h>
#include <sofa/component/linearsolver/direct/AsyncSparseLDLSolver.h>
#include <sofa/component/linearsolver/direct/EigenSimplicialLDLT.h>
#include <sofa/component/linearsolver/direct/EigenSolverFactory.h>
#include <sofa/component/linearsolver/ordering/NaturalOrderingMethod.h>
#include <sofa/component/linearsystem/MatrixLinearSystem.h>
#include <sofa/component/statecontainer/MechanicalObject.h>

#include <sofa/core/ConstraintParams.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/linearalgebra/BaseMatrix.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/linearalgebra/FullVector.h>
#include <sofa/simulation/DefaultAnimationLoop.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/simulation/task/MainTaskSchedulerFactory.h>
#include <sofa/simulation/task/TaskScheduler.h>

#include <Eigen/Dense>

/**
 * Checks the product J * A^{-1} * J^T (buildComplianceMatrix, addJMInvJt) computed
 * by the direct linear solvers, against a dense reference.
 *
 * The test problem is shared by all the solvers:
 * - A is a 9x9 SPD matrix. Its 9 DOFs are split over two MechanicalObject ranges:
 *   a Vec3 object with 2 nodes (columns 0-5), and a Vec1 object with 3 nodes
 *   (columns 6-8). A couples the two ranges.
 * - J has 5 rows. Some rows touch a single object, others both. Row 2 is empty:
 *   it must remain empty in the result, and must not be regularized.
 *
 * J is always written through the BaseMatrix interface, so that the tests do not
 * depend on the concrete type of the constraint matrix used by the solvers.
 */
namespace
{

using namespace sofa;

using MatrixType = linearalgebra::CompressedRowSparseMatrix<SReal>;
using VectorType = linearalgebra::FullVector<SReal>;
using LinearSystem = component::linearsystem::MatrixLinearSystem<MatrixType, VectorType>;
using NaturalOrdering = component::linearsolver::ordering::NaturalOrderingMethod;
using MechanicalObject3 = component::statecontainer::MechanicalObject<defaulttype::Vec3Types>;
using MechanicalObject1 = component::statecontainer::MechanicalObject<defaulttype::Vec1Types>;
using DenseMatrix = Eigen::Matrix<SReal, Eigen::Dynamic, Eigen::Dynamic>;

/// Description of the problem shared by all the tests
struct Problem
{
    static constexpr sofa::Size nbNodes3 = 2; ///< number of nodes in the Vec3 object
    static constexpr sofa::Size nbNodes1 = 3; ///< number of nodes in the Vec1 object
    static constexpr sofa::Size offset1 = 3 * nbNodes3; ///< first column of the Vec1 object
    static constexpr sofa::Size n = offset1 + nbNodes1;
    static constexpr sofa::Size m = 5;
    static constexpr sofa::Index emptyRow = 2;

    struct Entry3 { sofa::Index row; sofa::Index node; type::Vec3 value; };
    struct Entry1 { sofa::Index row; sofa::Index node; SReal value; };

    /// Constraint entries on the Vec3 object. Only non-zero components are
    /// meaningful, but MechanicalObject writes the full Deriv.
    static inline const std::vector<Entry3> entries3 {
        {0, 0, {1.0, 0.5, 0.0}},
        {3, 1, {0.0, -1.0, 0.25}},
        {4, 0, {0.0, 0.0, 1.0}},
    };

    /// Constraint entries on the Vec1 object
    static inline const std::vector<Entry1> entries1 {
        {1, 2, 2.0},
        {3, 0, 1.5},
        {4, 1, -0.5},
    };

    static DenseMatrix denseA()
    {
        DenseMatrix A = DenseMatrix::Zero(n, n);
        for (sofa::Index i = 0; i < n; ++i)
        {
            A(i, i) = 4.0 + 0.1 * i;
            if (i > 0)
            {
                A(i, i - 1) = A(i - 1, i) = -1.0;
            }
        }
        // coupling between the two object ranges
        A(1, 7) = A(7, 1) = 0.3;
        A(4, 8) = A(8, 4) = -0.2;
        return A;
    }

    static DenseMatrix denseJ()
    {
        DenseMatrix J = DenseMatrix::Zero(m, n);
        for (const auto& [row, node, value] : entries3)
        {
            for (sofa::Index k = 0; k < 3; ++k)
            {
                J(row, 3 * node + k) += value[k];
            }
        }
        for (const auto& [row, node, value] : entries1)
        {
            J(row, offset1 + node) += value;
        }
        return J;
    }

    /// Write the non-zero values of the dense J into any matrix, through the
    /// BaseMatrix interface only
    static void writeJ(linearalgebra::BaseMatrix& J)
    {
        const DenseMatrix Jd = denseJ();
        J.resize(m, n);
        for (sofa::Index i = 0; i < m; ++i)
        {
            for (sofa::Index j = 0; j < n; ++j)
            {
                if (Jd(i, j) != 0)
                {
                    J.add(i, j, Jd(i, j));
                }
            }
        }
        J.compress();
    }
};

constexpr SReal fact = 0.75;
constexpr SReal tolerance = 1e-10;

void initTaskScheduler()
{
    auto* taskScheduler = simulation::MainTaskSchedulerFactory::createInRegistry();
    ASSERT_NE(taskScheduler, nullptr);
    if (taskScheduler->getThreadCount() < 1)
    {
        taskScheduler->init(std::max(2u, simulation::TaskScheduler::GetHardwareThreadsCount()));
    }
}

/// Solver traits ////////////////////////////////////////////////////////////

template<class TSolver, bool TParallel>
struct SolverTraits
{
    using Solver = TSolver;
    static constexpr bool parallel = TParallel;
    static void registerFactories() {}
};

using SparseLDL = component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
using AsyncSparseLDL = component::linearsolver::direct::AsyncSparseLDLSolver<MatrixType, VectorType>;
/// A CRS-based direct solver which does not override addJMInvJtLocal: it uses
/// the generic implementation of MatrixLinearSolver
using EigenLDLT = component::linearsolver::direct::EigenSimplicialLDLT<SReal>;

template<bool TParallel>
struct EigenLDLTTraits : SolverTraits<EigenLDLT, TParallel>
{
    static void registerFactories()
    {
        // the factories are populated when the module is initialized, which does not
        // happen here since the test links the library directly
        component::linearsolver::direct::MainSimplicialLDLTFactory::registerSolver<
            Eigen::NaturalOrdering<int>, SReal>("Natural");
    }
};

struct SparseLDLSequentialTraits : SolverTraits<SparseLDL, false> {};
struct SparseLDLParallelTraits : SolverTraits<SparseLDL, true> {};
struct AsyncSparseLDLTraits : SolverTraits<AsyncSparseLDL, false> {};
struct EigenLDLTSequentialTraits : EigenLDLTTraits<false> {};
struct EigenLDLTParallelTraits : EigenLDLTTraits<true> {};

/// Fixture //////////////////////////////////////////////////////////////////

template<class Traits>
class ComplianceMatrix_test : public sofa::testing::BaseTest
{
public:
    using Solver = typename Traits::Solver;

    simulation::Node::SPtr root;
    typename LinearSystem::SPtr linearSystem;
    typename Solver::SPtr solver;
    MechanicalObject3::SPtr mstate3;
    MechanicalObject1::SPtr mstate1;

    DenseMatrix Adense;
    DenseMatrix Jdense;

    void doSetUp() override
    {
        Traits::registerFactories();
        if constexpr (Traits::parallel)
        {
            initTaskScheduler();
        }

        Adense = Problem::denseA();
        Jdense = Problem::denseJ();

        root = simulation::MainSimulation::getSimulation()->createNewGraph("root");
        root->addObject(core::objectmodel::New<simulation::DefaultAnimationLoop>());

        const auto ordering = core::objectmodel::New<NaturalOrdering>();
        root->addObject(ordering);

        linearSystem = core::objectmodel::New<LinearSystem>();
        root->addObject(linearSystem);

        solver = core::objectmodel::New<Solver>();
        solver->l_orderingMethod.set(ordering.get());
        solver->l_linearSystem.set(linearSystem.get());
        solver->d_parallelInverseProduct.setValue(Traits::parallel);
        root->addObject(solver);

        // Two mechanical states, in two child nodes (one state per node). The
        // constraint Jacobian visitor visits them in this order, so the Vec3
        // object owns the columns [0, 6) and the Vec1 object the columns [6, 9).
        const auto node3 = root->createChild("vec3");
        mstate3 = core::objectmodel::New<MechanicalObject3>();
        node3->addObject(mstate3);

        const auto node1 = root->createChild("vec1");
        mstate1 = core::objectmodel::New<MechanicalObject1>();
        node1->addObject(mstate1);

        simulation::node::initRoot(root.get());
        ASSERT_TRUE(solver->isComponentStateValid());

        mstate3->resize(Problem::nbNodes3);
        mstate1->resize(Problem::nbNodes1);

        writeConstraintJacobian();
        assembleAndFactorize();
    }

    void doTearDown() override
    {
        if (root)
        {
            simulation::node::unload(root);
        }
    }

    /// Fill the constraint Jacobians of both mechanical states
    void writeConstraintJacobian()
    {
        {
            auto c = helper::getWriteOnlyAccessor(*mstate3->write(core::vec_id::write_access::constraintJacobian));
            c->clear();
            for (const auto& [row, node, value] : Problem::entries3)
            {
                c->writeLine(row).addCol(node, value);
            }
        }
        {
            auto c = helper::getWriteOnlyAccessor(*mstate1->write(core::vec_id::write_access::constraintJacobian));
            c->clear();
            for (const auto& [row, node, value] : Problem::entries1)
            {
                c->writeLine(row).addCol(node, defaulttype::Vec1Types::Deriv(value));
            }
        }
    }

    /// Write A into the linear system, and factorize it
    void assembleAndFactorize()
    {
        linearSystem->resizeSystem(Problem::n); // also invalidates the factorization
        MatrixType* A = linearSystem->getSystemMatrix();
        ASSERT_NE(A, nullptr);
        for (sofa::Index i = 0; i < Problem::n; ++i)
        {
            for (sofa::Index j = 0; j < Problem::n; ++j)
            {
                if (Adense(i, j) != 0)
                {
                    A->add(i, j, Adense(i, j));
                }
            }
        }
        A->compress();

        // solveSystem goes through the factorization in all the solvers, including
        // the asynchronous one (for which invertSystem would not make the
        // factorization available to the main thread)
        linearSystem->getRHSVector()->clear();
        solver->solveSystem();
    }

    /// W = fact * J * A^{-1} * J^T
    DenseMatrix expectedCompliance() const
    {
        return fact * Jdense * Adense.inverse() * Jdense.transpose();
    }

    static void expectNear(const linearalgebra::BaseMatrix& actual, const DenseMatrix& expected, const std::string& what)
    {
        ASSERT_EQ(actual.rowSize(), static_cast<linearalgebra::BaseMatrix::Index>(expected.rows()));
        ASSERT_EQ(actual.colSize(), static_cast<linearalgebra::BaseMatrix::Index>(expected.cols()));
        for (Eigen::Index i = 0; i < expected.rows(); ++i)
        {
            for (Eigen::Index j = 0; j < expected.cols(); ++j)
            {
                EXPECT_NEAR(actual.element(i, j), expected(i, j), tolerance)
                    << what << " mismatch at (" << i << "," << j << ")";
            }
        }
    }
};

using SolverTypes = ::testing::Types<
    SparseLDLSequentialTraits,
    SparseLDLParallelTraits,
    AsyncSparseLDLTraits,
    EigenLDLTSequentialTraits,
    EigenLDLTParallelTraits
>;

class SolverTypeNames
{
public:
    template<class T>
    static std::string GetName(int)
    {
        if constexpr (std::is_same_v<T, SparseLDLSequentialTraits>) return "SparseLDL";
        if constexpr (std::is_same_v<T, SparseLDLParallelTraits>) return "SparseLDLParallel";
        if constexpr (std::is_same_v<T, AsyncSparseLDLTraits>) return "AsyncSparseLDL";
        if constexpr (std::is_same_v<T, EigenLDLTSequentialTraits>) return "GenericEigenLDLT";
        if constexpr (std::is_same_v<T, EigenLDLTParallelTraits>) return "GenericEigenLDLTParallel";
        return "Unknown";
    }
};

TYPED_TEST_SUITE(ComplianceMatrix_test, SolverTypes, SolverTypeNames);

/// The reference itself: row 2 of J is empty
TYPED_TEST(ComplianceMatrix_test, problemHasAnEmptyRow)
{
    EXPECT_EQ(this->Jdense.row(Problem::emptyRow).norm(), 0);
    for (sofa::Index i = 0; i < Problem::m; ++i)
    {
        if (i != Problem::emptyRow)
        {
            EXPECT_GT(this->Jdense.row(i).norm(), 0) << "row " << i;
        }
    }
}

/// addJMInvJt with a J provided by the caller
TYPED_TEST(ComplianceMatrix_test, addJMInvJt)
{
    typename TestFixture::Solver::JMatrixType J;
    Problem::writeJ(J);

    linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(this->solver->addJMInvJt(&W, &J, fact));

    this->expectNear(W, this->expectedCompliance(), "J*A^-1*J^T");
}

/// addJMInvJt adds to the result: it does not overwrite it
TYPED_TEST(ComplianceMatrix_test, addJMInvJtAccumulates)
{
    typename TestFixture::Solver::JMatrixType J;
    Problem::writeJ(J);

    linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();
    DenseMatrix initial = DenseMatrix::Zero(Problem::m, Problem::m);
    for (sofa::Index i = 0; i < Problem::m; ++i)
    {
        for (sofa::Index j = 0; j < Problem::m; ++j)
        {
            initial(i, j) = 0.01 * (1 + i + 2 * j);
            W.set(i, j, initial(i, j));
        }
    }

    ASSERT_TRUE(this->solver->addJMInvJt(&W, &J, fact));

    this->expectNear(W, initial + this->expectedCompliance(), "W0 + J*A^-1*J^T");
}

/// J of another type than the solver's: the solver must convert it
TYPED_TEST(ComplianceMatrix_test, addJMInvJtFromFullMatrix)
{
    linearalgebra::FullMatrix<SReal> J;
    Problem::writeJ(J);

    linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(this->solver->addJMInvJt(&W, &J, fact));

    this->expectNear(W, this->expectedCompliance(), "J*A^-1*J^T");
}

/// J in a map-based sparse matrix: the solver must convert it
TYPED_TEST(ComplianceMatrix_test, addJMInvJtFromSparseMatrix)
{
    linearalgebra::SparseMatrix<SReal> J;
    Problem::writeJ(J);

    linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(this->solver->addJMInvJt(&W, &J, fact));

    this->expectNear(W, this->expectedCompliance(), "J*A^-1*J^T");
}

/// J is built from the constraint Jacobians stored in the mechanical states
TYPED_TEST(ComplianceMatrix_test, buildComplianceMatrix)
{
    const core::ConstraintParams cparams;

    linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(this->solver->buildComplianceMatrix(&cparams, &W, fact, 0));

    this->expectNear(W, this->expectedCompliance(), "J*A^-1*J^T");
}

/// The regularization term is added on the diagonal of the non-empty rows only
TYPED_TEST(ComplianceMatrix_test, buildComplianceMatrixRegularization)
{
    const core::ConstraintParams cparams;
    constexpr SReal regularization = 0.125;

    linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(this->solver->buildComplianceMatrix(&cparams, &W, fact, regularization));

    DenseMatrix expected = this->expectedCompliance();
    for (sofa::Index i = 0; i < Problem::m; ++i)
    {
        if (i != Problem::emptyRow)
        {
            expected(i, i) += regularization;
        }
    }
    this->expectNear(W, expected, "J*A^-1*J^T + reg*I");

    EXPECT_EQ(W.element(Problem::emptyRow, Problem::emptyRow), 0)
        << "the empty constraint row must not be regularized";
}

/// buildComplianceMatrix after the constraint Jacobian changed: the solver must
/// not reuse the previous J
TYPED_TEST(ComplianceMatrix_test, buildComplianceMatrixTwice)
{
    const core::ConstraintParams cparams;

    {
        linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
        W.clear();
        ASSERT_TRUE(this->solver->buildComplianceMatrix(&cparams, &W, fact, 0));
    }

    // keep only the constraints on the Vec1 object
    {
        auto c = helper::getWriteOnlyAccessor(*this->mstate3->write(core::vec_id::write_access::constraintJacobian));
        c->clear();
    }
    this->Jdense.leftCols(Problem::offset1).setZero();

    linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();
    ASSERT_TRUE(this->solver->buildComplianceMatrix(&cparams, &W, fact, 0));

    this->expectNear(W, this->expectedCompliance(), "J*A^-1*J^T");
}

} // namespace
