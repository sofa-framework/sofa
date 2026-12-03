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

#include <SofaCHOLMOD/EigenCholmodSupernodalLLT.h>
#include <SofaCHOLMOD/CholmodSolverProxy.h>
#include <SofaCHOLMOD/init.h>
#include <sofa/component/linearsolver/ordering/NaturalOrderingMethod.h>
#include <sofa/component/linearsystem/MatrixLinearSystem.h>
#include <sofa/component/statecontainer/MechanicalObject.h>

#include <sofa/core/ConstraintParams.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/simulation/DefaultAnimationLoop.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>

#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sofa/linearalgebra/FullVector.h>
#include <sofa/linearalgebra/SparseMatrix.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/type/Mat.h>

#include <Eigen/Dense>

namespace sofacholmod
{

using sofa::core::objectmodel::New;
using NaturalOrdering = sofa::component::linearsolver::ordering::NaturalOrderingMethod;

namespace
{
/// Instantiate a CHOLMOD solver with a NaturalOrderingMethod and init() it.
/// sofacholmod::init() populates the internal solver factory (idempotent).
template<class Solver>
typename Solver::SPtr makeSolver(NaturalOrdering::SPtr& orderingOut)
{
    sofacholmod::init();
    auto solver = New<Solver>();
    orderingOut = New<NaturalOrdering>();
    solver->l_orderingMethod.set(orderingOut.get());
    solver->init();
    return solver;
}
}

/// The factory must produce a CholmodSolverProxy (not the generic wrapper),
/// otherwise the optimized addJMInvJtLocal path is silently bypassed and the
/// solver falls back to a slow full-solve-per-constraint-row implementation.
TEST(EigenCholmodSupernodalLLT, FactoryRegistersCholmodProxy)
{
    sofacholmod::init();

    ASSERT_TRUE(MainCholmodSupernodalLLTFactory::hasSolver<SReal>("Natural"));

    auto* proxy = MainCholmodSupernodalLLTFactory::getSolver<SReal>("Natural");
    ASSERT_NE(proxy, nullptr);
    EXPECT_NE(dynamic_cast<CholmodSolverProxy*>(proxy), nullptr)
        << "the CHOLMOD factory must produce a CholmodSolverProxy";
    delete proxy;
}

/// Solve a SPD tridiagonal system and check the residual A*x == b.
TEST(EigenCholmodSupernodalLLT, SolveSPDScalar)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = EigenCholmodSupernodalLLT<SReal>;

    NaturalOrdering::SPtr ordering;
    const Solver::SPtr solver = makeSolver<Solver>(ordering);

    constexpr int n = 6;
    MatrixType A(n, n);
    for (int i = 0; i < n; ++i)
    {
        A.add(i, i, 2.0 + 0.1 * i); // SPD, diagonally dominant
        if (i > 0)
        {
            A.add(i, i - 1, -1.0);
            A.add(i - 1, i, -1.0);
        }
    }
    A.compress();

    VectorType b(n), x(n);
    for (int i = 0; i < n; ++i)
    {
        b[i] = static_cast<SReal>(i + 1);
    }

    solver->invert(A);
    solver->solve(A, x, b);

    for (int i = 0; i < n; ++i)
    {
        SReal Ax = 0;
        for (int j = 0; j < n; ++j)
        {
            Ax += A(i, j) * x[j];
        }
        EXPECT_NEAR(Ax, b[i], 1e-9) << "residual mismatch at row " << i;
    }
}

/// Same, using the Mat3x3 block template.
TEST(EigenCholmodSupernodalLLT, SolveSPDBlock3x3)
{
    using Block = sofa::type::Mat<3, 3, SReal>;
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<Block>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = EigenCholmodSupernodalLLT<Block>;

    NaturalOrdering::SPtr ordering;
    const Solver::SPtr solver = makeSolver<Solver>(ordering);

    // Two SPD diagonal blocks.
    constexpr int n = 6;
    MatrixType A(n, n);
    Block B0; B0.identity();
    Block B1; B1.clear(); B1[0][0] = 2.0; B1[1][1] = 4.0; B1[2][2] = 8.0;
    A.add(0, 0, B0);
    A.add(3, 3, B1);
    A.compress();

    VectorType b(n), x(n);
    b[0] = 1.0; b[1] = 2.0; b[2] = 3.0;
    b[3] = 4.0; b[4] = 8.0; b[5] = 16.0;

    solver->invert(A);
    solver->solve(A, x, b);

    const SReal expected[n] = {1.0, 2.0, 3.0, 2.0, 2.0, 2.0};
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(x[i], expected[i], 1e-9) << "at index " << i;
    }
}

/// Verify the CHOLMOD-specific addJMInvJtLocal against a dense reference
/// W = fact * J * A^{-1} * J^T. This exercises the CholmodSolverProxy path
/// (forward-solve via cholmod_solve2 + the dsyrk symmetric product).
TEST(EigenCholmodSupernodalLLT, AddJMInvJtMatchesDenseReference)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using Solver = EigenCholmodSupernodalLLT<SReal>;

    NaturalOrdering::SPtr ordering;
    const Solver::SPtr solver = makeSolver<Solver>(ordering);

    constexpr int n = 6;
    MatrixType A(n, n);
    Eigen::MatrixXd Adense = Eigen::MatrixXd::Zero(n, n);
    const auto addA = [&](int i, int j, double v) { A.add(i, j, v); Adense(i, j) += v; };
    for (int i = 0; i < n; ++i)
    {
        addA(i, i, 2.0 + 0.1 * i);
        if (i > 0)
        {
            addA(i, i - 1, -1.0);
            addA(i - 1, i, -1.0);
        }
    }
    A.compress();

    solver->invert(A);
    // A directly-instantiated solver is not necessarily left in the Valid state
    // by init(); addJMInvJtLocal early-returns unless the component is valid.
    solver->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);

    // Constraint Jacobian J (m x n), sparse. It is written through the BaseMatrix
    // interface only, so that the test does not depend on the concrete JMatrixType.
    constexpr int m = 3;
    Solver::JMatrixType J;
    sofa::linearalgebra::BaseMatrix& Jbase = J;
    Jbase.resize(m, n);
    Eigen::MatrixXd Jdense = Eigen::MatrixXd::Zero(m, n);
    const auto setJ = [&](int i, int j, double v) { Jbase.add(i, j, v); Jdense(i, j) += v; };
    setJ(0, 0, 1.0); setJ(0, 2, -0.5);
    setJ(1, 1, 2.0); setJ(1, 4, 1.0);
    setJ(2, 3, 1.0); setJ(2, 5, -1.0);
    Jbase.compress();

    const SReal fact = 0.75;

    sofa::linearalgebra::FullMatrix<SReal> W;
    W.resize(m, m);

    const bool ok = solver->addJMInvJtLocal(&A, &W, &J, fact);
    ASSERT_TRUE(ok);

    const Eigen::MatrixXd Wref = fact * Jdense * Adense.inverse() * Jdense.transpose();

    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            EXPECT_NEAR(W.element(i, j), Wref(i, j), 1e-8)
                << "compliance mismatch at (" << i << "," << j << ")";
        }
    }
}

namespace
{
using DenseMatrix = Eigen::MatrixXd;
using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
using VectorType = sofa::linearalgebra::FullVector<SReal>;
using LinearSystem = sofa::component::linearsystem::MatrixLinearSystem<MatrixType, VectorType>;
using MechanicalObject3 = sofa::component::statecontainer::MechanicalObject<sofa::defaulttype::Vec3Types>;
using MechanicalObject1 = sofa::component::statecontainer::MechanicalObject<sofa::defaulttype::Vec1Types>;

/**
 * A 9x9 SPD system whose DOFs are split over two MechanicalObject ranges: a Vec3
 * object with 2 nodes (columns 0-5) and a Vec1 object with 3 nodes (columns 6-8).
 * J has 5 rows, some on one object, some on both. Row 2 is empty.
 */
struct Problem
{
    static constexpr sofa::Size nbNodes3 = 2;
    static constexpr sofa::Size nbNodes1 = 3;
    static constexpr sofa::Size offset1 = 3 * nbNodes3;
    static constexpr sofa::Size n = offset1 + nbNodes1;
    static constexpr sofa::Size m = 5;
    static constexpr sofa::Index emptyRow = 2;

    struct Entry3 { sofa::Index row; sofa::Index node; sofa::type::Vec3 value; };
    struct Entry1 { sofa::Index row; sofa::Index node; SReal value; };

    static inline const std::vector<Entry3> entries3 {
        {0, 0, {1.0, 0.5, 0.0}},
        {3, 1, {0.0, -1.0, 0.25}},
        {4, 0, {0.0, 0.0, 1.0}},
    };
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

    /// Write the non-zero values of J through the BaseMatrix interface only
    static void writeJ(sofa::linearalgebra::BaseMatrix& J)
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

void expectNear(const sofa::linearalgebra::BaseMatrix& actual, const DenseMatrix& expected, const std::string& what)
{
    ASSERT_EQ(actual.rowSize(), static_cast<sofa::linearalgebra::BaseMatrix::Index>(expected.rows()));
    ASSERT_EQ(actual.colSize(), static_cast<sofa::linearalgebra::BaseMatrix::Index>(expected.cols()));
    for (Eigen::Index i = 0; i < expected.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < expected.cols(); ++j)
        {
            EXPECT_NEAR(actual.element(i, j), expected(i, j), tolerance)
                << what << " mismatch at (" << i << "," << j << ")";
        }
    }
}
}

/// Same checks as in the tests of the direct solvers (Sofa.Component.LinearSolver.Direct):
/// the solver is placed in a scene with its linear system and two mechanical states,
/// so that the public API (addJMInvJt, buildComplianceMatrix) is tested.
class EigenCholmodSupernodalLLTScene : public sofa::testing::BaseTest
{
public:
    using Solver = EigenCholmodSupernodalLLT<SReal>;

    sofa::simulation::Node::SPtr root;
    LinearSystem::SPtr linearSystem;
    Solver::SPtr solver;
    MechanicalObject3::SPtr mstate3;
    MechanicalObject1::SPtr mstate1;

    DenseMatrix Adense;
    DenseMatrix Jdense;

    void doSetUp() override
    {
        sofacholmod::init();

        Adense = Problem::denseA();
        Jdense = Problem::denseJ();

        root = sofa::simulation::MainSimulation::getSimulation()->createNewGraph("root");
        root->addObject(New<sofa::simulation::DefaultAnimationLoop>());

        const auto ordering = New<NaturalOrdering>();
        root->addObject(ordering);

        linearSystem = New<LinearSystem>();
        root->addObject(linearSystem);

        solver = New<Solver>();
        solver->l_orderingMethod.set(ordering.get());
        solver->l_linearSystem.set(linearSystem.get());
        root->addObject(solver);

        // the constraint Jacobian visitor visits the states in this order: the Vec3
        // object owns the columns [0, 6), the Vec1 object the columns [6, 9)
        const auto node3 = root->createChild("vec3");
        mstate3 = New<MechanicalObject3>();
        node3->addObject(mstate3);

        const auto node1 = root->createChild("vec1");
        mstate1 = New<MechanicalObject1>();
        node1->addObject(mstate1);

        sofa::simulation::node::initRoot(root.get());
        ASSERT_TRUE(solver->isComponentStateValid());

        mstate3->resize(Problem::nbNodes3);
        mstate1->resize(Problem::nbNodes1);

        {
            auto c = sofa::helper::getWriteOnlyAccessor(*mstate3->write(sofa::core::vec_id::write_access::constraintJacobian));
            c->clear();
            for (const auto& [row, node, value] : Problem::entries3)
            {
                c->writeLine(row).addCol(node, value);
            }
        }
        {
            auto c = sofa::helper::getWriteOnlyAccessor(*mstate1->write(sofa::core::vec_id::write_access::constraintJacobian));
            c->clear();
            for (const auto& [row, node, value] : Problem::entries1)
            {
                c->writeLine(row).addCol(node, sofa::defaulttype::Vec1Types::Deriv(value));
            }
        }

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

        linearSystem->getRHSVector()->clear();
        solver->solveSystem(); // factorization
    }

    void doTearDown() override
    {
        if (root)
        {
            sofa::simulation::node::unload(root);
        }
    }

    DenseMatrix expectedCompliance() const
    {
        return fact * Jdense * Adense.inverse() * Jdense.transpose();
    }
};

TEST_F(EigenCholmodSupernodalLLTScene, addJMInvJt)
{
    Solver::JMatrixType J;
    Problem::writeJ(J);

    sofa::linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(solver->addJMInvJt(&W, &J, fact));

    expectNear(W, expectedCompliance(), "J*A^-1*J^T");
}

/// addJMInvJt adds to the result: the row and column of the empty constraint row
/// keep their initial values
TEST_F(EigenCholmodSupernodalLLTScene, addJMInvJtAccumulates)
{
    Solver::JMatrixType J;
    Problem::writeJ(J);

    sofa::linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    DenseMatrix initial(Problem::m, Problem::m);
    for (sofa::Index i = 0; i < Problem::m; ++i)
    {
        for (sofa::Index j = 0; j < Problem::m; ++j)
        {
            initial(i, j) = 0.01 * (1 + i + 2 * j);
            W.set(i, j, initial(i, j));
        }
    }

    ASSERT_TRUE(solver->addJMInvJt(&W, &J, fact));

    expectNear(W, initial + expectedCompliance(), "W0 + J*A^-1*J^T");
}

/// J of another type than the solver's: the solver must convert it
TEST_F(EigenCholmodSupernodalLLTScene, addJMInvJtFromFullMatrix)
{
    sofa::linearalgebra::FullMatrix<SReal> J;
    Problem::writeJ(J);

    sofa::linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(solver->addJMInvJt(&W, &J, fact));

    expectNear(W, expectedCompliance(), "J*A^-1*J^T");
}

TEST_F(EigenCholmodSupernodalLLTScene, buildComplianceMatrix)
{
    const sofa::core::ConstraintParams cparams;

    sofa::linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(solver->buildComplianceMatrix(&cparams, &W, fact, 0));

    expectNear(W, expectedCompliance(), "J*A^-1*J^T");
}

/// The regularization term is added on the diagonal of the non-empty rows only
TEST_F(EigenCholmodSupernodalLLTScene, buildComplianceMatrixRegularization)
{
    const sofa::core::ConstraintParams cparams;
    constexpr SReal regularization = 0.125;

    sofa::linearalgebra::FullMatrix<SReal> W(Problem::m, Problem::m);
    W.clear();

    ASSERT_TRUE(solver->buildComplianceMatrix(&cparams, &W, fact, regularization));

    DenseMatrix expected = expectedCompliance();
    for (sofa::Index i = 0; i < Problem::m; ++i)
    {
        if (i != Problem::emptyRow)
        {
            expected(i, i) += regularization;
        }
    }
    expectNear(W, expected, "J*A^-1*J^T + reg*I");

    EXPECT_EQ(W.element(Problem::emptyRow, Problem::emptyRow), 0)
        << "the empty constraint row must not be regularized";
}

} // namespace sofacholmod
