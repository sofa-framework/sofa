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
#include <sofa/component/linearsolver/ordering/NaturalOrderingMethod.h>
#include <sofa/component/linearsolver/direct/SparseCommon.h>
#include <sofa/component/linearsystem/MatrixLinearSystem.h>
#include <sofa/simulation/Node.h>
#include <sofa/simpleapi/SimpleApi.h>

#include <sofa/testing/NumericTest.h>
#include <sofa/type/Mat.h>
#include <sofa/type/Vec.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/linearalgebra/SparseMatrix.h>
#include <sofa/simulation/task/MainTaskSchedulerFactory.h>
#include <sofa/simulation/task/TaskScheduler.h>

#include <map>
#include <random>
#include <tuple>


TEST(SparseLDLSolver, EmptySystem)
{
    // required to be able to use EXPECT_MSG_NOEMIT and EXPECT_MSG_EMIT
    sofa::helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance() ) ;

    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;

    MatrixType matrix;
    matrix.resize(0, 0);
    matrix.compress();

    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, sofa::linearalgebra::FullVector<SReal> >;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    solver->init();

    EXPECT_MSG_EMIT(Warning);
    solver->invert(matrix);
}

TEST(SparseLDLSolver, EmptyMState)
{
    // required to be able to use EXPECT_MSG_NOEMIT and EXPECT_MSG_EMIT
    sofa::helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance() ) ;

    const sofa::simulation::Node::SPtr root = sofa::simulation::MainSimulation::getSimulation()->createNewGraph("root");

    const auto plugins = sofa::testing::makeScopedPlugin({
        Sofa.Component.LinearSolver.Direct,
        Sofa.Component.IntegrationScheme.Backward,
        Sofa.Component.StateContainer});

    sofa::simpleapi::createObject(root, "DefaultAnimationLoop");
    sofa::simpleapi::createObject(root, "EulerImplicitIntegrationScheme");
    sofa::simpleapi::createObject(root, "SparseLDLSolver", {{"template", "CompressedRowSparseMatrixd"}});
    sofa::simpleapi::createObject(root, "MechanicalObject", {{"template", "Vec3"}, {"position", ""}});

    sofa::simulation::node::initRoot(root.get());

    {
        EXPECT_MSG_EMIT(Warning);
        sofa::simulation::node::animate(root.get(), 0.5_sreal);
    }

    sofa::simulation::node::unload(root);
}


// A topological change occurs leading to a mechanical object without any DOF
TEST(SparseLDLSolver, TopologyChangeEmptyMState)
{
    // required to be able to use EXPECT_MSG_NOEMIT and EXPECT_MSG_EMIT
    sofa::helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance() ) ;

    const sofa::simulation::Node::SPtr root = sofa::simulation::MainSimulation::getSimulation()->createNewGraph("root");

    const auto plugins = sofa::testing::makeScopedPlugin({
        Sofa.Component.LinearSolver.Direct,
        Sofa.Component.Mass,
        Sofa.Component.IntegrationScheme.Backward,
        Sofa.Component.StateContainer,
        Sofa.Component.Topology.Container.Dynamic,
        Sofa.Component.Topology.Utility});

    sofa::simpleapi::createObject(root, "DefaultAnimationLoop");
    sofa::simpleapi::createObject(root, "EulerImplicitIntegrationScheme");
    sofa::simpleapi::createObject(root, "SparseLDLSolver", {{"template", "CompressedRowSparseMatrixd"}});
    sofa::simpleapi::createObject(root, "PointSetTopologyContainer", {{"position", "0 0 0"}});
    sofa::simpleapi::createObject(root, "PointSetTopologyModifier");
    sofa::simpleapi::createObject(root, "MechanicalObject", {{"template", "Vec3"}});
    sofa::simpleapi::createObject(root, "UniformMass", {{"totalMass", "1.0"}});
    sofa::simpleapi::createObject(root, "TopologicalChangeProcessor",
                                  {{"useDataInputs", "true"}, {"timeToRemove", "0.05"},
                                   {"pointsToRemove", "0"}});

    sofa::simulation::node::initRoot(root.get());

    {
        EXPECT_MSG_NOEMIT(Warning);
        sofa::simulation::node::animate(root.get(), 0.1_sreal);
    }

    {
        EXPECT_MSG_EMIT(Warning);
        sofa::simulation::node::animate(root.get(), 0.1_sreal);
    }

    sofa::simulation::node::unload(root);
}



TEST(SparseLDLSolver, AssociatedLinearSystem)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, sofa::linearalgebra::FullVector<SReal> >;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    solver->init();
    EXPECT_NE(solver->getContext(), nullptr);

    auto* system = solver->getLinearSystem();
    EXPECT_NE(system, nullptr);

    using MatrixSystem = sofa::component::linearsystem::MatrixLinearSystem<MatrixType, sofa::linearalgebra::FullVector<SReal> >;
    auto* matrixSystem = dynamic_cast<MatrixSystem*>(system);
    EXPECT_NE(matrixSystem, nullptr);

    EXPECT_EQ(MatrixSystem::GetCustomTemplateName(), MatrixType::Name());
}

TEST(SparseLDLSolver, Scalar1x1)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    // Explicitly set NaturalOrderingMethod to avoid uninitialized permutation
    using NaturalOrdering = sofa::component::linearsolver::ordering::NaturalOrderingMethod;
    const NaturalOrdering::SPtr ordering = sofa::core::objectmodel::New<NaturalOrdering>();
    solver->l_orderingMethod.set(ordering.get());

    MatrixType A(1, 1);
    A.add(0, 0, 2.0);
    A.compress();

    VectorType b(1), x(1);
    b[0] = 4.0;

    solver->init();
    solver->invert(A);
    solver->solve(A, x, b);

    msg_info("Test") << "x[0] = " << x[0];
    std::cout << "[DEBUG_LOG] Scalar1x1: x[0] = " << x[0] << std::endl;
    EXPECT_NEAR(x[0], 2.0, 1e-10) << "Expected 2.0, got " << x[0];
}

TEST(SparseLDLSolver, IdentityMatrix)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    // Explicitly set NaturalOrderingMethod
    using NaturalOrdering = sofa::component::linearsolver::ordering::NaturalOrderingMethod;
    const NaturalOrdering::SPtr ordering = sofa::core::objectmodel::New<NaturalOrdering>();
    solver->l_orderingMethod.set(ordering.get());

    constexpr int n = 5;
    MatrixType A(n, n);
    for (int i = 0; i < n; ++i)
    {
        A.add(i, i, 1.0);
    }
    A.compress();

    VectorType b(n), x(n);
    for (int i = 0; i < n; ++i)
    {
        b[i] = (SReal)(i + 1);
    }

    solver->init();
    solver->invert(A);
    solver->solve(A, x, b);

    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(x[i], b[i], 1e-10) << "At index " << i << ", expected " << b[i] << ", got " << x[i];
    }
}

TEST(SparseLDLSolver, BlockMatrix3x3)
{
    using Block = sofa::type::Mat<3, 3, SReal>;
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<Block>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    // Explicitly set NaturalOrderingMethod
    using NaturalOrdering = sofa::component::linearsolver::ordering::NaturalOrderingMethod;
    const NaturalOrdering::SPtr ordering = sofa::core::objectmodel::New<NaturalOrdering>();
    solver->l_orderingMethod.set(ordering.get());

    constexpr int nBlocks = 2;
    MatrixType A(nBlocks * 3, nBlocks * 3);

    // [B0 0]
    // [0  B1]
    // where B0 = [1 0 0]
    //            [0 1 0]
    //            [0 0 1]
    // and B1 = [2 0 0]
    //          [0 4 0]
    //          [0 0 8]
    
    // Block 0: Identity
    Block B0; B0.identity();
    A.add(0, 0, B0);
    
    // Block 1: Diagonal
    Block B1; B1.clear();
    B1[0][0] = 2.0; B1[1][1] = 4.0; B1[2][2] = 8.0;
    A.add(3, 3, B1);
    
    A.compress();

    // The system size is nBlocks * 3 = 6
    VectorType b(6), x(6);
    b[0] = 1.0; b[1] = 2.0; b[2] = 3.0;
    b[3] = 4.0; b[4] = 8.0; b[5] = 16.0;

    solver->init();
    solver->invert(A);
    solver->solve(A, x, b);

    // Expected x = [1, 2, 3, 2, 2, 2]
    
    EXPECT_NEAR(x[0], 1.0, 1e-10);
    EXPECT_NEAR(x[1], 2.0, 1e-10);
    EXPECT_NEAR(x[2], 3.0, 1e-10);
    
    EXPECT_NEAR(x[3], 2.0, 1e-10);
    EXPECT_NEAR(x[4], 2.0, 1e-10);
    EXPECT_NEAR(x[5], 2.0, 1e-10);
}

TEST(SparseLDLSolver, BlockMatrix3x3_NonDiagonal)
{
    using Block = sofa::type::Mat<3, 3, SReal>;
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<Block>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    // Explicitly set NaturalOrderingMethod
    using NaturalOrdering = sofa::component::linearsolver::ordering::NaturalOrderingMethod;
    const NaturalOrdering::SPtr ordering = sofa::core::objectmodel::New<NaturalOrdering>();
    solver->l_orderingMethod.set(ordering.get());

    constexpr int nBlocks = 1;
    MatrixType A(nBlocks * 3, nBlocks * 3);

    // Symmetric 3x3 block
    // [ 2  1  0 ]
    // [ 1  2  1 ]
    // [ 0  1  2 ]
    Block B;
    B.clear();
    B[0][0] = 2.0; B[0][1] = 1.0; B[0][2] = 0.0;
    B[1][0] = 1.0; B[1][1] = 2.0; B[1][2] = 1.0;
    B[2][0] = 0.0; B[2][1] = 1.0; B[2][2] = 2.0;
    A.addBlock(0, 0, B);

    A.compress();

    VectorType b(3), x(3);
    // b = A * [1, 1, 1] = [3, 4, 3]
    b[0] = 3.0; b[1] = 4.0; b[2] = 3.0;

    solver->init();
    solver->invert(A);
    solver->solve(A, x, b);

    EXPECT_NEAR(x[0], 1.0, 1e-10);
    EXPECT_NEAR(x[1], 1.0, 1e-10);
    EXPECT_NEAR(x[2], 1.0, 1e-10);
}

TEST(SparseLDLSolver, DiagonalMatrix)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    const int n = 5;
    MatrixType A(n, n);
    for (int i = 0; i < n; ++i)
        A.add(i, i, (SReal)(i + 1));
    A.compress();

    VectorType b(n), x(n);
    for (int i = 0; i < n; ++i)
        b[i] = 1.0;

    solver->init();
    solver->invert(A);
    solver->solve(A, x, b);

    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(x[i], 1.0 / (i + 1), 1e-10);
}

TEST(SparseLDLSolver, SimpleSPD2x2)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    // A = [ 2 -1 ]
    //     [ -1 2 ]
    MatrixType A(2, 2);
    A.add(0, 0, 2.0);
    A.add(0, 1, -1.0);
    A.add(1, 0, -1.0);
    A.add(1, 1, 2.0);
    A.compress();

    VectorType b(2), x(2);
    b[0] = 1.0;
    b[1] = 0.0;
    // Expected x = [2/3, 1/3]

    solver->init();
    solver->invert(A);
    solver->solve(A, x, b);

    EXPECT_NEAR(x[0], 2.0/3.0, 1e-10);
    EXPECT_NEAR(x[1], 1.0/3.0, 1e-10);
}

TEST(SparseLDLSolver, SimpleSPD3x3)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    // A = [ 4  12 -16 ]
    //     [ 12 37 -43 ]
    //     [-16 -43 98 ]
    MatrixType A(3, 3);
    A.add(0, 0, 4.0); A.add(0, 1, 12.0); A.add(0, 2, -16.0);
    A.add(1, 0, 12.0); A.add(1, 1, 37.0); A.add(1, 2, -43.0);
    A.add(2, 0, -16.0); A.add(2, 1, -43.0); A.add(2, 2, 98.0);
    A.compress();

    VectorType b(3), x(3);
    b[0] = 1.0; b[1] = 2.0; b[2] = 3.0;

    solver->init();
    solver->invert(A);
    solver->solve(A, x, b);

    // Verify A*x = b
    VectorType Ax(3);
    for(int i=0; i<3; ++i) {
        Ax[i] = 0;
        for(int j=0; j<3; ++j) Ax[i] += A(i,j) * x[j];
    }

    EXPECT_NEAR(Ax[0], b[0], 1e-10);
    EXPECT_NEAR(Ax[1], b[1], 1e-10);
    EXPECT_NEAR(Ax[2], b[2], 1e-10);
}

TEST(SparseLDLSolver, MultiStepFactorization)
{
    using MatrixType = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
    using VectorType = sofa::linearalgebra::FullVector<SReal>;
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, VectorType>;
    const Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();

    const int n = 3;
    MatrixType A(n, n);
    A.add(0, 0, 2.0); A.add(0, 1, -1.0);
    A.add(1, 0, -1.0); A.add(1, 1, 2.0); A.add(1, 2, -1.0);
    A.add(2, 1, -1.0); A.add(2, 2, 2.0);
    A.compress();

    VectorType b(n), x(n);
    for(int i=0; i<n; ++i) b[i] = 1.0;

    solver->init();
    
    // First solve
    solver->invert(A);
    solver->solve(A, x, b);
    
    // Change values but NOT shape
    {
        auto& values = const_cast<MatrixType::VecBlock&>(A.getColsValue());
        values[0] = 4.0; // A(0,0)
    }
    solver->invert(A);
    solver->solve(A, x, b);

    VectorType Ax(n);
    for(int i=0; i<n; ++i)
    {
        Ax[i] = 0;
        for(int j=0; j<n; ++j)
        {
            Ax[i] += A(i,j) * x[j];
        }
    }
    for(int i=0; i<n; ++i)
    {
        EXPECT_NEAR(Ax[i], b[i], 1e-10);
    }
}

namespace
{
/// Scalar triplets of a sparse symmetric positive definite matrix, built like a stiffness + mass
/// matrix of nbNodes nodes with 3 DOFs: a chain of nodes plus random connections. The entries
/// are scaled to be small (like in a mass matrix with small masses).
struct SPDTestSystem
{
    int systemSize { 0 };
    std::vector<std::tuple<int, int, SReal>> triplets;
};

SPDTestSystem generateSPDSystem(int nbNodes, int systemSize, unsigned int seed, SReal scale)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<SReal> dist(-1., 1.);
    std::uniform_int_distribution<int> nodeDist(0, nbNodes - 1);

    std::map<std::pair<int, int>, SReal> entries;
    const auto addEntry = [&](int i, int j, SReal v)
    {
        if (i < systemSize && j < systemSize)
        {
            entries[{i, j}] += v;
        }
    };

    // a random SPD 3x3 matrix S = R^T R + I, added between nodes a and b as a spring would
    const auto addSpring = [&](int a, int b)
    {
        sofa::type::Mat<3, 3, SReal> R;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                R(i, j) = dist(gen);
        sofa::type::Mat<3, 3, SReal> S = R.transposed() * R;
        for (int i = 0; i < 3; ++i)
            S(i, i) += 1;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
            {
                const SReal v = scale * S(i, j);
                addEntry(3 * a + i, 3 * a + j, v);
                addEntry(3 * b + i, 3 * b + j, v);
                addEntry(3 * a + i, 3 * b + j, -v);
                addEntry(3 * b + i, 3 * a + j, -v);
            }
    };

    for (int a = 0; a + 1 < nbNodes; ++a)
    {
        addSpring(a, a + 1);
    }
    for (int e = 0; e < 2 * nbNodes; ++e)
    {
        const int a = nodeDist(gen);
        const int b = nodeDist(gen);
        if (a != b)
        {
            addSpring(a, b);
        }
    }
    // mass
    for (int i = 0; i < systemSize; ++i)
    {
        addEntry(i, i, scale * (1 + 0.5 * dist(gen)));
    }

    SPDTestSystem system;
    system.systemSize = systemSize;
    for (const auto& [ij, v] : entries)
    {
        system.triplets.emplace_back(ij.first, ij.second, v);
    }
    return system;
}

template<class MatrixType>
MatrixType buildMatrix(const SPDTestSystem& system)
{
    MatrixType A(system.systemSize, system.systemSize);
    for (const auto& [i, j, v] : system.triplets)
    {
        A.add(i, j, v);
    }
    A.compress();
    return A;
}

template<class MatrixType>
auto createSolver()
{
    using Solver = sofa::component::linearsolver::direct::SparseLDLSolver<MatrixType, sofa::linearalgebra::FullVector<SReal> >;
    typename Solver::SPtr solver = sofa::core::objectmodel::New<Solver>();
    solver->init();
    return solver;
}

template<class MatrixType>
sofa::linearalgebra::FullVector<SReal> solveSystem(const SPDTestSystem& system, const sofa::linearalgebra::FullVector<SReal>& b)
{
    auto solver = createSolver<MatrixType>();
    MatrixType A = buildMatrix<MatrixType>(system);
    sofa::linearalgebra::FullVector<SReal> x(system.systemSize), rhs = b;
    solver->invert(A);
    solver->solve(A, x, rhs);
    return x;
}

sofa::linearalgebra::FullVector<SReal> randomVector(int size, unsigned int seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<SReal> dist(-1., 1.);
    sofa::linearalgebra::FullVector<SReal> v(size);
    for (int i = 0; i < size; ++i)
    {
        v[i] = dist(gen);
    }
    return v;
}

/// max_i |(A x - b)_i| / max_i |b_i|
SReal relativeResidual(const SPDTestSystem& system, const sofa::linearalgebra::FullVector<SReal>& x, const sofa::linearalgebra::FullVector<SReal>& b)
{
    std::vector<SReal> Ax(system.systemSize, 0);
    for (const auto& [i, j, v] : system.triplets)
    {
        Ax[i] += v * x[j];
    }
    SReal maxRes = 0, maxB = 0;
    for (int i = 0; i < system.systemSize; ++i)
    {
        maxRes = std::max(maxRes, std::abs(Ax[i] - b[i]));
        maxB = std::max(maxB, std::abs(b[i]));
    }
    return maxRes / maxB;
}

SReal relativeDifference(const sofa::linearalgebra::FullVector<SReal>& a, const sofa::linearalgebra::FullVector<SReal>& b)
{
    SReal maxDiff = 0, maxA = 0;
    for (decltype(a.size()) i = 0; i < a.size(); ++i)
    {
        maxDiff = std::max(maxDiff, std::abs(a[i] - b[i]));
        maxA = std::max(maxA, std::abs(a[i]));
    }
    return maxDiff / maxA;
}

using ScalarMatrix = sofa::linearalgebra::CompressedRowSparseMatrix<SReal>;
using BlockMatrix = sofa::linearalgebra::CompressedRowSparseMatrix<sofa::type::Mat<3, 3, SReal> >;
}

class SparseLDLSolverBlockVsScalar : public ::testing::TestWithParam<std::tuple<int, int, SReal>>
{};

// The factorization on 3x3 blocks gives the same solution as the factorization on scalars
TEST_P(SparseLDLSolverBlockVsScalar, Solve)
{
    const auto [nbNodes, missingDofs, scale] = GetParam();
    const int systemSize = 3 * nbNodes - missingDofs;

    const auto system = generateSPDSystem(nbNodes, systemSize, 42 + nbNodes, scale);
    const auto b = randomVector(systemSize, 7);

    const auto xScalar = solveSystem<ScalarMatrix>(system, b);
    const auto xBlock = solveSystem<BlockMatrix>(system, b);

    EXPECT_LT(relativeResidual(system, xScalar, b), 1e-10);
    EXPECT_LT(relativeResidual(system, xBlock, b), 1e-10);
    EXPECT_LT(relativeDifference(xScalar, xBlock), 1e-10);
}

// J * A^-1 * J^T computed with the factorization on 3x3 blocks is the same as with the factorization on scalars
TEST_P(SparseLDLSolverBlockVsScalar, AddJMInvJt)
{
    const auto [nbNodes, missingDofs, scale] = GetParam();
    const int systemSize = 3 * nbNodes - missingDofs;

    const auto system = generateSPDSystem(nbNodes, systemSize, 42 + nbNodes, scale);

    using JMatrix = sofa::linearalgebra::SparseMatrix<SReal>;
    constexpr int nbConstraints = 7;
    JMatrix J;
    J.resize(nbConstraints, systemSize);
    {
        std::mt19937 gen(3);
        std::uniform_real_distribution<SReal> dist(-1., 1.);
        std::uniform_int_distribution<int> colDist(0, systemSize - 1);
        for (int r = 0; r < nbConstraints; ++r)
        {
            for (int k = 0; k < 4; ++k)
            {
                J.add(r, colDist(gen), dist(gen));
            }
        }
        J.add(1, systemSize - 1, 1.); // the last DOF (possibly in an incomplete block)
    }

    // FullMatrix must not be copied (its implicit copy constructor is shallow): the result is an
    // output parameter instead of a returned value
    const auto compute = [&]<class MatrixType>(sofa::linearalgebra::FullMatrix<SReal>& result)
    {
        auto solver = createSolver<MatrixType>();
        MatrixType A = buildMatrix<MatrixType>(system);
        solver->invert(A);
        result.resize(nbConstraints, nbConstraints);
        result.clear();
        solver->addJMInvJtLocal(&A, &result, &J, 2.);
    };

    sofa::linearalgebra::FullMatrix<SReal> resScalar, resBlock;
    compute.template operator()<ScalarMatrix>(resScalar);
    compute.template operator()<BlockMatrix>(resBlock);

    SReal maxDiff = 0, maxValue = 0;
    for (int i = 0; i < nbConstraints; ++i)
    {
        for (int j = 0; j < nbConstraints; ++j)
        {
            maxDiff = std::max(maxDiff, std::abs(resScalar.element(i, j) - resBlock.element(i, j)));
            maxValue = std::max(maxValue, std::abs(resScalar.element(i, j)));
            EXPECT_DOUBLE_EQ(resBlock.element(i, j), resBlock.element(j, i));
        }
    }
    EXPECT_GT(maxValue, 0);
    EXPECT_LT(maxDiff / maxValue, 1e-10);
}

// J * A^-1 * J^T with more constraints than what is processed at once, compared to the solution of
// the system for each constraint. Two copies of the system are assembled without any coupling, as if
// there were two objects.
template<class MatrixType, class ResultMatrix>
void testManyConstraints(const SPDTestSystem& singleSystem, const bool parallel)
{
    constexpr SReal fact = 0.5;
    constexpr int nbConstraints = 45;
    constexpr int emptyRowPeriod = 7; // a row out of 7 is empty

    const int objectSize = singleSystem.systemSize;
    SPDTestSystem system = singleSystem;
    system.systemSize = 2 * objectSize;
    for (const auto& [i, j, v] : singleSystem.triplets)
    {
        system.triplets.emplace_back(i + objectSize, j + objectSize, v);
    }

    auto* taskScheduler = sofa::simulation::MainTaskSchedulerFactory::createInRegistry();
    ASSERT_NE(taskScheduler, nullptr);
    if (parallel && taskScheduler->getThreadCount() < 2)
    {
        taskScheduler->init(4);
    }

    sofa::linearalgebra::SparseMatrix<SReal> J;
    J.resize(nbConstraints, system.systemSize);
    {
        std::mt19937 gen(5);
        std::uniform_real_distribution<SReal> dist(-1., 1.);
        std::uniform_int_distribution<int> colDist(0, objectSize - 1);
        for (int r = 0; r < nbConstraints; ++r)
        {
            if (r % emptyRowPeriod == 3) continue;
            // constraints on the first object, on the second object, or on both
            for (int k = 0; k < 4; ++k)
            {
                const int object = r % 3 == 2 ? k % 2 : r % 3;
                J.add(r, object * objectSize + colDist(gen), dist(gen));
            }
        }
    }

    auto solver = createSolver<MatrixType>();
    solver->d_parallelInverseProduct.setValue(parallel);
    MatrixType A = buildMatrix<MatrixType>(system);
    solver->invert(A);

    // the product is added to the existing values
    constexpr SReal initialValue = 0.25;
    ResultMatrix result;
    result.resize(nbConstraints, nbConstraints);
    for (int i = 0; i < nbConstraints; ++i)
        for (int j = 0; j < nbConstraints; ++j)
            result.set(i, j, initialValue);

    ASSERT_TRUE(solver->addJMInvJtLocal(&A, &result, &J, fact));

    std::vector<std::vector<SReal>> expected(nbConstraints, std::vector<SReal>(nbConstraints, 0));
    SReal maxValue = 0;
    sofa::linearalgebra::FullVector<SReal> x(system.systemSize), b(system.systemSize);
    for (int j = 0; j < nbConstraints; ++j)
    {
        for (int d = 0; d < system.systemSize; ++d)
            b[d] = J.element(j, d);
        solver->solve(A, x, b);
        for (int i = 0; i < nbConstraints; ++i)
        {
            for (int d = 0; d < system.systemSize; ++d)
                expected[i][j] += fact * J.element(i, d) * x[d];
            maxValue = std::max(maxValue, std::abs(expected[i][j]));
        }
    }
    ASSERT_GT(maxValue, 0);

    for (int i = 0; i < nbConstraints; ++i)
    {
        for (int j = 0; j < nbConstraints; ++j)
        {
            EXPECT_NEAR(result.element(i, j) - initialValue, expected[i][j], 1e-10 * std::max<SReal>(maxValue, 1)) << i << ", " << j;
            EXPECT_EQ(result.element(i, j), result.element(j, i));
        }
        if (i % emptyRowPeriod == 3)
        {
            EXPECT_EQ(result.element(i, i), initialValue);
        }
    }
}

TEST_P(SparseLDLSolverBlockVsScalar, AddJMInvJtManyConstraints)
{
    const auto [nbNodes, missingDofs, scale] = GetParam();
    const auto system = generateSPDSystem(nbNodes, 3 * nbNodes - missingDofs, 42 + nbNodes, scale);

    for (const bool parallel : {false, true})
    {
        SCOPED_TRACE(parallel ? "parallel" : "sequential");
        testManyConstraints<ScalarMatrix, sofa::linearalgebra::FullMatrix<SReal>>(system, parallel);
        testManyConstraints<BlockMatrix, sofa::linearalgebra::FullMatrix<SReal>>(system, parallel);
        testManyConstraints<BlockMatrix, sofa::linearalgebra::LPtrFullMatrix<SReal>>(system, parallel);
        // not a dense matrix: written through the BaseMatrix interface
        testManyConstraints<BlockMatrix, sofa::linearalgebra::SparseMatrix<SReal>>(system, parallel);
    }
}

// Second factorization with the same pattern but different values: the symbolic factorization is reused
TEST_P(SparseLDLSolverBlockVsScalar, Refactorization)
{
    const auto [nbNodes, missingDofs, scale] = GetParam();
    const int systemSize = 3 * nbNodes - missingDofs;

    const auto system1 = generateSPDSystem(nbNodes, systemSize, 42 + nbNodes, scale);
    auto system2 = system1;
    {
        // same pattern, different values: A2 = 2 * A1 + diag
        for (auto& [i, j, v] : system2.triplets)
        {
            v *= 2;
            if (i == j) v += scale;
        }
    }
    const auto b = randomVector(systemSize, 11);

    const auto solveTwice = [&]<class MatrixType>()
    {
        auto solver = createSolver<MatrixType>();
        sofa::linearalgebra::FullVector<SReal> x(systemSize), rhs = b;

        MatrixType A1 = buildMatrix<MatrixType>(system1);
        solver->invert(A1);
        solver->solve(A1, x, rhs);
        EXPECT_LT(relativeResidual(system1, x, b), 1e-10);

        MatrixType A2 = buildMatrix<MatrixType>(system2);
        solver->invert(A2);
        solver->solve(A2, x, rhs);
        EXPECT_LT(relativeResidual(system2, x, b), 1e-10);
        return x;
    };

    const auto xScalar = solveTwice.template operator()<ScalarMatrix>();
    const auto xBlock = solveTwice.template operator()<BlockMatrix>();
    EXPECT_LT(relativeDifference(xScalar, xBlock), 1e-10);
}

INSTANTIATE_TEST_SUITE_P(SparseLDLSolver, SparseLDLSolverBlockVsScalar,
    ::testing::Values(
        std::make_tuple(1, 0, 1.),
        std::make_tuple(2, 0, 1.),
        std::make_tuple(50, 0, 1.),
        std::make_tuple(300, 0, 1.),
        std::make_tuple(300, 0, 1e-5),  // small entries: a threshold on the determinant would fail
        std::make_tuple(50, 1, 1.),     // incomplete last block (padding)
        std::make_tuple(50, 2, 1.),     // incomplete last block (padding)
        std::make_tuple(1, 2, 1.)       // a single incomplete block
    ));

// A singular pivot is detected (no threshold, only an exact zero), and reported as an error.
// The failed factorization is not used: solving gives a zero solution, J * A^-1 * J^T is not
// computed. A following factorization with the same pattern, but non-singular, succeeds.
template<class MatrixType>
void testSingularMatrix()
{
    // 2 blocks: the second one is a rank-deficient block (rank 2)
    // A2 has the same pattern as A, but it is not singular
    MatrixType A(6, 6), A2(6, 6);
    for (int i = 0; i < 3; ++i)
    {
        A.add(i, i, 1.);
        A2.add(i, i, 1.);
    }
    A.add(3, 3, 1.); A.add(3, 4, 1.);
    A.add(4, 3, 1.); A.add(4, 4, 1.);
    A.add(5, 5, 1.);
    A.compress();

    A2.add(3, 3, 1.); A2.add(3, 4, 1.);
    A2.add(4, 3, 1.); A2.add(4, 4, 2.);
    A2.add(5, 5, 1.);
    A2.compress();

    auto solver = createSolver<MatrixType>();

    sofa::linearalgebra::FullVector<SReal> b(6), x(6);
    for (int i = 0; i < 6; ++i)
    {
        b[i] = i + 1;
        x[i] = 42;
    }

    using JMatrix = sofa::linearalgebra::SparseMatrix<SReal>;
    JMatrix J;
    J.resize(2, 6);
    J.add(0, 3, 1.);
    J.add(1, 4, 1.);
    sofa::linearalgebra::FullMatrix<SReal> result(2, 2);

    {
        EXPECT_MSG_EMIT(Error, Warning);
        solver->invert(A);
    }

    // the incomplete factorization is not used
    solver->solve(A, x, b);
    for (int i = 0; i < 6; ++i)
    {
        EXPECT_EQ(x[i], 0) << "i = " << i;
    }

    result.clear();
    EXPECT_FALSE(solver->addJMInvJtLocal(&A, &result, &J, 1.));

    // same pattern: the symbolic decomposition must be recomputed anyway, since the previous
    // factorization did not complete
    {
        EXPECT_MSG_NOEMIT(Error, Warning);
        solver->invert(A2);
    }
    solver->solve(A2, x, b);

    // A2 x = b
    const SReal expected[6] = { 1, 2, 3, 3, 1, 6 };
    for (int i = 0; i < 6; ++i)
    {
        EXPECT_NEAR(x[i], expected[i], 1e-12) << "i = " << i;
    }

    // J * A2^-1 * J^T, with A2^-1 restricted to DOFs 3 and 4: [[2, -1], [-1, 1]]
    result.clear();
    EXPECT_TRUE(solver->addJMInvJtLocal(&A2, &result, &J, 1.));
    EXPECT_NEAR(result.element(0, 0), 2, 1e-12);
    EXPECT_NEAR(result.element(0, 1), -1, 1e-12);
    EXPECT_NEAR(result.element(1, 0), -1, 1e-12);
    EXPECT_NEAR(result.element(1, 1), 1, 1e-12);
}

TEST(SparseLDLSolver, BlockMatrixSingular)
{
    sofa::helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance());
    testSingularMatrix<BlockMatrix>();
}

TEST(SparseLDLSolver, ScalarMatrixSingular)
{
    sofa::helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance());
    testSingularMatrix<ScalarMatrix>();
}
