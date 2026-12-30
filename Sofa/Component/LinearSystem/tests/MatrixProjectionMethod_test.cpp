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

#include <sofa/Modules.h>
#include <sofa/core/BaseMapping.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/behavior/BaseForceField.h>
#include <sofa/core/behavior/BaseMatrixLinearSystem.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>

#include <functional>

namespace sofa
{

using Matrix = linearalgebra::FullMatrix<SReal>;
using MatrixIndex = linearalgebra::BaseMatrix::Index;

/// The container of the global matrix, the linear system and the projection method under
/// test. The linear system and the projection method both have a variant taking advantage
/// of a constant sparsity pattern, and both variants take a different code path once the
/// pattern has been built, so every combination is tested.
struct Parameters
{
    std::string matrixTemplate;
    std::string linearSystem;
    std::string projectionMethod;
};

static std::string testName(const ::testing::TestParamInfo<Parameters>& info)
{
    return info.param.matrixTemplate + "_" + info.param.linearSystem + "_"
        + info.param.projectionMethod;
}

/// The assembled matrix is 6x6: two independent particles of 3 degrees of freedom.
static constexpr MatrixIndex matrixSize = 6;

/// The number of times the matrix is assembled. The systems and projection methods
/// relying on a constant sparsity pattern only use it from the second assembly on, so
/// more than one is required to cover them.
static constexpr unsigned int nbAssembly = 3;

/// Initializes a scene, assembles its matrix `nbAssembly` times, and returns every assembly.
/// `changeScene` is called before each assembly except the first one, with its index.
static void assembleScene(const simulation::Node::SPtr& root, MatrixIndex expectedSize,
                          std::array<Matrix, nbAssembly>& results,
                          const std::function<void(unsigned int)>& changeScene = {})
{
    simulation::node::initRoot(root.get());

    auto mparams = *core::MechanicalParams::defaultInstance();
    mparams.setKFactor(1_sreal);

    auto* forceField = root->getTreeObject<core::behavior::BaseForceField>();
    ASSERT_NE(forceField, nullptr);

    auto* system = root->getTreeObject<core::behavior::BaseMatrixLinearSystem>();
    ASSERT_NE(system, nullptr);

    for (unsigned int assembly = 0; assembly < nbAssembly; ++assembly)
    {
        if (changeScene && assembly > 0)
        {
            changeScene(assembly);
        }

        // force fields usually pre-compute elements required by the assembly in addForce
        core::MultiVecDerivId forceId = core::vec_id::write_access::externalForce;
        forceField->addForce(&mparams, forceId);

        system->buildSystemMatrix(&mparams);

        const linearalgebra::BaseMatrix* matrix = system->getSystemBaseMatrix();
        ASSERT_NE(matrix, nullptr);
        ASSERT_EQ(matrix->rowSize(), expectedSize);
        ASSERT_EQ(matrix->colSize(), expectedSize);

        Matrix& result = results[assembly];
        result.resize(expectedSize, expectedSize);
        for (MatrixIndex i = 0; i < expectedSize; ++i)
        {
            for (MatrixIndex j = 0; j < expectedSize; ++j)
            {
                result.set(i, j, matrix->element(i, j));
            }
        }
    }

    simulation::node::unload(root);
}

/// Compares every assembly to its reference
static void expectSameMatrices(const std::array<Matrix, nbAssembly>& actual,
                               const std::array<Matrix, nbAssembly>& reference, SReal tolerance)
{
    for (unsigned int assembly = 0; assembly < nbAssembly; ++assembly)
    {
        ASSERT_EQ(actual[assembly].rowSize(), reference[assembly].rowSize());
        ASSERT_EQ(actual[assembly].colSize(), reference[assembly].colSize());

        for (MatrixIndex i = 0; i < reference[assembly].rowSize(); ++i)
        {
            for (MatrixIndex j = 0; j < reference[assembly].colSize(); ++j)
            {
                EXPECT_NEAR(actual[assembly].element(i, j), reference[assembly].element(i, j), tolerance)
                    << "at (" << i << ", " << j << ") of assembly " << assembly;
            }
        }
    }
}

/// The states on which the spring is applied
enum class SpringTarget
{
    Dofs,          ///< the degrees of freedom of the two particles
    MappedDofs,    ///< a mapped copy of each particle
    GatheredDofs   ///< a single mapped state, copy of both particles: it has two parents
};

/// Assembles the matrix of a scene made of two independent particles coupled by a
/// spring. The spring is applied either directly on the degrees of freedom, or on
/// identity-mapped copies of them:
///
///     root
///      |- <linear system>
///      |- p0 - dofs               (+ p0/mapped/dofs and an IdentityMapping)
///      |- p1 - dofs               (+ p1/mapped/dofs and an IdentityMapping)
///      |- SpringForceField        (on the dofs, or on the mapped ones)
///      |- <projection methods>    (only when the spring is applied on mapped states)
///
/// The mapped copies can also be gathered in a single node, child of p0 and p1, with a
/// SubsetMultiMapping.
///
/// The matrix is assembled `nbAssembly` times, and every assembly is returned.
static void assembleMatrix(const Parameters& parameters, SpringTarget target,
                           std::array<Matrix, nbAssembly>& results)
{
    const auto plugins = testing::makeScopedPlugin({
        Sofa.Component.LinearSystem,
        Sofa.Component.Mapping.Linear,
        Sofa.Component.SolidMechanics.Spring,
        Sofa.Component.StateContainer});

    const simulation::Node::SPtr root = simulation::getSimulation()->createNewGraph("root");

    simpleapi::createObject(root, parameters.linearSystem, {{"template", parameters.matrixTemplate}});

    static const std::array<std::string, 2> positions { "0 0 0", "2 0 0" };
    std::array<std::string, 2> springTargets;

    for (std::size_t i = 0; i < 2; ++i)
    {
        const std::string name = "p" + std::to_string(i);

        const auto particle = simpleapi::createChild(root, name);
        simpleapi::createObject(particle, "MechanicalObject",
            {{"name", "dofs"}, {"template", "Vec3"}, {"position", positions[i]}});

        springTargets[i] = "@/" + name + "/dofs";

        if (target == SpringTarget::MappedDofs)
        {
            const auto mapped = simpleapi::createChild(particle, "mapped");
            simpleapi::createObject(mapped, "MechanicalObject",
                {{"name", "dofs"}, {"template", "Vec3"}, {"position", positions[i]}});
            simpleapi::createObject(mapped, "IdentityMapping", {});

            springTargets[i] = "@/" + name + "/mapped/dofs";
        }
    }

    if (target == SpringTarget::GatheredDofs)
    {
        const auto gathered = simpleapi::createChild(root->getChild("p0"), "gathered");
        root->getChild("p1")->addChild(gathered);

        simpleapi::createObject(gathered, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"}});
        simpleapi::createObject(gathered, "SubsetMultiMapping",
            {{"template", "Vec3,Vec3"}, {"input", springTargets[0] + " " + springTargets[1]},
             {"output", "@./dofs"},
             // parent index, index in this parent
             {"indexPairs", "0 0  1 0"}});

        springTargets.fill("@/p0/gathered/dofs");
        simpleapi::createObject(root, parameters.projectionMethod,
            {{"template", "CompressedRowSparseMatrixd"},
             {"mechanicalStates", springTargets[0] + " " + springTargets[1]}});
    }
    else if (target == SpringTarget::MappedDofs)
    {
        // one projection method per ordered pair of mapped states: the contribution of
        // the spring is split into as many mapped matrices. Contrary to the global
        // matrix, the mapped matrices are always in the CRS format.
        for (const auto& first : springTargets)
        {
            for (const auto& second : springTargets)
            {
                simpleapi::createObject(root, parameters.projectionMethod,
                    {{"template", "CompressedRowSparseMatrixd"},
                     {"mechanicalStates", first + " " + second}});
            }
        }
    }

    simpleapi::createObject(root, "SpringForceField",
        {{"name", "spring"},
         {"object1", springTargets[0]},
         {"object2", springTargets[1]},
         // index1 index2 stiffness damping restLength
         {"spring", target == SpringTarget::GatheredDofs ? "0 1 100 0 1" : "0 0 100 0 1"}});

    assembleScene(root, matrixSize, results);
}

class MatrixProjectionMethodTest : public ::testing::TestWithParam<Parameters> {};

/// A force field acting on mapped states is projected into the global matrix as
/// J^T K J. The mappings here are identities, so J = I, and the projection must
/// reproduce exactly the matrix obtained by applying the same force field directly on
/// the degrees of freedom of the system.
///
/// The comparison is sensitive in both directions: a missing coupling term and a
/// spurious contribution both break the equality.
TEST_P(MatrixProjectionMethodTest, mappedForceFieldMatchesNonMapped)
{
    std::array<Matrix, nbAssembly> reference, projected;
    assembleMatrix(GetParam(), SpringTarget::Dofs, reference);
    assembleMatrix(GetParam(), SpringTarget::MappedDofs, projected);

    expectSameMatrices(projected, reference, 1e-12_sreal);
}

/// Guards the test above: it would still pass if both matrices were empty. The spring
/// couples the two particles, so both off-diagonal blocks must be non-zero, i.e. the
/// projection must produce the coupling terms and not only the diagonal ones.
TEST_P(MatrixProjectionMethodTest, mappedForceFieldProducesCouplingTerms)
{
    std::array<Matrix, nbAssembly> projected;
    assembleMatrix(GetParam(), SpringTarget::MappedDofs, projected);

    for (unsigned int assembly = 0; assembly < nbAssembly; ++assembly)
    {
        SReal diagonalBlocks = 0_sreal;
        SReal offDiagonalBlocks = 0_sreal;

        for (MatrixIndex i = 0; i < matrixSize; ++i)
        {
            for (MatrixIndex j = 0; j < matrixSize; ++j)
            {
                const bool sameParticle = (i < 3) == (j < 3);
                (sameParticle ? diagonalBlocks : offDiagonalBlocks) +=
                    std::abs(projected[assembly].element(i, j));
            }
        }

        EXPECT_GT(diagonalBlocks, 0_sreal) << "at assembly " << assembly;
        EXPECT_GT(offDiagonalBlocks, 0_sreal) << "at assembly " << assembly;
    }
}

/// Same comparison with a single mapped state, which has two parents. Its matrix is
/// projected on each pair of parents, and their Jacobians have different sparsity patterns.
TEST_P(MatrixProjectionMethodTest, mappedStateWithTwoParentsMatchesNonMapped)
{
    std::array<Matrix, nbAssembly> reference, projected;
    assembleMatrix(GetParam(), SpringTarget::Dofs, reference);
    assembleMatrix(GetParam(), SpringTarget::GatheredDofs, projected);

    expectSameMatrices(projected, reference, 1e-12_sreal);
}

/// What changes in the scene between two assemblies
enum class Change { None, NewSpring, Rotation };

/// Assembles the matrix of a rigid body carrying points, attached to particles by springs:
///
///     root
///      |- <linear system>
///      |- body - dofs             (+ body/points/dofs and a RigidMapping)
///      |- particles - dofs
///      |- SpringForceField        (between body/points/dofs and particles/dofs)
///      |- <projection methods>    (one per pair of states involving the mapped points)
///
/// Only some of the points have a spring: the other ones have no contribution in the
/// mapped matrices.
static void assembleMatrixOfAttachedBody(const Parameters& parameters,
                                         const std::string& mappedMatrixTemplate, Change change,
                                         std::array<Matrix, nbAssembly>& results)
{
    const auto plugins = testing::makeScopedPlugin({
        Sofa.Component.LinearSystem,
        Sofa.Component.Mapping.NonLinear,
        Sofa.Component.SolidMechanics.Spring,
        Sofa.Component.StateContainer});

    const simulation::Node::SPtr root = simulation::MainSimulation::getSimulation()->createNewGraph("root");
    simpleapi::createObject(root, parameters.linearSystem, {{"template", parameters.matrixTemplate}});

    const auto body = simpleapi::createChild(root, "body");
    const auto bodyDofs = simpleapi::createObject(body, "MechanicalObject",
        {{"name", "dofs"}, {"template", "Rigid3"}, {"position", "0 0 0 0 0 0 1"}});

    const auto points = simpleapi::createChild(body, "points");
    simpleapi::createObject(points, "MechanicalObject",
        {{"name", "dofs"}, {"template", "Vec3"},
         {"position", "1 0 0  0 1 0  0 0 1  1 1 0  0 1 1  1 0 1"}});
    const auto mapping = simpleapi::createObject(points, "RigidMapping", {});

    const auto particles = simpleapi::createChild(root, "particles");
    simpleapi::createObject(particles, "MechanicalObject",
        {{"name", "dofs"}, {"template", "Vec3"}, {"position", "1 2 3  3 1 2  2 -1 1"}});

    // index1 index2 stiffness damping restLength
    const std::string springs = "2 0 100 0 1  5 1 50 0 1";
    const auto forceField = simpleapi::createObject(root, "SpringForceField",
        {{"object1", "@/body/points/dofs"}, {"object2", "@/particles/dofs"}, {"spring", springs}});

    for (const std::string pair : {"@/body/points/dofs @/body/points/dofs",
                                   "@/body/points/dofs @/particles/dofs",
                                   "@/particles/dofs @/body/points/dofs"})
    {
        simpleapi::createObject(root, parameters.projectionMethod,
            {{"template", mappedMatrixTemplate}, {"mechanicalStates", pair}});
    }

    static constexpr MatrixIndex size = 6 + 3 * 3; // the body and the three particles
    assembleScene(root, size, results, [&](const unsigned int assembly)
    {
        if (change == Change::NewSpring && assembly == 1)
        {
            // on a point and a particle which had no contribution
            forceField->findData("spring")->read(springs + "  0 2 80 0 1");
        }
        else if (change == Change::Rotation)
        {
            // the attached points have null coordinates in the first assembly, not in the next ones
            static const std::array<std::string, nbAssembly> positions {
                "0 0 0 0 0 0 1", "0 0 0 0.1 0.5 0.5 0.7", "0 0 0 0.5 0.1 0.7 0.5"};
            bodyDofs->findData("position")->read(positions[assembly]);
            dynamic_cast<core::BaseMapping*>(mapping.get())->apply();
        }
    });
}

/// Compares the projection to the one of dense mapped matrices: they do not have any
/// sparsity pattern, so all the rows of the Jacobians are computed at each assembly.
static void compareToDenseMappedMatrices(const Parameters& parameters, Change change)
{
    std::array<Matrix, nbAssembly> reference, projected;
    assembleMatrixOfAttachedBody({"FullMatrix", "MatrixLinearSystem", "MatrixProjectionMethod"},
        "FullMatrix", change, reference);
    assembleMatrixOfAttachedBody(parameters, "CompressedRowSparseMatrixd", change, projected);

    expectSameMatrices(projected, reference, 1e-10_sreal);

    // Guards the comparison: it would still pass if the matrices were empty, or if the
    // scene had not changed
    SReal norm = 0_sreal;
    SReal variation = 0_sreal;
    for (MatrixIndex i = 0; i < reference[0].rowSize(); ++i)
    {
        for (MatrixIndex j = 0; j < reference[0].colSize(); ++j)
        {
            norm += std::abs(reference[0].element(i, j));
            variation += std::abs(reference[1].element(i, j) - reference[0].element(i, j));
        }
    }
    EXPECT_GT(norm, 0_sreal);
    EXPECT_EQ(variation > 0_sreal, change != Change::None);
}

/// The points without any contribution must not have any influence, whether it is the first
/// assembly or not.
TEST_P(MatrixProjectionMethodTest, pointsWithoutContribution)
{
    compareToDenseMappedMatrices(GetParam(), Change::None);
}

/// The sparsity pattern changes between two assemblies. It is not supported by
/// ConstantSparsityPatternSystem, whatever the projection method.
class ChangingSparsityPatternTest : public MatrixProjectionMethodTest {};

/// The sparsity pattern of the mapped matrices changes, and so does the one of the Jacobian
TEST_P(ChangingSparsityPatternTest, newContribution)
{
    compareToDenseMappedMatrices(GetParam(), Change::NewSpring);
}

/// Only the sparsity pattern of the Jacobian changes: it does not contain its null values
TEST_P(ChangingSparsityPatternTest, rotation)
{
    compareToDenseMappedMatrices(GetParam(), Change::Rotation);
}

INSTANTIATE_TEST_SUITE_P(MatrixProjectionMethod, MatrixProjectionMethodTest,
    ::testing::ValuesIn(std::vector<Parameters>{
        {"FullMatrix", "MatrixLinearSystem", "MatrixProjectionMethod"},
        {"FullMatrix", "MatrixLinearSystem", "ConstantSparsityProjectionMethod"},
        {"CompressedRowSparseMatrixd", "MatrixLinearSystem", "MatrixProjectionMethod"},
        {"CompressedRowSparseMatrixd", "MatrixLinearSystem", "ConstantSparsityProjectionMethod"},
        // ConstantSparsityPatternSystem only exists for the CRS format
        {"CompressedRowSparseMatrixd", "ConstantSparsityPatternSystem", "MatrixProjectionMethod"},
        {"CompressedRowSparseMatrixd", "ConstantSparsityPatternSystem", "ConstantSparsityProjectionMethod"},
    }),
    testName);

INSTANTIATE_TEST_SUITE_P(MatrixProjectionMethod, ChangingSparsityPatternTest,
    ::testing::ValuesIn(std::vector<Parameters>{
        {"FullMatrix", "MatrixLinearSystem", "MatrixProjectionMethod"},
        {"FullMatrix", "MatrixLinearSystem", "ConstantSparsityProjectionMethod"},
        {"CompressedRowSparseMatrixd", "MatrixLinearSystem", "MatrixProjectionMethod"},
        {"CompressedRowSparseMatrixd", "MatrixLinearSystem", "ConstantSparsityProjectionMethod"},
    }),
    testName);

}
