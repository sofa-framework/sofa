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
#pragma once

#include <sofa/Modules.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/behavior/BaseMatrixLinearSystem.h>
#include <sofa/core/behavior/MechanicalState.h>
#include <sofa/core/behavior/MultiVec.h>
#include <sofa/defaulttype/RigidTypes.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/helper/accessor.h>
#include <sofa/linearalgebra/BaseMatrix.h>
#include <sofa/linearalgebra/BaseVector.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/MechanicalOperations.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/VectorOperations.h>
#include <sofa/testing/BaseTest.h>
#include <sofa/testing/ScopedPlugin.h>

#include <random>
#include <sstream>

/**
 * Checks of an assembled global matrix which do not depend on the assembly code:
 * - the matrix-free product computed by the mechanical visitors (addMBKdx), which is the
 *   reference used by the iterative solvers,
 * - the finite differences of the forces, which check the physics itself.
 */
namespace sofa::component::linearsystem::testing
{

/// Factors of the mass, damping and stiffness matrices in the assembled matrix mM + bB + kK
struct Factors
{
    SReal m{};
    SReal b{};
    SReal k{};
};

inline core::MechanicalParams makeMechanicalParams(const Factors& factors)
{
    core::MechanicalParams mparams(*core::MechanicalParams::defaultInstance());
    mparams.setMFactor(factors.m);
    mparams.setBFactor(factors.b);
    mparams.setKFactor(factors.k);
    // the exact geometric stiffness of the non-linear mappings is not symmetric
    mparams.setSupportOnlySymmetricMatrix(false);
    return mparams;
}

/// Propagate the positions and velocities to the mapped states, then compute the forces. Most
/// force fields compute in addForce what they need for the assembly, and the mappings need the
/// forces on their output for the geometric stiffness.
inline void computeForces(simulation::Node* root, const core::MechanicalParams& mparams)
{
    simulation::common::MechanicalOperations mop(&mparams, root);
    mop.propagateXAndV(core::vec_id::write_access::position, core::vec_id::write_access::velocity);
    mop.computeForce(core::vec_id::write_access::force);
}

/// Product of the assembled matrix by a vector
inline sofa::type::vector<SReal> multiply(const linearalgebra::BaseMatrix& matrix,
                                          const sofa::type::vector<SReal>& x)
{
    sofa::type::vector<SReal> result(matrix.rowSize(), 0_sreal);
    for (linearalgebra::BaseMatrix::Index i = 0; i < matrix.rowSize(); ++i)
    {
        for (linearalgebra::BaseMatrix::Index j = 0; j < matrix.colSize(); ++j)
        {
            result[i] += matrix.element(i, j) * x[j];
        }
    }
    return result;
}

inline sofa::type::vector<SReal> toVector(const linearalgebra::BaseVector& v)
{
    sofa::type::vector<SReal> result(v.size());
    for (linearalgebra::BaseVector::Index i = 0; i < v.size(); ++i)
    {
        result[i] = v.element(i);
    }
    return result;
}

/// Largest absolute difference between two vectors, relative to the largest absolute value of
/// the reference (or absolute if the reference is null)
inline SReal relativeDifference(const sofa::type::vector<SReal>& value,
                                const sofa::type::vector<SReal>& reference)
{
    SReal difference{};
    SReal norm{};
    for (std::size_t i = 0; i < reference.size(); ++i)
    {
        difference = std::max(difference, std::abs(value[i] - reference[i]));
        norm = std::max(norm, std::abs(reference[i]));
    }
    return norm > 0 ? difference / norm : difference;
}

/**
 * Compare the matrix assembled by the linear system to the matrix-free product computed by the
 * mechanical visitors, i.e. (mM + bB + kK) x, including the mapped components (J^T K J, the
 * geometric stiffness of the mappings, the mapped masses, etc.).
 *
 * The matrix must have been built with the same factors. If the projective constraints are
 * applied, the rows and columns of the constrained DoFs are replaced by the identity in the
 * assembled matrix, so the reference is P (mM + bB + kK) P x + (I - P) x.
 *
 * The product is compared on a few random vectors.
 */
inline ::testing::AssertionResult matchesMatrixFreeProduct(
    simulation::Node* root, core::behavior::BaseMatrixLinearSystem* system, const Factors& factors,
    bool projectiveConstraintsApplied, SReal tolerance = 1e-10_sreal)
{
    const linearalgebra::BaseMatrix* matrix = system->getSystemBaseMatrix();
    linearalgebra::BaseVector* solution = system->getSystemSolutionBaseVector();
    linearalgebra::BaseVector* rhs = system->getSystemRHSBaseVector();
    if (!matrix || !solution || !rhs)
    {
        return ::testing::AssertionFailure() << "The linear system has no matrix or no vectors";
    }
    if (matrix->rowSize() != solution->size() || matrix->colSize() != solution->size())
    {
        return ::testing::AssertionFailure()
               << "The matrix is " << matrix->rowSize() << "x" << matrix->colSize()
               << " while there are " << solution->size() << " DoFs";
    }

    const core::MechanicalParams mparams = makeMechanicalParams(factors);
    simulation::common::VectorOperations vop(&mparams, root);
    simulation::common::MechanicalOperations mop(&mparams, root);
    // allocated also in the mapped states (propagate = true)
    core::behavior::MultiVecDeriv dx(&vop);
    core::behavior::MultiVecDeriv df(&vop);
    dx.realloc(&vop, true, true);
    df.realloc(&vop, true, true);

    std::mt19937 generator(123);
    std::uniform_real_distribution<SReal> distribution(-1_sreal, 1_sreal);

    for (unsigned int trial = 0; trial < 3; ++trial)
    {
        sofa::type::vector<SReal> x(solution->size());
        for (auto& xi : x)
        {
            xi = distribution(generator);
        }

        // x on the DoFs of the system, then propagated to the mapped states
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            solution->set(i, x[i]);
        }
        system->dispatchSystemSolution(dx);
        if (projectiveConstraintsApplied)
        {
            mop.projectResponse(dx);
        }
        system->setSystemSolution(dx);
        const auto projectedX = toVector(*solution);

        // as in GraphScatteredMatrix::apply
        mop.propagateDxAndResetDf(dx, df);
        mop.addMBKdx(df, core::MatricesFactors::M(factors.m), core::MatricesFactors::B(factors.b),
                     core::MatricesFactors::K(factors.k), false, true);
        if (projectiveConstraintsApplied)
        {
            mop.projectResponse(df);
        }
        system->setRHS(df);
        auto expected = toVector(*rhs);
        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            expected[i] += x[i] - projectedX[i];
        }

        const auto assembled = multiply(*matrix, x);
        const SReal difference = relativeDifference(assembled, expected);
        if (!(difference <= tolerance))
        {
            auto failure = ::testing::AssertionFailure();
            failure << "Relative difference " << difference
                    << " between the assembled matrix and "
                       "the matrix-free product (trial "
                    << trial << ").\nassembled: ";
            for (const auto v : assembled) failure << v << " ";
            failure << "\nmatrix-free: ";
            for (const auto v : expected) failure << v << " ";
            return failure;
        }
    }
    return ::testing::AssertionSuccess();
}

/// All the modules required by the scenes of the tests
inline auto loadAssemblyTestPlugins()
{
    return sofa::testing::makeScopedPlugin(
        {Sofa.Component.AnimationLoop, Sofa.Component.LinearSystem, Sofa.Component.StateContainer,
         Sofa.Component.Mass, Sofa.Component.MechanicalLoad, Sofa.Component.SolidMechanics.Spring,
         Sofa.Component.Constraint.Projective, Sofa.Component.Mapping.Linear,
         Sofa.Component.Mapping.NonLinear, Sofa.Component.Topology.Container.Dynamic,
         Sofa.Component.Collision.Detection.Algorithm,
         Sofa.Component.Collision.Detection.Intersection, Sofa.Component.Collision.Geometry,
         Sofa.Component.Collision.Response.Contact});
}

/// Dense matrix, copyable (the copy of a FullMatrix shares its data)
struct DenseMatrix
{
    using Index = linearalgebra::BaseMatrix::Index;

    DenseMatrix(Index nbRows, Index nbCols)
        : m_nbRows(nbRows), m_nbCols(nbCols), m_values(nbRows * nbCols, 0_sreal)
    {
    }

    Index rowSize() const { return m_nbRows; }
    Index colSize() const { return m_nbCols; }
    SReal element(Index i, Index j) const { return m_values[i * m_nbCols + j]; }
    void set(Index i, Index j, SReal value) { m_values[i * m_nbCols + j] = value; }

   private:
    Index m_nbRows{};
    Index m_nbCols{};
    sofa::type::vector<SReal> m_values;
};

/// Copy of an assembled matrix
inline DenseMatrix copyMatrix(const linearalgebra::BaseMatrix& matrix)
{
    DenseMatrix copy(matrix.rowSize(), matrix.colSize());
    for (linearalgebra::BaseMatrix::Index i = 0; i < matrix.rowSize(); ++i)
    {
        for (linearalgebra::BaseMatrix::Index j = 0; j < matrix.colSize(); ++j)
        {
            copy.set(i, j, matrix.element(i, j));
        }
    }
    return copy;
}

/// Compare two assembled matrices: largest absolute difference relative to the largest absolute
/// entry of the reference
template <class Matrix, class Reference>
::testing::AssertionResult sameMatrices(const Matrix& matrix, const Reference& reference,
                                        SReal tolerance = 1e-12_sreal)
{
    if (matrix.rowSize() != reference.rowSize() || matrix.colSize() != reference.colSize())
    {
        return ::testing::AssertionFailure()
               << "The matrix is " << matrix.rowSize() << "x" << matrix.colSize() << " instead of "
               << reference.rowSize() << "x" << reference.colSize();
    }
    SReal difference{};
    SReal norm{};
    typename Reference::Index worstRow{}, worstCol{};
    for (typename Reference::Index i = 0; i < reference.rowSize(); ++i)
    {
        for (typename Reference::Index j = 0; j < reference.colSize(); ++j)
        {
            norm = std::max(norm, std::abs(reference.element(i, j)));
            const SReal d = std::abs(matrix.element(i, j) - reference.element(i, j));
            if (d > difference)
            {
                difference = d;
                worstRow = i;
                worstCol = j;
            }
        }
    }
    if (difference > tolerance * std::max(norm, 1_sreal))
    {
        return ::testing::AssertionFailure()
               << "Largest difference " << difference << " at (" << worstRow << ", " << worstCol
               << "): " << matrix.element(worstRow, worstCol) << " instead of "
               << reference.element(worstRow, worstCol)
               << " (largest entry of the reference: " << norm << ")";
    }
    return ::testing::AssertionSuccess();
}

/**
 * Compare the stiffness matrix (df/dx, including the mapped terms J^T K J and the geometric
 * stiffness of the mappings) assembled by the linear system to central finite differences of the
 * forces on the DoFs of the system. The velocities must be zero.
 *
 * The projective constraints must not be applied by the linear system.
 *
 * Contrary to the matrix-free product, this check does not rely on the derivatives implemented
 * in the components, so it also checks that they are consistent with the forces.
 */
inline ::testing::AssertionResult matchesFiniteDifferences(
    simulation::Node* root, core::behavior::BaseMatrixLinearSystem* system,
    SReal epsilon = 1e-6_sreal, SReal tolerance = 1e-6_sreal)
{
    const core::MechanicalParams mparams = makeMechanicalParams({0_sreal, 0_sreal, 1_sreal});
    computeForces(root, mparams);
    system->buildSystemMatrix(&mparams);

    const linearalgebra::BaseMatrix* matrix = system->getSystemBaseMatrix();
    linearalgebra::BaseVector* solution = system->getSystemSolutionBaseVector();
    linearalgebra::BaseVector* rhs = system->getSystemRHSBaseVector();
    if (!matrix || !solution || !rhs)
    {
        return ::testing::AssertionFailure() << "The linear system has no matrix or no vectors";
    }
    const auto stiffness = copyMatrix(*matrix);
    const auto n = stiffness.rowSize();

    simulation::common::VectorOperations vop(&mparams, root);
    simulation::common::MechanicalOperations mop(&mparams, root);
    core::behavior::MultiVecCoord x0(&vop);
    core::behavior::MultiVecDeriv dx(&vop);
    x0.realloc(&vop, true, true);
    dx.realloc(&vop, true, true);
    vop.v_eq(x0, core::vec_id::read_access::position);

    const auto forceAt = [&](SReal step)
    {
        vop.v_eq(core::vec_id::write_access::position, x0);
        vop.v_peq(core::vec_id::write_access::position, dx, step);
        computeForces(root, mparams);
        system->setRHS(core::vec_id::write_access::force);
        return toVector(*rhs);
    };

    DenseMatrix finiteDifferences(n, n);
    for (linearalgebra::BaseMatrix::Index j = 0; j < n; ++j)
    {
        for (linearalgebra::BaseMatrix::Index i = 0; i < n; ++i)
        {
            solution->set(i, i == j ? 1_sreal : 0_sreal);
        }
        system->dispatchSystemSolution(dx);

        const auto forward = forceAt(epsilon);
        const auto backward = forceAt(-epsilon);
        for (linearalgebra::BaseMatrix::Index i = 0; i < n; ++i)
        {
            finiteDifferences.set(i, j, (forward[i] - backward[i]) / (2 * epsilon));
        }
    }

    vop.v_eq(core::vec_id::write_access::position, x0);
    computeForces(root, mparams);

    return sameMatrices(stiffness, finiteDifferences, tolerance);
}

/// The linear system component and the template of its matrix
struct SystemParameters
{
    std::string linearSystem;
    std::string matrixTemplate;
};

inline std::string systemName(const ::testing::TestParamInfo<SystemParameters>& info)
{
    return info.param.linearSystem + "_" + info.param.matrixTemplate;
}

/// The linear systems assembling the matrix of the scenes below. The size of all the DoFs in the
/// scenes is a multiple of 3.
inline std::vector<SystemParameters> allLinearSystems()
{
    return {
        {"MatrixLinearSystem", "FullMatrix"},
        {"MatrixLinearSystem", "CompressedRowSparseMatrixd"},
        {"MatrixLinearSystem", "CompressedRowSparseMatrixMat3x3d"},
        {"ConstantSparsityPatternSystem", "CompressedRowSparseMatrixd"},
    };
}

template <class T>
std::string toString(const sofa::type::vector<T>& values)
{
    std::ostringstream stream;
    for (const auto& v : values)
    {
        stream << v << " ";
    }
    return stream.str();
}

inline core::behavior::BaseMatrixLinearSystem* asLinearSystem(
    const core::objectmodel::BaseComponent::SPtr& object)
{
    return dynamic_cast<core::behavior::BaseMatrixLinearSystem*>(object.get());
}

/**
 * A scene with all the kinds of contributions to the global matrix:
 *
 *     root
 *      |- <linear system>
 *      |- deformable: 12 particles, mass, springs, damping, projective constraint
 *      |- rigid: 2 rigid frames and their mass
 *      |   |- points: 4 points mapped by a RigidMapping (non-linear), with a mass,
 *      |       |      springs between the two frames and damping
 *      |       |- distances: 2 distances between points, mapped by a DistanceMapping
 *      |                     (second level of non-linear mapping), with a constant force
 *      |                     and springs
 *      |- springs between deformable particles and mapped points
 *
 * The springs are stretched or compressed in the rest configuration, so that the geometric
 * stiffness of the mappings is not zero. The exact geometric stiffness is used (and not the
 * default stabilized approximation), so that the stiffness is the derivative of the forces. The
 * gravity also applies a force on the mapped mass.
 */
struct MechanicalScene
{
    core::objectmodel::BaseComponent::SPtr linearSystem;
    core::behavior::MechanicalState<defaulttype::Vec3Types>* deformable{nullptr};
    core::behavior::MechanicalState<defaulttype::Rigid3Types>* rigid{nullptr};
    sofa::type::vector<type::Vec3> deformableRestPositions;
    sofa::type::vector<defaulttype::Rigid3Types::Coord> rigidRestPositions;

    static constexpr bool hasProjectiveConstraints = true;

    MechanicalScene(simulation::Node* root, const SystemParameters& parameters,
                    const std::string& linearSystemName = "linearSystem")
    {
        simpleapi::createObject(root, "DefaultAnimationLoop", {});
        linearSystem = simpleapi::createObject(
            root, parameters.linearSystem,
            {{"name", linearSystemName}, {"template", parameters.matrixTemplate}});

        for (unsigned int i = 0; i < 12; ++i)
        {
            deformableRestPositions.emplace_back(i % 2, (i / 2) % 2, i / 4);
        }
        sofa::type::vector<std::string> springs;
        for (unsigned int i = 0; i < 12; ++i)
        {
            for (unsigned int j = i + 1; j < 12; ++j)
            {
                const SReal distance =
                    (deformableRestPositions[i] - deformableRestPositions[j]).norm();
                if (distance < 1.5)
                {
                    springs.push_back(std::to_string(i) + " " + std::to_string(j) + " 100 0 " +
                                      std::to_string(0.9 * distance));
                }
            }
        }

        const auto deformableNode = simpleapi::createChild(root, "deformable");
        deformable = dynamic_cast<core::behavior::MechanicalState<defaulttype::Vec3Types>*>(
            simpleapi::createObject(deformableNode, "MechanicalObject",
                                    {{"name", "dofs"},
                                     {"template", "Vec3"},
                                     {"position", toString(deformableRestPositions)}})
                .get());
        simpleapi::createObject(deformableNode, "UniformMass", {{"vertexMass", "0.5"}});
        simpleapi::createObject(deformableNode, "SpringForceField",
                                {{"name", "springs"}, {"spring", toString(springs)}});
        simpleapi::createObject(deformableNode, "UniformVelocityDampingForceField",
                                {{"dampingCoefficient", "0.3"}, {"implicit", "true"}});
        simpleapi::createObject(deformableNode, "FixedProjectiveConstraint", {{"indices", "0"}});

        using RigidCoord = defaulttype::Rigid3Types::Coord;
        rigidRestPositions.push_back(
            RigidCoord(type::Vec3(0, 0, 4), type::Quat<SReal>::identity()));
        rigidRestPositions.push_back(
            RigidCoord(type::Vec3(1.5, 0, 4), type::Quat<SReal>::identity()));
        const auto rigidNode = simpleapi::createChild(root, "rigid");
        rigid = dynamic_cast<core::behavior::MechanicalState<defaulttype::Rigid3Types>*>(
            simpleapi::createObject(rigidNode, "MechanicalObject",
                                    {{"name", "dofs"},
                                     {"template", "Rigid3"},
                                     {"position", toString(rigidRestPositions)}})
                .get());
        simpleapi::createObject(rigidNode, "UniformMass",
                                {{"template", "Rigid3"}, {"totalMass", "2"}});

        const auto pointsNode = simpleapi::createChild(rigidNode, "points");
        simpleapi::createObject(
            pointsNode, "MechanicalObject",
            {{"name", "dofs"},
             {"template", "Vec3"},
             {"position", "0.2 0.1 4.3  -0.1 0.3 3.8  1.7 0.2 4.2  1.4 -0.2 3.9"}});
        simpleapi::createObject(pointsNode, "RigidMapping",
                                {{"globalToLocalCoords", "true"},
                                 {"rigidIndexPerPoint", "0 0 1 1"},
                                 {"geometricStiffness", "Exact"}});
        simpleapi::createObject(pointsNode, "UniformMass", {{"vertexMass", "0.2"}});
        simpleapi::createObject(pointsNode, "SpringForceField",
                                {{"name", "springs"}, {"spring", "0 2 50 0 1.2  1 3 50 0 1.9"}});
        simpleapi::createObject(pointsNode, "UniformVelocityDampingForceField",
                                {{"dampingCoefficient", "0.4"}, {"implicit", "true"}});
        simpleapi::createObject(pointsNode, "EdgeSetTopologyContainer",
                                {{"name", "topology"}, {"edges", "0 2  1 3"}});

        const auto distancesNode = simpleapi::createChild(pointsNode, "distances");
        simpleapi::createObject(distancesNode, "MechanicalObject",
                                {{"name", "dofs"}, {"template", "Vec1"}});
        simpleapi::createObject(distancesNode, "DistanceMapping",
                                {{"topology", "@../topology"},
                                 {"restLengths", "1.2 1.7"},
                                 {"geometricStiffness", "Exact"}});
        simpleapi::createObject(distancesNode, "ConstantForceField",
                                {{"template", "Vec1"}, {"indices", "0 1"}, {"forces", "3 -2"}});
        simpleapi::createObject(distancesNode, "RestShapeSpringsForceField",
                                {{"template", "Vec1"}, {"stiffness", "20"}});

        simpleapi::createObject(root, "SpringForceField",
                                {{"name", "interactionSprings"},
                                 {"object1", "@deformable/dofs"},
                                 {"object2", "@rigid/points/dofs"},
                                 {"spring", "11 1 80 0 1.5  10 0 80 0 2"}});
    }

    /// Move the independent DoFs to a configuration depending on the step. The sparsity pattern
    /// of the matrix does not change, but its values do.
    void move(unsigned int step) const
    {
        auto x = helper::getWriteAccessor(*deformable->write(core::vec_id::write_access::position));
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            x[i] = deformableRestPositions[i] +
                   0.05 * std::sin(1.3 * i + step) * type::Vec3(1, 0.5, -0.3);
        }

        auto r = helper::getWriteAccessor(*rigid->write(core::vec_id::write_access::position));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            r[i].getCenter() =
                rigidRestPositions[i].getCenter() + 0.02 * step * type::Vec3(1, -1, 0.5);
            r[i].getOrientation() =
                type::Quat<SReal>(type::Vec3(1, 2, 3 * i).normalized(), 0.1 * step + 0.2 * i);
        }
    }
};

}  // namespace sofa::component::linearsystem::testing
