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
#include <sofa/component/constraint/lagrangian/model/UnilateralConstraintResolution.h>
#include <sofa/component/constraint/lagrangian/solver/NNCGConstraintSolver.h>
#include <sofa/testing/BaseTest.h>
#include <sofa/type/Vec.h>

#include <array>
#include <cmath>
#include <limits>
#include <string>

namespace
{

using sofa::component::constraint::lagrangian::model::UnilateralConstraintResolutionWithFriction;
using sofa::component::constraint::lagrangian::solver::GenericConstraintProblem;
using sofa::component::constraint::lagrangian::solver::NNCGConstraintSolver;
using sofa::type::Vec3;

/**
 * Solves the contacts of a rigid box thrown on the floor, with friction. There is one contact at each of
 * its four lower corners. They depend on each other, so that it takes several iterations to solve them.
 */
struct NNCGConstraintSolver_test : public sofa::testing::BaseTest
{
    static constexpr int nbContacts = 4;
    static constexpr int nbLines = 3 * nbContacts;
    static constexpr SReal mu = 0.5;

    NNCGConstraintSolver::SPtr solver = sofa::core::objectmodel::New<NNCGConstraintSolver>();
    GenericConstraintProblem problem { solver.get() };

    void solve(SReal mass, SReal tolerance, int maxIterations, const Vec3& freeMotion = { 0.3, -0.1, 0.1 })
    {
        const Vec3 halfSize { 0.2, 0.1, 0.1 };
        const std::array<Vec3, 3> directions { Vec3{0, 1, 0}, Vec3{1, 0, 0}, Vec3{0, 0, 1} }; // normal, tangents
        const std::array<Vec3, nbContacts> corners {
            Vec3{-halfSize[0], -halfSize[1], -halfSize[2]}, Vec3{-halfSize[0], -halfSize[1], halfSize[2]},
            Vec3{ halfSize[0], -halfSize[1], -halfSize[2]}, Vec3{ halfSize[0], -halfSize[1], halfSize[2]} };

        const Vec3 h2 = halfSize.linearProduct(halfSize);
        const Vec3 inertia = Vec3{h2[1] + h2[2], h2[0] + h2[2], h2[0] + h2[1]} * (mass / 3);

        problem.clear(nbLines);
        for (int i = 0; i < nbLines; ++i)
        {
            const Vec3& corner = corners[i / 3];
            const Vec3& direction = directions[i % 3];
            problem.dFree[i] = freeMotion * direction;

            // displacement of the corner, due to a unit force on each of the corners
            for (int j = 0; j < nbLines; ++j)
            {
                const Vec3& force = directions[j % 3];
                const Vec3 rotation = cross(corners[j / 3], force).linearDivision(inertia);
                problem.W[i][j] = (force / mass + cross(rotation, corner)) * direction;
            }
        }
        for (int i = 0; i < nbContacts; ++i)
        {
            problem.constraintsResolutions[3 * i] = new UnilateralConstraintResolutionWithFriction(mu);
        }

        solver->d_maxIt.setValue(maxIterations);
        problem.maxIterations = maxIterations;
        problem.tolerance = tolerance;
        solver->doSolve(&problem);
    }

    /// The error is the sum over all the lines, and so is the tolerance.
    bool hasConverged() const { return problem.currentError < problem.tolerance * nbLines; }

    /// A contact only pushes, and its friction is at most mu times as strong
    void checkCoulombLaw()
    {
        for (int i = 0; i < nbLines; i += 3)
        {
            const SReal normalForce = problem.f[i];
            const SReal friction = std::hypot(problem.f[i + 1], problem.f[i + 2]);
            EXPECT_GE(normalForce, 0) << "contact " << i / 3;
            EXPECT_LE(friction, mu * normalForce * (1 + 10 * std::numeric_limits<SReal>::epsilon())) << "contact " << i / 3;
        }
    }

    /// The box ends up lying on the floor
    void checkGaps()
    {
        for (int i = 0; i < nbLines; i += 3)
        {
            SReal gap = problem.dFree[i];
            for (int j = 0; j < nbLines; ++j)
            {
                gap += problem.W[i][j] * problem.f[j];
            }
            EXPECT_NEAR(gap, 0, 1e-3) << "contact " << i / 3;
        }
    }
};

TEST_F(NNCGConstraintSolver_test, convergence)
{
    solve(100_sreal, 1e-5_sreal, 1000);
    EXPECT_TRUE(hasConverged());
    checkCoulombLaw();
    checkGaps();
}

/// The mass of the box changes the scale of the forces, but not the displacements that they cause. A light box
/// must be solved like a heavy one, although a tiny force is enough to move it.
TEST_F(NNCGConstraintSolver_test, convergenceDoesNotDependOnMass)
{
    solve(1024_sreal, 1e-6_sreal, 1000);
    EXPECT_TRUE(hasConverged());
    const int iterations = problem.currentIterations;

    solve(1_sreal / 1024, 1e-6_sreal, 1000); // powers of two, so that the rounding errors are the same
    EXPECT_TRUE(hasConverged());
    EXPECT_EQ(problem.currentIterations, iterations);
    checkCoulombLaw();
    checkGaps();
}

/// Forces returned because the maximum number of iterations is reached
TEST_F(NNCGConstraintSolver_test, coulombLawAtMaxIterations)
{
    for (int maxIterations = 1; maxIterations <= 10; ++maxIterations)
    {
        SCOPED_TRACE("maxIterations = " + std::to_string(maxIterations));
        solve(1_sreal, 1e-12_sreal, maxIterations);
        EXPECT_EQ(problem.currentIterations, maxIterations);
        checkCoulombLaw();
    }
}

/// Forces returned because an iteration no longer changes them, although the tolerance, zero, is never reached
TEST_F(NNCGConstraintSolver_test, stagnation)
{
    solve(1_sreal, 0_sreal, 1000);
    EXPECT_LT(problem.currentIterations, 1000);
    checkCoulombLaw();
    checkGaps();
}

/// Same as above when the box leaves the floor: the forces are zero from the start
TEST_F(NNCGConstraintSolver_test, stagnationOfNullForces)
{
    solve(1_sreal, 0_sreal, 1000, { 0, 0.1, 0 });
    EXPECT_LT(problem.currentIterations, 1000);
    for (int i = 0; i < nbLines; ++i)
    {
        EXPECT_EQ(problem.f[i], 0) << "line " << i;
    }
}

} // namespace
