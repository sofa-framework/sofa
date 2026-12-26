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
#include <sofa/component/linearsolver/preconditioner/config.h>
#include <sofa/component/linearsystem/TypedMatrixLinearSystem.h>
#include <sofa/core/behavior/BaseRotationFinder.h>

namespace sofa::component::linearsolver::preconditioner
{

/**
 * Linear system whose matrix R contains the rotation of each node, used by a WarpPreconditioner to
 * warp another linear system (the main system).
 *
 * The matrix of the main system is assembled only from time to time. If the main solver factorized
 * the matrix A0, assembled in a configuration where the rotations of the nodes were R0, the current
 * matrix is approximated by R * A0 * R^T, where R = Rcurrent * R0^T are the rotations since the
 * assembly of A0.
 */
template<class TMatrix, class TVector>
class RotationMatrixSystem : public linearsystem::TypedMatrixLinearSystem<TMatrix, TVector>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE2(RotationMatrixSystem, TMatrix, TVector), SOFA_TEMPLATE2(linearsystem::TypedMatrixLinearSystem, TMatrix, TVector));

    Data<unsigned int> d_assemblingRate;

    SingleLink<MyType, sofa::core::behavior::BaseMatrixLinearSystem, BaseLink::FLAG_STOREPATH | BaseLink::FLAG_STRONGLINK> l_mainAssembledSystem;
    SingleLink<MyType, sofa::core::behavior::BaseRotationFinder, BaseLink::FLAG_STOREPATH | BaseLink::FLAG_STRONGLINK> l_rotationFinder;

    void init() override;
    void bwdInit() override;
    void reset() override;

    /// Assemble the main system if necessary, and compute the current rotations.
    /// updateRotationsSinceFactorization must be called before using the system matrix.
    void buildSystemMatrix(const core::MechanicalParams* mparams) override;

    bool haveDofsChanged() override;

    /// Compute the system matrix: the rotations since the assembly of the matrix factorized by the
    /// main solver.
    /// @param isLastAssembledMatrix true if the main solver relies on the last assembled matrix, false
    /// if it relies on the previous one (see LinearSolver::isFactorizationUpToDate)
    void updateRotationsSinceFactorization(bool isLastAssembledMatrix);

protected:
    RotationMatrixSystem();

    // count the number of steps since the last assembly
    unsigned int m_assemblyCounter {};

    /// Rotations from the rest configuration, computed in the last call to buildSystemMatrix
    TMatrix m_currentRotations;

    /// Rotations from the rest configuration when the main system has been assembled
    /// @{
    TMatrix m_newAssemblyRotations; ///< not yet processed by the main solver
    TMatrix m_lastAssemblyRotations;
    TMatrix m_previousAssemblyRotations;
    /// @}

    bool m_hasNewAssembly { false };
    bool m_isMatrixOutdated { true };
    bool m_isRelativeToLastAssembly { true };

    void reinitAssemblyCounter();

    /// Size of the main system, or 0 if it has not been assembled
    sofa::Size getMainSystemSize() const;

    void computeCurrentRotations(sofa::Size systemSize);
};

#if !defined(SOFA_COMPONENT_LINEARSOLVER_PRECONDITIONER_ROTATIONMATRIXSYSTEM_CPP)
extern template class SOFA_COMPONENT_LINEARSOLVER_PRECONDITIONER_API RotationMatrixSystem< RotationMatrix<SReal>, FullVector<SReal> >;
#endif

}  // namespace sofa::component::linearsolver::preconditioner
