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
#include <sofa/component/linearsolver/iterative/config.h>

#include <sofa/component/linearsolver/iterative/MatrixLinearSolver.h>
#include <sofa/core/behavior/IterativeSolver.h>
#include <sofa/helper/SelectableItem.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sofa/linearalgebra/FullVector.h>

#include <Eigen/SparseCore>
#include <Eigen/IterativeLinearSolvers>

#include <array>
#include <type_traits>
#include <variant>

/**
 * \brief Eigen's BiCGSTAB stops on a different convergence indicator depending on the release:
 * - Eigen 5.0.x: on the absolute residual |r|
 * - Previous releases: on the relative residual |r|/|b|
 *
 * \see https://gitlab.com/libeigen/eigen/-/work_items/3058
 *
 * \note Master is back to the relative residual, not yet released
 * (https://gitlab.com/libeigen/eigen/-/commit/93ff388841b11694bc16dfbd79bcf6136383a376)
 */
#define SOFA_EIGEN_BICGSTAB_USES_ABSOLUTE_TOLERANCE \
    (EIGEN_VERSION_AT_LEAST(5, 0, 0) && !EIGEN_VERSION_AT_LEAST(5, 1, 0))

namespace sofa::component::linearsolver::iterative
{

/**
 * \brief Linear system solver using the stabilized bi-conjugate gradient (BiCGSTAB) of Eigen.
 *
 * BiCGSTAB extends the conjugate gradient method to non-symmetric matrices.
 *
 * \tparam TMatrix Type of the assembled system matrix
 * \tparam TVector Type of the right-hand side and solution vectors
 */
template<class TMatrix, class TVector>
class EigenBiCGSTAB : public sofa::component::linearsolver::MatrixLinearSolver<TMatrix, TVector>,
                      public sofa::core::behavior::IterativeSolver
{
public:
    SOFA_CLASS2(SOFA_TEMPLATE2(EigenBiCGSTAB, TMatrix, TVector),
                SOFA_TEMPLATE2(sofa::component::linearsolver::MatrixLinearSolver, TMatrix, TVector),
                sofa::core::behavior::IterativeSolver);

    using Matrix = TMatrix;
    using Vector = TVector;
    using Real = typename Matrix::Real;
    using EigenSparseMatrix = Eigen::SparseMatrix<Real, Eigen::RowMajor>;

    struct IdentityPreconditioner
    {
        using EigenType = Eigen::IdentityPreconditioner;
        static constexpr sofa::helper::Item getItem()
        {
            return {"Identity", "No preconditioning"};
        }
    };

    struct DiagonalPreconditioner
    {
        using EigenType = Eigen::DiagonalPreconditioner<Real>;
        static constexpr sofa::helper::Item getItem()
        {
            return {"Diagonal", "Jacobi preconditioner"};
        }
    };

    struct IncompleteLUTPreconditioner
    {
        using EigenType = Eigen::IncompleteLUT<Real>;
        static constexpr sofa::helper::Item getItem()
        {
            return {"IncompleteLUT", "Incomplete LU factorization with dual threshold (ILUT)"};
        }
    };

    template<class... Preconditioners>
    struct PreconditionerSet
    {
        using EigenSolverVariant = std::variant<Eigen::BiCGSTAB<EigenSparseMatrix, typename Preconditioners::EigenType>...>;

        struct PreconditionerType final : sofa::helper::SelectableItem<PreconditionerType>
        {
            using sofa::helper::SelectableItem<PreconditionerType>::SelectableItem;
            using sofa::helper::SelectableItem<PreconditionerType>::operator=;
            using sofa::helper::SelectableItem<PreconditionerType>::operator==;
            static constexpr std::array s_items{Preconditioners::getItem()...};
            static_assert(std::is_same_v<typename decltype(s_items)::value_type, sofa::helper::Item>);
        };
    };

    using AvailablePreconditioners = PreconditionerSet<IdentityPreconditioner, DiagonalPreconditioner, IncompleteLUTPreconditioner>;
    using PreconditionerType = typename AvailablePreconditioners::PreconditionerType;

    Data<PreconditionerType> d_preconditioner; ///< Preconditioner of the iterations
    Data<Real> d_ILUTDropTolerance; ///< Threshold below which entries of the IncompleteLUT factors are dropped. Defaults to Eigen's.
    Data<int> d_ILUTFillFactor; ///< Maximum number of entries kept per row of the IncompleteLUT factors, as a multiple of the average number per row of the matrix. Defaults to Eigen's.

    void init() override;

    /**
     * @brief Hands A to the Eigen solver and computes the preconditioner from it.
     *
     * The non-zero entries of A are copied into a matrix that Eigen reads in place. Eigen
     * computes the preconditioner in two steps:
     * - an analysis of the sparsity pattern of A: a fill-reducing ordering for IncompleteLUT,
     *   nothing for the others. It only runs again when the sparsity pattern of A, or the
     *   selected preconditioner, changes.
     * - a factorization from the values of A.
     *
     * @param A The system matrix.
     */
    void invert(Matrix& A) override;

    /**
     * @brief Solves A x = b with BiCGSTAB, using the preconditioner computed by invert().
     *
     * @param A The system matrix (unused: the solver works on the matrix given to invert()).
     * @param x On input, the initial guess. On output, the solution.
     * @param b The right-hand side.
     */
    void solve(Matrix& A, Vector& x, Vector& b) override;

    bool supportNonSymmetricSystem() const override { return true; }

    static const std::string GetCustomTemplateName()
    {
        return TMatrix::Name();
    }

protected:
    EigenBiCGSTAB();

    using EigenSparseMatrixMap = Eigen::Map<EigenSparseMatrix>;
    using EigenVectorMap = Eigen::Map<Eigen::Matrix<Real, Eigen::Dynamic, 1>>;

    /// Replaces m_eigenSolver by a BiCGSTAB instance using the selected preconditioner.
    template<std::size_t Id>
    void selectPreconditioner(std::size_t selectedId);

    /// Copy of the system matrix in standard CSR form. The Eigen solver keeps pointers to its arrays.
    sofa::linearalgebra::CompressedRowSparseMatrix<Real> m_csrMatrix;

    /// Sparsity pattern of m_csrMatrix at the last analyzePattern(), compared in invert() to
    /// skip the analysis when the pattern is unchanged.
    typename sofa::linearalgebra::CompressedRowSparseMatrix<Real>::VecIndex m_analysedRowBegin;
    typename sofa::linearalgebra::CompressedRowSparseMatrix<Real>::VecIndex m_analysedColsIndex;

    /// Eigen's BiCGSTAB with the selected preconditioner.
    typename AvailablePreconditioners::EigenSolverVariant m_eigenSolver;
};

#if !defined(SOFA_COMPONENT_LINEARSOLVER_ITERATIVE_EIGENBICGSTAB_CPP)
extern template class SOFA_COMPONENT_LINEARSOLVER_ITERATIVE_API EigenBiCGSTAB<linearalgebra::CompressedRowSparseMatrix<SReal>, linearalgebra::FullVector<SReal>>;
#endif

} // namespace sofa::component::linearsolver::iterative
