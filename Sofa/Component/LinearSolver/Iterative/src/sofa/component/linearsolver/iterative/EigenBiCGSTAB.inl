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
#include <sofa/component/linearsolver/iterative/EigenBiCGSTAB.h>
#include <sofa/helper/ScopedAdvancedTimer.h>

#include <cmath>
#include <type_traits>

namespace sofa::component::linearsolver::iterative
{

template<class TMatrix, class TVector>
EigenBiCGSTAB<TMatrix, TVector>::EigenBiCGSTAB()
    : d_preconditioner(initData(&d_preconditioner, PreconditionerType("Diagonal"), "preconditioner", ("Preconditioner of the iterations:\n" + PreconditionerType::dataDescription()).c_str()))
    , d_ILUTDropTolerance(initData(&d_ILUTDropTolerance, Eigen::NumTraits<Real>::dummy_precision(), "ILUTDropTolerance", "Threshold below which entries of the IncompleteLUT factors are dropped. Defaults to Eigen's."))
    , d_ILUTFillFactor(initData(&d_ILUTFillFactor, 10, "ILUTFillFactor", "Maximum number of entries kept per row of the IncompleteLUT factors, as a multiple of the average number per row of the matrix. Defaults to Eigen's."))
{
}

template<class TMatrix, class TVector>
void EigenBiCGSTAB<TMatrix, TVector>::init()
{
    Inherit1::init();

    if (d_ILUTFillFactor.getValue() < 1)
    {
        msg_error() << "ILUTFillFactor must be at least 1, got " << d_ILUTFillFactor.getValue();
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }

    this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
}

template<class TMatrix, class TVector>
template<std::size_t Id>
void EigenBiCGSTAB<TMatrix, TVector>::selectPreconditioner(const std::size_t selectedId)
{
    if (selectedId == Id)
    {
        m_eigenSolver.template emplace<Id>();
    }
    else
    {
        if constexpr (Id > 0)
        {
            selectPreconditioner<Id - 1>(selectedId);
        }
    }
}

template<class TMatrix, class TVector>
void EigenBiCGSTAB<TMatrix, TVector>::invert(Matrix& A)
{
    if (this->isComponentStateInvalid()) return;

    {
        SCOPED_TIMER_VARNAME(copyTimer, "copyMatrixData");
        m_csrMatrix.copyNonZeros(A);
        m_csrMatrix.compress();
    }

    m_csrMatrix.fullRows();

    if (m_csrMatrix.rowBegin.size() != static_cast<std::size_t>(m_csrMatrix.rows()) + 1)
    {
        msg_error() << "Cannot solve a matrix of size " << m_csrMatrix.rows() << "x"
                    << m_csrMatrix.cols() << " described by " << m_csrMatrix.rowBegin.size()
                    << " row offsets (" << m_csrMatrix.rows() + 1 << " expected)"
                    << ": it likely contains entries outside its bounds.";
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }

    const EigenSparseMatrixMap map(m_csrMatrix.rows(), m_csrMatrix.cols(), m_csrMatrix.getColsValue().size(),
                                   reinterpret_cast<typename EigenSparseMatrixMap::StorageIndex*>(m_csrMatrix.rowBegin.data()),
                                   reinterpret_cast<typename EigenSparseMatrixMap::StorageIndex*>(m_csrMatrix.colsIndex.data()),
                                   m_csrMatrix.colsValue.data());

    bool analyzePattern = m_analysedRowBegin != m_csrMatrix.rowBegin || m_analysedColsIndex != m_csrMatrix.colsIndex;

    // A preconditioner changed at run time needs a new solver and a new pattern analysis
    const std::size_t selectedId = d_preconditioner.getValue();
    if (selectedId != m_eigenSolver.index())
    {
        selectPreconditioner<std::variant_size_v<decltype(m_eigenSolver)> - 1>(selectedId);
        analyzePattern = true;
    }

    const auto computePreconditioner = [this, &map, analyzePattern](auto& solver)
    {
        if constexpr (std::is_same_v<typename std::decay_t<decltype(solver)>::Preconditioner, typename IncompleteLUTPreconditioner::EigenType>)
        {
            solver.preconditioner().setDroptol(d_ILUTDropTolerance.getValue());
            solver.preconditioner().setFillfactor(d_ILUTFillFactor.getValue());
        }

        if (analyzePattern)
        {
            SCOPED_TIMER_VARNAME(patternAnalysisTimer, "patternAnalysis");
            solver.analyzePattern(map);
        }

        {
            SCOPED_TIMER_VARNAME(preconditionerTimer, "computePreconditioner");
            solver.factorize(map);
        }

        // Eigen reports a row with no entry at all as a numerical issue
        if (solver.info() != Eigen::Success)
        {
            msg_error() << "Cannot compute the preconditioner: the matrix has an empty row.";
            this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        }
    };
    std::visit(computePreconditioner, m_eigenSolver);

    if (analyzePattern)
    {
        m_analysedRowBegin = m_csrMatrix.rowBegin;
        m_analysedColsIndex = m_csrMatrix.colsIndex;
    }
}

template<class TMatrix, class TVector>
void EigenBiCGSTAB<TMatrix, TVector>::solve(Matrix& A, Vector& x, Vector& b)
{
    SOFA_UNUSED(A);

    if (this->isComponentStateInvalid()) return;

    EigenVectorMap xMap(x.ptr(), x.size());
    EigenVectorMap bMap(b.ptr(), b.size());

    // The tolerance bounds |r|²/|b|², while Eigen bounds |r|/|b|
    const Real tolerance = d_tolerance.getValue();
#if SOFA_EIGEN_BICGSTAB_USES_ABSOLUTE_TOLERANCE
    const Real eigenTolerance = std::sqrt(tolerance) * bMap.stableNorm();
#else
    const Real eigenTolerance = std::sqrt(tolerance);
#endif

    const auto solveSystem = [this, &xMap, &bMap, tolerance, eigenTolerance](auto& solver)
    {
        solver.setMaxIterations(d_maxIter.getValue());
        solver.setTolerance(eigenTolerance);

        {
            SCOPED_TIMER_VARNAME(solveTimer, "EigenBiCGSTAB::solve");
            xMap = solver.solveWithGuess(bMap, xMap);
        }

        const Real error = solver.error() * solver.error();
        msg_info() << "Solved in " << solver.iterations() << " iterations, sqr(|r|)/sqr(|b|) = " << error;
        msg_warning_when(error > tolerance)
            << "Did not converge: sqr(|r|)/sqr(|b|) = " << error << " after "
            << solver.iterations() << " iterations, for a tolerance of " << tolerance;
    };
    std::visit(solveSystem, m_eigenSolver);
}

} // namespace sofa::component::linearsolver::iterative
