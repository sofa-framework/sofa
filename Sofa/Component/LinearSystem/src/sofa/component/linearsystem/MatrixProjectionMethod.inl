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
#include <sofa/component/linearsystem/MatrixProjectionMethod.h>
#include <sofa/core/BaseMapping.h>
#include <sofa/core/behavior/BaseMechanicalState.h>
#include <sofa/core/ConstraintParams.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/simulation/mechanicalvisitor/MechanicalResetConstraintVisitor.h>
#include <sofa/core/behavior/LinearSolver.h>
#include <set>


namespace sofa::component::linearsystem
{

template <class TMatrix>
MatrixProjectionMethod<TMatrix>::~MatrixProjectionMethod() = default;

template <class TMatrix>
MatrixProjectionMethod<TMatrix>::MatrixProjectionMethod()
    : d_areJacobiansConstant(initData(&d_areJacobiansConstant, false, "areJacobiansConstant", "True if mapping jacobians are considered constant over time. They are computed only the first time."))
{}

template <class TMatrix>
void MatrixProjectionMethod<TMatrix>::reinit()
{
    Inherit1::reinit();

    //cached jacobians are invalidated
    m_mappingJacobians.reset();
    m_compactJacobians.clear();
}

template <class TMatrix>
MatrixProjectionMethod<TMatrix>::MatrixProjectionMethod(
    const PairMechanicalStates& states) : MatrixProjectionMethod()
{
    this->setPairStates(states);
}

template <class TMatrix>
std::shared_ptr<MappedMatrix> MatrixProjectionMethod<TMatrix>::createMappedMatrix() const
{
    return std::make_shared<TypedMappedMatrix<TMatrix> >();
}

template <class TMatrix>
bool MatrixProjectionMethod<TMatrix>::supports(const PairMechanicalStates& pairStates) const
{
    return std::all_of(pairStates.begin(), pairStates.end(), [](const auto* mstate)
    {
        return mstate && mstate->getMatrixBlockSize() % Traits::BlockSize == 0;
    });
}

template <class TMatrix>
bool MatrixProjectionMethod<TMatrix>::computeMatrixJacobians(
    const core::MechanicalParams* mparams, const simulation::MappingGraph& mappingGraph,
    Storage& matrixToProject)
{
    if (!m_mappingJacobians.has_value() || !d_areJacobiansConstant.getValue())
    {
        m_compactJacobians.clear();

        auto* rowState = this->l_mechanicalStates[0];
        auto* colState = this->l_mechanicalStates[1];

        if (rowState == colState)
        {
            // same state on both sides: one Jacobian, built for the union of
            // the row and column DoFs
            const auto J = computeJacobiansFrom(
                rowState, mparams, mappingGraph, matrixToProject, AffectedSide::Both);
            if (!J)
            {
                m_mappingJacobians.reset();
                return false;
            }

            m_mappingJacobians.emplace(
                sofa::type::fixed_array<simulation::MappingJacobians<JacobianMatrix>, 2>({*J, *J}));
        }
        else
        {
            // coupling term: rows index the first state, columns the second
            const auto J0 = computeJacobiansFrom(
                rowState, mparams, mappingGraph, matrixToProject, AffectedSide::Rows);
            const auto J1 = J0 ? computeJacobiansFrom(
                colState, mparams, mappingGraph, matrixToProject, AffectedSide::Columns) : std::nullopt;
            if (!J0 || !J1)
            {
                m_mappingJacobians.reset();
                return false;
            }

            m_mappingJacobians.emplace(
                sofa::type::fixed_array<simulation::MappingJacobians<JacobianMatrix>, 2>({*J0, *J1}));
        }
    }
    return true;
}

template <class TMatrix>
void MatrixProjectionMethod<TMatrix>::computeMatrixProduct(
    const simulation::MappingGraph& mappingGraph, Storage& matrixToProject, linearalgebra::BaseMatrix* globalMatrix)
{
    if (Traits::isStructurallyEmpty(matrixToProject))
    {
        return;
    }

    const PairMechanicalStates mstatePair { this->l_mechanicalStates[0], this->l_mechanicalStates[1] };

    const auto checkSize = [this](const std::string_view name, const auto& matrix,
        const core::behavior::BaseMechanicalState* rowState, const core::behavior::BaseMechanicalState* colState)
    {
        const bool isValid = sofa::Size(matrix.rowSize()) == rowState->getMatrixSize()
            && sofa::Size(matrix.colSize()) == colState->getMatrixSize();
        msg_error_when(!isValid) << "[" << name << "] Incompatible matrix size "
            << matrix.rowSize() << "x" << matrix.colSize() << ", expected "
            << rowState->getMatrixSize() << "x" << colState->getMatrixSize()
            << ". The matrix is not projected.";
        return isValid;
    };

    if (!checkSize("K", matrixToProject, mstatePair[0], mstatePair[1]))
    {
        return;
    }

    const auto inputs1 = mappingGraph.getTopMostMechanicalStates(mstatePair[0]);
    const auto inputs2 = mappingGraph.getTopMostMechanicalStates(mstatePair[1]);

    std::set< std::pair<core::behavior::BaseMechanicalState*, core::behavior::BaseMechanicalState*> > uniquePairs;
    for (auto* a : inputs1)
    {
        for (auto* b : inputs2)
        {
            uniquePairs.insert({a, b});
        }
    }

    for (const auto& [a, b] : uniquePairs)
    {
        const auto J0 = (*m_mappingJacobians)[0].getJacobianFrom(a);
        const auto J1 = (*m_mappingJacobians)[1].getJacobianFrom(b);

        if ((J0 && !checkSize("J0", *J0, mstatePair[0], a)) ||
            (J1 && !checkSize("J1", *J1, mstatePair[1], b)))
        {
            continue;
        }

        const type::Vec2u positionInGlobalMatrix = mappingGraph.getPositionInGlobalMatrix(a, b);

#ifndef NDEBUG
        // check if the projected matrix fits in globalMatrix
        const auto lastRow = positionInGlobalMatrix[0] + (J0 ? J0->colSize() : matrixToProject.rowSize());
        const auto lastCol = positionInGlobalMatrix[1] + (J1 ? J1->colSize() : matrixToProject.colSize());
        if (lastRow > static_cast<std::size_t>(globalMatrix->rowSize()) ||
            lastCol > static_cast<std::size_t>(globalMatrix->colSize()))
        {
            msg_error() << "A projected matrix placed at (" << positionInGlobalMatrix
                << ") and ending at (" << lastRow << " " << lastCol
                << ") does not fit into the global matrix of size "
                << globalMatrix->rowSize() << "x" << globalMatrix->colSize()
                << ". It is ignored.";
            continue;
        }
#endif

        this->addProjection(matrixToProject, J0.get(), J1.get(), *globalMatrix, positionInGlobalMatrix);
    }
}

template <class TMatrix>
void MatrixProjectionMethod<TMatrix>::addProjection(Storage& K, const JacobianMatrix* J0,
    const JacobianMatrix* J1, linearalgebra::BaseMatrix& globalMatrix,
    const type::Vec2u& positionInGlobalMatrix)
{
    if (!addProjectionIfDense(K, J0, J1, globalMatrix, positionInGlobalMatrix))
    {
        Traits::addProjection(K, J0, J1, globalMatrix, positionInGlobalMatrix);
    }
}

template <class TMatrix>
bool MatrixProjectionMethod<TMatrix>::addProjectionIfDense(Storage& K, const JacobianMatrix* J0,
    const JacobianMatrix* J1, linearalgebra::BaseMatrix& globalMatrix,
    const type::Vec2u& positionInGlobalMatrix)
{
    if constexpr (requires { Traits::visitEntries(K, [](auto, auto, auto){}); })
    {
        if (!J0 || !J1 || J0->colsValue.empty() || J1->colsValue.empty())
        {
            return false;
        }

        const ProjectionLocation location {
            positionInGlobalMatrix[0], positionInGlobalMatrix[1],
            static_cast<sofa::Size>(J0->colSize()), static_cast<sofa::Size>(J1->colSize()) };
        const auto [it, isFirstProjection] = m_isProjectionDense.try_emplace(location, false);
        if (isFirstProjection)
        {
            it->second = isMostlyDense(*J0) && isMostlyDense(*J1);
        }

        if (it->second)
        {
            const auto& compactJ0 = m_compactJacobians.try_emplace(J0, *J0).first->second;
            const auto& compactJ1 = m_compactJacobians.try_emplace(J1, *J1).first->second;
            addDenseProjection<Traits>(K, compactJ0, compactJ1, globalMatrix, positionInGlobalMatrix);
            return true;
        }
    }
    return false;
}

template <class TMatrix>
void MatrixProjectionMethod<TMatrix>::projectMatrixToGlobalMatrix(const core::MechanicalParams* mparams,
    const simulation::MappingGraph& mappingGraph,
    MappedMatrix& matrixToProject, linearalgebra::BaseMatrix* globalMatrix)
{
    auto* typedMatrix = dynamic_cast<TypedMappedMatrix<TMatrix>*>(&matrixToProject);
    if (!typedMatrix)
    {
        msg_error() << "The matrix to project has not been created by this type of projection method. "
                       "The matrix is not projected.";
        return;
    }

    Storage& matrix = typedMatrix->getStorage();
    if (!computeMatrixJacobians(mparams, mappingGraph, matrix))
    {
        // the product J^T K J is undefined: K does not match the size of its states
        return;
    }
    computeMatrixProduct(mappingGraph, matrix, globalMatrix);
}

template <class TMatrix>
auto MatrixProjectionMethod<TMatrix>::identifyAffectedDoFs(
    core::behavior::BaseMechanicalState* mstate, const Storage& matrix, AffectedSide side) -> AffectedDoFs
{
    const auto blockSize = static_cast<sofa::SignedIndex>(mstate->getMatrixBlockSize());
    const auto nbDofs = static_cast<sofa::SignedIndex>(mstate->getSize());

    const bool useRows    = (side == AffectedSide::Rows    || side == AffectedSide::Both);
    const bool useColumns = (side == AffectedSide::Columns || side == AffectedSide::Both);

    AffectedDoFs result;
    std::set<unsigned int> setAffectedDoFs;
    std::optional<sofa::SignedIndex> firstOutOfRange;

    const auto insertDof = [&](sofa::SignedIndex index)
    {
        const sofa::SignedIndex dofId = index / blockSize;
        if (index < 0 || dofId >= nbDofs)
        {
            ++result.nbOutOfRange;
            if (!firstOutOfRange)
            {
                firstOutOfRange = index;
            }
            return;
        }
        setAffectedDoFs.insert(static_cast<unsigned int>(dofId));
    };

    if (useRows)
    {
        Traits::visitRows(matrix, insertDof);
    }
    if (useColumns)
    {
        Traits::visitColumns(matrix, insertDof);
    }

    if (result.nbOutOfRange > 0)
    {
        msg_error() << result.nbOutOfRange << " matrix index(es) map to a DoF which is out of range for state '"
                    << mstate->getPathName() << "' (size " << nbDofs << ", block size " << blockSize
                    << "), the first one being index " << *firstOutOfRange
                    << ". The matrix is not projected.";
    }

    result.dofs.assign(setAffectedDoFs.begin(), setAffectedDoFs.end());
    return result;
}

template <class TMatrix>
auto MatrixProjectionMethod<TMatrix>::computeJacobiansFrom(
    core::behavior::BaseMechanicalState* mstate, const core::MechanicalParams* mparams,
    const simulation::MappingGraph& mappingGraph, Storage& matrix, AffectedSide side)
    -> std::optional<simulation::MappingJacobians<JacobianMatrix>>
{
    core::ConstraintParams cparams(*mparams);

    simulation::MappingJacobians<JacobianMatrix> jacobians(*mstate);

    // optimisation to build only the relevant entries of the jacobian matrices
    // The relevant entries are the ones that have an influence on the result
    // of the product J^T * K * J.
    // J does not need to be fully computed if K is sparse.
    // The affected DoFs are identified even for unmapped states, to detect a matrix
    // which does not match the size of its state.
    Traits::finalize(matrix);
    const AffectedDoFs affectedDoFs = identifyAffectedDoFs(mstate, matrix, side);
    if (affectedDoFs.nbOutOfRange > 0)
    {
        return std::nullopt;
    }

    if (!mappingGraph.hasAnyMappingInput(mstate) || affectedDoFs.dofs.empty())
    {
        return jacobians;
    }

    auto mappingJacobianId = sofa::core::vec_id::write_access::mappingJacobian;
    simulation::mechanicalvisitor::MechanicalResetConstraintVisitor(&cparams).execute(this->getSolveContext());
    mstate->buildIdentityBlocksInJacobian(affectedDoFs.dofs, mappingJacobianId);

    // apply the mappings from the bottom to the top, so it builds the jacobian
    // matrices, transforming the space from the input DoFs to the space of the
    // top most DoFs
    const auto parentMappings = mappingGraph.getBottomUpMappingsFrom(mstate);
    for (auto* mapping : parentMappings)
    {
        mapping->applyJT(&cparams, mappingJacobianId, mappingJacobianId);
    }

    // copy the jacobian matrix stored in the mechanical states into a local
    // matrix data structure
    const auto inputs = mappingGraph.getTopMostMechanicalStates(mstate);
    for (auto* input : inputs)
    {
        auto J = std::make_shared<JacobianMatrix>();
        jacobians.addJacobianToTopMostParent(J, input);
        J->resize(mstate->getMatrixSize(), input->getMatrixSize());
        unsigned int offset {};
        input->copyToBaseMatrix(J.get(), mappingJacobianId, offset);

        //set the sizes again because in some cases they are changed in copyToBaseMatrix
        J->nCol = input->getMatrixSize();
        J->nRow = mstate->getMatrixSize();
        J->nBlockCol = J->nCol;
        J->nBlockRow = J->nRow;

        J->fullRows();
    }

    return jacobians;
}

template <class TMatrix>
core::objectmodel::BaseContext* MatrixProjectionMethod<TMatrix>::getSolveContext()
{
    auto* linearSolver = this->getContext()->template get<sofa::core::behavior::LinearSolver>(core::objectmodel::BaseContext::Local);
    if (linearSolver)
    {
        return linearSolver->getContext();
    }
    linearSolver = this->getContext()->template get<sofa::core::behavior::LinearSolver>(core::objectmodel::BaseContext::SearchUp);
    if (linearSolver)
    {
        return linearSolver->getContext();
    }

    return this->getContext();
}

}
