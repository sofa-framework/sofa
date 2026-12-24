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
#include <sofa/component/linearsolver/iterative/MatrixLinearSolver.h>

#include <sofa/simulation/mechanicalvisitor/MechanicalGetConstraintJacobianVisitor.h>
using sofa::simulation::mechanicalvisitor::MechanicalGetConstraintJacobianVisitor;

#include <sofa/core/ObjectFactory.h>
#include <sofa/component/linearsystem/MatrixLinearSystem.inl>

namespace sofa::component::linearsolver
{

using namespace sofa::component::linearsystem;

template<class Matrix, class Vector>
MatrixLinearSolver<Matrix,Vector>::MatrixLinearSolver()
    : Inherit()
    , d_parallelInverseProduct(initData(&d_parallelInverseProduct, false,
                                        "parallelInverseProduct", "Parallelize the computation of the product J*M^{-1}*J^T "
                                                                  "where M is the matrix of the linear system and J is any "
                                                                  "matrix with compatible dimensions"))
    , l_linearSystem(initLink("linearSystem", "The linear system to solve"))
    , invertData()
    , d_factorizationInvalidation(initData(&d_factorizationInvalidation, false, "factorizationInvalidation", "Internal data for the detection of cache invalidation of the matrix factorization"))
{
    d_factorizationInvalidation.setReadOnly(true);
    d_factorizationInvalidation.setDisplayed(false);

    this->addUpdateCallback("parallelInverseProduct", {&d_parallelInverseProduct},
    [this](const core::DataTracker& tracker) -> sofa::core::objectmodel::ComponentState
    {
        SOFA_UNUSED(tracker);
        if (d_parallelInverseProduct.getValue())
        {
            initTaskScheduler();
        }
        return this->d_componentState.getValue();
    },
    {});
}

template<class Matrix, class Vector>
MatrixLinearSolver<Matrix,Vector>::~MatrixLinearSolver() = default;

template<class Matrix, class Vector>
void MatrixLinearSolver<Matrix,Vector>::init()
{
    Inherit1::init();

    checkLinearSystem();

    this->d_componentState.setValue(core::objectmodel::ComponentState::Valid);
}

template <class Matrix, class Vector>
void MatrixLinearSolver<Matrix, Vector, NoThreadManager>::checkLinearSystem()
{
    doCheckLinearSystem<MatrixLinearSystem<Matrix, Vector> >();
}

template <class Matrix, class Vector>
template<class TLinearSystemType>
void MatrixLinearSolver<Matrix, Vector, NoThreadManager>::doCheckLinearSystem()
{
    if (!l_linearSystem)
    {
        sofa::type::vector<TypedMatrixLinearSystem<Matrix, Vector>* > listLinearSystems;
        this->getContext()->getObjects(listLinearSystems);

        listLinearSystems.erase(std::remove(listLinearSystems.begin(), listLinearSystems.end(), nullptr),
                                listLinearSystems.end());

        if (listLinearSystems.empty())
        {
            sofa::type::vector<sofa::core::behavior::BaseMatrixLinearSystem* > listBaseLinearSystems;
            this->getContext()->getObjects(listBaseLinearSystems);

            if (listBaseLinearSystems.empty())
            {
                msg_info() << "A linear system is required, but has not been found. Add a linear system to your scene to "
                    "remove this warning. The list of available linear system components is: ["
                    << sofa::core::ObjectFactory::getInstance()->listClassesDerivedFrom<sofa::core::behavior::BaseMatrixLinearSystem>() << "].\n"
                    << "A component of type " << TLinearSystemType::GetClass()->className << " (template "
                    << TLinearSystemType::GetClass()->templateName << ") will be automatically added for you in Node "
                    << this->getContext()->getPathName() << ".";
            }
            else
            {
                msg_warning() << "A linear system has been found, but not the expected type. "
                    << "Add a linear system with a compatible type to your scene to remove this warning.\n"
                    << "A component of type " << TLinearSystemType::GetClass()->className << " (template "
                    << TLinearSystemType::GetClass()->templateName << ") will be automatically added for you in Node "
                    << this->getContext()->getPathName() << ".";
            }
            createDefaultLinearSystem<TLinearSystemType>();
        }
        else
        {
            sofa::type::vector<MatrixLinearSolver<Matrix, Vector>* > listSolvers;
            this->getContext()->getObjects(listSolvers);

            listSolvers.erase(std::remove(listSolvers.begin(), listSolvers.end(), nullptr),
                              listSolvers.end());

            sofa::type::vector<TypedMatrixLinearSystem<Matrix, Vector>* > notAlreadyAssociated;
            for (auto system : listLinearSystems)
            {
                if (std::none_of(listSolvers.begin(), listSolvers.end(),
                    [system](auto solver)
                    {
                        return solver && solver->l_linearSystem.get() == system;
                    }))
                {
                    notAlreadyAssociated.push_back(system);
                }
            }

            if (notAlreadyAssociated.empty())
            {
                msg_warning() << "A linear system has been found, but it is already associated to another linear solver. "
                    << "A component of type " << TLinearSystemType::GetClass()->className << " (template "
                    << TLinearSystemType::GetClass()->templateName << ") will be automatically added for you in Node "
                    << this->getContext()->getPathName() << ".";
                createDefaultLinearSystem<TLinearSystemType>();
            }
            else
            {
                auto* firstCandidate = *notAlreadyAssociated.begin();
                if (notAlreadyAssociated.size() == 1)
                {
                    msg_info() << "Linear system found: " << firstCandidate->getPathName();
                }
                else
                {
                    msg_warning() << "Several linear systems have been found and are candidates to be associated "
                        << "to this linear solver. The first one in the list is selected. Set the link " << l_linearSystem.getLinkedPath()
                        << " properly to remove this warning.";
                }
                l_linearSystem.set(firstCandidate);
            }
        }
    }

    // this serves as an observer on the matrix to detect when the matrix is re-initialized or cleared
    if (l_linearSystem)
    {
        d_factorizationInvalidation.setParent(&l_linearSystem->d_matrixChanged);
    }
}


template <class Matrix, class Vector>
template <class TLinearSystemType>
void MatrixLinearSolver<Matrix, Vector>::createDefaultLinearSystem()
{
    if (auto system = sofa::core::objectmodel::New<TLinearSystemType>())
    {
        this->getContext()->addObject(system);
        system->setName(
            this->getContext()->getNameHelper().resolveName(system->getClassName(), {}));
        system->f_printLog.setValue(this->f_printLog.getValue());
        l_linearSystem.set(system);
    }
    else
    {
        msg_error() << TLinearSystemType::GetClass()->className << " failed to be instantiated";
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    }
}

template<class Matrix, class Vector>
MatrixInvertData * MatrixLinearSolver<Matrix,Vector>::getMatrixInvertData(linearalgebra::BaseMatrix * /*m*/)
{
    if (invertData==nullptr)
    {
        invertData = std::unique_ptr<MatrixInvertData>(createInvertData());
    }
    return invertData.get();
}

template<class Matrix, class Vector>
MatrixInvertData * MatrixLinearSolver<Matrix,Vector>::createInvertData()
{
    msg_error("MatrixLinearSolver") << "The solver didn't implement MatrixLinearSolver::getMatrixInvertData this function is not available in MatrixLinearSolver, nullptr is return." ;
    return nullptr;
}

template<class Matrix, class Vector>
void MatrixLinearSolver<Matrix,Vector>::solveSystem()
{
    auto* systemMatrix = l_linearSystem->getSystemMatrix();
    if (!systemMatrix)
    {
        msg_error() << "System matrix is not setup properly";
        return;
    }

    // Step 1: Invert the system, e.g. factorization of the matrix
    this->invertIfInvalidated(*systemMatrix);

    // Step 2: Solve the system based on the system inversion
    this->solve(*systemMatrix, *l_linearSystem->getSolutionVector(), *this->l_linearSystem->getRHSVector());
}

template<class Matrix, class Vector>
Vector* MatrixLinearSolver<Matrix,Vector>::createPersistentVector()
{
    return new Vector;
}

template<class Matrix, class Vector>
void MatrixLinearSolver<Matrix,Vector>::deletePersistentVector(Vector* v)
{
    delete v;
}

template<class Matrix, class Vector>
Matrix* MatrixLinearSolver<Matrix,Vector>::createMatrix()
{
    return new Matrix;
}

template<class Matrix, class Vector>
void MatrixLinearSolver<Matrix,Vector>::deleteMatrix(Matrix* v)
{
    delete v;
}

template <class Matrix, class Vector>
void MatrixLinearSolver<Matrix, Vector>::invertSystem()
{
    if (l_linearSystem)
    {
        this->invertIfInvalidated(*l_linearSystem->getSystemMatrix());
    }
}

template <class Matrix, class Vector>
void MatrixLinearSolver<Matrix, Vector, NoThreadManager>::invertIfInvalidated(Matrix& M)
{
    // since this Data is linked to the linear system, the linear system may have modified this value
    if (d_factorizationInvalidation.getValue())
    {
        invert(M);
        d_factorizationInvalidation.setValue(false);
    }
}

template <class Matrix, class Vector>
bool MatrixLinearSolver<Matrix, Vector>::addJMInvJtLocal(Matrix* M, ResMatrixType* result, const JMatrixType* J, const SReal fact)
{
    if (!this->isComponentStateValid())
    {
        return true;
    }

    if (!d_parallelInverseProduct.getValue())
    {
        return singleThreadAddJMInvJtLocal(M, result, J, fact);
    }

    static_assert(std::is_same_v<JMatrixType, linearalgebra::SparseMatrix<Real>>, "This function supposes a SparseMatrix");

    auto* systemMatrix = l_linearSystem->getSystemMatrix();
    if (!systemMatrix)
    {
        msg_error() << "System matrix is not setup properly";
        return false;
    }

    this->invertIfInvalidated(*systemMatrix);

    simulation::TaskScheduler* taskScheduler = simulation::MainTaskSchedulerFactory::createInRegistry();
    assert(taskScheduler);

    // An empty row of J does not contribute to the result: no need to solve the system for it
    sofa::type::vector<typename JMatrixType::Index> nonEmptyRows;
    linearalgebra::forEachRow(*J, [&nonEmptyRows](const auto row, const auto& cols)
    {
        if (!cols.empty())
        {
            nonEmptyRows.push_back(row);
        }
    });

    sofa::type::vector<Vector> rhsVector(nonEmptyRows.size());
    sofa::type::vector<Vector> lhsVector(nonEmptyRows.size());
    sofa::type::vector<Vector> columnResult(nonEmptyRows.size());

    std::mutex mutex;

    simulation::parallelForEach(*taskScheduler, std::size_t{0}, nonEmptyRows.size(),
        [&](const std::size_t i)
        {
            const auto row = nonEmptyRows[i];

            rhsVector[i].resize(J->colSize());
            lhsVector[i].resize(J->colSize());
            columnResult[i].resize(J->rowSize());

            // STEP 1 : put each line of matrix Jt in the right hand term of the system
            // (the vector has just been resized, so it is zero)
            linearalgebra::forEachEntryInRow(*J, row, [&rhs = rhsVector[i]](const auto col, const Real value)
            {
                rhs.set(col, value);
            });

            // STEP 2 : solve the system :
            this->solve(*systemMatrix, lhsVector[i], rhsVector[i]);

            // STEP 3 : project the result using matrix J
            linearalgebra::forEachRow(*J, [&](const auto row2, const auto& cols)
            {
                Real acc = 0;
                linearalgebra::forEachEntryInRow(cols, [&](const auto col2, const Real val2)
                {
                    acc += val2 * lhsVector[i].element(col2);
                });
                acc *= fact;
                columnResult[i][row2] += acc;
            });

            // STEP 4 : assembly of the result
            std::lock_guard lock(mutex);

            linearalgebra::forEachRow(*J, [&](const auto row2, const auto& /*cols*/)
            {
                result->add(row2, row, columnResult[i][row2]);
            });
        }
    );

    return true;
}

template<class Matrix, class Vector>
bool MatrixLinearSolver<Matrix, Vector>::singleThreadAddJMInvJtLocal(Matrix* M, ResMatrixType* result, const JMatrixType* J, const SReal fact)
{
    SOFA_UNUSED(M);
    static_assert(std::is_same_v<JMatrixType, linearalgebra::SparseMatrix<Real>>, "This function supposes a SparseMatrix");

    auto* systemMatrix = l_linearSystem->getSystemMatrix();
    if (!systemMatrix)
    {
        msg_error() << "System matrix is not setup properly";
        return false;
    }

    auto* rhsVector = l_linearSystem->getRHSVector();
    auto* lhsVector = l_linearSystem->getSolutionVector();

    this->invertIfInvalidated(*systemMatrix);

    linearalgebra::forEachRow(*J, [&](const auto row, const auto& rowEntries)
    {
        // An empty row of J does not contribute to the result: no need to solve the system for it
        if (rowEntries.empty())
        {
            return;
        }

        // STEP 1 : put each line of matrix Jt in the right hand term of the system
        for (typename JMatrixType::Index i = 0; i < J->colSize(); ++i)
        {
            rhsVector->set(i, 0);
        }
        linearalgebra::forEachEntryInRow(rowEntries, [rhsVector](const auto col, const Real value)
        {
            rhsVector->set(col, value);
        });

        // STEP 2 : solve the system :
        this->solve(*systemMatrix, *lhsVector, *rhsVector);

        // STEP 3 : project the result using matrix J
        linearalgebra::forEachRow(*J, [&](const auto row2, const auto& cols)
        {
            Real acc = 0;
            linearalgebra::forEachEntryInRow(cols, [&](const auto col2, const Real val2)
            {
                acc += val2 * lhsVector->element(col2);
            });
            acc *= fact;
            result->add(row2, row, acc);
        });
    });

    return true;
}

template<class Matrix, class Vector>
bool MatrixLinearSolver<Matrix,Vector>::addMInvJtLocal(Matrix * /*M*/,ResMatrixType * result,const JMatrixType * J, SReal fact)
{
    auto* rhsVector = l_linearSystem->getRHSVector();
    auto* lhsVector = l_linearSystem->getSolutionVector();
    linearalgebra::forEachRow(*J, [&](const auto row, const auto& rowEntries)
    {
        // An empty row of J does not contribute to the result: no need to solve the system for it
        if (rowEntries.empty())
        {
            return;
        }

        // STEP 1 : put each line of matrix Jt in the right hand term of the system
        for (typename JMatrixType::Index i = 0; i < J->colSize(); ++i)
        {
            rhsVector->set(i, 0);
        }
        linearalgebra::forEachEntryInRow(rowEntries, [rhsVector](const auto col, const Real value)
        {
            rhsVector->set(col, value);
        });

        // STEP 2 : solve the system :
        solveSystem();

        // STEP 3 : store the solution M^-1 * J^T (one row per row of J)
        for (typename JMatrixType::Index i = 0; i < J->colSize(); ++i)
        {
            result->add(row, i, lhsVector->element(i) * fact);
        }
    });

    return true;
}

template<class Matrix, class Vector>
bool MatrixLinearSolver<Matrix,Vector>::addJMInvJt(linearalgebra::BaseMatrix* result, linearalgebra::BaseMatrix* J, SReal fact)
{
    if (J->rowSize() == 0)
    {
        return true;
    }

    const JMatrixType * j_local = internalData.getLocalJ(J);
    ResMatrixType * res_local = internalData.getLocalRes(result);
    const bool res = addJMInvJtLocal(l_linearSystem->getSystemMatrix(), res_local, j_local, fact);
    internalData.addLocalRes(result);
    return res;
}

template<class Matrix, class Vector>
bool MatrixLinearSolver<Matrix,Vector>::addMInvJt(linearalgebra::BaseMatrix* result, linearalgebra::BaseMatrix* J, SReal fact)
{
    if (J->rowSize()==0) return true;

    const JMatrixType * j_local = internalData.getLocalJ(J);
    ResMatrixType * res_local = internalData.getLocalRes(result);
    const bool res = addMInvJtLocal(l_linearSystem->getSystemMatrix(), res_local, j_local, fact);
    internalData.addLocalRes(result);
    return res;
}

template<class Matrix, class Vector>
bool MatrixLinearSolver<Matrix,Vector>::buildComplianceMatrix(const sofa::core::ConstraintParams* cparams, linearalgebra::BaseMatrix* result, SReal fact, SReal regularizationTerm)
{
    JMatrixType * j_local = internalData.getLocalJ();
    j_local->clear();
    j_local->resize(result->rowSize(), l_linearSystem->getSystemMatrix()->colSize());

    if (result->rowSize() == 0)
    {
        return true;
    }

    executeVisitor(MechanicalGetConstraintJacobianVisitor(cparams, j_local));

    bool boolRes = addJMInvJt(result, j_local, fact);

    if (boolRes && regularizationTerm > std::numeric_limits<SReal>::epsilon())
    {
        linearalgebra::forEachRow(*j_local, [result, regularizationTerm](const auto row, const auto& cols)
        {
            if (!cols.empty())
            {
                result->add(row, row, regularizationTerm);
            }
        });
    }

    return boolRes;
}

template<class Matrix, class Vector>
void MatrixLinearSolver<Matrix,Vector>::applyConstraintForce(const sofa::core::ConstraintParams* cparams, sofa::core::MultiVecDerivId dx, const linearalgebra::BaseVector* f)
{
    auto* systemMatrix = l_linearSystem->getSystemMatrix();
    auto* lhsVector = l_linearSystem->getSolutionVector();
    auto* rhsVector = l_linearSystem->getRHSVector();

    rhsVector->clear();
    rhsVector->resize(systemMatrix->colSize());
    /// rhs = J^t * f
    internalData.projectForceInConstraintSpace(rhsVector, f);
    /// lhs = M^-1 * rhs
    this->solve(*systemMatrix, *lhsVector, *rhsVector);

    l_linearSystem->dispatchSystemSolution(dx);
    l_linearSystem->dispatchSystemRHS(cparams->lambda());
}

} // namespace sofa::component::linearsolver
