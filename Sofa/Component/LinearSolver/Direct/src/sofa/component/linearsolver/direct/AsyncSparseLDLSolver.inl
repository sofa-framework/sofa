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

#include <sofa/component/linearsolver/direct/AsyncSparseLDLSolver.h>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/simulation/events/AnimateBeginEvent.h>

namespace sofa::component::linearsolver::direct
{

template <class TMatrix, class TVector, class TThreadManager>
AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::AsyncSparseLDLSolver()
    : d_enableAssembly(initData(&d_enableAssembly, true, "enableAssembly", "Allow assembly of the linear system"))
{
    // required to receive AnimateBeginEvent
    this->f_listening.setValue(true);
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::init()
{
    Inherit1::init();

    if (!this->isComponentStateInvalid())
    {
        if (this->l_linearSystem)
        {
            this->l_linearSystem->d_enableAssembly.setParent(&d_enableAssembly);
            this->l_linearSystem->setDofChangeCallback([this]()
            {
                finishAsyncFactorization();
                // this factorization does not correspond to the new degrees of freedom
                waitForAsyncTask = true;
            });
        }

        waitForAsyncTask = true;
        m_asyncThreadInvertData = &m_secondInvertData;
        m_mainThreadInvertData = static_cast<InvertData*>(this->invertData.get());
    }
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::reset()
{
    // the factorization reads the system matrix: it must be finished before the next assembly
    finishAsyncFactorization();

    d_enableAssembly.setValue(true);
    waitForAsyncTask = true;
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::handleEvent(core::objectmodel::Event* event)
{
    Inherit1::handleEvent(event);

    if (simulation::AnimateBeginEvent::checkEventType(event) && isAsyncFactorizationFinished())
    {
        finishAsyncFactorization();
    }
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::updateFactorization()
{
    if (this->d_factorizationInvalidation.getValue())
    {
        if (this->invertData == nullptr)
        {
            this->getMatrixInvertData(this->l_linearSystem->getSystemMatrix());
            m_mainThreadInvertData = static_cast<InvertData*>(this->invertData.get());
        }

        // A new matrix has been assembled: the previous factorization, if any, can be used from now.
        // It must be finished because the factorizations share the same buffers.
        finishAsyncFactorization();

        // The size of the system changed, for example because of a topological change: the previous
        // factorization cannot be used to solve the system. The new one must be waited for.
        if (m_mainThreadInvertData->systemSize != this->l_linearSystem->getSystemMatrix()->colSize())
        {
            waitForAsyncTask = true;
        }

        // matrix assembly is temporarily stopped until the end of the factorization
        d_enableAssembly.setValue(false);

        launchAsyncFactorization();
        this->d_factorizationInvalidation.setValue(false);
    }

    if (waitForAsyncTask)
    {
        waitForAsyncTask = false;
        finishAsyncFactorization();
    }
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::invertSystem()
{
    if (this->l_linearSystem)
    {
        updateFactorization();
    }
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::solveSystem()
{
    SCOPED_TIMER_VARNAME(solveSystemTimer, "solveSystem");

    auto* A = this->l_linearSystem->getSystemMatrix();
    if (!A)
    {
        msg_error() << "System matrix is not setup properly";
        return;
    }

    updateFactorization();

    auto* b = this->l_linearSystem->getRHSVector();
    auto* x = this->l_linearSystem->getSolutionVector();

    this->solve(*A, *x, *b);

    // The matrix is no longer read by the asynchronous factorization: allow the next assembly as soon
    // as possible, because several systems can be assembled during a time step (Newton iterations).
    // The new factorization is not used yet: the next solve may rely on the same system.
    if (!d_enableAssembly.getValue() && isAsyncFactorizationFinished())
    {
        d_enableAssembly.setValue(true);
    }
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::solve(Matrix& M, Vector& x, Vector& b)
{
    SOFA_UNUSED(M);

    if (!m_mainThreadInvertData || !Inherit1::solve_cpu(x.ptr(), b.ptr(), m_mainThreadInvertData))
    {
        // there is no factorization, or it failed: there is no valid solution
        x.clear();
    }
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::invert(TMatrix& M)
{
    Inherit1::factorize(M, m_asyncThreadInvertData);
}

template <class TMatrix, class TVector, class TThreadManager>
bool AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::addJMInvJtLocal(
    TMatrix* M, ResMatrixType* result, const JMatrixType* J, SReal fact)
{
    SOFA_UNUSED(M);

    // this function can be called before solveSystem
    updateFactorization();

    if (!m_mainThreadInvertData)
    {
        // no matrix has been assembled
        return false;
    }

    return Inherit1::doAddJMInvJtLocal(result, J, fact, m_mainThreadInvertData);
}

template <class TMatrix, class TVector, class TThreadManager>
AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::~AsyncSparseLDLSolver()
{
    if (this->l_linearSystem)
    {
        this->l_linearSystem->setDofChangeCallback({});
    }

    if (m_asyncResult.valid())
        m_asyncResult.get();
}

template <class TMatrix, class TVector, class TThreadManager>
bool AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::isAsyncFactorizationFinished() const
{
    return m_asyncResult.valid() &&
        m_asyncResult.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::launchAsyncFactorization()
{
    m_asyncResult = std::async(std::launch::async, &AsyncSparseLDLSolver::asyncFactorization, this);
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::asyncFactorization()
{
    SCOPED_TIMER_TR("asyncFactorization");

    this->invert(*this->l_linearSystem->getSystemMatrix());
}

template <class TMatrix, class TVector, class TThreadManager>
void AsyncSparseLDLSolver<TMatrix, TVector, TThreadManager>::finishAsyncFactorization()
{
    if (!m_asyncResult.valid())
    {
        return;
    }

    m_asyncResult.get();

    // the new factorization is now the one used to solve the system
    std::swap(m_mainThreadInvertData, m_asyncThreadInvertData);

    this->reportFactorization(*m_mainThreadInvertData);

    // factorization is finished: matrix assembly is authorized once again
    d_enableAssembly.setValue(true);
}

} // namespace sofa::component::linearsolver::direct
