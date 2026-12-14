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

#include <sofa/core/objectmodel/BaseComponent.h>
#include <sofa/simulation/task/TaskSchedulerUser.h>
#include <sofa/core/behavior/BaseAnimationLoop.h>
#include <sofa/core/behavior/ConstraintSolver.h>
#include <sofa/simulation/CollisionAnimationLoop.h>
#include <sofa/core/MultiVecId.h>
#include <sofa/simulation/VectorOperations.h>
#include <sofa/simulation/mappinggraph/MappingGraphUser.h>

#include <sofa/simulation/fwd.h>


namespace sofa::core
{
class ExecParams;
}


namespace sofa::simulation
{

/**
 *  \brief Component responsible of integrating the time for the full simulation based on a Newton-Raphson algorithm.
 */
class SOFA_SIMULATION_CORE_API NewtonRaphson : public CollisionAnimationLoop,
                                               public TaskSchedulerUser,
                                               public sofa::simulation::MappingGraphUser
{
public:
    typedef sofa::core::objectmodel::BaseContext BaseContext;
    SOFA_CLASS2(NewtonRaphson, CollisionAnimationLoop, TaskSchedulerUser);

    virtual void init() override;
    virtual void integrate(const core::ExecParams* params, SReal dt) override;

    Data<unsigned int> d_maxNbIterationsNewton; ///< Maximum number of iteration for the Newton algorithm
    Data<unsigned int> d_maxNbIterationsLineSearch; ///< Maximum number of iteration for the backtracking linesearch algorithm
    Data<SReal> d_newtonStepSize; ///< Size of the first newton step before the linesearch
    Data<SReal> d_lineSearchReductionRate; ///< Taken in [0,1[ representing the fraction of diminution of the step done in the backtracking line search (if set to 0.3, the first line search will reduce the step from 1.0 to 0.7)
    Data<SReal> d_lineSearchArmijoFactor; ///< Taken in [0,1[ it represents a tolerance on the residual in term of the linear approximation. e.g., for a value of 0.01, it means we want the solution to decrease the residual as much as 0.01 times the linear approximation in the same direction.
    Data<SReal> d_residualThreshold; ///< Threshold under which, the residual is considered to be sufficiently low. Newton algorithm will stop after reaching a lower value
    Data<SReal> d_currentResidual; ///< Current value of the residual
    Data<bool> d_alwaysAdvanceTime; ///< Even if the residual increased after the newton step, advance time anyway.
    Data<bool> d_solveVelocityConstraintFirst; ///< solve separately velocity constraint violations before position constraint violations
    Data<bool> d_parallelODESolving; ///< If true, solves all the ODEs in parallel during the free motion step.

protected:
    NewtonRaphson();
    ~NewtonRaphson() override;

    SingleLink<NewtonRaphson, sofa::core::behavior::ConstraintSolver, BaseLink::FLAG_STOREPATH|BaseLink::FLAG_STRONGLINK> l_constraintSolver;

    void preSolve(const core::ExecParams* paramsms, core::ConstraintParams* cparams, common::VectorOperations* vop, common::MechanicalOperations* mop, SReal dt, Node* node);
    void newtonSolve(const core::ExecParams* params, core::ConstraintParams* cparams, common::VectorOperations* vop, common::MechanicalOperations* mop,  SReal dt, const sofa::core::MultiVecCoordId & xId, const sofa::core::MultiVecDerivId & vId, Node* node);
    void postSolve(const core::ExecParams* params, core::ConstraintParams* cparams, common::VectorOperations* vop, common::MechanicalOperations* mop, SReal startTime, SReal dt, Node* node);

    void computeCollision(const core::ExecParams* params) override;
    void computeGeometricalStiffness(const core::MechanicalParams* mparams, const core::ConstraintParams* cparams, Node* node);
    void solveConstraints(const core::MechanicalParams* mparams, const core::ConstraintParams* cparams, common::VectorOperations* vop, common::MechanicalOperations* mop, sofa::core::MultiVecCoordId xId, sofa::core::MultiVecDerivId vId, SReal dt);

    bool m_solveConstraints;
    bool m_advanceTime;
    core::ConstraintParams m_cparams;


};

} // namespace sofa::simulation
