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
#include <sofa/core/BaseLocalMappingMatrix.h>
#include <sofa/core/BaseMapping.h>
#include <sofa/core/BaseMatrixAccumulatorComponent.h>
#include <sofa/core/BaseState.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/objectmodel/BaseNode.h>
#include <sofa/linearalgebra/BaseMatrix.h>

namespace sofa::core
{

BaseMapping::BaseMapping()
    : f_mapForces(initData(&f_mapForces, true, "mapForces", "Are forces mapped ?"))
    , f_mapConstraints(initData(&f_mapConstraints, true, "mapConstraints", "Are constraints mapped ?"))
    , f_mapMasses(initData(&f_mapMasses, true, "mapMasses", "Are masses mapped ?"))
    , f_mapMatrices(initData(&f_mapMatrices, false, "mapMatrices", "Are matrix explicit mapped?"))
{
    this->addAlias(&f_mapForces, "isMechanical");
    this->addAlias(&f_mapConstraints, "isMechanical");
    this->addAlias(&f_mapMasses, "isMechanical");
}

/// Destructor
BaseMapping::~BaseMapping()
{}

void BaseMapping::applyJ(
    const MechanicalParams* mparams, MultiVecDerivId outVel, ConstMultiVecDerivId inVel)
{
    this->applyJacobianVectorProduct(
        mparams, outVel, inVel, mparams ? mparams->x() : sofa::core::vec_id::read_access::position);
}

void BaseMapping::applyJacobianVectorProduct(
    const MechanicalParams* mparams,
    MultiVecDerivId tangentOutId,
    ConstMultiVecDerivId tangentInId,
    ConstMultiVecCoordId positionInId)
{
    SOFA_UNUSED(positionInId);

    // This mapping overrides neither applyJ nor applyJacobianVectorProduct: the default
    // implementation of applyJ called this method again
    if (m_isForwardingJacobianVectorProductToApplyJ)
    {
        msg_error() << "applyJacobianVectorProduct is not implemented.";
        return;
    }

    // Compatibility layer: a mapping which has not been updated still implements the deprecated
    // applyJ instead of applyJacobianVectorProduct
    struct ForwardingGuard
    {
        explicit ForwardingGuard(bool& flag) : m_flag(flag), m_previousValue(flag) { m_flag = true; }
        ~ForwardingGuard() { m_flag = m_previousValue; }
        bool& m_flag;
        bool m_previousValue;
    } guard(m_isForwardingJacobianVectorProductToApplyJ);
    warnIfNonLinearMappingUsesDeprecatedApplyJ();
    this->applyJ(mparams, tangentOutId, tangentInId);
}

void BaseMapping::errorMissingInputPositions(const BaseState* state,
                                             ConstMultiVecCoordId positionInId) const
{
    msg_error_once() << "Cannot compute the Jacobian-vector product: the input state '"
                     << (state ? state->getPathName() : std::string("null"))
                     << "' does not hold the positions " << positionInId;
}

void BaseMapping::warnIfNonLinearMappingUsesDeprecatedApplyJ()
{
    if (!this->isLinear())
    {
        dmsg_warning_once() << "This non-linear mapping implements the deprecated method applyJ instead "
                          "of the Jacobian-vector product (doApplyJacobianVectorProduct). The "
                          "Jacobian is not evaluated at the requested input positions. applyJ has "
                          "been deprecated since v26.12 and will be removed in v27.06.";
    }
}

bool BaseMapping::setFrom(BaseState*  )
{
    dmsg_error() << "Calling a virtual method not implemented." ;
    return false;
}


bool BaseMapping::setTo( BaseState*  )
{
    dmsg_error() << "Calling a virtual method not implemented." ;
    return false;
}


bool BaseMapping::areForcesMapped() const
{
    return f_mapForces.getValue();
}

bool BaseMapping::areConstraintsMapped() const
{
    return f_mapConstraints.getValue();
}

bool BaseMapping::areMassesMapped() const
{
    return f_mapMasses.getValue();
}

bool BaseMapping::areMatricesMapped() const
{
    return f_mapMatrices.getValue();
}

void BaseMapping::setForcesMapped(bool b)
{
    f_mapForces.setValue(b);
}

void BaseMapping::setConstraintsMapped(bool b)
{
    f_mapConstraints.setValue(b);
}

void BaseMapping::setMassesMapped(bool b)
{
    f_mapMasses.setValue(b);
}
void BaseMapping::setMatricesMapped(bool b)
{
    f_mapMatrices.setValue(b);
}


void BaseMapping::setNonMechanical()
{
    setForcesMapped(false);
    setConstraintsMapped(false);
    setMassesMapped(false);
}

/// Return true if this mapping should be used as a mechanical mapping.
bool BaseMapping::isMechanical() const
{
    return areForcesMapped() || areConstraintsMapped() || areMassesMapped();
}

/// Get the (sparse) jacobian matrix of this mapping, as used in applyJ/applyJT.
/// This matrix should have as many columns as DOFs in the input mechanical states
/// (one after the other in case of multi-mappings), and as many lines as DOFs in
/// the output mechanical states.
///
/// applyJ(out, in) should be equivalent to $out = J in$.
/// applyJT(out, in) should be equivalent to $out = J^T in$.
///
/// @TODO Note that if the mapping provides this matrix, then a default implementation
/// of all other related methods could be provided, or optionally used to verify the
/// provided implementations for debugging.
const sofa::linearalgebra::BaseMatrix* BaseMapping::getJ(const MechanicalParams* /*mparams*/)
{
    dmsg_error() << "Calling a virtual method not implemented." ;
    return getJ();
}

const sofa::linearalgebra::BaseMatrix* BaseMapping::getJ()
{
    dmsg_error() << "Calling a virtual method not implemented." ;
    return nullptr;
}

sofa::linearalgebra::BaseMatrix* BaseMapping::createMappedMatrix(const behavior::BaseMechanicalState* /*state1*/, const behavior::BaseMechanicalState* /*state2*/, func_createMappedMatrix)
{
    dmsg_error() << "Calling a virtual method not implemented." ;
    return nullptr;
}

void BaseMapping::buildGeometricStiffnessMatrix(sofa::core::GeometricStiffnessMatrix* matrices)
{
    SOFA_UNUSED(matrices);
}

bool BaseMapping::testMechanicalState(BaseState* state)
{
    bool isMecha = false;
    if(state)
    {
        const behavior::BaseMechanicalState* toMechaModel = state->toBaseMechanicalState();
        isMecha = (toMechaModel) ? true : false;
    }
    return isMecha;
}

bool BaseMapping::insertInNode( objectmodel::BaseNode* node )
{
    if( isMechanical() ) node->addMechanicalMapping(this);
    else node->addMapping(this);
    Inherit1::insertInNode(node);
    return true;
}

bool BaseMapping::removeInNode( objectmodel::BaseNode* node )
{
    node->removeMechanicalMapping(this);
    node->removeMapping(this);
    Inherit1::removeInNode(node);
    return true;
}
} // namespace sofa::core
