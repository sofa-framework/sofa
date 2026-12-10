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

#include <sofa/core/State.h>
#include <sofa/core/behavior/BaseMechanicalState.h>
#include <sofa/core/Mapping.h>
#include <sofa/core/MechanicalParams.h>
#include <iostream>

namespace sofa::core
{

template <class In, class Out>
Mapping<In,Out>::Mapping(State<In>* from, State<Out>* to)
    : BaseMapping()
    , fromModel(initLink("input", "Input object to map"), from)
    , toModel(initLink("output", "Output object to map"), to)
    , f_applyRestPosition( initData( &f_applyRestPosition, false, "applyRestPosition", "set to true to apply this mapping to restPosition at init"))
{
    if(to != nullptr && !testMechanicalState(to))
        setNonMechanical();
}

template <class In, class Out>
Mapping<In,Out>::~Mapping()
{
}

template <class In, class Out>
State<In>* Mapping<In,Out>::getFromModel()
{
    return this->fromModel;
}

template <class In, class Out>
State<Out>* Mapping<In,Out>::getToModel()
{
    return this->toModel;
}

template <class In, class Out>
type::vector<BaseState*> Mapping<In,Out>::getFrom()
{
    type::vector<BaseState*> vec(1,this->fromModel.get());
    return  vec;
}

template <class In, class Out>
type::vector<BaseState*> Mapping<In,Out>::getTo()
{
    type::vector<BaseState*> vec(1,this->toModel.get());
    return vec;
}

///<TO REMOVE>
///Necessary ?
template <class In, class Out>
type::vector<behavior::BaseMechanicalState*> Mapping<In,Out>::getMechFrom()
{
    type::vector<behavior::BaseMechanicalState*> vec;
    behavior::BaseMechanicalState* meshFrom = this->fromModel.get()->toBaseMechanicalState();
    if(meshFrom)
        vec.push_back(meshFrom);

    return vec;
}

template <class In, class Out>
type::vector<behavior::BaseMechanicalState*> Mapping<In,Out>::getMechTo()
{
    type::vector<behavior::BaseMechanicalState*> vec;
    behavior::BaseMechanicalState* meshTo = this->toModel.get()->toBaseMechanicalState();
    if(meshTo)
        vec.push_back(meshTo);

    return vec;
}

template <class In, class Out>
void Mapping<In,Out>::init()
{
    Inherit1::init();

    if(toModel && !testMechanicalState(toModel.get()))
    {
        setNonMechanical();
    }

    apply(mechanicalparams::defaultInstance(), vec_id::write_access::position, vec_id::read_access::position);
    applyJacobianVectorProduct(mechanicalparams::defaultInstance(), vec_id::write_access::velocity, vec_id::read_access::velocity, vec_id::read_access::position);
    if (f_applyRestPosition.getValue())
        apply(mechanicalparams::defaultInstance(), vec_id::write_access::restPosition, vec_id::read_access::restPosition);
}

template <class In, class Out>
sofa::linearalgebra::BaseMatrix* Mapping<In,Out>::createMappedMatrix(const behavior::BaseMechanicalState* state1, const behavior::BaseMechanicalState* state2, func_createMappedMatrix m_createMappedMatrix)
{
    sofa::linearalgebra::BaseMatrix* result;
    if( !this->areMatricesMapped() )
    {
        msg_warning() << "Mapping::createMappedMatrix() this mapping do not support matrices building. Set mapMatrices to true" << getClassName();
        return nullptr;
    }

    result = (*m_createMappedMatrix)(state1,state2);

    return result;

}






template <class In, class Out>
void Mapping<In,Out>::apply(const MechanicalParams* mparams, MultiVecCoordId outPos, ConstMultiVecCoordId inPos)
{
    State<In>* from = this->fromModel.get();
    State<Out>*  to = this->toModel.get();
    if(from && to)
    {
        OutDataVecCoord* out = outPos[to].write();
        const InDataVecCoord* in = inPos[from].read();
        if(out && in)
        {
            this->apply(mparams, *out, *in);
        }
    }
}  // Mapping::apply

template <class TIn, class TOut>
void Mapping<TIn, TOut>::applyJacobianVectorProduct(const MechanicalParams* mparams,
                                                    MultiVecDerivId tangentOutId,
                                                    ConstMultiVecDerivId tangentInId,
                                                    ConstMultiVecCoordId positionInId)
{
    State<In>* from = this->fromModel.get();
    State<Out>* to = this->toModel.get();
    if (!from || !to)
    {
        return;
    }

    OutDataVecDeriv* tangentOut = tangentOutId[to].write();
    const InDataVecDeriv* tangentIn = tangentInId[from].read();
    const InDataVecCoord* positionIn = positionInId[from].read();

    if (!tangentOut || !tangentIn)
    {
        // the states do not track this quantity: there is nothing to propagate
        return;
    }
    if (!positionIn)
    {
        this->errorMissingInputPositions(from, positionInId);
        return;
    }

    this->doApplyJacobianVectorProduct(mparams, *tangentOut, *tangentIn, *positionIn);
}

template <class TIn, class TOut>
void Mapping<TIn, TOut>::applyJ(const MechanicalParams* mparams,
                                MultiVecDerivId outVel,
                                ConstMultiVecDerivId inVel)
{
    this->applyJacobianVectorProduct(
        mparams, outVel, inVel, mparams ? mparams->x() : vec_id::read_access::position);
}

template <class TIn, class TOut>
void Mapping<TIn, TOut>::doApplyJacobianVectorProduct(const MechanicalParams* mparams,
                                                      OutDataVecDeriv& tangentOut,
                                                      const InDataVecDeriv& tangentIn,
                                                      const InDataVecCoord& positionIn)
{
    SOFA_UNUSED(positionIn);

    this->warnIfNonLinearMappingUsesDeprecatedApplyJ();

    // Compatibility layer: a mapping which has not been updated still implements the deprecated
    // applyJ instead of doApplyJacobianVectorProduct
    SOFA_CORE_BEGIN_IGNORE_DEPRECATION_WARNINGS
    this->applyJ(mparams, tangentOut, tangentIn);
    SOFA_CORE_END_IGNORE_DEPRECATION_WARNINGS
}

template <class TIn, class TOut>
void Mapping<TIn, TOut>::applyJ(const MechanicalParams* mparams,
                                OutDataVecDeriv& out,
                                const InDataVecDeriv& in)
{
    SOFA_UNUSED(mparams);
    SOFA_UNUSED(out);
    SOFA_UNUSED(in);
    msg_error() << "doApplyJacobianVectorProduct is not implemented.";
}

template <class In, class Out>
void Mapping<In,Out>::applyJT(const MechanicalParams *mparams, MultiVecDerivId inForce, ConstMultiVecDerivId outForce)
{
    State<In>* from = this->fromModel.get();
    State<Out>*  to = this->toModel.get();
    if(from && to)
    {
        InDataVecDeriv* out = inForce[from].write();
        const OutDataVecDeriv* in = outForce[to].read();
        if(out && in)
        {
            this->applyJT(mparams, *out, *in);
        }
    }
}// Mapping::applyJT

/// ApplyJT (Constraint)///
template <class In, class Out>
void Mapping<In,Out>::applyJT(const ConstraintParams* cparams, MultiMatrixDerivId inConst, ConstMultiMatrixDerivId outConst )
{
    State<In>* from = this->fromModel.get();
    State<Out>*  to = this->toModel.get();
    if(from && to)
    {
        InDataMatrixDeriv* out = inConst[from].write();
        const OutDataMatrixDeriv* in = outConst[to].read();
        if(out && in)
        {
            this->applyJT(cparams, *out, *in);
        }
    }
}// Mapping::applyJT (Constraint)


template <class In, class Out>
void Mapping<In,Out>::applyDJT(const MechanicalParams* /*mparams */ , MultiVecDerivId /*parentForce*/, ConstMultiVecDerivId  /*childForce*/ )
{
    //applyDJT
}


template <class In, class Out>
void Mapping<In,Out>::computeAccFromMapping(const MechanicalParams* mparams, MultiVecDerivId outAcc, ConstMultiVecDerivId inVel, ConstMultiVecDerivId inAcc )
{
    State<In>* from = this->fromModel.get();
    State<Out>*  to = this->toModel.get();
    if(from && to)
    {
        OutDataVecDeriv* out = outAcc[to].write();
        const InDataVecDeriv* inV = inVel[from].read();
        const InDataVecDeriv* inA = inAcc[from].read();
        if(out && inV && inA)
            this->computeAccFromMapping(mparams, *out, *inV, *inA);
    }
}// Mapping::computeAccFromMapping

template <class In, class Out>
void Mapping<In,Out>::disable()
{
}

template <class In, class Out>
void Mapping<In,Out>::setModels(State<In>* from, State<Out>* to)
{
    this->fromModel.set( from );
    this->toModel.set( to );
    if(to != nullptr && !testMechanicalState(to))
        setNonMechanical();
}

template <class In, class Out>
bool Mapping<In,Out>::setFrom(BaseState* from)
{
    if( !from ) return false;

    State<In>* in = dynamic_cast< State<In>* >(from);
    if( !in )
    {
        msg_error() << "setFrom " << from->getName() << " should be of type " << sofa::helper::NameDecoder::getTypeName<State<In>>();
        return false;
    }

    this->fromModel.set( in );
    return true;
}

template <class In, class Out>
bool Mapping<In,Out>::setTo(BaseState* to)
{
    if( !to ) return false;

    State<Out>* out = dynamic_cast< State<Out>* >(to);
    if( !out )
    {
        msg_error() << "setTo " << to->getName() << " should be of type " << sofa::helper::NameDecoder::getTypeName< State<Out> >();
        return false;
    }

    this->toModel.set( out );

    if( !testMechanicalState(out))
        setNonMechanical();

    return true;
}
} // namespace sofa::core
