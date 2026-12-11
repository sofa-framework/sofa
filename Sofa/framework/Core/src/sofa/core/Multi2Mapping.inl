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

#include <sofa/core/Multi2Mapping.h>
#include <sofa/core/behavior/BaseMechanicalState.h>
#include <sofa/core/MechanicalParams.h>

namespace sofa::core
{

template < class In1, class In2, class Out >
Multi2Mapping<In1,In2,Out>::Multi2Mapping()
    : fromModels1(initLink("input1", "Input Object(s) (1st Data type)"))
    , fromModels2(initLink("input2", "Input Object(s) (2nd Data type)"))
    , toModels(initLink("output", "Output Object(s)"))
    , f_applyRestPosition( initData( &f_applyRestPosition, false, "applyRestPosition", "set to true to apply this mapping to restPosition at init"))
{
}

template < class In1, class In2, class Out >
void Multi2Mapping<In1,In2,Out>::addInputModel1(State<In1>* from, const std::string& path)
{
    if (from)
        this->fromModels1.add(from,path);
    else if (!path.empty())
        this->fromModels1.addPath(path);
}

template < class In1, class In2, class Out >
void Multi2Mapping<In1,In2,Out>::addInputModel2(State<In2>* from, const std::string& path)
{
    if (from)
        this->fromModels2.add(from,path);
    else if (!path.empty())
        this->fromModels2.addPath(path);
}

template< class In1, class In2, class Out >
void Multi2Mapping<In1,In2,Out>::addOutputModel(State<Out>* to, const std::string& path)
{
    if (to)
        this->toModels.add(to,path);
    else if (!path.empty())
        this->toModels.addPath(path);
    if (to && isMechanical() && !testMechanicalState(to))
        setNonMechanical();
}

template< class In1, class In2, class Out >
const typename Multi2Mapping<In1,In2,Out>::VecFromModels1& Multi2Mapping<In1,In2,Out>::getFromModels1()
{
    return fromModels1.getValue();
}

template< class In1, class In2, class Out >
const typename Multi2Mapping<In1,In2,Out>::VecFromModels2& Multi2Mapping<In1,In2,Out>::getFromModels2()
{
    return fromModels2.getValue();
}

template< class In1, class In2, class Out >
const typename Multi2Mapping<In1,In2,Out>::VecToModels& Multi2Mapping<In1,In2,Out>::getToModels()
{
    return toModels.getValue();
}

template< class In1, class In2, class Out >
type::vector<BaseState*> Multi2Mapping<In1,In2,Out>::getFrom()
{
    const VecFromModels1& models1 = getFromModels1();
    const VecFromModels2& models2 = getFromModels2();
    const size_t size1 = models1.size();
    const size_t size2 = models2.size();
    type::vector<BaseState*> baseModels(size1+size2);
    for (size_t i=0; i<size1; ++i) baseModels[      i] = models1[i].ptr.get();
    for (size_t i=0; i<size2; ++i) baseModels[size1+i] = models2[i].ptr.get();
    return baseModels;
}

template< class In1, class In2, class Out >
type::vector<BaseState* > Multi2Mapping<In1,In2,Out>::getTo()
{
    const VecToModels& models = getToModels();
    const size_t size = models.size();
    type::vector<BaseState*> baseModels(size);
    for (size_t i=0; i<size; ++i) baseModels[i] = models[i].ptr.get();
    return baseModels;
}

template < class In1, class In2,class Out>
type::vector<behavior::BaseMechanicalState*> Multi2Mapping<In1,In2,Out>::getMechFrom()
{
    type::vector<behavior::BaseMechanicalState*> mechFromVec;
    for (size_t i=0 ; i<this->fromModels1.size() ; i++)
    {
        behavior::BaseMechanicalState* meshFrom = this->fromModels1.get((unsigned)i)->toBaseMechanicalState();
        if(meshFrom)
            mechFromVec.push_back(meshFrom);
    }
    for (size_t i=0 ; i<this->fromModels2.size() ; i++)
    {
        behavior::BaseMechanicalState* meshFrom = this->fromModels2.get((unsigned)i)->toBaseMechanicalState();
        if(meshFrom)
            mechFromVec.push_back(meshFrom);
    }
    return mechFromVec;
}

template < class In1, class In2,class Out>
type::vector<behavior::BaseMechanicalState*> Multi2Mapping<In1,In2,Out>::getMechTo()
{
    type::vector<behavior::BaseMechanicalState*> mechToVec;
    for (size_t i=0 ; i<this->toModels.size() ; i++)
    {
        behavior::BaseMechanicalState* meshTo = this->toModels.get((unsigned)i)->toBaseMechanicalState();
        if(meshTo)
            mechToVec.push_back(meshTo);
    }
    return mechToVec;
}

template<class DataTypes, VecType vtype, VecAccess vaccess>
auto* GetData(const StateVecAccessor<DataTypes, vtype, vaccess>& stateVecAccessor)
{
    if constexpr (vaccess == VecAccess::V_READ)
    {
        return stateVecAccessor.read();
    }
    else
    {
        return stateVecAccessor.write();
    }
}

template <VecType vtype, VecAccess vaccess>
void getDataVecFromMultiVecId(auto* self, const auto& links, const TMultiVecId<vtype, vaccess> &id, auto &v)
{
    v.reserve(links.size());
    for (unsigned int i = 0; i < links.size(); ++i)
    {
        auto* data = GetData(id[links[i]]);
        if (data == nullptr)
        {
            msg_error(self) << "Cannot find a Data in '" << links[i]->getPathName() << "' associated to the id " << id;
        }
        v.push_back(data);
    }
}

template < class In1, class In2,class Out>
void Multi2Mapping<In1,In2,Out>::apply (const MechanicalParams* mparams, MultiVecCoordId outPos, ConstMultiVecCoordId inPos )
{
    type::vector<DataVecCoord_t<Out>*> vecOutPos;
    getDataVecFromMultiVecId(this, toModels, outPos, vecOutPos);

    type::vector<const DataVecCoord_t<In1>*> vecIn1Pos;
    getDataVecFromMultiVecId(this, fromModels1, inPos, vecIn1Pos);

    type::vector<const DataVecCoord_t<In2>*> vecIn2Pos;
    getDataVecFromMultiVecId(this, fromModels2, inPos, vecIn2Pos);

    this->apply(mparams, vecOutPos, vecIn1Pos, vecIn2Pos);
}

template <class TIn1, class TIn2, class TOut>
void Multi2Mapping<TIn1, TIn2, TOut>::applyJacobianVectorProduct(const MechanicalParams* mparams,
                                                                 MultiVecDerivId tangentOutId,
                                                                 ConstMultiVecDerivId tangentInId,
                                                                 ConstMultiVecCoordId positionInId)
{
    // Retrieve the vector id of each state of links. Return the first state which does not hold
    // it, or nullptr if they all hold it.
    const auto getVectors = [](const auto& links, const auto& id, auto& v) -> const BaseState*
    {
        v.reserve(links.size());
        for (unsigned int i = 0; i < links.size(); ++i)
        {
            auto* data = GetData(id[links[i]]);
            if (!data)
            {
                return links[i];
            }
            v.push_back(data);
        }
        return nullptr;
    };

    type::vector<DataVecDeriv_t<Out>*> vecTangentOut;
    type::vector<const DataVecDeriv_t<In1>*> vecTangentIn1;
    type::vector<const DataVecDeriv_t<In2>*> vecTangentIn2;
    if (getVectors(toModels, tangentOutId, vecTangentOut)
        || getVectors(fromModels1, tangentInId, vecTangentIn1)
        || getVectors(fromModels2, tangentInId, vecTangentIn2))
    {
        // the states do not track this quantity: there is nothing to propagate
        return;
    }

    type::vector<const DataVecCoord_t<In1>*> vecPositionIn1;
    type::vector<const DataVecCoord_t<In2>*> vecPositionIn2;
    const BaseState* missing = getVectors(fromModels1, positionInId, vecPositionIn1);
    if (!missing)
    {
        missing = getVectors(fromModels2, positionInId, vecPositionIn2);
    }
    if (missing)
    {
        this->errorMissingInputPositions(missing, positionInId);
        return;
    }

    this->doApplyJacobianVectorProduct(mparams, vecTangentOut, vecTangentIn1, vecTangentIn2,
                                       vecPositionIn1, vecPositionIn2);
}

template <class TIn1, class TIn2, class TOut>
void Multi2Mapping<TIn1, TIn2, TOut>::applyJ(const MechanicalParams* mparams,
                                             MultiVecDerivId outVel,
                                             ConstMultiVecDerivId inVel)
{
    this->applyJacobianVectorProduct(
        mparams, outVel, inVel, mparams ? mparams->x() : vec_id::read_access::position);
}

template < class In1, class In2,class Out>
void Multi2Mapping<In1,In2,Out>::applyJT (const MechanicalParams* mparams, MultiVecDerivId inForce, ConstMultiVecDerivId outForce )
{
    type::vector<DataVecDeriv_t<In1>*> vecOut1Force;
    getDataVecFromMultiVecId(this, fromModels1, inForce, vecOut1Force);

    type::vector<DataVecDeriv_t<In2>*> vecOut2Force;
    getDataVecFromMultiVecId(this, fromModels2, inForce, vecOut2Force);

    type::vector<const DataVecDeriv_t<Out>*> vecInForce;
    getDataVecFromMultiVecId(this, toModels, outForce, vecInForce);

    this->applyJT(mparams, vecOut1Force, vecOut2Force, vecInForce);
}

template < class In1, class In2,class Out>
void Multi2Mapping<In1,In2,Out>::applyJT(const ConstraintParams* cparams, MultiMatrixDerivId inConst, ConstMultiMatrixDerivId outConst )
{
    type::vector<DataMatrixDeriv_t<In1>*> matOut1Const;
    getDataVecFromMultiVecId(this, fromModels1, inConst, matOut1Const);

    type::vector<DataMatrixDeriv_t<In2>*> matOut2Const;
    getDataVecFromMultiVecId(this, fromModels2, inConst, matOut2Const);

    type::vector<const DataMatrixDeriv_t<Out>*> matInConst;
    getDataVecFromMultiVecId(this, toModels, outConst, matInConst);

    this->applyJT(cparams, matOut1Const, matOut2Const, matInConst);
}

template < class In1, class In2,class Out>
void Multi2Mapping<In1,In2,Out>::computeAccFromMapping(const MechanicalParams* mparams, MultiVecDerivId outAcc, ConstMultiVecDerivId inVel, ConstMultiVecDerivId inAcc )
{
    type::vector<DataVecDeriv_t<Out>*> vecOutAcc;
    getDataVecFromMultiVecId(this, toModels, outAcc, vecOutAcc);

    type::vector<const DataVecDeriv_t<In1>*> vecIn1Vel;
    getDataVecFromMultiVecId(this, fromModels1, inVel, vecIn1Vel);

    type::vector<const DataVecDeriv_t<In1>*> vecIn1Acc;
    getDataVecFromMultiVecId(this, fromModels1, inAcc, vecIn1Acc);

   type::vector<const DataVecDeriv_t<In2>*> vecIn2Vel;
    getDataVecFromMultiVecId(this, fromModels2, inVel, vecIn2Vel);

    type::vector<const DataVecDeriv_t<In2>*> vecIn2Acc;
    getDataVecFromMultiVecId(this, fromModels2, inAcc, vecIn2Acc);

    this->computeAccFromMapping(mparams, vecOutAcc, vecIn1Vel, vecIn2Vel,vecIn1Acc, vecIn2Acc);
}

template < class In1, class In2, class Out >
void Multi2Mapping<In1, In2, Out>::init()
{
    Inherit1::init();

    for (auto toModel : this->toModels)
    {
        if (!toModel->toBaseMechanicalState())
        {
            this->setNonMechanical();
        }
    }

    apply(mechanicalparams::defaultInstance() , vec_id::write_access::position, vec_id::read_access::position);
    applyJacobianVectorProduct(mechanicalparams::defaultInstance(), vec_id::write_access::velocity, vec_id::read_access::velocity, vec_id::read_access::position);
    if (f_applyRestPosition.getValue())
        apply(mechanicalparams::defaultInstance(), vec_id::write_access::restPosition, vec_id::read_access::restPosition);
}

template < class In1, class In2, class Out >
void Multi2Mapping<In1,In2,Out>::disable()
{
}
} // namespace sofa
