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

#include <sofa/component/mapping/nonlinear/DeformableOnRigidFrameMapping.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/core/topology/BaseMeshTopology.h>
#include <sofa/core/topology/TopologyDataHandler.h>
#include <sofa/core/BaseLocalMappingMatrix.h>
#include <sofa/core/MechanicalParams.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace sofa::component::mapping::nonlinear
{

template <class TIn, class TInRoot, class TOut>
DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::DeformableOnRigidFrameMapping()
    : d_index (initData (&d_index, ( unsigned ) 0, "index", "input DOF index" ) )
    , d_indexFromEnd(initData (&d_indexFromEnd, false, "indexFromEnd", "input DOF index starts from the end of input DOFs vector") )
    , d_repartition (initData (&d_repartition, "repartition", "number of dest dofs per entry dof" ) )
    , d_rootAngularForceScaleFactor(initData(&d_rootAngularForceScaleFactor, (Real)1.0, "rootAngularForceScaleFactor", "Scale factor applied on the angular force accumulated on the rigid model"))
    , d_rootLinearForceScaleFactor(initData(&d_rootLinearForceScaleFactor, (Real)1.0, "rootLinearForceScaleFactor", "Scale factor applied on the linear force accumulated on the rigid model"))
    , m_fromModel(nullptr)
    , m_toModel(nullptr)
    , m_fromRootModel(nullptr)
{
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::init()
{

    if(this->getFromModels1().empty())
    {
        msg_error() << "Error while initializing ; input Model not found" ;
        return;
    }

    if(this->getToModels().empty())
    {
        msg_error() << "Error while initializing ; output Model not found" ;
        return;
    }

    m_fromModel = this->getFromModels1()[0];
    m_toModel = this->getToModels()[0];
    m_toModel->resize(m_fromModel->getSize());

    //Root
    if(!this->getFromModels2().empty())
    {
        m_fromRootModel = this->getFromModels2()[0];
        msg_info() << "Root Model found : Name = " << m_fromRootModel->getName() ;
    }

    Inherit::init();
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::setRepartition(unsigned int value)
{
    type::vector<unsigned int>& rep = *this->d_repartition.beginEdit();
    rep.clear();
    rep.push_back(value);
    this->d_repartition.endEdit();
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::setRepartition(sofa::type::vector<unsigned int> values)
{
    d_repartition.setValue(values);
}

template <class TIn, class TInRoot, class TOut>
bool DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::updateRigidIndices(const std::size_t nbPoints, const std::size_t nbRigids)
{
    const auto& repartition = d_repartition.getValue();

    m_rigidIndices.clear();

    if (repartition.empty())
    {
        const std::size_t index = d_index.getValue();
        if (index >= nbRigids)
        {
            msg_error() << "Invalid '" << d_index.getName() << "': " << index << ". The rigid input contains "
                << nbRigids << " frame(s)";
            return false;
        }
        m_rigidIndices.resize(nbPoints, static_cast<unsigned int>(d_indexFromEnd.getValue() ? nbRigids - 1 - index : index));
        return true;
    }

    if (repartition.size() != 1 && repartition.size() != nbRigids)
    {
        msg_error() << "Invalid '" << d_repartition.getName() << "': it must contain either a single value, or one value "
            "per rigid frame (" << nbRigids << "), but it contains " << repartition.size() << " values";
        return false;
    }

    // a single value is applied to all the rigid frames
    const auto nbPointsOnRigid = [&repartition](const std::size_t rigidId) -> std::size_t
    {
        return repartition.size() == 1 ? repartition[0] : repartition[rigidId];
    };

    std::size_t total = 0;
    for (std::size_t rigidId = 0; rigidId < nbRigids; ++rigidId)
    {
        total += nbPointsOnRigid(rigidId);
    }
    if (total != nbPoints)
    {
        msg_error() << "Invalid '" << d_repartition.getName() << "': it distributes " << total
            << " points, but the deformable input contains " << nbPoints << " points";
        return false;
    }

    m_rigidIndices.reserve(nbPoints);
    for (std::size_t rigidId = 0; rigidId < nbRigids; ++rigidId)
    {
        for (std::size_t i = 0; i < nbPointsOnRigid(rigidId); ++i)
        {
            m_rigidIndices.push_back(static_cast<unsigned int>(rigidId));
        }
    }
    return true;
}

template <class TIn, class TInRoot, class TOut>
bool DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::updateRotations(const InVecCoord& inDeformed, const InRootVecCoord& inRigid)
{
    if (!updateRigidIndices(inDeformed.size(), inRigid.size()))
    {
        rotatedPoints.clear();
        m_rotations.clear();
        return false;
    }

    m_rotations.resize(inRigid.size());
    for (std::size_t i = 0; i < inRigid.size(); ++i)
    {
        inRigid[i].writeRotationMatrix(m_rotations[i]);
    }

    rotatedPoints.resize(inDeformed.size());
    for (std::size_t i = 0; i < inDeformed.size(); ++i)
    {
        rotatedPoints[i] = m_rotations[m_rigidIndices[i]] * inDeformed[i];
    }
    return true;
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::apply( typename Out::VecCoord& out, const typename In::VecCoord& inDeformed, const typename InRoot::VecCoord* inRigid  )
{
    if(!m_fromRootModel && !this->getFromModels2().empty())
    {
        m_fromRootModel = this->getFromModels2()[0];
    }

    out.resize(inDeformed.size());

    if (m_fromRootModel)
    {
        if (!inRigid)
        {
            msg_error() << "Cannot access the positions of the rigid input";
            return;
        }

        if (!updateRotations(inDeformed, *inRigid))
        {
            return;
        }

        for (std::size_t i = 0; i < inDeformed.size(); ++i)
        {
            out[i] = rotatedPoints[i];
            out[i] += (*inRigid)[m_rigidIndices[i]].getCenter();
        }
    }
    else  // no m_fromRootModel found => mapping is identity !
    {
        rotatedPoints.resize(inDeformed.size());
        for (std::size_t i = 0; i < inDeformed.size(); ++i)
        {
            rotatedPoints[i] = inDeformed[i];
            out[i] = inDeformed[i];
        }
    }
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::apply(
    const core::MechanicalParams* /* mparams */, const type::vector<OutDataVecCoord*>& dataVecOutPos,
    const type::vector<const InDataVecCoord*>& dataVecInPos ,
    const type::vector<const InRootDataVecCoord*>& dataVecInRootPos)
{
    if(dataVecOutPos.empty() || dataVecInPos.empty())
        return;

    const InRootVecCoord* inroot = nullptr;

    //We need only one input In model and input Root model (if present)
    OutVecCoord& out = *dataVecOutPos[0]->beginEdit();
    const InVecCoord& in = dataVecInPos[0]->getValue();

    if (!dataVecInRootPos.empty())
        inroot = &dataVecInRootPos[0]->getValue();

    apply(out, in, inroot);

    dataVecOutPos[0]->endEdit();
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::applyJ( typename Out::VecDeriv&  out , const typename In::VecDeriv& inDeformed , const typename InRoot::VecDeriv* inRigid)
{
    out.resize(inDeformed.size());

    if (m_fromRootModel)
    {
        const std::size_t nbPoints = std::min(inDeformed.size(), m_rigidIndices.size());
        for (std::size_t i = 0; i < nbPoints; ++i)
        {
            const auto rigidId = m_rigidIndices[i];
            const InRootDeriv& rigidVelocity = (*inRigid)[rigidId];

            out[i] = getVCenter(rigidVelocity);
            out[i] += cross(getVOrientation(rigidVelocity), rotatedPoints[i]);
            out[i] += m_rotations[rigidId] * inDeformed[i];
        }
    }
    else // no root model: identity
    {
        for (std::size_t i = 0; i < inDeformed.size(); ++i)
        {
            out[i] = inDeformed[i];
        }
    }
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::applyJ(
    const core::MechanicalParams* /* mparams */, const type::vector< OutDataVecDeriv*>& dataVecOutVel,
    const type::vector<const InDataVecDeriv*>& dataVecInVel,
    const type::vector<const InRootDataVecDeriv*>& dataVecInRootVel)
{
    if(dataVecOutVel.empty() || dataVecInVel.empty())
        return;

    const InRootVecDeriv* inroot = nullptr;

    //We need only one input In model and input Root model (if present)
    OutVecDeriv& out = *dataVecOutVel[0]->beginEdit();
    const InVecDeriv& in = dataVecInVel[0]->getValue();

    if (!dataVecInRootVel.empty())
    {
        if (auto* front = dataVecInRootVel.front(); front != nullptr)
        {
            inroot = &front->getValue();
        }
    }

    if (inroot || !m_fromRootModel)
    {
        applyJ(out, in, inroot);
    }
    else
    {
        msg_error() << "Null pointer when trying to access root Data";
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    }

    dataVecOutVel[0]->endEdit();
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::applyJT( typename In::VecDeriv& out, const typename Out::VecDeriv& in, typename InRoot::VecDeriv* outRoot)
{
    if (m_fromRootModel)
    {
        if (in.size() > rotatedPoints.size())
        {
            msg_warning() << "applyJT was called before any apply (" << in.size() << "!=" << rotatedPoints.size() << ")";

            updateRotations(m_fromModel->read(core::vec_id::read_access::position)->getValue(),
                            m_fromRootModel->read(core::vec_id::read_access::position)->getValue());
        }

        const std::size_t nbPoints = std::min(in.size(), m_rigidIndices.size());
        for (std::size_t i = 0; i < nbPoints; ++i)
        {
            const auto rigidId = m_rigidIndices[i];
            const Deriv& f = in[i];

            getVCenter((*outRoot)[rigidId]) += f;
            getVOrientation((*outRoot)[rigidId]) += cross(rotatedPoints[i], f);
            out[i] += m_rotations[rigidId].multTranspose(f);
        }
    }
    else // no root model: identity
    {
        out.resize(in.size());
        for (std::size_t i = 0; i < in.size(); ++i)
        {
            out[i] += in[i];
        }
    }
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::applyJT(
    const core::MechanicalParams* /* mparams */, const type::vector< InDataVecDeriv*>& dataVecOutForce,
    const type::vector< InRootDataVecDeriv*>& dataVecOutRootForce,
    const type::vector<const OutDataVecDeriv*>& dataVecInForce)
{
    if(dataVecOutForce.empty() || dataVecInForce.empty())
        return;

    InRootVecDeriv* outroot = nullptr;

    //We need only one input In model and input Root model (if present)
    InVecDeriv& out = *dataVecOutForce[0]->beginEdit();
    const OutVecDeriv& in = dataVecInForce[0]->getValue();

    if (!dataVecOutRootForce.empty())
        outroot = dataVecOutRootForce[0]->beginEdit();

    applyJT(out,in, outroot);

    dataVecOutForce[0]->endEdit();
    if (outroot != nullptr)
        dataVecOutRootForce[0]->endEdit();
}

template <class TIn, class TInRoot, class TOut>
bool DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::hasGeometricStiffness() const
{
    // without rigid frame, the mapping is the identity
    return m_fromModel && m_toModel && m_fromRootModel && d_geometricStiffness.getValue().getSelectedId() != 0;
}

template <class TIn, class TInRoot, class TOut>
auto DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::computeGeometricStiffness(
    const std::size_t pointId, const OutDeriv& force) const -> GeometricStiffnessBlocks
{
    GeometricStiffnessBlocks K;

    const Mat& R = m_rotations[m_rigidIndices[pointId]];
    const OutCoord& r = rotatedPoints[pointId];

    if (d_geometricStiffness.getValue().getSelectedId() == 1) // Exact
    {
        // torque       = r x f    =>  d(torque)       = f x (r x omega) - f x (R dq)
        // local force  = R^T f    =>  d(local force)  = R^T (f x omega)
        const Mat crossF = type::crossProductMatrix<Real>(force);
        K.rigidRigid = crossF * type::crossProductMatrix<Real>(r);
        K.localRigid = R.multTranspose(crossF);
        K.rigidLocal = K.localRigid.transposed(); // because crossF is skew-symmetric
        return K;
    }

    // Stabilized: projection of the symmetric part of the exact matrix on the negative semi-definite matrices.
    //
    // It is expressed as a function of (omega, y), with y = R dq. In the orthonormal basis (e1, e2, e3) such that
    // f = |f| e3 and r = a e1 + c e3, the symmetric part of the matrix is the quadratic form
    //     |f| ( -c (omega_1^2 + omega_2^2) + a omega_1 omega_3 + 2 (omega_1 y_2 - omega_2 y_1) )
    // It decouples into two independent 2x2 matrices of the form [-c, s; s, 0]:
    //   - s = 1 for the variables omega_2 and -y_1
    //   - s = sqrt(1 + a^2/4) for the variables omega_1 and (a/2 omega_3 + y_2) / s
    // Both have exactly one negative eigenvalue: lambda = (-c - sqrt(c^2 + 4 s^2)) / 2, of eigenvector (lambda, s).
    const Real forceNorm = force.norm();
    if (forceNorm <= std::numeric_limits<Real>::min())
    {
        return K;
    }

    const Vector e3 = force / forceNorm;
    const Real c = dot(r, e3);
    Vector e1 = r - e3 * c;
    Real a = e1.norm();
    if (a > 100 * std::numeric_limits<Real>::epsilon() * r.norm())
    {
        e1 /= a;
        // orthogonalize again: rounding errors are amplified when r and f are almost collinear
        e1 -= e3 * dot(e1, e3);
        e1.normalize();
    }
    else // r and f are collinear: any direction orthogonal to f is valid
    {
        a = 0;
        const Vector axis = std::abs(e3[0]) < static_cast<Real>(0.5) ? Vector(1, 0, 0) : Vector(0, 1, 0);
        e1 = cross(axis, e3);
        e1.normalize();
    }
    const Vector e2 = cross(e3, e1);

    const auto addEigenPair = [&K, &R, forceNorm](const Real eigenvalue, const Vector& omega, const Vector& y)
    {
        const Vector q = R.multTranspose(y);
        const Real factor = forceNorm * eigenvalue / (omega.norm2() + y.norm2());
        K.rigidRigid += type::dyad(omega, omega) * factor;
        K.rigidLocal += type::dyad(omega, q) * factor;
        K.localRigid += type::dyad(q, omega) * factor;
        K.localLocal += type::dyad(q, q) * factor;
    };

    const Real lambda1 = (-c - std::sqrt(c * c + 4)) / 2;
    addEigenPair(lambda1, e2 * lambda1, -e1);

    const Real lambda2 = (-c - std::sqrt(c * c + 4 + a * a)) / 2;
    addEigenPair(lambda2, e1 * lambda2 + e3 * (a / 2), e2);

    return K;
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::applyDJT(const core::MechanicalParams* mparams, core::MultiVecDerivId inForce, core::ConstMultiVecDerivId outForce)
{
    // outForce is the change of force: the force itself is found in mparams
    SOFA_UNUSED(outForce);

    if (!hasGeometricStiffness())
    {
        return;
    }

    const Real kFactor = static_cast<Real>(mparams->kFactor());

    const auto childForce = sofa::helper::getReadAccessor(*mparams->readF(m_toModel));
    const auto localDx = sofa::helper::getReadAccessor(*mparams->readDx(m_fromModel));
    const auto rigidDx = sofa::helper::getReadAccessor(*mparams->readDx(m_fromRootModel));
    auto localForce = sofa::helper::getWriteAccessor(*inForce[m_fromModel].write());
    auto rigidForce = sofa::helper::getWriteAccessor(*inForce[m_fromRootModel].write());

    const std::size_t nbPoints = std::min<std::size_t>(childForce.size(), m_rigidIndices.size());
    for (std::size_t i = 0; i < nbPoints; ++i)
    {
        const auto rigidId = m_rigidIndices[i];
        const GeometricStiffnessBlocks K = computeGeometricStiffness(i, childForce[i]);
        const Vector omega = getVOrientation(rigidDx[rigidId]);
        const Vector dq = localDx[i];

        getVOrientation(rigidForce[rigidId]) += (K.rigidRigid * omega + K.rigidLocal * dq) * kFactor;
        localForce[i] += (K.localRigid * omega + K.localLocal * dq) * kFactor;
    }
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::updateK(const core::MechanicalParams* mparams, core::ConstMultiVecDerivId outForce)
{
    SOFA_UNUSED(mparams);

    if (!hasGeometricStiffness())
    {
        m_geometricStiffnessMatrix.resize(0, 0);
        return;
    }

    // the parent dofs are ordered as in getFrom(): the deformable dofs, then the rigid dofs
    const auto rigidOffset = m_fromModel->getSize() * In::deriv_total_size;
    const auto size = rigidOffset + m_fromRootModel->getSize() * InRoot::deriv_total_size;
    m_geometricStiffnessMatrix.resize(size, size);

    const auto addBlock = [this](const auto row, const auto col, const Mat& block)
    {
        for (sofa::Size i = 0; i < N; ++i)
        {
            for (sofa::Size j = 0; j < N; ++j)
            {
                m_geometricStiffnessMatrix.add(row + i, col + j, block(i, j));
            }
        }
    };

    const auto childForce = sofa::helper::getReadAccessor(*outForce[m_toModel].read());
    const auto nbPoints = static_cast<sofa::Size>(std::min<std::size_t>(childForce.size(), m_rigidIndices.size()));
    for (sofa::Size i = 0; i < nbPoints; ++i)
    {
        const GeometricStiffnessBlocks K = computeGeometricStiffness(i, childForce[i]);
        const auto local = i * In::deriv_total_size;
        const auto rotation = rigidOffset + m_rigidIndices[i] * InRoot::deriv_total_size + InRoot::spatial_dimensions;

        addBlock(rotation, rotation, K.rigidRigid);
        addBlock(rotation, local, K.rigidLocal);
        addBlock(local, rotation, K.localRigid);
        addBlock(local, local, K.localLocal);
    }
    m_geometricStiffnessMatrix.compress();
}

template <class TIn, class TInRoot, class TOut>
const linearalgebra::BaseMatrix* DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::getK()
{
    return m_geometricStiffnessMatrix.rowSize() > 0 ? &m_geometricStiffnessMatrix : nullptr;
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::buildGeometricStiffnessMatrix(core::GeometricStiffnessMatrix* matrices)
{
    if (!hasGeometricStiffness())
    {
        return;
    }

    if (d_geometricStiffness.getValue().getSelectedId() == 1)
    {
        // the exact geometric stiffness is a non-symmetric matrix
        checkLinearSolverSymmetry(matrices->getMechanicalParams());
    }

    const auto rigidRigid = matrices->getMappingDerivativeIn(m_fromRootModel).withRespectToPositionsIn(m_fromRootModel);
    const auto rigidLocal = matrices->getMappingDerivativeIn(m_fromRootModel).withRespectToPositionsIn(m_fromModel);
    const auto localRigid = matrices->getMappingDerivativeIn(m_fromModel).withRespectToPositionsIn(m_fromRootModel);
    const auto localLocal = matrices->getMappingDerivativeIn(m_fromModel).withRespectToPositionsIn(m_fromModel);

    const auto childForce = m_toModel->readTotalForces();
    const auto nbPoints = static_cast<sofa::Size>(std::min<std::size_t>(m_toModel->getSize(), m_rigidIndices.size()));
    for (sofa::Size i = 0; i < nbPoints; ++i)
    {
        const GeometricStiffnessBlocks K = computeGeometricStiffness(i, childForce[i]);
        const auto local = i * In::deriv_total_size;
        const auto rotation = m_rigidIndices[i] * InRoot::deriv_total_size + InRoot::spatial_dimensions;

        rigidRigid(rotation, rotation) += K.rigidRigid;
        rigidLocal(rotation, local) += K.rigidLocal;
        localRigid(local, rotation) += K.localRigid;
        localLocal(local, local) += K.localLocal;
    }
}

template <class TIn, class TInRoot, class TOut>
const type::vector<linearalgebra::BaseMatrix*>* DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::getJs()
{
    m_jacobians.clear();

    const auto nbPoints = static_cast<sofa::Size>(rotatedPoints.size());

    m_localJacobian.resizeBlocks(nbPoints, nbPoints);
    for (sofa::Size i = 0; i < nbPoints; ++i)
    {
        m_localJacobian.addBlock(i, i, m_fromRootModel ? m_rotations[m_rigidIndices[i]] : Mat::Identity());
    }
    m_localJacobian.compress();
    m_jacobians.push_back(&m_localJacobian);

    if (m_fromRootModel)
    {
        m_rigidJacobian.resizeBlocks(nbPoints, static_cast<sofa::Size>(m_rotations.size()));
        for (sofa::Size i = 0; i < nbPoints; ++i)
        {
            const Mat crossR = type::crossProductMatrix<Real>(rotatedPoints[i]);
            typename RigidJacobian::Block block;
            for (sofa::Size row = 0; row < N; ++row)
            {
                block(row, row) = 1;
                for (sofa::Size col = 0; col < N; ++col)
                {
                    block(row, N + col) = -crossR(row, col); // omega x r = - r x omega
                }
            }
            m_rigidJacobian.addBlock(i, m_rigidIndices[i], block);
        }
        m_rigidJacobian.compress();
        m_jacobians.push_back(&m_rigidJacobian);
    }

    return &m_jacobians;
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::computeAccFromMapping(
    const core::MechanicalParams* mparams, const type::vector<OutDataVecDeriv*>& dataVecOutAcc,
    const type::vector<const InDataVecDeriv*>& dataVecInVel,
    const type::vector<const InRootDataVecDeriv*>& dataVecInRootVel,
    const type::vector<const InDataVecDeriv*>& dataVecInAcc,
    const type::vector<const InRootDataVecDeriv*>& dataVecInRootAcc)
{
    // J a
    applyJ(mparams, dataVecOutAcc, dataVecInAcc, dataVecInRootAcc);

    if (!m_fromRootModel || dataVecOutAcc.empty() || dataVecInVel.empty() || dataVecInRootVel.empty())
    {
        return;
    }

    // dJ v: centrifugal and Coriolis accelerations
    auto acceleration = sofa::helper::getWriteAccessor(*dataVecOutAcc[0]);
    const auto localVelocity = sofa::helper::getReadAccessor(*dataVecInVel[0]);
    const auto rigidVelocity = sofa::helper::getReadAccessor(*dataVecInRootVel[0]);

    const std::size_t nbPoints = std::min<std::size_t>(localVelocity.size(), m_rigidIndices.size());
    for (std::size_t i = 0; i < nbPoints; ++i)
    {
        const auto rigidId = m_rigidIndices[i];
        const Vector omega = getVOrientation(rigidVelocity[rigidId]);
        const Vector relativeVelocity = m_rotations[rigidId] * localVelocity[i];
        acceleration[i] += cross(omega, cross(omega, rotatedPoints[i]) + relativeVelocity * static_cast<Real>(2));
    }
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::applyJT( typename In::MatrixDeriv&  out , const typename Out::MatrixDeriv&  in , typename InRoot::MatrixDeriv*  outroot)
{
    for (auto rowIt = in.begin(); rowIt != in.end(); ++rowIt)
    {
        auto colIt = rowIt.begin();
        const auto colItEnd = rowIt.end();

        // Creates a constraint only if the input constraint is not empty.
        if (colIt == colItEnd)
        {
            continue;
        }

        typename In::MatrixDeriv::RowIterator o = out.writeLine(rowIt.index());

        if (!m_fromRootModel) // identity
        {
            for (; colIt != colItEnd; ++colIt)
            {
                o.addCol(colIt.index(), InDeriv(colIt.val()));
            }
            continue;
        }

        // contributions gathered by rigid frame
        std::map<unsigned int, InRootDeriv> rigidContributions;

        for (; colIt != colItEnd; ++colIt)
        {
            const auto pointId = colIt.index();
            if (static_cast<std::size_t>(pointId) >= m_rigidIndices.size())
            {
                continue;
            }
            const auto rigidId = m_rigidIndices[pointId];
            const Deriv f = colIt.val();

            o.addCol(pointId, InDeriv(m_rotations[rigidId].multTranspose(f)));

            InRootDeriv& rigidContribution = rigidContributions[rigidId];
            getVCenter(rigidContribution) += f * d_rootLinearForceScaleFactor.getValue();
            getVOrientation(rigidContribution) += cross(rotatedPoints[pointId], f) * d_rootAngularForceScaleFactor.getValue();
        }

        if (!rigidContributions.empty())
        {
            typename InRoot::MatrixDeriv::RowIterator oRoot = outroot->writeLine(rowIt.index());
            for (const auto& [rigidId, contribution] : rigidContributions)
            {
                oRoot.addCol(rigidId, contribution);
            }
        }
    }
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::applyJT(
    const core::ConstraintParams* /* cparams */, const type::vector< InDataMatrixDeriv*>& dataMatOutConst ,
    const type::vector< InRootDataMatrixDeriv*>&  dataMatOutRootConst ,
    const type::vector<const OutDataMatrixDeriv*>& dataMatInConst)
{
    if(dataMatOutConst.empty() || dataMatInConst.empty())
        return;

    InRootMatrixDeriv* outroot = nullptr;

    //We need only one input In model and input Root model (if present)
    InMatrixDeriv& out = *dataMatOutConst[0]->beginEdit();
    const OutMatrixDeriv& in = dataMatInConst[0]->getValue();

    if (!dataMatOutRootConst.empty())
        outroot = dataMatOutRootConst[0]->beginEdit();

    applyJT(out,in, outroot);

    dataMatOutConst[0]->endEdit();
    if (outroot != nullptr)
        dataMatOutRootConst[0]->endEdit();
}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::handleTopologyChange(core::topology::Topology* t)
{
    const core::topology::BaseMeshTopology* from = t->toBaseMeshTopology();
    if(from == nullptr ) {
        msg_error() << __FUNCTION__ << ": could not cast topology to BaseMeshTopology";
        return;
    }
    const std::list<const core::topology::TopologyChange *>::const_iterator itBegin = from->beginChange();
    const std::list<const core::topology::TopologyChange *>::const_iterator itEnd = from->endChange();

    for ( std::list<const core::topology::TopologyChange *>::const_iterator changeIt = itBegin;
            changeIt != itEnd; ++changeIt )
    {
        const core::topology::TopologyChangeType changeType = ( *changeIt )->getChangeType();
        switch ( changeType )
        {
            case core::topology::TRIANGLESADDED:       ///< To notify the end for the current sequence of topological change events
            {
                core::Multi2Mapping<TIn, TInRoot, TOut>::apply(core::mechanicalparams::defaultInstance(), core::vec_id::write_access::restPosition, core::vec_id::read_access::restPosition);
                if(this->f_applyRestPosition.getValue() )
                    core::Multi2Mapping<TIn, TInRoot, TOut>::apply(core::mechanicalparams::defaultInstance(), core::vec_id::write_access::position, core::vec_id::read_access::position);
                break;
            }
            default:
                break;

        }

    }

}

template <class TIn, class TInRoot, class TOut>
void DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>::draw(const core::visual::VisualParams* vparams)
{
    if (!vparams->displayFlags().getShowMappings()) return;
    std::vector< sofa::type::Vec3 > points;
    sofa::type::Vec3 point;

    const typename Out::VecCoord& x = m_toModel->read(core::vec_id::read_access::position)->getValue();
    for (unsigned int i=0; i<x.size(); i++)
    {
        point = Out::getCPos(x[i]);
        points.push_back(point);
    }
    vparams->drawTool()->drawPoints(points, 7, sofa::type::RGBAColor::yellow());
}

} // namespace sofa::component::mapping::nonlinear
