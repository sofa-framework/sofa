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

#include <sofa/core/VecId.h>

namespace sofa::core
{

/// Ids of the standard vectors stored in a State, e.g. sofa::core::vec_id::write_access::position
namespace vec_id
{
namespace read_access
{
static constexpr inline auto position = ConstVecCoordId::state<CoordState::POSITION>();
static constexpr inline auto restPosition = ConstVecCoordId::state<CoordState::REST_POSITION>();
static constexpr inline auto freePosition = ConstVecCoordId::state<CoordState::FREE_POSITION>();
static constexpr inline auto resetPosition = ConstVecCoordId::state<CoordState::RESET_POSITION>();

static constexpr inline auto velocity = ConstVecDerivId::state<DerivState::VELOCITY>();
static constexpr inline auto resetVelocity = ConstVecDerivId::state<DerivState::RESET_VELOCITY>();
static constexpr inline auto freeVelocity = ConstVecDerivId::state<DerivState::FREE_VELOCITY>();
static constexpr inline auto normal = ConstVecDerivId::state<DerivState::NORMAL>();
static constexpr inline auto force = ConstVecDerivId::state<DerivState::FORCE>();
static constexpr inline auto externalForce = ConstVecDerivId::state<DerivState::EXTERNAL_FORCE>();
static constexpr inline auto dx = ConstVecDerivId::state<DerivState::DX>();
static constexpr inline auto dforce = ConstVecDerivId::state<DerivState::DFORCE>();

static constexpr inline auto constraintJacobian = ConstMatrixDerivId::state<MatrixDerivState::CONSTRAINT_JACOBIAN>();
static constexpr inline auto mappingJacobian = ConstMatrixDerivId::state<MatrixDerivState::MAPPING_JACOBIAN>();
}

namespace write_access
{
static constexpr inline auto position = VecCoordId::state<CoordState::POSITION>();
static constexpr inline auto restPosition = VecCoordId::state<CoordState::REST_POSITION>();
static constexpr inline auto freePosition = VecCoordId::state<CoordState::FREE_POSITION>();
static constexpr inline auto resetPosition = VecCoordId::state<CoordState::RESET_POSITION>();

static constexpr inline auto velocity = VecDerivId::state<DerivState::VELOCITY>();
static constexpr inline auto resetVelocity = VecDerivId::state<DerivState::RESET_VELOCITY>();
static constexpr inline auto freeVelocity = VecDerivId::state<DerivState::FREE_VELOCITY>();
static constexpr inline auto normal = VecDerivId::state<DerivState::NORMAL>();
static constexpr inline auto force = VecDerivId::state<DerivState::FORCE>();
static constexpr inline auto externalForce = VecDerivId::state<DerivState::EXTERNAL_FORCE>();
static constexpr inline auto dx = VecDerivId::state<DerivState::DX>();
static constexpr inline auto dforce = VecDerivId::state<DerivState::DFORCE>();

static constexpr inline auto constraintJacobian = MatrixDerivId::state<MatrixDerivState::CONSTRAINT_JACOBIAN>();
static constexpr inline auto mappingJacobian = MatrixDerivId::state<MatrixDerivState::MAPPING_JACOBIAN>();
}
}

} // namespace sofa::core
