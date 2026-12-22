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

#include <sofa/core/TVecId.h>

namespace sofa::core
{

/// Ids of the vectors that every State provides, e.g. sofa::core::vec_id::write_access::position
namespace vec_id
{
namespace read_access
{
static constexpr inline auto position = ConstVecCoordId(Coord::POSITION);
static constexpr inline auto restPosition = ConstVecCoordId(Coord::REST_POSITION);
static constexpr inline auto freePosition = ConstVecCoordId(Coord::FREE_POSITION);
static constexpr inline auto resetPosition = ConstVecCoordId(Coord::RESET_POSITION);

static constexpr inline auto velocity = ConstVecDerivId(Deriv::VELOCITY);
static constexpr inline auto resetVelocity = ConstVecDerivId(Deriv::RESET_VELOCITY);
static constexpr inline auto freeVelocity = ConstVecDerivId(Deriv::FREE_VELOCITY);
static constexpr inline auto normal = ConstVecDerivId(Deriv::NORMAL);
static constexpr inline auto force = ConstVecDerivId(Deriv::FORCE);
static constexpr inline auto externalForce = ConstVecDerivId(Deriv::EXTERNAL_FORCE);
static constexpr inline auto dx = ConstVecDerivId(Deriv::DX);
static constexpr inline auto dforce = ConstVecDerivId(Deriv::DFORCE);

static constexpr inline auto constraintJacobian = ConstMatrixDerivId(MatrixDeriv::CONSTRAINT_JACOBIAN);
static constexpr inline auto mappingJacobian = ConstMatrixDerivId(MatrixDeriv::MAPPING_JACOBIAN);
}

namespace write_access
{
static constexpr inline auto position = VecCoordId(Coord::POSITION);
static constexpr inline auto restPosition = VecCoordId(Coord::REST_POSITION);
static constexpr inline auto freePosition = VecCoordId(Coord::FREE_POSITION);
static constexpr inline auto resetPosition = VecCoordId(Coord::RESET_POSITION);

static constexpr inline auto velocity = VecDerivId(Deriv::VELOCITY);
static constexpr inline auto resetVelocity = VecDerivId(Deriv::RESET_VELOCITY);
static constexpr inline auto freeVelocity = VecDerivId(Deriv::FREE_VELOCITY);
static constexpr inline auto normal = VecDerivId(Deriv::NORMAL);
static constexpr inline auto force = VecDerivId(Deriv::FORCE);
static constexpr inline auto externalForce = VecDerivId(Deriv::EXTERNAL_FORCE);
static constexpr inline auto dx = VecDerivId(Deriv::DX);
static constexpr inline auto dforce = VecDerivId(Deriv::DFORCE);

static constexpr inline auto constraintJacobian = MatrixDerivId(MatrixDeriv::CONSTRAINT_JACOBIAN);
static constexpr inline auto mappingJacobian = MatrixDerivId(MatrixDeriv::MAPPING_JACOBIAN);
}
}

} // namespace sofa::core
