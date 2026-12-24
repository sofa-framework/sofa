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

/// Maps a VecType to a DataTypes member typedef representing the state variables
/// Example: StateType_t<DataTypes, core::V_COORD> returns the type DataTypes::Coord
template<class DataTypes, core::VecType vtype> struct StateType {};
template<class DataTypes, core::VecType vtype> using StateType_t = typename StateType<DataTypes, vtype>::type;

template<class DataTypes> struct StateType<DataTypes, core::V_COORD>
{
    using type = typename DataTypes::Coord;
};
template<class DataTypes> struct StateType<DataTypes, core::V_DERIV>
{
    using type = typename DataTypes::Deriv;
};
template<class DataTypes> struct StateType<DataTypes, core::V_MATDERIV>
{
    using type = typename DataTypes::MatrixDeriv;
};

/// Maps a VecType to a DataTypes member static variable representing the size of the state variables
/// Example: StateTypeSize_v<DataTypes, core::V_COORD> is the value of DataTypes::coord_total_size
template<class DataTypes, core::VecType vtype> struct StateTypeSize {};
template<class DataTypes, core::VecType vtype> inline constexpr sofa::Size StateTypeSize_v = StateTypeSize<DataTypes, vtype>::total_size;

template<class DataTypes> struct StateTypeSize<DataTypes, core::V_COORD>
{
    static constexpr sofa::Size total_size = DataTypes::coord_total_size;
};
template<class DataTypes> struct StateTypeSize<DataTypes, core::V_DERIV>
{
    static constexpr sofa::Size total_size = DataTypes::deriv_total_size;
};

/// Maps a VecType to a DataTypes member typedef representing a vector of state variables
/// Example: StateVecType_t<DataTypes, core::V_COORD> returns the type DataTypes::VecCoord
template<class DataTypes, core::VecType vtype> struct StateVecType {};
template<class DataTypes, core::VecType vtype> using StateVecType_t = typename StateVecType<DataTypes, vtype>::type;

template<class DataTypes> struct StateVecType<DataTypes, core::V_COORD>
{
    using type = typename DataTypes::VecCoord;
};
template<class DataTypes> struct StateVecType<DataTypes, core::V_DERIV>
{
    using type = typename DataTypes::VecDeriv;
};

} // namespace sofa::core
