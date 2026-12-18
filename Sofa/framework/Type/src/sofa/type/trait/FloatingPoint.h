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
#include <type_traits>

namespace sofa::type
{

/**
 * Floating-point type in which the values of a scalar type are expressed.
 *
 * A floating-point type is its own floating-point type. A scalar type which is not a
 * floating-point type, for example a number type carrying more data than its value, specializes
 * FloatingPoint to give the type of its value. The conversion of such a scalar type to its
 * floating-point type is expected to be explicit, since it may lose data.
 *
 * Use it where a value must be passed to an interface which accepts only floating-point types,
 * such as BaseMatrix::add, or computed at compile time.
 */
template <class Scalar>
struct FloatingPoint
{
    using type = Scalar;
};

template <class Scalar>
using FloatingPoint_t = typename FloatingPoint<Scalar>::type;

/**
 * Value of a scalar in its floating-point type (see FloatingPoint): the scalar itself for a
 * floating-point type, its explicit conversion otherwise.
 *
 * Overloads for Vec and Mat convert each component.
 */
template <class Scalar>
requires (std::is_floating_point_v<Scalar> || !std::is_same_v<FloatingPoint_t<Scalar>, Scalar>)
constexpr FloatingPoint_t<Scalar> toFloatingPoint(const Scalar& value)
{
    return static_cast<FloatingPoint_t<Scalar>>(value);
}

}
