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
#include <sofa/core/VecId.h>

#include <span>

namespace sofa::core
{

SOFA_CORE_API const std::unordered_map<VecType, std::string> VecTypeLabels {
    {V_ALL, "(V_ALL)"},
    {V_COORD, "(V_COORD)"},
    {V_DERIV, "(V_DERIV)"},
    {V_MATDERIV, "(V_MATDERIV)"}
};

namespace
{

struct StandardVecInfo
{
    const char* name;
    const char* group;
};

/// Indexed by CoordState
constexpr StandardVecInfo coordInfo[] = {
    {"null", ""},
    {"position", "States"},
    {"restPosition", "Rest States"},
    {"freePosition", "Free Motion"},
    {"resetPosition", "States"},
};

/// Indexed by DerivState
constexpr StandardVecInfo derivInfo[] = {
    {"null", ""},
    {"velocity", "States"},
    {"resetVelocity", "States"},
    {"freeVelocity", "Free Motion"},
    {"normal", "States"},
    {"force", "Force"},
    {"externalForce", "Force"},
    {"dx", "States"},
    {"dforce", "Force"},
};

/// Indexed by MatrixDerivState
constexpr StandardVecInfo matrixDerivInfo[] = {
    {"null", ""},
    {"holonomic", "Jacobian"},
    {"nonHolonomic", "Jacobian"},
};

static_assert(std::size(coordInfo) == getFirstDynamicIndex(V_COORD));
static_assert(std::size(derivInfo) == getFirstDynamicIndex(V_DERIV));
static_assert(std::size(matrixDerivInfo) == getFirstDynamicIndex(V_MATDERIV));

/// Names and groups of the standard vectors of a type: empty for V_ALL
std::span<const StandardVecInfo> standardVecInfo(VecType t)
{
    switch (t)
    {
        case V_COORD:    return coordInfo;
        case V_DERIV:    return derivInfo;
        case V_MATDERIV: return matrixDerivInfo;
        default:         return {};
    }
}

} // namespace

std::string BaseVecId::getName() const
{
    const auto info = standardVecInfo(type);
    std::string name = index < info.size() ? info[index].name : std::to_string(index);
    return name + VecTypeLabels.at(type);
}

std::string BaseVecId::getGroup() const
{
    const auto info = standardVecInfo(type);
    return index < info.size() ? info[index].group : std::string{};
}

} // namespace sofa::core
