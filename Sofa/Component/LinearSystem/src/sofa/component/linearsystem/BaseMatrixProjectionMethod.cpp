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
#include <sofa/component/linearsystem/BaseMatrixProjectionMethod.h>
#include <sofa/core/behavior/BaseMechanicalState.h>

namespace sofa::component::linearsystem
{

BaseMatrixProjectionMethod::~BaseMatrixProjectionMethod() = default;

bool BaseMatrixProjectionMethod::hasPairStates(const PairMechanicalStates& pairStates) const
{
    return l_mechanicalStates.size() >= 2 &&
        l_mechanicalStates[0] == pairStates[0] &&
        l_mechanicalStates[1] == pairStates[1];
}

void BaseMatrixProjectionMethod::setPairStates(const PairMechanicalStates& pairStates)
{
    l_mechanicalStates.clear();
    l_mechanicalStates.add(pairStates[0]);
    l_mechanicalStates.add(pairStates[1]);
}

}
