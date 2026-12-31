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

#include <sofa/config.h>
SOFA_HEADER_DEPRECATED("v26.12", "v27.06", "sofa/component/mapping/nonlinear/DeformableOnRigidFrameMapping.h")

// The component has been moved: the target must be linked to Sofa.Component.Mapping.NonLinear
#include <sofa/component/mapping/nonlinear/DeformableOnRigidFrameMapping.h>

namespace sofa::component::mapping::linear
{

template <class TIn, class TInRoot, class TOut>
using DeformableOnRigidFrameMapping = sofa::component::mapping::nonlinear::DeformableOnRigidFrameMapping<TIn, TInRoot, TOut>;

}
