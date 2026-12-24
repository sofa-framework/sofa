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
#define SOFA_COMPONENT_VISUAL_VISUALPOINTCLOUD_CPP
#include <sofa/component/visual/VisualPointCloud.inl>
#include <sofa/core/ObjectFactory.h>

namespace sofa::component::visual
{

void registerVisualPointCloud(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(core::ObjectRegistrationData("Render a point cloud.")
        .add<VisualPointCloud<defaulttype::Vec1Types>>()
        .add<VisualPointCloud<defaulttype::Vec2Types>>()
        .add<VisualPointCloud<defaulttype::Vec3Types>>(true)
        .add<VisualPointCloud<defaulttype::Vec6Types>>()
        .add<VisualPointCloud<defaulttype::Rigid2Types>>()
        .add<VisualPointCloud<defaulttype::Rigid3Types>>()
    );
}

template class SOFA_COMPONENT_VISUAL_API VisualPointCloud<defaulttype::Vec1Types>;
template class SOFA_COMPONENT_VISUAL_API VisualPointCloud<defaulttype::Vec2Types>;
template class SOFA_COMPONENT_VISUAL_API VisualPointCloud<defaulttype::Vec3Types>;
template class SOFA_COMPONENT_VISUAL_API VisualPointCloud<defaulttype::Vec6Types>;
template class SOFA_COMPONENT_VISUAL_API VisualPointCloud<defaulttype::Rigid2Types>;
template class SOFA_COMPONENT_VISUAL_API VisualPointCloud<defaulttype::Rigid3Types>;


}
