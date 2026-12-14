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
#include <sofa/component/topology/container/dynamic/config.h>

#include <sofa/type/vector.h>
#include <algorithm>
#include <sofa/core/topology/BaseTopology.h>

namespace sofa::component::topology::container::dynamic
{

using PointID = core::topology::BaseMeshTopology::PointID;


/**
* This class store all the info to create a new point in the mesh taking into account estimated id
* id of duplicated point if this point will be splitted due to a cut.
* This structure also store all the ancestors and coefficient to efficently add this point into the current mesh.
*/
class SOFA_COMPONENT_TOPOLOGY_CONTAINER_DYNAMIC_API PointToAdd
{
public:
    PointToAdd(PointID idPoint,
        const sofa::type::vector<PointID>& ancestors,
        const sofa::type::vector<SReal>& coefs, SReal snapValue = 1_sreal)
        : m_idPoint(idPoint)
        , m_ancestors(ancestors)
        , m_coefs(coefs)
        , m_snapValue(snapValue)
    {
        if (ancestors.size() != coefs.size())
        {
            msg_error("PointToAdd") << "Not the same size of ancestors: " << ancestors.size() << " vs coefs: " << coefs.size() << " given for PointToAdd with ancestors: " << ancestors;
            m_ancestorType = sofa::geometry::ElementType::UNKNOWN;
            return;
        }
    }


    // bool return true if point is snap
    void updatePointIDForDuplication(bool split = true) 
    {
        if (m_ancestorType == sofa::geometry::ElementType::POINT)
        {
            m_idClone = m_idPoint;
            m_idPoint = m_ownerId;
            m_isSnapped = true;
        }
        else if (m_ancestorType == sofa::geometry::ElementType::EDGE)
        {
            m_idClone = m_idPoint + 1;
        }
        else if (m_ancestorType == sofa::geometry::ElementType::TRIANGLE)
        {
            // point in middle of a triangle. It should not be duplicated
        }

        if (split == false)
            m_idClone = sofa::InvalidID;
    }

    PointID getNbrNewPoint()
    {
        PointID nbr = 2;
        if (m_isSnapped)
            nbr--;
        if (m_idClone == sofa::InvalidID)
            nbr--;

        return nbr;
    }


    void printValue()
    {
        msg_info("PointToAdd") << "PTA: " << m_ancestors << " | idPoint: " << m_idPoint << " | idClone: " << m_idClone << " | m_ancestorType: " << int(m_ancestorType);
        msg_info("PointToAdd") << "PTA: " << m_ancestors << " | coefs: " << m_coefs;
    }


    /// True if this point is on edge [a, b], in any order
    bool isOnEdge(PointID a, PointID b) const
    {
        return m_ancestors.size() == 2 && ((m_ancestors[0] == a && m_ancestors[1] == b) || (m_ancestors[0] == b && m_ancestors[1] == a));
    }

    /// True if both points are defined by the same ancestors, in any order: the same point computed from 2 neighbor triangles
    bool hasSameAncestors(const PointToAdd& other) const
    {
        return m_ancestors.size() == other.m_ancestors.size() && std::is_permutation(m_ancestors.begin(), m_ancestors.end(), other.m_ancestors.begin());
    }


    /// Future pointID of this pointToAdd
    PointID m_idPoint = sofa::InvalidID;
    /// Future pointID of this pointToAdd if this point is duplicated due to a cut
    PointID m_idClone = sofa::InvalidID;

    sofa::geometry::ElementType m_ancestorType = sofa::geometry::ElementType::UNKNOWN;

    core::topology::BaseMeshTopology::ElemID m_ownerId = sofa::InvalidID;

    /// List of ancestors (existing point ID of the mesh)
    sofa::type::vector<PointID> m_ancestors;
    /// List of corresponding coefficients 
    sofa::type::vector<SReal> m_coefs;

    bool m_isSnapped = false;

    SReal m_snapValue;
};


} //namespace sofa::component::topology::container::dynamic
