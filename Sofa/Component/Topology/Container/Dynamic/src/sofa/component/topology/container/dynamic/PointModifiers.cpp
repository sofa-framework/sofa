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
#include <sofa/component/topology/container/dynamic/PointModifiers.h>
#include <algorithm>

namespace sofa::component::topology::container::dynamic
{

PointToAdd::PointToAdd(PointID idPoint,
    const sofa::type::vector<PointID>& ancestors,
    const sofa::type::vector<SReal>& coefs,
    ElemID ownerId, SReal snapValue)
    : m_idPoint(idPoint)
    , m_ownerId(ownerId)
    , m_ancestors(ancestors)
    , m_coefs(coefs)
    , m_snapValue(snapValue)
{
    if (ancestors.size() != coefs.size())
    {
        msg_error("PointToAdd") << "Not the same size of ancestors: " << ancestors.size() << " vs coefs: " << coefs.size() << " given for PointToAdd with ancestors: " << ancestors;
        return;
    }

    if (ancestors.size() == 2)
        m_ancestorType = sofa::geometry::ElementType::EDGE;
    else if (ancestors.size() == 3)
        m_ancestorType = sofa::geometry::ElementType::TRIANGLE;
    else
        msg_error("PointToAdd") << "A PointToAdd should have 2 (edge) or 3 (triangle) ancestors, got: " << ancestors;
}


void PointToAdd::snapOnVertex(PointID vertexId)
{
    m_ancestorType = sofa::geometry::ElementType::POINT;
    m_ownerId = vertexId;
}


void PointToAdd::updatePointIDForDuplication(bool split)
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


PointID PointToAdd::getNbrNewPoint() const
{
    PointID nbr = 2;
    if (m_isSnapped)
        nbr--;
    if (m_idClone == sofa::InvalidID)
        nbr--;

    return nbr;
}


void PointToAdd::printValue() const
{
    msg_info("PointToAdd") << "PTA: " << m_ancestors << " | idPoint: " << m_idPoint << " | idClone: " << m_idClone << " | m_ancestorType: " << int(m_ancestorType);
    msg_info("PointToAdd") << "PTA: " << m_ancestors << " | coefs: " << m_coefs;
}


bool PointToAdd::hasSameAncestors(const PointToAdd& other) const
{
    return m_ancestors.size() == other.m_ancestors.size() && std::is_permutation(m_ancestors.begin(), m_ancestors.end(), other.m_ancestors.begin());
}

} //namespace sofa::component::topology::container::dynamic
