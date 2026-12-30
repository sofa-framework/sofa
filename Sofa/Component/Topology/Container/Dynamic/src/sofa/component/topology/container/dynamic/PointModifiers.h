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
    using ElemID = core::topology::BaseMeshTopology::ElemID;

    /** Point interpolated from 2 (EDGE) or 3 (TRIANGLE) ancestors, the ancestor type is deduced from their number.
    * @param idPoint future id of the point in the mesh
    * @param ownerId id of the edge or triangle containing the point
    */
    PointToAdd(PointID idPoint,
        const sofa::type::vector<PointID>& ancestors,
        const sofa::type::vector<SReal>& coefs,
        ElemID ownerId = sofa::InvalidID, SReal snapValue = 1_sreal);

    /// Snap this point on the existing vertex @p vertexId, applied by @sa updatePointIDForDuplication
    void snapOnVertex(PointID vertexId);

    /// Set the final point ids: a snapped point reuses its vertex, a point on an edge gets a clone id if @p split is true
    void updatePointIDForDuplication(bool split = true);

    /// Number of points this point adds to the mesh: 0, 1 or 2
    PointID getNbrNewPoint() const;

    void printValue() const;

    /// True if this point is on edge [a, b], in any order
    bool isOnEdge(PointID a, PointID b) const
    {
        return m_ancestors.size() == 2 && ((m_ancestors[0] == a && m_ancestors[1] == b) || (m_ancestors[0] == b && m_ancestors[1] == a));
    }

    /// True if both points are defined by the same ancestors, in any order: the same point computed from 2 neighbor triangles
    bool hasSameAncestors(const PointToAdd& other) const;


    /// Future id of this point, or id of the vertex it is snapped on
    PointID getIdPoint() const { return m_idPoint; }
    /// Future id of the duplicated point if the cut splits this point, InvalidID otherwise
    PointID getIdClone() const { return m_idClone; }
    /// Type of the element containing this point: POINT if snapped on a vertex, EDGE or TRIANGLE
    sofa::geometry::ElementType getAncestorType() const { return m_ancestorType; }
    /// Id of the vertex, edge or triangle containing this point
    ElemID getOwnerId() const { return m_ownerId; }
    /// Ids of the existing vertices this point is interpolated from
    const sofa::type::vector<PointID>& getAncestors() const { return m_ancestors; }
    /// Barycentric coefficients of the ancestors
    const sofa::type::vector<SReal>& getCoefs() const { return m_coefs; }
    /// True if this point reuses an existing vertex
    bool isSnapped() const { return m_isSnapped; }
    /// Snapping value given at construction
    SReal getSnapValue() const { return m_snapValue; }

private:
    /// Future pointID of this pointToAdd
    PointID m_idPoint = sofa::InvalidID;
    /// Future pointID of this pointToAdd if this point is duplicated due to a cut
    PointID m_idClone = sofa::InvalidID;

    sofa::geometry::ElementType m_ancestorType = sofa::geometry::ElementType::UNKNOWN;

    ElemID m_ownerId = sofa::InvalidID;

    /// List of ancestors (existing point ID of the mesh)
    sofa::type::vector<PointID> m_ancestors;
    /// List of corresponding coefficients
    sofa::type::vector<SReal> m_coefs;

    bool m_isSnapped = false;

    SReal m_snapValue;
};


} //namespace sofa::component::topology::container::dynamic
