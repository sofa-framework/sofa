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

#include <sofa/component/solidmechanics/fem/elastic/BaseElementLinearFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/FEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/impl/rotations/HexahedronRotation.h>
#include <sofa/component/solidmechanics/fem/elastic/impl/rotations/IdentityRotation.h>
#include <sofa/component/solidmechanics/fem/elastic/impl/rotations/PolarDecomposition.h>
#include <sofa/component/solidmechanics/fem/elastic/impl/rotations/RotationMethodsContainer.h>
#include <sofa/component/solidmechanics/fem/elastic/impl/rotations/TriangleRotation.h>
#include <sofa/core/behavior/ForceField.h>
#include <sofa/core/behavior/RotationFinder.h>
#include <sofa/component/solidmechanics/fem/elastic/CauchyStressEvaluator.h>

#if !defined(SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_ELEMENT_COROTATIONAL_FEM_FORCE_FIELD_CPP)
#include <sofa/fem/FiniteElement[all].h>
#endif

namespace sofa::component::solidmechanics::fem::elastic
{

/**
 * @brief A container for rotation computation methods in corotational formulations
 *
 * This class provides element-specific rotation computation strategies for common element types.
 *
 * @tparam DataTypes The data type used throughout the simulation (e.g., sofa::defaulttype::Vec3Types for 3D)
 * @tparam ElementType The element type (e.g., sofa::geometry::Triangle, sofa::geometry::Tetrahedron)
 *
 * Inherits from RotationMethodsContainer with pre-defined rotation strategies.
 *
 * The class is specialized for some elements because some rotation strategies can be used only
 * for specific elements.
 */
template <class DataTypes, class ElementType>
struct RotationMethods : RotationMethodsContainer<DataTypes, ElementType,
    RigidFitStablePolarDecomposition<DataTypes, ElementType>, RigidFitPolarDecomposition<DataTypes, ElementType>, IdentityRotation,
    AffineFitStablePolarDecomposition<DataTypes, ElementType>, AffineFitPolarDecomposition<DataTypes, ElementType>
>
{
    using Inherit = RotationMethodsContainer<DataTypes, ElementType,
        RigidFitStablePolarDecomposition<DataTypes, ElementType>, RigidFitPolarDecomposition<DataTypes, ElementType>, IdentityRotation,
        AffineFitStablePolarDecomposition<DataTypes, ElementType>, AffineFitPolarDecomposition<DataTypes, ElementType>>;
    explicit RotationMethods(sofa::core::objectmodel::BaseObject* parent) : Inherit(parent)
    {}
};

template <class Real>
using Vec3Real = sofa::defaulttype::StdVectorTypes<sofa::type::Vec<3, Real>, sofa::type::Vec<3, Real>, Real>;

//partial specialization for linear triangle in 3D
template <class Real>
struct RotationMethods<Vec3Real<Real>, sofa::geometry::Triangle> : RotationMethodsContainer<Vec3Real<Real>, sofa::geometry::Triangle,
    RigidFitStablePolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>, RigidFitPolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>, IdentityRotation, TriangleRotation<Vec3Real<Real>>,
    AffineFitStablePolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>, AffineFitPolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>
>
{
    using Inherit = RotationMethodsContainer<Vec3Real<Real>, sofa::geometry::Triangle,
        RigidFitStablePolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>, RigidFitPolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>, IdentityRotation, TriangleRotation<Vec3Real<Real>>,
        AffineFitStablePolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>, AffineFitPolarDecomposition<Vec3Real<Real>, sofa::geometry::Triangle>>;

    explicit RotationMethods(sofa::core::objectmodel::BaseObject* parent) : Inherit(parent)
    {
        this->d_rotationMethod.setValue(TriangleRotation<Vec3Real<Real>>::getItem().key);
    }
};

//partial specialization for linear tetrahedron
template <class DataTypes>
struct RotationMethods<DataTypes, sofa::geometry::Tetrahedron> : RotationMethodsContainer<DataTypes, sofa::geometry::Tetrahedron,
    RigidFitStablePolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>, RigidFitPolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>, IdentityRotation, TriangleRotation<DataTypes>,
    AffineFitStablePolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>, AffineFitPolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>
>
{
    using Inherit = RotationMethodsContainer<DataTypes, sofa::geometry::Tetrahedron,
        RigidFitStablePolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>, RigidFitPolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>, IdentityRotation, TriangleRotation<DataTypes>,
        AffineFitStablePolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>, AffineFitPolarDecomposition<DataTypes, sofa::geometry::Tetrahedron>>;

    explicit RotationMethods(sofa::core::objectmodel::BaseObject* parent) : Inherit(parent)
    {
        this->d_rotationMethod.setValue(TriangleRotation<DataTypes>::getItem().key);
    }
};

//partial specialization for linear hexahedron
template <class DataTypes>
struct RotationMethods<DataTypes, sofa::geometry::Hexahedron> : RotationMethodsContainer<DataTypes, sofa::geometry::Hexahedron,
    RigidFitStablePolarDecomposition<DataTypes, sofa::geometry::Hexahedron>, RigidFitPolarDecomposition<DataTypes, sofa::geometry::Hexahedron>, IdentityRotation, HexahedronRotation<DataTypes>,
    AffineFitStablePolarDecomposition<DataTypes, sofa::geometry::Hexahedron>, AffineFitPolarDecomposition<DataTypes, sofa::geometry::Hexahedron>
>
{
    using Inherit = RotationMethodsContainer<DataTypes, sofa::geometry::Hexahedron,
        RigidFitStablePolarDecomposition<DataTypes, sofa::geometry::Hexahedron>, RigidFitPolarDecomposition<DataTypes, sofa::geometry::Hexahedron>, IdentityRotation, HexahedronRotation<DataTypes>,
        AffineFitStablePolarDecomposition<DataTypes, sofa::geometry::Hexahedron>, AffineFitPolarDecomposition<DataTypes, sofa::geometry::Hexahedron>>;

    explicit RotationMethods(sofa::core::objectmodel::BaseObject* parent) : Inherit(parent)
    {
        this->d_rotationMethod.setValue(HexahedronRotation<DataTypes>::getItem().key);
    }
};

//partial specialization for quadratic tetrahedron
template <class DataTypes>
struct RotationMethods<DataTypes, sofa::geometry::QuadraticTetrahedron> : RotationMethodsContainer<DataTypes, sofa::geometry::QuadraticTetrahedron,
    RigidFitPolarDecomposition<DataTypes, sofa::geometry::QuadraticTetrahedron>, IdentityRotation,
    AffineFitPolarDecomposition<DataTypes, sofa::geometry::QuadraticTetrahedron>
>
{
    using Inherit = RotationMethodsContainer<DataTypes, sofa::geometry::QuadraticTetrahedron,
        RigidFitPolarDecomposition<DataTypes, sofa::geometry::QuadraticTetrahedron>, IdentityRotation,
        AffineFitPolarDecomposition<DataTypes, sofa::geometry::QuadraticTetrahedron>>;

    explicit RotationMethods(sofa::core::objectmodel::BaseObject* parent) : Inherit(parent)
    {
        this->d_rotationMethod.setValue(RigidFitPolarDecomposition<DataTypes, sofa::geometry::QuadraticTetrahedron>::getItem().key);
    }
};


template <class DataTypes, class ElementType>
class CorotationalFEMForceField :
    public BaseElementLinearFEMForceField<DataTypes, ElementType>,
    public FEMForceField<DataTypes, DataTypes, ElementType>,
    public sofa::core::behavior::RotationFinder<DataTypes>,
    public CauchyStressEvaluator<DataTypes>
{
public:
    SOFA_CLASS3(
        SOFA_TEMPLATE2(CorotationalFEMForceField, DataTypes, ElementType),
        SOFA_TEMPLATE2(BaseElementLinearFEMForceField, DataTypes, ElementType),
        SOFA_TEMPLATE3(FEMForceField, DataTypes, DataTypes, ElementType),
        SOFA_TEMPLATE(sofa::core::behavior::RotationFinder, DataTypes));

private:
    using trait = sofa::component::solidmechanics::fem::elastic::trait<DataTypes, DataTypes, ElementType>;
    using ElementGradient = typename trait::ElementGradient;
    using ElementDisplacement = typename trait::ElementDisplacement;
    using RotationMatrix = sofa::type::Mat<trait::spatial_dimensions, trait::spatial_dimensions, sofa::Real_t<DataTypes>>;
    using DeformationGradient = typename trait::DeformationGradient;
    using StressVoigtVector = typename trait::StressVoigtVector;

public:

    CorotationalFEMForceField();

    void init() override;

    void buildStiffnessMatrix(sofa::core::behavior::StiffnessMatrix* matrix) override;

    using sofa::core::behavior::ForceField<DataTypes>::getPotentialEnergy;
    SReal getPotentialEnergy(const sofa::core::MechanicalParams*, const sofa::DataVecCoord_t<DataTypes>& x) const override;

    const sofa::type::vector<RotationMatrix>& getElementRotations() const { return m_rotations; }

    /// Rotation of each node from the rest configuration to the configuration of the last computed
    /// forces. It is the average of the rotations of the elements around the node, or the identity
    /// if there is none. In 2D, it is the rotation around the z-axis.
    const sofa::type::vector<sofa::type::Mat<3, 3, sofa::Real_t<DataTypes>>>& getRotations() override;

    /// Write the rotations of the nodes in the diagonal blocks of a matrix, from the row offset
    void getRotations(sofa::linearalgebra::BaseMatrix* m, int offset = 0) override;

    StressVoigtVector computeStress(const DeformationGradient& F, sofa::Size elementId) override;

    sofa::Data<bool> d_consistentTangent;
    sofa::Data<bool> d_symmetrizeTangent;

protected:

    void beforeElementForce(const sofa::core::MechanicalParams* mparams,
        sofa::type::vector<ElementGradient>& f,
        const sofa::VecCoord_t<DataTypes>& x) override;

    void computeElementsForces(
        const sofa::simulation::Range<std::size_t>& range,
        const sofa::core::MechanicalParams* mparams,
        sofa::type::vector<ElementGradient>& f,
        const sofa::VecCoord_t<DataTypes>& x) override;

    void computeElementsForcesDeriv(
        const sofa::simulation::Range<std::size_t>& range,
        const sofa::core::MechanicalParams* mparams,
        sofa::type::vector<ElementGradient>& elementForcesDeriv,
        const sofa::VecDeriv_t<DataTypes>& nodeDx) override;

    sofa::type::vector<RotationMatrix> m_rotations;
    sofa::type::vector<RotationMatrix> m_initialRotationsTransposed;

    /// Storage for getRotations
    sofa::type::vector<sofa::type::Mat<3, 3, sofa::Real_t<DataTypes>>> m_nodeRotations;

    /// Element stiffness plus the stiffness due to the element rotation, in the element frame,
    /// accumulated in computeElementsForces. Empty if consistentTangent is off.
    sofa::type::vector<typename trait::ElementHessian> m_tangents;

    /// Local displacement of the element nodes in the element's own rotated frame. Flat vector.
    ElementDisplacement computeElementLocalDisplacement(
        const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& nodes,
        const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& restNodes,
        const RotationMatrix& rotation) const;

    sofa::Coord_t<DataTypes> translation(const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& nodes) const;
    static sofa::Coord_t<DataTypes> computeCentroid(const std::array<sofa::Coord_t<DataTypes>, trait::NumberOfNodesInElement>& nodes);

    RotationMethods<DataTypes, ElementType> m_rotationMethods;

    void computeRotations(sofa::type::vector<RotationMatrix>& rotations,
        const sofa::VecCoord_t<DataTypes>& nodePositions,
        const sofa::VecCoord_t<DataTypes>& nodeRestPositions);
    void computeInitialRotations();
};



#if !defined(SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_COROTATIONAL_FEM_FORCE_FIELD_CPP)
// extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec1Types, sofa::geometry::Edge>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec2Types, sofa::geometry::Edge>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::Edge>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec2Types, sofa::geometry::Triangle>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::Triangle>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec2Types, sofa::geometry::Quad>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::Quad>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::Tetrahedron>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::Hexahedron>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::Prism>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::Pyramid>;

extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec2Types, sofa::geometry::QuadraticEdge>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::QuadraticEdge>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec2Types, sofa::geometry::QuadraticTriangle>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::QuadraticTriangle>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec2Types, sofa::geometry::QuadraticQuad>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::QuadraticQuad>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::QuadraticTetrahedron>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_API CorotationalFEMForceField<sofa::defaulttype::Vec3Types, sofa::geometry::QuadraticHexahedron>;
#endif

}  // namespace sofa::component::solidmechanics::fem::elastic
