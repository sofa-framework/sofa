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
#define SOFA_COMPONENT_FORCEFIELD_CONSTANTFORCEFIELD_CPP

#include <sofa/component/mechanicalload/ConstantForceField.inl>
#include <sofa/core/ObjectFactory.h>

#include <sofa/defaulttype/VecTypes.h>
#include <sofa/defaulttype/RigidTypes.h>

namespace sofa::component::mechanicalload
{

using namespace sofa::defaulttype;

namespace
{
/// Calls f(force, position) for each force applied to an existing degree of freedom, in the order of the forces
template<class DataTypes, class Indices, class F>
void forEachAppliedForce(const Indices& indices, const typename DataTypes::VecDeriv& forces,
                         bool indexFromEnd, const typename DataTypes::VecCoord& positions, F&& f)
{
    for (std::size_t i = 0; i < indices.size() && i < forces.size(); ++i)
    {
        const auto index = indexFromEnd ? positions.size() - 1 - indices[i] : indices[i];
        if (index < positions.size())
            f(forces[i], positions[index]);
    }
}
}

/// The constant forces derive from the potential -f . x. A constant torque does not derive from a
/// potential in 3D (the rotations do not commute): it is not taken into account.
template <> SOFA_COMPONENT_MECHANICALLOAD_API
SReal ConstantForceField<defaulttype::Rigid3Types>::getPotentialEnergy(const core::MechanicalParams*, const DataVecCoord& x) const
{
    SReal energy = 0;
    bool hasTorque = false;
    forEachAppliedForce<defaulttype::Rigid3Types>(d_indices.getValue(), d_forces.getValue(), d_indexFromEnd.getValue(), x.getValue(),
        [&](const Deriv& force, const Coord& position)
        {
            energy -= force.getVCenter() * position.getCenter();
            hasTorque |= force.getVOrientation().norm2() > 0;
        });
    if (hasTorque)
    {
        msg_warning_once() << "A constant torque does not derive from a potential energy: it is not taken into account in the potential energy";
    }
    return energy;
}

/// In 2D, both the constant forces and the constant torques derive from a potential:
/// -f . x - tau theta.
template <> SOFA_COMPONENT_MECHANICALLOAD_API
SReal ConstantForceField<defaulttype::Rigid2Types>::getPotentialEnergy(const core::MechanicalParams*, const DataVecCoord& x) const
{
    SReal energy = 0;
    forEachAppliedForce<defaulttype::Rigid2Types>(d_indices.getValue(), d_forces.getValue(), d_indexFromEnd.getValue(), x.getValue(),
        [&](const Deriv& force, const Coord& position)
        {
            energy -= force.getVCenter() * position.getCenter();
            energy -= force.getVOrientation() * position.getOrientation();
        });
    return energy;
}

void registerConstantForceField(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(core::ObjectRegistrationData("Constant forces applied to given degrees of freedom.")
        .add< ConstantForceField<Vec3Types> >()
        .add< ConstantForceField<Vec2Types> >()
        .add< ConstantForceField<Vec1Types> >()
        .add< ConstantForceField<Vec6Types> >()
        .add< ConstantForceField<Rigid3Types> >()
        .add< ConstantForceField<Rigid2Types> >());
}

template class SOFA_COMPONENT_MECHANICALLOAD_API ConstantForceField<Vec3Types>;
template class SOFA_COMPONENT_MECHANICALLOAD_API ConstantForceField<Vec2Types>;
template class SOFA_COMPONENT_MECHANICALLOAD_API ConstantForceField<Vec1Types>;
template class SOFA_COMPONENT_MECHANICALLOAD_API ConstantForceField<Vec6Types>;
template class SOFA_COMPONENT_MECHANICALLOAD_API ConstantForceField<Rigid3Types>;
template class SOFA_COMPONENT_MECHANICALLOAD_API ConstantForceField<Rigid2Types>;


} // namespace sofa::component::mechanicalload
