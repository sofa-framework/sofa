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
#include <sofa/component/solidmechanics/fem/hyperelastic/HyperelasticMaterial.h>

namespace sofa::component::solidmechanics::fem::hyperelastic
{

template <class DataTypes>
void HyperelasticMaterial<DataTypes>::init()
{
    sofa::core::objectmodel::BaseObject::init();

    if (!this->isComponentStateInvalid())
    {
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
    }
}

template <class TDataTypes>
auto HyperelasticMaterial<TDataTypes>::computeStress(const DeformationGradient& F, sofa::Size elementId) -> StressVoigtVector
{
    SOFA_UNUSED(elementId);

    Strain<DataTypes> strain(deformationGradient, F);
    const auto P = this->firstPiolaKirchhoffStress(strain);
    const auto J = strain.getDeterminantDeformationGradient();
    using std::abs; // found by argument-dependent lookup for the Real which are not floating-point types
    assert(abs(J) > std::numeric_limits<Real>::epsilon());
    const auto sigma = (static_cast<Real>(1)/J) * P * F.transposed();

    StressVoigtVector stressVoigt;
    for (sofa::Size i = 0; i < type::NumberOfIndependentElements<spatial_dimensions>; ++i)
    {
        const auto [p, q] = type::toTensorIndices<spatial_dimensions>(i);
        stressVoigt[i] = (p == q) ? sigma(p, q) : static_cast<Real>(0.5) * (sigma(p, q) + sigma(q, p));
    }

    return stressVoigt;
}

}  // namespace elasticity
