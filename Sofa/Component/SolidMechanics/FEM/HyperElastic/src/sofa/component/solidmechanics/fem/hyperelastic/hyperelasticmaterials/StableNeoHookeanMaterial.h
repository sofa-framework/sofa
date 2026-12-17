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

#include <sofa/component/solidmechanics/fem/hyperelastic/config.h>
#include <sofa/component/solidmechanics/fem/hyperelastic/HyperelasticMaterial.h>
#include <sofa/component/solidmechanics/fem/hyperelastic/hyperelasticmaterials/LinearMechanicalParametersComponent.h>

#if !defined(SOFA_COMPONENT_SOLIDMECHANICS_FEM_HYPERELASTIC_MATERIAL_STABLENEOHOOKEANMATERIAL_CPP)
#include <sofa/defaulttype/VecTypes.h>
#endif

namespace sofa::component::solidmechanics::fem::hyperelastic
{

/**
 * Stable Neo-Hookean material.
 *
 * From:
 * Smith, Breannan, Fernando De Goes, and Theodore Kim.
 * "Stable neo-hookean flesh simulation."
 * ACM Transactions on Graphics (TOG) 37.2 (2018): 1-15.
 *
 * The regularized origin barrier is removed according to:
 * Kim, Theodore, and David Eberle.
 * "Dynamic deformables: implementation and production practicalities (now with code!)."
 * ACM SIGGRAPH 2022 Courses. 2022.
 *
 * Strain energy density, with J = det(F) and I_C = tr(F^T F):
 *   W = mu/2 (I_C - d) - mu (J - 1) + (lambda + mu)/2 (J - 1)^2
 *     = mu/2 (I_C - d) + (lambda + mu)/2 (J - alpha)^2 + constant,  alpha = 1 + mu / (lambda + mu)
 * where lambda and mu are the Lamé coefficients computed from the Young's modulus and the
 * Poisson's ratio.
 *
 * The stress and its derivative are written directly in terms of F (and not of C = F^T F as in
 * a PK2-based material): P = mu F + (lambda + mu) (J - alpha) cof(F), which is polynomial in F.
 * It is therefore well-defined for degenerate (J = 0) and inverted (J < 0) elements, which is
 * the whole point of this model. A formulation based on C^-1 is singular at J = 0.
 *
 * The material tangent dP/dF is indefinite when (J - alpha) < 0 is large (e.g. inverted
 * elements). Use the eigenvalues filter of the force field (materialEigenvaluesFilter =
 * "ClampNegative") to get a positive semi-definite stiffness matrix in such cases.
 */
template <class DataTypes>
class StableNeoHookeanMaterial :
    public HyperelasticMaterial<DataTypes>,
    public LinearMechanicalParametersComponent<DataTypes>
{
public:
    SOFA_CLASS2(
        StableNeoHookeanMaterial,
        HyperelasticMaterial<DataTypes>,
        LinearMechanicalParametersComponent<DataTypes>);

private:
    using Real = sofa::Real_t<DataTypes>;

    static constexpr sofa::Size spatial_dimensions = DataTypes::spatial_dimensions;

    using DeformationGradient = typename HyperelasticMaterial<DataTypes>::DeformationGradient;
    using StressTensor = typename HyperelasticMaterial<DataTypes>::StressTensor;
    using TangentModulus = typename HyperelasticMaterial<DataTypes>::TangentModulus;

    using LinearMechanicalParametersComponent<DataTypes>::m_lambda;
    using LinearMechanicalParametersComponent<DataTypes>::m_mu;

public:
    StressTensor firstPiolaKirchhoffStress(Strain<DataTypes>& strain) override;

    TangentModulus materialTangentModulus(Strain<DataTypes>& strain) override;

    Real strainEnergyDensity(Strain<DataTypes>& strain) override;

private:
    [[nodiscard]]
    Real alpha() const;
};

#if !defined(SOFA_COMPONENT_SOLIDMECHANICS_FEM_HYPERELASTIC_MATERIAL_STABLENEOHOOKEANMATERIAL_CPP)
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_HYPERELASTIC_API StableNeoHookeanMaterial<sofa::defaulttype::Vec1Types>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_HYPERELASTIC_API StableNeoHookeanMaterial<sofa::defaulttype::Vec2Types>;
extern template class SOFA_COMPONENT_SOLIDMECHANICS_FEM_HYPERELASTIC_API StableNeoHookeanMaterial<sofa::defaulttype::Vec3Types>;
#endif

} // namespace sofa::component::solidmechanics::fem::hyperelastic
