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

#include <sofa/component/solidmechanics/fem/hyperelastic/hyperelasticmaterials/StableNeoHookeanMaterial.h>
#include <sofa/component/solidmechanics/fem/hyperelastic/HyperelasticMaterial.inl>

namespace sofa::component::solidmechanics::fem::hyperelastic
{

namespace stableneohookean
{

/// Cofactor matrix of F: cof(F) = dJ/dF = J F^-T, computed without any inversion
template <sofa::Size N, class Real>
sofa::type::Mat<N, N, Real> cofactor(const sofa::type::Mat<N, N, Real>& F)
{
    sofa::type::Mat<N, N, Real> cof;
    if constexpr (N == 1)
    {
        cof(0, 0) = 1;
    }
    else if constexpr (N == 2)
    {
        cof(0, 0) = F(1, 1);
        cof(0, 1) = -F(1, 0);
        cof(1, 0) = -F(0, 1);
        cof(1, 1) = F(0, 0);
    }
    else
    {
        static_assert(N == 3);
        for (sofa::Size i = 0; i < 3; ++i)
        {
            const sofa::Size i1 = (i + 1) % 3, i2 = (i + 2) % 3;
            for (sofa::Size j = 0; j < 3; ++j)
            {
                const sofa::Size j1 = (j + 1) % 3, j2 = (j + 2) % 3;
                cof(i, j) = F(i1, j1) * F(i2, j2) - F(i1, j2) * F(i2, j1);
            }
        }
    }
    return cof;
}

/// Levi-Civita symbol in 3D, for indices in {0, 1, 2}
constexpr int leviCivita(int a, int b, int c)
{
    return (a - b) * (b - c) * (c - a) / 2;
}

/// Second derivative of J = det(F): d cof(F)_ij / d F_kl
template <sofa::Size N, class Real>
Real hessianDeterminant(const sofa::type::Mat<N, N, Real>& F,
                        sofa::Index i, sofa::Index j, sofa::Index k, sofa::Index l)
{
    if constexpr (N == 1)
    {
        return 0;
    }
    else if constexpr (N == 2)
    {
        // epsilon_ik * epsilon_jl
        const auto eps = [](sofa::Index a, sofa::Index b) -> Real { return a == b ? 0 : (a < b ? 1 : -1); };
        return eps(i, k) * eps(j, l);
    }
    else
    {
        // epsilon_ikm * epsilon_jln * F_mn
        if (i == k || j == l)
        {
            return 0;
        }
        const sofa::Index m = 3 - i - k;
        const sofa::Index n = 3 - j - l;
        return static_cast<Real>(
            leviCivita(static_cast<int>(i), static_cast<int>(k), static_cast<int>(m)) *
            leviCivita(static_cast<int>(j), static_cast<int>(l), static_cast<int>(n))) * F(m, n);
    }
}

}

template <class DataTypes>
auto StableNeoHookeanMaterial<DataTypes>::alpha() const -> Real
{
    return static_cast<Real>(1) + m_mu / (m_lambda + m_mu);
}

template <class DataTypes>
auto StableNeoHookeanMaterial<DataTypes>::firstPiolaKirchhoffStress(Strain<DataTypes>& strain) -> StressTensor
{
    const DeformationGradient& F = strain.deformationGradient();
    const Real J = strain.getDeterminantDeformationGradient();

    // P = mu F + (lambda + mu) (J - alpha) dJ/dF
    return m_mu * F + ((m_lambda + m_mu) * (J - alpha())) * stableneohookean::cofactor(F);
}

template <class DataTypes>
auto StableNeoHookeanMaterial<DataTypes>::materialTangentModulus(Strain<DataTypes>& strain) -> TangentModulus
{
    const DeformationGradient& F = strain.deformationGradient();
    const Real J = strain.getDeterminantDeformationGradient();
    const DeformationGradient cof = stableneohookean::cofactor(F);

    const Real mu = m_mu;
    const Real lambdaMu = m_lambda + m_mu;
    const Real JminusAlpha = J - alpha();

    // dP_ij/dF_kl = mu delta_ik delta_jl + (lambda + mu) cof_ij cof_kl
    //               + (lambda + mu) (J - alpha) d^2J / dF_ij dF_kl
    return TangentModulus(
        [&](sofa::Index i, sofa::Index j, sofa::Index k, sofa::Index l)
        {
            Real A = lambdaMu * cof(i, j) * cof(k, l)
                + lambdaMu * JminusAlpha * stableneohookean::hessianDeterminant(F, i, j, k, l);
            if (i == k && j == l)
            {
                A += mu;
            }
            return A;
        });
}

template <class DataTypes>
auto StableNeoHookeanMaterial<DataTypes>::strainEnergyDensity(Strain<DataTypes>& strain) -> Real
{
    const Real I_C = strain.getInvariant1();
    const Real Jm1 = strain.getDeterminantDeformationGradient() - static_cast<Real>(1);

    // Equal to mu/2 (I_C - d) + (lambda + mu)/2 (J - alpha)^2 up to a constant chosen such that
    // the energy vanishes in the rest configuration
    return static_cast<Real>(0.5) * m_mu * (I_C - static_cast<Real>(spatial_dimensions))
        - m_mu * Jm1
        + static_cast<Real>(0.5) * (m_lambda + m_mu) * Jm1 * Jm1;
}

} // namespace sofa::component::solidmechanics::fem::hyperelastic
