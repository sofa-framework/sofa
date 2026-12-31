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

#include <sofa/component/solidmechanics/fem/hyperelastic/hyperelasticmaterials/OgdenMaterial.h>
#include <sofa/component/solidmechanics/fem/hyperelastic/PK2HyperelasticMaterial.inl>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <iomanip>

namespace sofa::component::solidmechanics::fem::hyperelastic
{

template <class DataTypes>
OgdenMaterial<DataTypes>::OgdenMaterial()
    : m_mu(initData(&m_mu, sofa::type::vector<Real>{static_cast<Real>(1e2)}, "mu",
                      "Material constant relevant to the shear modulus"))
    , m_alpha(initData(&m_alpha, sofa::type::vector<Real>{static_cast<Real>(1.5)}, "alpha",
                      "Material constant exponent related to strain-stiffening"))
    , m_kappa(initData(&m_kappa, static_cast<Real>(1e3), "kappa",
                      "Material constant related to the bulk modulus"))
{}

template <class DataTypes>
void OgdenMaterial<DataTypes>::init()
{
    const auto& mu = m_mu.getValue();
    const auto& alpha = m_alpha.getValue();

    if (mu.empty() || mu.size() != alpha.size())
    {
        msg_error() << "mu and alpha must be non-empty and of the same size (got " << mu.size()
                    << " and " << alpha.size() << ")";
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    }

    if (std::any_of(alpha.begin(), alpha.end(), [](Real a) { return a == static_cast<Real>(0); }))
    {
        msg_error() << "alpha values must be non-zero";
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    }

    PK2HyperelasticMaterial<DataTypes>::init();
}

template <class DataTypes>
auto OgdenMaterial<DataTypes>::secondPiolaKirchhoffStress(Strain<DataTypes>& strain) -> StressTensor
{
    using EigenMatrix = Eigen::Matrix<Real, spatial_dimensions, spatial_dimensions>;

    const auto& C = strain.getRightCauchyGreenTensor();
    const auto C_1 = sofa::type::inverse(C);

    const auto J = strain.getDeterminantDeformationGradient();
    assert(J > 0);

    const auto S_isochoric = [this, J, &strain, &C_1, &C] ()
    {
        const auto& mu = m_mu.getValue();
        const auto& alpha = m_alpha.getValue();

        EigenMatrix CEigen;
        for (sofa::Index m = 0; m < spatial_dimensions; ++m)
            for (sofa::Index n = 0; n < spatial_dimensions; ++n) 
                CEigen(m, n) = C(m, n);

        Eigen::SelfAdjointEigenSolver<EigenMatrix> EigenProblemSolver(CEigen, Eigen::ComputeEigenvectors);
        if (EigenProblemSolver.info() != Eigen::Success)
            dmsg_warning("OgdenMaterial") << "EigenSolver iterations failed to converge";

        const auto eigenvectors = EigenProblemSolver.eigenvectors();
        const auto eigenvalues = EigenProblemSolver.eigenvalues();

        StressTensor S{};

        for (sofa::Index p = 0; p < mu.size(); ++p)
        {
            const Real FJ = pow(J, -alpha[p] / static_cast<Real>(spatial_dimensions));

            // Precompute trace of C^(alpha/2) and eigenvalue powers: lambda^(alpha/2 - 1)
            const Real aBy2 = static_cast<Real>(0.5) * alpha[p];
            const Real aBy2Minus1 = aBy2 - static_cast<Real>(1);
            Real trCaBy2{static_cast<Real>(0)};
            typename DataTypes::Coord eigenvaluePowers{};
            for (sofa::Index n = 0; n < spatial_dimensions; ++n)
            {
                trCaBy2 += pow(eigenvalues(n), aBy2);
                eigenvaluePowers(n) = pow(eigenvalues(n), aBy2Minus1);
            }

            const Real coefS1 = FJ * mu[p] / (alpha[p] * static_cast<Real>(2));
            const Real coefS2 = -FJ * mu[p] / (alpha[p] * static_cast<Real>(2 * spatial_dimensions)) * trCaBy2;

            for (sofa::Index i = 0; i < spatial_dimensions; ++i)
            {
                for (sofa::Index j = 0; j < spatial_dimensions; ++j)
                {
                    for (sofa::Index n = 0; n < spatial_dimensions; ++n)
                        S(i,j) += coefS1 * eigenvaluePowers(n) * eigenvectors(i,n) * eigenvectors(j,n);
                    S(i,j) += coefS2 * C_1(j, i);
                }
            }
        }

        return static_cast<Real>(2) * S;
    }();

    const auto S_volumetric = [this, J, &C_1]()
    {
        const Real kappa = m_kappa.getValue();
        return kappa * log(J) * C_1;
    }();

    return S_isochoric + S_volumetric;
}

template <class DataTypes>
auto OgdenMaterial<DataTypes>::elasticityTensor(Strain<DataTypes>& strain) -> ElasticityTensor
{
    using EigenMatrix = Eigen::Matrix<Real, spatial_dimensions, spatial_dimensions>;

    const auto& mu = m_mu.getValue();
    const auto& alpha = m_alpha.getValue();
    const Real kappa = m_kappa.getValue();

    const auto& C = strain.getRightCauchyGreenTensor();
    const auto C_1 = sofa::type::inverse(C);

    const Real J = strain.getDeterminantDeformationGradient();
    assert(J > 0);

    EigenMatrix CEigen;
    for (sofa::Index m = 0; m < spatial_dimensions; ++m)
        for (sofa::Index n = 0; n < spatial_dimensions; ++n)
            CEigen(m, n) = C(m, n);

    Eigen::SelfAdjointEigenSolver<EigenMatrix> EigenProblemSolver(CEigen, Eigen::ComputeEigenvectors);
    if (EigenProblemSolver.info() != Eigen::Success)
        dmsg_warning("OgdenMaterial") << "EigenSolver iterations failed to converge";
    const auto eigenvectors = EigenProblemSolver.eigenvectors();
    const auto eigenvalues = EigenProblemSolver.eigenvalues();

    const auto nbTerms = mu.size();
    sofa::type::vector<Real> FJ(nbTerms), aBy2Minus1(nbTerms), trCaBy2(nbTerms);
    sofa::type::vector<typename DataTypes::Coord> eigenvaluePowers1(nbTerms), eigenvaluePowers2(nbTerms);
    sofa::type::vector<RightCauchyGreenTensor> CaBy2Minus1(nbTerms);

    RightCauchyGreenTensor EigenBasis;
    for (sofa::Index n = 0; n < spatial_dimensions; ++n)
        for (sofa::Index m = 0; m < spatial_dimensions; ++m) 
            EigenBasis(n,m) = eigenvectors(n,m);

    // Precompute terms that are shared over the upcoming ijkl loop
    for (sofa::Index p = 0; p < nbTerms; ++p)
    {
        FJ[p] = pow(J, -alpha[p] / static_cast<Real>(spatial_dimensions));

        // Trace of C^(alpha/2) and eigenvalue powers: lambda^(a/2 - 1) and lambda^(a/2 - 2)
        const Real aBy2 = static_cast<Real>(0.5) * alpha[p];
        aBy2Minus1[p] = aBy2 - static_cast<Real>(1);
        for (sofa::Index n = 0; n < spatial_dimensions; ++n)
        {
            trCaBy2[p] += pow(eigenvalues(n), aBy2);
            eigenvaluePowers1[p](n) = pow(eigenvalues(n), aBy2Minus1[p]);
            eigenvaluePowers2[p](n) = pow(eigenvalues(n), aBy2Minus1[p] - static_cast<Real>(1));
        }

        // C^(alpha1/2 - 1) from eigenbasis: V * D * V^T; D_i = lambda_i^(alpha1/2 - 1)
        RightCauchyGreenTensor D;
        for (sofa::Index n = 0; n < spatial_dimensions; ++n)
            D(n,n) = eigenvaluePowers1[p](n);
        CaBy2Minus1[p] = EigenBasis*D*(EigenBasis.transposed());
    }

    return ElasticityTensor(
        [&](sofa::Index i, sofa::Index j, sofa::Index k, sofa::Index l)
        {
            // Derivative of S_isochoric with respect to C
            const Real T_isochoric = [&]()
            {
                Real sum{static_cast<Real>(0)};

                for (sofa::Index p = 0; p < nbTerms; ++p)
                {
                    const Real coefSpectral = FJ[p] * mu[p] / alpha[p] * aBy2Minus1[p];
                    const Real coefRotational = FJ[p] * mu[p] / alpha[p];

                    // Spectral decomposition contributions; derivatives of eigenvalues and eigenvectors
                    for (sofa::Index n = 0; n < spatial_dimensions; ++n)
                    {
                        sum += coefSpectral * eigenvaluePowers2[p](n) * eigenvectors(i,n) * eigenvectors(j,n)
                             * eigenvectors(k,n) * eigenvectors(l,n);

                        for (sofa::Index m = 0; m < spatial_dimensions; ++m)
                        {
                            // This sum is taken over only for m != n
                            if (m == n) continue;
                            
                            // Eigenvalue multiplicity (val1 == val2) causes an indeterminate form;
                            // In that case, the limit of the expression is used
                            constexpr Real tol = static_cast<Real>(1e-8);
                            using std::abs;
                            const Real maxEval = std::max(abs(eigenvalues(n)), abs(eigenvalues(m)));
                            const bool isDegenerate = abs(eigenvalues(n) - eigenvalues(m)) < maxEval * tol;
                            const Real eigenvalueMultiplier = isDegenerate
                                ? aBy2Minus1[p] * eigenvaluePowers2[p](n) 
                                : (eigenvaluePowers1[p](n) - eigenvaluePowers1[p](m)) / (eigenvalues(n) - eigenvalues(m));

                            sum += static_cast<Real>(0.5) * coefRotational * eigenvalueMultiplier *
                                       (eigenvectors(i,n) * eigenvectors(j,m) * eigenvectors(k,m) * eigenvectors(l,n)
                                        + eigenvectors(i,n) * eigenvectors(j,m) * eigenvectors(k,n) * eigenvectors(l,m));
                        }
                    }

                    // Remaining terms grouped to highlight respective contribution from 
                    // differentiating coefS1, coefS2 and C^(-1) from S_isochoric
                    sum += FJ[p] * mu[p] * (
                            // Contribution from derivative of F(J)
                            trCaBy2[p] / static_cast<Real>(2 * spatial_dimensions * spatial_dimensions) * C_1(j,i) * C_1(l,k) - 
                            // Contribution from derivatives of C^(alpha/2 - 1) and tr(C^(alpha/2))
                            (CaBy2Minus1[p](j,i) * C_1(l,k) + C_1(j,i) * CaBy2Minus1[p](k,l)) 
                            / static_cast<Real>(2 * spatial_dimensions) +
                            // Contribution from derivative of C^(-1) 
                            trCaBy2[p] / (static_cast<Real>(2 * spatial_dimensions) * alpha[p]) 
                            * (C_1(j,k) * C_1(l,i) + C_1(j,l) * C_1(k,i))
                    );
                }

                return sum;
            }();

            // Derivative of S_volumetric with respect to C
            const Real T_volumetric = static_cast<Real>(0.5) * kappa * C_1(l,k) * C_1(j,i) 
                - static_cast<Real>(0.5) * kappa * log(J) 
                    * (C_1(j,k) * C_1(l,i) + C_1(j,l) * C_1(k,i));

            return static_cast<Real>(2) * (T_isochoric + T_volumetric);
        });
}

template <class DataTypes>
auto OgdenMaterial<DataTypes>::strainEnergyDensity(Strain<DataTypes>& strain) -> Real
{
    using EigenMatrix = Eigen::Matrix<Real, spatial_dimensions, spatial_dimensions>;

    const auto& mu = m_mu.getValue();
    const auto& alpha = m_alpha.getValue();
    const Real kappa = m_kappa.getValue();

    const auto& C = strain.getRightCauchyGreenTensor();

    const Real J = strain.getDeterminantDeformationGradient();
    assert(J > 0);

    EigenMatrix CEigen;
    for (sofa::Index m = 0; m < spatial_dimensions; ++m)
        for (sofa::Index n = 0; n < spatial_dimensions; ++n)
            CEigen(m, n) = C(m, n);

    Eigen::SelfAdjointEigenSolver<EigenMatrix> EigenProblemSolver(CEigen, Eigen::EigenvaluesOnly);
    if (EigenProblemSolver.info() != Eigen::Success)
        dmsg_warning("OgdenMaterial") << "EigenSolver iterations failed to converge";
    const auto eigenvalues = EigenProblemSolver.eigenvalues();

    Real W_isochoric{static_cast<Real>(0)};
    for (sofa::Index p = 0; p < mu.size(); ++p)
    {
        const Real aBy2 = static_cast<Real>(0.5) * alpha[p];
        Real trCaBy2{static_cast<Real>(0)};
        for (sofa::Index n = 0; n < spatial_dimensions; ++n)
            trCaBy2 += pow(eigenvalues(n), aBy2);

        const Real FJ = pow(J, -alpha[p] / static_cast<Real>(spatial_dimensions));
        W_isochoric += mu[p] / (alpha[p] * alpha[p]) * (FJ * trCaBy2 - static_cast<Real>(spatial_dimensions));
    }

    const Real logJ = log(J);
    const Real W_volumetric = static_cast<Real>(0.5) * kappa * logJ * logJ;

    return W_isochoric + W_volumetric;
}

}  // namespace elasticity
