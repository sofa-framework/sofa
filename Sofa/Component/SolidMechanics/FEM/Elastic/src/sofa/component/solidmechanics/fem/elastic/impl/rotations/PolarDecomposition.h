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

#include <sofa/core/trait/DataTypes.h>
#include <sofa/fem/FiniteElement.h>
#include <sofa/helper/SelectableItem.h>
#include <sofa/helper/decompose.h>

namespace sofa::component::solidmechanics::fem::elastic
{

/// How the motion of the nodes is fitted before the polar decomposition.
enum class Fit { Rigid, Affine };

/// How the polar decomposition is computed: 
/// Standard calls Decompose::polarDecomposition
/// Stable calls Decompose::polarDecomposition_stable
enum class Algorithm { Standard, Stable };

/**
 * @brief Estimates the element rotation from a fitted deformation gradient.
 *
 * The fitted matrix F = sum_k p_k w_k^T approximates the map between centered
 * rest and current node positions. Its polar decomposition F = R S provides R.
 * - Rigid fit: best-fit rotation, exact for rigid motion.
 * - Affine fit: least-squares affine map, exact for affine motion.
 */
template <class DataTypes, class ElementType, Fit FitType, Algorithm AlgorithmType>
struct PolarDecomposition
{
    using RotationMatrix = sofa::type::Mat<DataTypes::spatial_dimensions, DataTypes::spatial_dimensions, sofa::Real_t<DataTypes>>;
    using StretchMatrix = RotationMatrix;

    /// Number of dimensions by which the element is embedded in the ambient space.
    // TODO: embedded elements (Codimension > 0) are not fully supported.
    static constexpr sofa::Size Codimension =
        DataTypes::spatial_dimensions - sofa::fem::FiniteElement<ElementType, DataTypes>::TopologicalDimension;

    /// Computes the arithmetic mean of the element's node positions.
    template<std::size_t NumberOfNodesInElement>
    static sofa::Coord_t<DataTypes> computeElementCentroid(const std::array<sofa::Coord_t<DataTypes>, NumberOfNodesInElement>& nodes)
    {
        sofa::Coord_t<DataTypes> centroid;
        for (const auto& node : nodes)
        {
            centroid += node;
        }
        centroid /= static_cast<sofa::Real_t<DataTypes>>(NumberOfNodesInElement);
        return centroid;
    }

    /// Fit weights from centered rest positions q_k, with M = sum_k q_k q_k^T:
    /// - rigid fit: w_k = q_k
    /// - affine fit: w_k = M^-1 q_k
    template<std::size_t NumberOfNodesInElement>
    static auto computeFitWeights(const std::array<sofa::Coord_t<DataTypes>, NumberOfNodesInElement>& nodesRestPosition)
    {
        const auto t0 = computeElementCentroid(nodesRestPosition);

        sofa::type::Mat<NumberOfNodesInElement, DataTypes::spatial_dimensions, sofa::Real_t<DataTypes>> Q(sofa::type::NOINIT);
        for (sofa::Size j = 0; j < NumberOfNodesInElement; ++j)
        {
            Q[j] = nodesRestPosition[j] - t0;
        }

        if constexpr (Codimension > 0)
        {
            // M is singular for embedded elements; use the rigid-fit weights.
            return Q;
        }
        else
        {
            const auto M = Q.multTranspose(Q);
            // Condition the matrices against deterioration due to small element size by scaling
            // with 1/tr(M). Computed rotations are unaffected.
            const auto oneByTraceM = static_cast<sofa::Real_t<DataTypes>>(1) / sofa::type::trace(M);
            if constexpr (FitType == Fit::Affine)
            {
                return Q * (M * oneByTraceM).inverted() * oneByTraceM;
            }
            else
            {
                return Q * oneByTraceM;
            }
        }
    }

    /// Computes F = sum_k p_k w_k^T from centered current positions p_k.
    template<std::size_t NumberOfNodesInElement>
    static RotationMatrix computeFitMatrix(
        const std::array<sofa::Coord_t<DataTypes>, NumberOfNodesInElement>& nodesPosition,
        const sofa::type::Mat<NumberOfNodesInElement, DataTypes::spatial_dimensions, sofa::Real_t<DataTypes>>& w)
    {
        const auto t = computeElementCentroid(nodesPosition);

        sofa::type::Mat<NumberOfNodesInElement, DataTypes::spatial_dimensions, sofa::Real_t<DataTypes>> P(sofa::type::NOINIT);
        for (sofa::Size j = 0; j < NumberOfNodesInElement; ++j)
        {
            P[j] = nodesPosition[j] - t;
        }

        return P.multTranspose(w);
    }

    /// Computes the element rotation R from the polar decomposition F = R S.
    template<std::size_t NumberOfNodesInElement>
    void computeRotation(RotationMatrix& rotationMatrix, const RotationMatrix& initialRotationMatrix,
        const std::array<sofa::Coord_t<DataTypes>, NumberOfNodesInElement>& nodesPosition,
        const std::array<sofa::Coord_t<DataTypes>, NumberOfNodesInElement>& nodesRestPosition) const
    {
        SOFA_UNUSED(initialRotationMatrix);

        const auto F = computeFitMatrix<NumberOfNodesInElement>(nodesPosition, computeFitWeights(nodesRestPosition));

        if constexpr (AlgorithmType == Algorithm::Standard)
        {
            sofa::helper::Decompose<sofa::Real_t<DataTypes>>::polarDecomposition(F, rotationMatrix);
        }
        else
        {
            sofa::helper::Decompose<sofa::Real_t<DataTypes>>::polarDecomposition_stable(F, rotationMatrix);
        }
    }

    /// Rotation Jacobian G_k = A^-1 [w_k]_x, with S = R^T F and
    /// A = tr(S) I - S in 3D, or A = tr(S) in 2D.
    /// @return false for embedded elements or singular A.
    template<std::size_t NumberOfNodesInElement, class JacobianBlock>
    bool computeRotationJacobian(std::array<JacobianBlock, NumberOfNodesInElement>& jacobian,
        const RotationMatrix& rotationMatrix,
        const std::array<sofa::Coord_t<DataTypes>, NumberOfNodesInElement>& nodesPosition,
        const std::array<sofa::Coord_t<DataTypes>, NumberOfNodesInElement>& nodesRestPosition)
    {
        if constexpr (DataTypes::spatial_dimensions == 1)
        {
            // In 1D, there is no rotation.
            return true;
        }
        else if constexpr (Codimension > 0)
        {
            // The rotation Jacobian is not implemented for embedded elements.
            jacobian = {};
            return false;
        }
        else
        {
            const auto w = computeFitWeights(nodesRestPosition);
            const auto F = computeFitMatrix<NumberOfNodesInElement>(nodesPosition, w);
            const StretchMatrix S = rotationMatrix.multTranspose(F);

            sofa::type::Mat<JacobianBlock::nbLines, JacobianBlock::nbLines, sofa::Real_t<DataTypes>> A;
            if constexpr (DataTypes::spatial_dimensions == 3)
            {
                A = StretchMatrix::Identity() * sofa::type::trace(S) - S;
            }
            else
            {
                A(0, 0) = sofa::type::trace(S);
            }

            decltype(A) inverseA(sofa::type::NOINIT);
            if (!inverseA.invert(A))
            {
                jacobian = {};
                return false;
            }

            for (sofa::Size k = 0; k < NumberOfNodesInElement; ++k)
            {
                jacobian[k] = inverseA * sofa::type::crossProductMatrix(w[k]);
            }
            return true;
        }
    }

    static constexpr sofa::helper::Item getItem()
    {
        if constexpr (AlgorithmType == Algorithm::Standard)
        {
            if constexpr (FitType == Fit::Rigid)
            {
                return {"polar", "Polar decomposition of the rigid fit"};
            }
            else
            {
                return {"polar_affine", "Polar decomposition of the affine fit"};
            }
        }
        else
        {
            if constexpr (FitType == Fit::Rigid)
            {
                return {"stable_polar", "Stable polar decomposition of the rigid fit"};
            }
            else
            {
                return {"stable_polar_affine", "Stable polar decomposition of the affine fit"};
            }
        }
    }
};

template <class DataTypes, class ElementType>
using RigidFitPolarDecomposition = PolarDecomposition<DataTypes, ElementType, Fit::Rigid, Algorithm::Standard>;

template <class DataTypes, class ElementType>
using AffineFitPolarDecomposition = PolarDecomposition<DataTypes, ElementType, Fit::Affine, Algorithm::Standard>;

template <class DataTypes, class ElementType>
using RigidFitStablePolarDecomposition = PolarDecomposition<DataTypes, ElementType, Fit::Rigid, Algorithm::Stable>;

template <class DataTypes, class ElementType>
using AffineFitStablePolarDecomposition = PolarDecomposition<DataTypes, ElementType, Fit::Affine, Algorithm::Stable>;

}
