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
#include <sofa/linearalgebra/BaseMatrix.h>
#include <sofa/linearalgebra/RotationMatrix.h>
#include <sofa/type/Mat.h>

namespace sofa::component::solidmechanics::fem::elastic
{

/**
 * Write the rotation of each node in the diagonal blocks of a matrix (see BaseRotationFinder).
 *
 * @param matrix The matrix to write into. The other entries are not modified.
 * @param offset Index of the first row (and column) corresponding to the first node
 * @param nbNodes Number of nodes
 * @param getNodeRotation Function returning the rotation matrix of a node from its index
 */
template<class GetNodeRotation>
void writeNodeRotations(sofa::linearalgebra::BaseMatrix* matrix, const sofa::SignedIndex offset,
    const sofa::Size nbNodes, const GetNodeRotation& getNodeRotation)
{
    using Rotation = std::decay_t<decltype(getNodeRotation(sofa::Index{}))>;
    static constexpr sofa::SignedIndex N = Rotation::nbLines;

    const auto writeRotations = [&](const auto& setEntry)
    {
        for (sofa::Index node = 0; node < nbNodes; ++node)
        {
            const Rotation& R = getNodeRotation(node);
            const sofa::SignedIndex firstRow = offset + static_cast<sofa::SignedIndex>(node) * N;
            for (sofa::Index i = 0; i < N; ++i)
            {
                for (sofa::Index j = 0; j < N; ++j)
                {
                    setEntry(firstRow, i, j, R(i, j));
                }
            }
        }
    };

    const auto writeInRotationMatrix = [&]<class Real>(sofa::linearalgebra::RotationMatrix<Real>& rotationMatrix)
    {
        auto& values = rotationMatrix.getVector();
        writeRotations([&values](const sofa::SignedIndex firstRow, const sofa::Index i, const sofa::Index j, const auto value)
        {
            values[(firstRow + i) * 3 + j] = static_cast<Real>(value);
        });
    };

    // The blocks of a RotationMatrix are 3x3: its entries can be directly accessed if they match
    if (N == 3 && offset % 3 == 0)
    {
        if (auto* rotationMatrixd = dynamic_cast<sofa::linearalgebra::RotationMatrix<double>*>(matrix))
        {
            writeInRotationMatrix(*rotationMatrixd);
            return;
        }
        if (auto* rotationMatrixf = dynamic_cast<sofa::linearalgebra::RotationMatrix<float>*>(matrix))
        {
            writeInRotationMatrix(*rotationMatrixf);
            return;
        }
    }

    writeRotations([matrix](const sofa::SignedIndex firstRow, const sofa::Index i, const sofa::Index j, const auto value)
    {
        matrix->set(firstRow + i, firstRow + j, value);
    });
}

}
