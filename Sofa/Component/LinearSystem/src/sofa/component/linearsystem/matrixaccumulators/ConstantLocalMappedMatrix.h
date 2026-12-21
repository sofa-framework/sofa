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

#include <sofa/component/linearsystem/matrixaccumulators/AssemblingMappedMatrixAccumulator.h>
#include <sofa/component/linearsystem/matrixaccumulators/ConstantLocalMatrix.h>

namespace sofa::component::linearsystem
{

/**
 * Local matrix using the insertion order to insert the value directly into the compressed mapped
 * matrix. The shared mapped matrix must be a scalar CRS matrix.
 */
template<core::matrixaccumulator::Contribution c, class TReal>
class ConstantLocalMappedMatrix :
    public ConstantLocalMatrix<linearalgebra::CompressedRowSparseMatrix<TReal>, c>,
    public AssemblingMappedMatrixAccumulator<c>
{
public:
    SOFA_CLASS2(ConstantLocalMappedMatrix,
        SOFA_TEMPLATE2(ConstantLocalMatrix, linearalgebra::CompressedRowSparseMatrix<TReal>, c),
        AssemblingMappedMatrixAccumulator<c>);
    using ComponentType = typename Inherit1::ComponentType;
};

}
