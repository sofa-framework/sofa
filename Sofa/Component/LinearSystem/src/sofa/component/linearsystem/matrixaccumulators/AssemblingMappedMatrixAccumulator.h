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

#include <sofa/component/linearsystem/MappedMatrix.h>
#include <sofa/component/linearsystem/matrixaccumulators/AssemblingMatrixAccumulator.h>

namespace sofa::component::linearsystem
{

/**
 * Similar to AssemblingMatrixAccumulator but dedicated for mapped components.
 * Instead of writing directly into the global matrix, AssemblingMappedMatrixAccumulator writes into
 * a local matrix, so it can be transformed from the mapped
 * space to the global space, using matrix product with the Jacobian matrix of the mapping.
 *
 * The type of the local matrix is unknown from the accumulator.
 */
template<sofa::core::matrixaccumulator::Contribution c>
class AssemblingMappedMatrixAccumulator : public virtual AssemblingMatrixAccumulator<c>
{
public:
    SOFA_CLASS(AssemblingMappedMatrixAccumulator, AssemblingMatrixAccumulator<c>);
    using ComponentType = typename Inherit1::ComponentType;

    void shareMatrix(const std::shared_ptr<MappedMatrix>& m);

    const std::shared_ptr<MappedMatrix>& getMatrix() const;

protected:

    std::shared_ptr<MappedMatrix> m_mappedMatrix;

    AssemblingMappedMatrixAccumulator();
};

template <sofa::core::matrixaccumulator::Contribution c>
void AssemblingMappedMatrixAccumulator<c>::shareMatrix(const std::shared_ptr<MappedMatrix>& m)
{
    m_mappedMatrix = m;
    this->m_globalMatrix = m_mappedMatrix ? m_mappedMatrix->getAssemblyTarget() : nullptr;
}

template <sofa::core::matrixaccumulator::Contribution c>
const std::shared_ptr<MappedMatrix>& AssemblingMappedMatrixAccumulator<c>::getMatrix() const
{
    return m_mappedMatrix;
}

template <sofa::core::matrixaccumulator::Contribution c>
AssemblingMappedMatrixAccumulator<c>::AssemblingMappedMatrixAccumulator()
: Inherit1()
{
    this->d_positionInGlobalMatrix.setDisplayed(false); //this inherited Data does not make sense for mapped local matrix
}

}
