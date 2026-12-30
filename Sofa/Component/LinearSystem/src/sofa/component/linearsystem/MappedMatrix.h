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
#include <sofa/component/linearsystem/config.h>
#include <sofa/component/linearsystem/MappedMatrixTraits.h>
#include <sofa/linearalgebra/BaseMatrix.h>

namespace sofa::component::linearsystem
{

/**
 * Storage of the contributions of the components associated to mapped mechanical states, before
 * their projection into the global matrix.
 *
 * The type of the underlying matrix is unknown from the linear system. A MappedMatrix is created by
 * a @BaseMatrixProjectionMethod, which is the only one able to project it.
 */
class MappedMatrix
{
public:
    using Index = linearalgebra::BaseMatrix::Index;

    virtual ~MappedMatrix() = default;

    /// Set the size of the matrix, and set all the values to 0
    virtual void resize(Index nbRows, Index nbCols) = 0;

    /// Set all the values to 0. The sparsity pattern, if any, is preserved.
    virtual void resetValues() = 0;

    /// Must be called once all the contributions have been added
    virtual void finalize() = 0;

    /// Return true if the matrix cannot contain any non-zero value, based on its structure and not
    /// on its values
    [[nodiscard]] virtual bool isStructurallyEmpty() const = 0;

    /// The matrix in which the components add their contributions
    [[nodiscard]] virtual linearalgebra::BaseMatrix* getAssemblyTarget() = 0;
};

/**
 * Implementation of @MappedMatrix for a given type of matrix.
 *
 * The operations depending on the type of matrix are defined in @MappedMatrixTraits.
 */
template<class TMatrix>
class TypedMappedMatrix final : public MappedMatrix
{
public:
    using Traits = MappedMatrixTraits<TMatrix>;
    using Storage = typename Traits::Storage;

    static_assert(std::is_base_of_v<linearalgebra::BaseMatrix, Storage>,
        "The storage of a mapped matrix must derive from BaseMatrix to receive the contributions");

    void resize(Index nbRows, Index nbCols) override { m_storage.resize(nbRows, nbCols); }
    void resetValues() override { Traits::resetValues(m_storage); }
    void finalize() override { Traits::finalize(m_storage); }
    [[nodiscard]] bool isStructurallyEmpty() const override { return Traits::isStructurallyEmpty(m_storage); }
    [[nodiscard]] linearalgebra::BaseMatrix* getAssemblyTarget() override { return &m_storage; }

    [[nodiscard]] Storage& getStorage() { return m_storage; }

private:
    Storage m_storage;
};

}
