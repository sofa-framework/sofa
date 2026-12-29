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
#include <sofa/component/linearsystem/MappedMatrixTraits.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/type/vector.h>
#include <Eigen/Dense>
#include <numeric>

namespace sofa::component::linearsystem
{

/**
 * Full matrix allocated only when it receives its first contribution.
 *
 * Some mapped states do not receive any contribution, e.g. the intermediate states in a chain of
 * mappings without geometric stiffness. It avoids allocating and projecting a full matrix of zeros.
 */
template<class TReal>
class LazyFullMatrix final : public linearalgebra::BaseMatrix
{
public:
    using Real = TReal;

    void resize(Index nbRows, Index nbCols) override
    {
        m_nbRows = nbRows;
        m_nbCols = nbCols;
        m_hasContribution = false;
    }

    void clear() override
    {
        if (m_hasContribution)
        {
            m_matrix.clear();
        }
    }

    [[nodiscard]] Index rowSize() const override { return m_nbRows; }
    [[nodiscard]] Index colSize() const override { return m_nbCols; }

    [[nodiscard]] SReal element(Index i, Index j) const override
    {
        return m_hasContribution ? m_matrix.element(i, j) : 0_sreal;
    }

    void set(Index i, Index j, double v) override
    {
        allocate();
        m_matrix.set(i, j, v);
    }

    using linearalgebra::BaseMatrix::add;
    void add(Index i, Index j, double v) override
    {
        allocate();
        m_matrix.add(i, j, v);
    }

    /// Return true if the matrix received a contribution since it has been resized
    [[nodiscard]] bool hasContribution() const { return m_hasContribution; }

    /// The underlying matrix. It is valid only if the matrix received a contribution.
    [[nodiscard]] const linearalgebra::FullMatrix<Real>& getMatrix() const { return m_matrix; }

private:
    void allocate()
    {
        if (!m_hasContribution)
        {
            m_matrix.resize(m_nbRows, m_nbCols); // the values are set to 0
            m_hasContribution = true;
        }
    }

    linearalgebra::FullMatrix<Real> m_matrix;
    Index m_nbRows {};
    Index m_nbCols {};
    bool m_hasContribution { false };
};

/**
 * Dense matrix. It is appropriate for small mechanical states whose DoFs are all coupled.
 *
 * As soon as the matrix receives a contribution, its structure is considered full, whatever its
 * values. The sparsity pattern of the projected matrix therefore does not depend on the values.
 */
template<class TReal>
struct MappedMatrixTraits<linearalgebra::FullMatrix<TReal> >
{
    using Real = TReal;
    using Storage = LazyFullMatrix<TReal>;
    using JacobianMatrix = linearalgebra::CompressedRowSparseMatrix<Real>;

    static constexpr sofa::Size BlockSize = 1;

    static void resetValues(Storage& matrix) { matrix.clear(); }
    static void finalize(Storage&) {}

    static bool isStructurallyEmpty(const Storage& matrix)
    {
        return !matrix.hasContribution() || matrix.rowSize() == 0 || matrix.colSize() == 0;
    }

    template<class Visitor>
    static void visitRows(const Storage& matrix, const Visitor& visitor)
    {
        for (sofa::SignedIndex i = 0; matrix.hasContribution() && i < matrix.rowSize(); ++i)
        {
            visitor(i);
        }
    }

    template<class Visitor>
    static void visitColumns(const Storage& matrix, const Visitor& visitor)
    {
        for (sofa::SignedIndex j = 0; matrix.hasContribution() && j < matrix.colSize(); ++j)
        {
            visitor(j);
        }
    }

    template<class Visitor>
    static void visitEntries(const Storage& matrix, const Visitor& visitor)
    {
        if (!matrix.hasContribution())
        {
            return;
        }
        const auto& values = matrix.getMatrix();
        for (sofa::SignedIndex i = 0; i < values.rowSize(); ++i)
        {
            for (sofa::SignedIndex j = 0; j < values.colSize(); ++j)
            {
                visitor(i, j, values[i][j]);
            }
        }
    }

    static void addProjection(Storage& storage, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix)
    {
        if (!storage.hasContribution())
        {
            return;
        }
        const auto& K = storage.getMatrix();

        using DenseMatrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        using DenseMap = Eigen::Map<const DenseMatrix, 0, Eigen::OuterStride<> >;

        const Eigen::Index nbRows = K.rowSize();
        const Eigen::Index nbCols = K.colSize();
        const Eigen::Index stride = nbRows > 1 ? K[1] - K[0] : nbCols;
        const DenseMap KMap(K.ptr(), nbRows, nbCols, Eigen::OuterStride<>(stride));

        // Only the DoFs involved in the Jacobian matrices are present in the dense products.
        // Otherwise, all the DoFs of the parent states would be coupled in the global matrix.
        const ActiveColumns active0(J0, nbRows);
        const ActiveColumns active1(J1, nbCols);

        DenseMatrix KJ;
        if (J1)
        {
            KJ.setZero(nbRows, active1.size());
            for (Eigen::Index i = 0; i < nbRows; ++i)
            {
                for (Eigen::Index k = 0; k < nbCols; ++k)
                {
                    const Real value = KMap(i, k);
                    for (auto e = J1->rowBegin[k]; e < J1->rowBegin[k + 1]; ++e)
                    {
                        KJ(i, active1.compressedIndex[J1->colsIndex[e]]) += value * J1->colsValue[e];
                    }
                }
            }
        }
        else
        {
            KJ = KMap;
        }

        DenseMatrix JT_K_J;
        if (J0)
        {
            JT_K_J.setZero(active0.size(), active1.size());
            for (Eigen::Index i = 0; i < nbRows; ++i)
            {
                for (auto e = J0->rowBegin[i]; e < J0->rowBegin[i + 1]; ++e)
                {
                    JT_K_J.row(active0.compressedIndex[J0->colsIndex[e]]).noalias() += J0->colsValue[e] * KJ.row(i);
                }
            }
        }
        else
        {
            JT_K_J.swap(KJ);
        }

        for (Eigen::Index i = 0; i < JT_K_J.rows(); ++i)
        {
            for (Eigen::Index j = 0; j < JT_K_J.cols(); ++j)
            {
                globalMatrix.add(active0.columns[i] + positionInGlobalMatrix[0],
                    active1.columns[j] + positionInGlobalMatrix[1], JT_K_J(i, j));
            }
        }
    }

private:

    /// List of the non-empty columns of a Jacobian matrix. A null Jacobian is the identity.
    struct ActiveColumns
    {
        ActiveColumns(const JacobianMatrix* J, const Eigen::Index identitySize)
        {
            if (J)
            {
                compressedIndex.resize(J->colSize(), -1);
                for (const auto col : J->colsIndex)
                {
                    compressedIndex[col] = 0;
                }
                for (std::size_t col = 0; col < compressedIndex.size(); ++col)
                {
                    if (compressedIndex[col] == 0)
                    {
                        compressedIndex[col] = size();
                        columns.push_back(static_cast<sofa::SignedIndex>(col));
                    }
                }
            }
            else
            {
                columns.resize(identitySize);
                std::iota(columns.begin(), columns.end(), 0);
            }
        }

        [[nodiscard]] Eigen::Index size() const { return static_cast<Eigen::Index>(columns.size()); }

        sofa::type::vector<sofa::SignedIndex> columns;
        sofa::type::vector<Eigen::Index> compressedIndex;
    };
};

}
