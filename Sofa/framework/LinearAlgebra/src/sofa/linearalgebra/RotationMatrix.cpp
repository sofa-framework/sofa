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
#define SOFA_SOFABASELINEARSOLVER_ROTATIONMATRIX_DEFINITION 1
#include <sofa/linearalgebra/RotationMatrix.h>
#include <sofa/linearalgebra/SparseMatrix.h>
#include <sofa/linearalgebra/BaseVector.h>

#include <algorithm>
#include <array>

namespace sofa::linearalgebra
{

template<class Real>
sofa::SignedIndex RotationMatrix<Real>::rowSize(void) const
{
    return (sofa::SignedIndex)data.size()/3;
}

/// Number of columns
template<class Real>
sofa::SignedIndex RotationMatrix<Real>::colSize(void) const
{
    return (sofa::SignedIndex)data.size()/3;
}

/// Read the value of the element at row i, column j (using 0-based indices)
template<class Real>
SReal RotationMatrix<Real>::element(sofa::SignedIndex i, sofa::SignedIndex j) const
{
    // Warning: MSVC 19.51 generates a wrong code if this test is based on the sign and the value of
    // j-(i/3)*3
    if (i / 3 != j / 3) return 0.0;

    return (SReal)data[i*3 + j%3];
}

/// Resize the matrix and reset all values to 0
template<class Real>
void RotationMatrix<Real>::resize(sofa::SignedIndex nbRow, sofa::SignedIndex nbCol)
{
    if (nbRow!=nbCol) return;
    data.resize(nbRow*3);
    clear();
}

/// Reset all values to 0
template<class Real>
void RotationMatrix<Real>::clear()
{
    std::fill(data.begin(), data.end(), static_cast<Real>(0));
}

template<class Real>
void RotationMatrix<Real>::setIdentity()
{
    clear();
    for (sofa::SignedIndex i = 0; i < rowSize(); ++i)
    {
        data[i * 3 + i % 3] = static_cast<Real>(1);
    }
}

/// Write the value of the element at row i, column j (using 0-based indices)
template<class Real>
void RotationMatrix<Real>::set(sofa::SignedIndex i, sofa::SignedIndex j, double v)
{
    if (i / 3 != j / 3) return;
    data[i*3 + j%3] = (Real)v;
}

/// Add v to the existing value of the element at row i, column j (using 0-based indices)
template<class Real>
void RotationMatrix<Real>::add(sofa::SignedIndex i, sofa::SignedIndex j, double v)
{
    if (i / 3 != j / 3) return;
    data[i*3 + j%3] += (Real)v;
}

template<class Real>
type::vector<Real>& RotationMatrix<Real>::getVector()
{
    return data;
}

template<class Real>
void RotationMatrix<Real>::opMulV(linearalgebra::BaseVector* result, const linearalgebra::BaseVector* v) const
{
    //Solve lv = R * lvR
    std::size_t k = 0;
    sofa::SignedIndex l = 0;
    while (k + 9 <= data.size())
    {
        result->set(l+0,(SReal)(data[k + 0] * v->element(l+0) + data[k + 1] * v->element(l+1) + data[k + 2] * v->element(l+2)));
        result->set(l+1,(SReal)(data[k + 3] * v->element(l+0) + data[k + 4] * v->element(l+1) + data[k + 5] * v->element(l+2)));
        result->set(l+2,(SReal)(data[k + 6] * v->element(l+0) + data[k + 7] * v->element(l+1) + data[k + 8] * v->element(l+2)));
        l+=3;
        k+=9;
    }
    opMulVIncompleteBlock(result, v, l, false);
}

template<class Real>
void RotationMatrix<Real>::opMulTV(linearalgebra::BaseVector* result, const linearalgebra::BaseVector* v) const
{
    std::size_t k = 0;
    sofa::SignedIndex l = 0;
    while (k + 9 <= data.size())
    {
        result->set(l+0,(SReal)(data[k + 0] * v->element(l+0) + data[k + 3] * v->element(l+1) + data[k + 6] * v->element(l+2)));
        result->set(l+1,(SReal)(data[k + 1] * v->element(l+0) + data[k + 4] * v->element(l+1) + data[k + 7] * v->element(l+2)));
        result->set(l+2,(SReal)(data[k + 2] * v->element(l+0) + data[k + 5] * v->element(l+1) + data[k + 8] * v->element(l+2)));
        l+=3;
        k+=9;
    }
    opMulVIncompleteBlock(result, v, l, true);
}

template<class Real>
void RotationMatrix<Real>::opMulVIncompleteBlock(linearalgebra::BaseVector* result,
    const linearalgebra::BaseVector* v, const sofa::SignedIndex firstRow, const bool transpose) const
{
    for (sofa::SignedIndex i = firstRow; i < rowSize(); ++i)
    {
        SReal value = 0;
        for (sofa::SignedIndex j = firstRow; j < colSize(); ++j)
        {
            value += (transpose ? element(j, i) : element(i, j)) * v->element(j);
        }
        result->set(i, value);
    }
}

template<class Real>
template<bool transposeThis>
void RotationMatrix<Real>::multiplyBlocks(RotationMatrix<Real>& result, const RotationMatrix<Real>& m) const
{
    assert(m.data.size() == data.size());

    const auto nbRows = rowSize();
    if (result.rowSize() != nbRows)
    {
        result.resize(nbRows, nbRows);
    }

    for (sofa::SignedIndex firstRow = 0; firstRow < nbRows; firstRow += 3)
    {
        const auto blockSize = std::min<sofa::SignedIndex>(3, nbRows - firstRow);
        const std::size_t offset = firstRow * 3;

        // the result can be one of the operands
        std::array<Real, 9> block {};
        for (sofa::SignedIndex i = 0; i < blockSize; ++i)
        {
            for (sofa::SignedIndex j = 0; j < blockSize; ++j)
            {
                for (sofa::SignedIndex k = 0; k < blockSize; ++k)
                {
                    if constexpr (transposeThis)
                    {
                        block[i * 3 + j] += data[offset + k * 3 + i] * m.data[offset + k * 3 + j];
                    }
                    else
                    {
                        block[i * 3 + j] += data[offset + i * 3 + k] * m.data[offset + j * 3 + k];
                    }
                }
            }
        }
        std::copy_n(block.begin(), blockSize * 3, result.data.begin() + offset);
    }
}

template<class Real>
void RotationMatrix<Real>::opMulTM(linearalgebra::BaseMatrix * bresult,linearalgebra::BaseMatrix * bm) const
{
    const auto* m = dynamic_cast<const RotationMatrix<Real>*>(bm);
    auto* result = dynamic_cast<RotationMatrix<Real>*>(bresult);
    if (m && result && m->data.size() == data.size())
    {
        multiplyBlocks<true>(*result, *m);
    }
    else
    {
        linearalgebra::BaseMatrix::opMulTM(bresult,bm);
    }
}

template<class Real>
void RotationMatrix<Real>::opMulMT(RotationMatrix<Real>& result, const RotationMatrix<Real>& m) const
{
    multiplyBlocks<false>(result, m);
}

template<class Real>
template<typename real2>
void RotationMatrix<Real>::rotateSparseMatrix(
    linearalgebra::BaseMatrix * result,
    const SparseMatrix<real2>* Jmat)
{
    for (const auto& [rowId, row] : *Jmat)
    {
        auto it = row.cbegin();
        while (it != row.cend())
        {
            // Gather all the entries of the row in the same block. Some of them may be missing. They
            // are copied because the result can be the input matrix.
            const sofa::SignedIndex firstCol = (it->first / 3) * 3;
            std::array<real2, 3> values {};
            for (; it != row.cend() && it->first < firstCol + 3; ++it)
            {
                values[it->first - firstCol] = it->second;
            }

            const auto blockSize = std::min<sofa::SignedIndex>(3, colSize() - firstCol);
            for (sofa::SignedIndex j = 0; j < blockSize; ++j)
            {
                SReal value = 0;
                for (sofa::SignedIndex i = 0; i < blockSize; ++i)
                {
                    value += values[i] * data[(firstCol + i) * 3 + j];
                }
                result->set(rowId, firstCol + j, value);
            }
        }
    }
}

template<class Real>
void RotationMatrix<Real>::rotateMatrix(linearalgebra::BaseMatrix * mat,const linearalgebra::BaseMatrix * Jmat)
{
    if (mat != Jmat)
    {
        mat->clear();
        mat->resize(Jmat->rowSize(),Jmat->colSize());
    }

    if (const auto* Jf = dynamic_cast<const SparseMatrix<float> * >(Jmat))
    {
        rotateSparseMatrix(mat, Jf);
    }
    else if (const auto* Jd = dynamic_cast<const SparseMatrix<double> * >(Jmat))
    {
        rotateSparseMatrix(mat, Jd);
    }
    else
    {
        dmsg_warning("RotationMatrix") << "rotateMatrix for this kind of matrix is not implemented" ;
    }
}

template<class Real>
std::ostream& operator << (std::ostream& out, const RotationMatrix<Real> & v )
{
    out.precision(4);
    out << "[";
    for (unsigned y=0; y<v.data.size(); y+=9)
    {
        for (sofa::SignedIndex x=0; x<3; ++x)
        {
            out << "\n[" << std::fixed << v.data[y+x*3] << " " << std::fixed << v.data[y+x*3+1] << " " << std::fixed << v.data[y+x*3+2] << "]";
        }
    }
    out << "\n]";
    return out;
}

template<>
const char* RotationMatrix<float>::Name() {
    return "RotationMatrixf";
}

template<>
const char* RotationMatrix<double>::Name() {
    return "RotationMatrixd";
}


template class SOFA_LINEARALGEBRA_API RotationMatrix<float>;
template class SOFA_LINEARALGEBRA_API RotationMatrix<double>;

template SOFA_LINEARALGEBRA_API std::ostream& operator << (std::ostream& out, const RotationMatrix<float>& v);
template SOFA_LINEARALGEBRA_API std::ostream& operator << (std::ostream& out, const RotationMatrix<double>& v);


} // namespace sofa::component::solver
