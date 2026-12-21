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
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrixMechanical.h>
#include <sofa/linearalgebra/FullVector.h>
#include <gtest/gtest.h>

using CRSMech = sofa::linearalgebra::CompressedRowSparseMatrixMechanical<double>;
using CRSMechMat3 = sofa::linearalgebra::CompressedRowSparseMatrixMechanical<sofa::type::Mat<3, 3, double>>;
using FVec = sofa::linearalgebra::FullVector<double>;

constexpr double kTol = 1e-10;

// ==================== Construction & Sizing ====================

TEST(CompressedRowSparseMatrixMechanical, DefaultConstruction)
{
    CRSMech m;
    EXPECT_EQ(m.rowSize(), 0);
    EXPECT_EQ(m.colSize(), 0);
    EXPECT_EQ(m.rowBSize(), 0);
    EXPECT_EQ(m.colBSize(), 0);
    EXPECT_EQ(m.nRow, 0);
    EXPECT_EQ(m.nCol, 0);
}

TEST(CompressedRowSparseMatrixMechanical, ConstructWithScalarDimensions)
{
    CRSMech m(6, 8);
    EXPECT_EQ(m.rowSize(), 6);
    EXPECT_EQ(m.colSize(), 8);
    EXPECT_EQ(m.rowBSize(), 6);
    EXPECT_EQ(m.colBSize(), 8);
}

TEST(CompressedRowSparseMatrixMechanical, Resize)
{
    CRSMech m(10, 10);
    m.set(0, 0, 5.0);
    m.compress();

    m.resize(5, 7);
    EXPECT_EQ(m.rowSize(), 5);
    EXPECT_EQ(m.colSize(), 7);
    EXPECT_EQ(m.rowBSize(), 5);
    EXPECT_EQ(m.colBSize(), 7);
}

TEST(CompressedRowSparseMatrixMechanical, ResizeBlock)
{
    CRSMech m;
    m.resizeBlock(3, 4);
    EXPECT_EQ(m.rowBSize(), 3);
    EXPECT_EQ(m.colBSize(), 4);
    EXPECT_EQ(m.nRow, 3);
    EXPECT_EQ(m.nCol, 4);
}

TEST(CompressedRowSparseMatrixMechanical, Extend)
{
    CRSMech m(4, 4);
    m.set(0, 0, 1.0);
    m.set(1, 1, 2.0);
    m.compress();

    m.extend(10, 10);
    EXPECT_EQ(m.rowSize(), 10);
    EXPECT_EQ(m.colSize(), 10);
    EXPECT_EQ(m.rowBSize(), 10);
    EXPECT_EQ(m.colBSize(), 10);

    // data is preserved
    EXPECT_NEAR(m.element(0, 0), 1.0, kTol);
    EXPECT_NEAR(m.element(1, 1), 2.0, kTol);
}

// ==================== Scalar Element Access ====================

TEST(CompressedRowSparseMatrixMechanical, SetAndElement)
{
    CRSMech m(5, 5);
    m.set(2, 3, 7.5);
    EXPECT_NEAR(m.element(2, 3), 7.5, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, AddScalar)
{
    CRSMech m(5, 5);
    m.set(0, 0, 3.0);
    m.compress();
    m.add(0, 0, 2.0);
    EXPECT_NEAR(m.element(0, 0), 5.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, ClearScalar)
{
    CRSMech m(5, 5);
    m.set(1, 2, 5.0);
    m.compress();
    m.clear(1, 2);
    EXPECT_NEAR(m.element(1, 2), 0.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, ElementNonExistent)
{
    CRSMech m(5, 5);
    m.set(0, 0, 1.0);
    m.compress();
    EXPECT_NEAR(m.element(3, 4), 0.0, kTol);
}

// ==================== Row/Column Clear ====================

TEST(CompressedRowSparseMatrixMechanical, ClearRow)
{
    CRSMech m(4, 4);
    m.set(1, 0, 1.0);
    m.set(1, 1, 2.0);
    m.set(1, 2, 3.0);
    m.set(1, 3, 4.0);
    m.set(0, 0, 10.0);
    m.set(2, 2, 20.0);
    m.compress();

    m.clearRow(1);

    EXPECT_NEAR(m.element(1, 0), 0.0, kTol);
    EXPECT_NEAR(m.element(1, 1), 0.0, kTol);
    EXPECT_NEAR(m.element(1, 2), 0.0, kTol);
    EXPECT_NEAR(m.element(1, 3), 0.0, kTol);
    // other rows unaffected
    EXPECT_NEAR(m.element(0, 0), 10.0, kTol);
    EXPECT_NEAR(m.element(2, 2), 20.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, ClearCol)
{
    CRSMech m(4, 4);
    m.set(0, 2, 1.0);
    m.set(1, 2, 2.0);
    m.set(2, 2, 3.0);
    m.set(3, 2, 4.0);
    m.set(0, 0, 10.0);
    m.set(3, 3, 20.0);
    m.compress();

    m.clearCol(2);

    EXPECT_NEAR(m.element(0, 2), 0.0, kTol);
    EXPECT_NEAR(m.element(1, 2), 0.0, kTol);
    EXPECT_NEAR(m.element(2, 2), 0.0, kTol);
    EXPECT_NEAR(m.element(3, 2), 0.0, kTol);
    // other columns unaffected
    EXPECT_NEAR(m.element(0, 0), 10.0, kTol);
    EXPECT_NEAR(m.element(3, 3), 20.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, ClearRowCol)
{
    CRSMech m(4, 4);
    // set up a symmetric-looking matrix with fullDiagonal
    m.set(0, 0, 1.0);
    m.set(0, 1, 2.0);
    m.set(1, 0, 2.0);
    m.set(1, 1, 3.0);
    m.set(1, 2, 4.0);
    m.set(2, 1, 4.0);
    m.set(2, 2, 5.0);
    m.set(3, 3, 6.0);
    m.compress();
    m.fullDiagonal();

    m.clearRowCol(1);

    // row 1 and column 1 should be zero
    for (int j = 0; j < 4; ++j)
        EXPECT_NEAR(m.element(1, j), 0.0, kTol) << "element(1," << j << ")";
    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(m.element(i, 1), 0.0, kTol) << "element(" << i << ",1)";

    // other entries unaffected
    EXPECT_NEAR(m.element(0, 0), 1.0, kTol);
    EXPECT_NEAR(m.element(2, 2), 5.0, kTol);
    EXPECT_NEAR(m.element(3, 3), 6.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, ClearOverride)
{
    CRSMech m(4, 4);
    m.set(0, 0, 1.0);
    m.set(1, 2, 5.0);
    m.set(2, 3, 7.0);
    m.compress();

    const auto numValuesBefore = m.getColsValue().size();
    EXPECT_GT(numValuesBefore, 0u);

    m.clear();

    // ClearByZeros=true zeros values, CompressZeros=false preserves structure
    EXPECT_EQ(m.getColsValue().size(), numValuesBefore);
    for (const auto& v : m.getColsValue())
    {
        EXPECT_NEAR(v, 0.0, kTol);
    }
}

// ==================== Diagonal ====================

TEST(CompressedRowSparseMatrixMechanical, FullDiagonal)
{
    CRSMech m(4, 4);
    m.set(0, 1, 2.0);
    m.set(2, 3, 5.0);
    m.compress();

    m.fullDiagonal();

    const auto& ri = m.getRowIndex();
    ASSERT_EQ(ri.size(), 4u);
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(ri[i], i);

    // diagonal entries exist (value is 0 where not explicitly set)
    EXPECT_NEAR(m.element(0, 0), 0.0, kTol);
    EXPECT_NEAR(m.element(1, 1), 0.0, kTol);
    EXPECT_NEAR(m.element(2, 2), 0.0, kTol);
    EXPECT_NEAR(m.element(3, 3), 0.0, kTol);
    // off-diagonal preserved
    EXPECT_NEAR(m.element(0, 1), 2.0, kTol);
    EXPECT_NEAR(m.element(2, 3), 5.0, kTol);
}

// ==================== Matrix-Vector Products ====================

TEST(CompressedRowSparseMatrixMechanical, MulVector)
{
    // M = [1 2 0]
    //     [0 3 4]
    //     [5 0 6]
    CRSMech m(3, 3);
    m.set(0, 0, 1.0); m.set(0, 1, 2.0);
    m.set(1, 1, 3.0); m.set(1, 2, 4.0);
    m.set(2, 0, 5.0); m.set(2, 2, 6.0);
    m.compress();

    FVec v(3);
    v[0] = 1.0; v[1] = 2.0; v[2] = 3.0;

    FVec res(3);
    m.mul(res, v);

    // M*v = [1+4, 6+12, 5+18] = [5, 18, 23]
    EXPECT_NEAR(res[0], 5.0, kTol);
    EXPECT_NEAR(res[1], 18.0, kTol);
    EXPECT_NEAR(res[2], 23.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, AddMulVector)
{
    // M = [2 1]
    //     [3 0]
    CRSMech m(2, 2);
    m.set(0, 0, 2.0); m.set(0, 1, 1.0);
    m.set(1, 0, 3.0);
    m.compress();

    FVec v(2);
    v[0] = 1.0; v[1] = 2.0;

    FVec res(2);
    res[0] = 0.0; res[1] = 0.0;
    m.addMul(res, v);

    // res = M * v = [2+2, 3+0] = [4, 3]
    EXPECT_NEAR(res[0], 4.0, kTol);
    EXPECT_NEAR(res[1], 3.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, AddMultTranspose)
{
    // For CRSMechanicalPolicy, IsAlwaysSymmetric=true so addMultTranspose
    // delegates to addMul (this^T == this for a symmetric matrix).
    // Use a symmetric matrix to verify.
    //
    // M = [1 2]
    //     [2 3]
    // v = [1, 2], expected M^T * v = M * v = [1+4, 2+6] = [5, 8]
    CRSMech m(2, 2);
    m.set(0, 0, 1.0); m.set(0, 1, 2.0);
    m.set(1, 0, 2.0); m.set(1, 1, 3.0);
    m.compress();

    FVec v(2);
    v[0] = 1.0; v[1] = 2.0;

    FVec res(2);
    res[0] = 0.0; res[1] = 0.0;
    m.addMultTranspose(res, v);

    EXPECT_NEAR(res[0], 5.0, kTol);
    EXPECT_NEAR(res[1], 8.0, kTol);
}

// ==================== Arithmetic Operators ====================

TEST(CompressedRowSparseMatrixMechanical, OperatorPlus)
{
    CRSMech A(3, 3), B(3, 3);
    A.set(0, 0, 1.0); A.set(0, 1, 2.0); A.set(1, 1, 3.0);
    B.set(0, 0, 4.0); B.set(1, 0, 1.0); B.set(1, 1, 2.0);
    A.compress();
    B.compress();

    CRSMech C = A + B;
    EXPECT_NEAR(C.element(0, 0), 5.0, kTol);
    EXPECT_NEAR(C.element(0, 1), 2.0, kTol);
    EXPECT_NEAR(C.element(1, 0), 1.0, kTol);
    EXPECT_NEAR(C.element(1, 1), 5.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, OperatorPlusEquals)
{
    CRSMech A(3, 3), B(3, 3);
    A.set(0, 0, 1.0); A.set(1, 1, 2.0);
    B.set(0, 0, 3.0); B.set(1, 1, 4.0); B.set(2, 2, 5.0);
    A.compress();
    B.compress();

    A += B;
    EXPECT_NEAR(A.element(0, 0), 4.0, kTol);
    EXPECT_NEAR(A.element(1, 1), 6.0, kTol);
    EXPECT_NEAR(A.element(2, 2), 5.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, OperatorMinusEquals)
{
    CRSMech A(3, 3), B(3, 3);
    A.set(0, 0, 5.0); A.set(1, 1, 8.0);
    B.set(0, 0, 2.0); B.set(1, 1, 3.0);
    A.compress();
    B.compress();

    A -= B;
    EXPECT_NEAR(A.element(0, 0), 3.0, kTol);
    EXPECT_NEAR(A.element(1, 1), 5.0, kTol);
}

// ==================== Info Methods ====================

TEST(CompressedRowSparseMatrixMechanical, GetCategory)
{
    CRSMech m;
    EXPECT_EQ(m.getCategory(), sofa::linearalgebra::BaseMatrix::MATRIX_SPARSE);
}

TEST(CompressedRowSparseMatrixMechanical, GetBlockRowsCols)
{
    CRSMech mScalar;
    EXPECT_EQ(mScalar.getBlockRows(), 1);
    EXPECT_EQ(mScalar.getBlockCols(), 1);

    CRSMechMat3 mBlock;
    EXPECT_EQ(mBlock.getBlockRows(), 3);
    EXPECT_EQ(mBlock.getBlockCols(), 3);
}

TEST(CompressedRowSparseMatrixMechanical, GetBandWidth)
{
    CRSMech mScalar;
    EXPECT_EQ(mScalar.getBandWidth(), 0); // NC - 1 = 0

    CRSMechMat3 mBlock;
    EXPECT_EQ(mBlock.getBandWidth(), 2); // NC - 1 = 2
}

TEST(CompressedRowSparseMatrixMechanical, RowColSize)
{
    CRSMech m(6, 8);
    EXPECT_EQ(m.rowSize(), 6);
    EXPECT_EQ(m.colSize(), 8);
    EXPECT_EQ(m.bRowSize(), 6);
    EXPECT_EQ(m.bColSize(), 8);
}

// ==================== Swap ====================

TEST(CompressedRowSparseMatrixMechanical, Swap)
{
    CRSMech a(4, 4), b(6, 6);
    a.set(0, 0, 1.0);
    a.set(1, 1, 2.0);
    a.compress();

    b.set(3, 3, 7.0);
    b.set(5, 5, 9.0);
    b.compress();

    a.swap(b);

    EXPECT_EQ(a.rowSize(), 6);
    EXPECT_EQ(a.colSize(), 6);
    EXPECT_NEAR(a.element(3, 3), 7.0, kTol);
    EXPECT_NEAR(a.element(5, 5), 9.0, kTol);

    EXPECT_EQ(b.rowSize(), 4);
    EXPECT_EQ(b.colSize(), 4);
    EXPECT_NEAR(b.element(0, 0), 1.0, kTol);
    EXPECT_NEAR(b.element(1, 1), 2.0, kTol);
}

// ==================== Filtering ====================

TEST(CompressedRowSparseMatrixMechanical, CopyUpper)
{
    CRSMech src(3, 3);
    src.set(0, 0, 1.0); src.set(0, 1, 2.0); src.set(0, 2, 3.0);
    src.set(1, 0, 4.0); src.set(1, 1, 5.0); src.set(1, 2, 6.0);
    src.set(2, 0, 7.0); src.set(2, 1, 8.0); src.set(2, 2, 9.0);
    src.compress();

    CRSMech dst;
    dst.copyUpper(src);

    // upper triangle: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2)
    EXPECT_NEAR(dst.element(0, 0), 1.0, kTol);
    EXPECT_NEAR(dst.element(0, 1), 2.0, kTol);
    EXPECT_NEAR(dst.element(0, 2), 3.0, kTol);
    EXPECT_NEAR(dst.element(1, 1), 5.0, kTol);
    EXPECT_NEAR(dst.element(1, 2), 6.0, kTol);
    EXPECT_NEAR(dst.element(2, 2), 9.0, kTol);

    // lower triangle should not be present
    EXPECT_NEAR(dst.element(1, 0), 0.0, kTol);
    EXPECT_NEAR(dst.element(2, 0), 0.0, kTol);
    EXPECT_NEAR(dst.element(2, 1), 0.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, CopyLower)
{
    CRSMech src(3, 3);
    src.set(0, 0, 1.0); src.set(0, 1, 2.0); src.set(0, 2, 3.0);
    src.set(1, 0, 4.0); src.set(1, 1, 5.0); src.set(1, 2, 6.0);
    src.set(2, 0, 7.0); src.set(2, 1, 8.0); src.set(2, 2, 9.0);
    src.compress();

    CRSMech dst;
    dst.copyLower(src);

    // lower triangle: (0,0), (1,0), (1,1), (2,0), (2,1), (2,2)
    EXPECT_NEAR(dst.element(0, 0), 1.0, kTol);
    EXPECT_NEAR(dst.element(1, 0), 4.0, kTol);
    EXPECT_NEAR(dst.element(1, 1), 5.0, kTol);
    EXPECT_NEAR(dst.element(2, 0), 7.0, kTol);
    EXPECT_NEAR(dst.element(2, 1), 8.0, kTol);
    EXPECT_NEAR(dst.element(2, 2), 9.0, kTol);

    // upper triangle should not be present
    EXPECT_NEAR(dst.element(0, 1), 0.0, kTol);
    EXPECT_NEAR(dst.element(0, 2), 0.0, kTol);
    EXPECT_NEAR(dst.element(1, 2), 0.0, kTol);
}

// ==================== Mat3x3d Block Spot-Check ====================

TEST(CompressedRowSparseMatrixMechanical, Mat3x3dScalarAccess)
{
    CRSMechMat3 m(9, 9);

    // set scalar entries within the block at block position (0, 0)
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            m.set(i, j, static_cast<double>(i * 3 + j + 1));

    m.compress();

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            EXPECT_NEAR(m.element(i, j), static_cast<double>(i * 3 + j + 1), kTol)
                << "element(" << i << "," << j << ")";
}

TEST(CompressedRowSparseMatrixMechanical, Mat3x3dResize)
{
    CRSMechMat3 m(9, 9);
    EXPECT_EQ(m.rowSize(), 9);
    EXPECT_EQ(m.colSize(), 9);
    EXPECT_EQ(m.rowBSize(), 3);
    EXPECT_EQ(m.colBSize(), 3);
}

TEST(CompressedRowSparseMatrixMechanical, Mat3x3dMulVector)
{
    // Single 3x3 block = diagonal [1, 2, 3]
    CRSMechMat3 m(3, 3);
    m.set(0, 0, 1.0);
    m.set(1, 1, 2.0);
    m.set(2, 2, 3.0);
    m.compress();

    FVec v(3);
    v[0] = 1.0; v[1] = 1.0; v[2] = 1.0;

    FVec res(3);
    m.mul(res, v);

    EXPECT_NEAR(res[0], 1.0, kTol);
    EXPECT_NEAR(res[1], 2.0, kTol);
    EXPECT_NEAR(res[2], 3.0, kTol);
}

// Rows 0, 1, 6 and 7 are absent
TEST(CompressedRowSparseMatrixMechanical, ClearRowColMissesSymmetricBlockWhenRowsAreSparse)
{
    CRSMech m(8, 8);
    m.set(2, 2, 22.0);
    m.set(2, 3, 23.0);
    m.set(3, 2, 32.0);
    m.set(3, 3, 33.0);
    m.set(4, 4, 44.0);
    m.set(5, 5, 55.0);
    m.compress();
    ASSERT_EQ(m.getRowIndex().size(), 4u) << "test needs rowIndex != identity";
    ASSERT_EQ(m.getRowIndex()[0], 2);

    m.clearRowCol(2);

    EXPECT_NEAR(m.element(2, 2), 0.0, kTol) << "row 2";
    EXPECT_NEAR(m.element(2, 3), 0.0, kTol) << "row 2";
    EXPECT_NEAR(m.element(3, 2), 0.0, kTol) << "column 2 must be cleared too";

    // everything outside row 2 / column 2 must survive
    EXPECT_NEAR(m.element(3, 3), 33.0, kTol);
    EXPECT_NEAR(m.element(4, 4), 44.0, kTol);
    EXPECT_NEAR(m.element(5, 5), 55.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, ClearRowColAsymmetricPatternMat3)
{
    // 2x2 grid of 3x3 blocks, block (1,0) is absent
    CRSMechMat3 m(6, 6);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            m.set(i, j, 1.0);           // block (0,0)
    for (int i = 0; i < 3; ++i)
        for (int j = 3; j < 6; ++j)
            m.set(i, j, 2.0);           // block (0,1)
    for (int i = 3; i < 6; ++i)
        for (int j = 3; j < 6; ++j)
            m.set(i, j, 3.0);           // block (1,1)
    m.compress();

    m.clearRowCol(0);

    for (int j = 0; j < 6; ++j)
        EXPECT_NEAR(m.element(0, j), 0.0, kTol) << "element(0," << j << ")";
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(m.element(i, 0), 0.0, kTol) << "element(" << i << ",0)";

    // block (0,1) rows 1 and 2 are neither in row 0 nor in column 0 and must survive
    EXPECT_NEAR(m.element(1, 3), 2.0, kTol);
    EXPECT_NEAR(m.element(2, 3), 2.0, kTol);
    EXPECT_NEAR(m.element(1, 4), 2.0, kTol);
    EXPECT_NEAR(m.element(2, 5), 2.0, kTol);

    // block (1,1) is untouched
    EXPECT_NEAR(m.element(3, 3), 3.0, kTol);
    EXPECT_NEAR(m.element(5, 5), 3.0, kTol);
}

// fullRows() registers rows with an empty range
TEST(CompressedRowSparseMatrixMechanical, ElementAfterFullRows)
{
    CRSMech m(6, 6);
    m.set(4, 4, 7.0);
    m.compress();
    m.fullRows();

    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            const double expected = (i == 4 && j == 4) ? 7.0 : 0.0;
            EXPECT_NEAR(m.element(i, j), expected, kTol) << "element(" << i << "," << j << ")";
        }
    }
}

// The zero stored at (2,2) is kept by compress(), but removed by the nonzeros filter
TEST(CompressedRowSparseMatrixMechanical, CopyNonZerosKeepEmptyRows)
{
    CRSMech src(4, 4);
    src.set(1, 1, 2.0);
    src.set(2, 2, 0.0);
    src.compress();
    ASSERT_EQ(src.getRowIndex().size(), 2u) << "the stored zero must keep row 2 on the source";

    CRSMech dst;
    dst.copyNonZeros(src, /*keepEmptyRows*/ true);

    ASSERT_EQ(dst.getRowIndex().size(), 2u) << "row 2 was emptied by the filter but must be kept";
    EXPECT_EQ(dst.getRowIndex()[0], 1);
    EXPECT_EQ(dst.getRowIndex()[1], 2);

    const auto range = dst.getRowRange(1);
    EXPECT_TRUE(range.empty()) << "row 2 should hold no block";
    EXPECT_NEAR(dst.element(1, 1), 2.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, CopyNonZerosDropsRowEmptiedByFilter)
{
    CRSMech src(4, 4);
    src.set(1, 1, 2.0);
    src.set(2, 2, 0.0);
    src.compress();

    CRSMech dst;
    dst.copyNonZeros(src);

    ASSERT_EQ(dst.getRowIndex().size(), 1u);
    EXPECT_EQ(dst.getRowIndex()[0], 1);
    EXPECT_NEAR(dst.element(1, 1), 2.0, kTol);
}

TEST(CompressedRowSparseMatrixMechanical, ClearRowOnEmptyMatrix)
{
    CRSMech m;
    EXPECT_NO_THROW(m.clearRow(3));
    EXPECT_EQ(m.getRowIndex().size(), 0u);
}

TEST(CompressedRowSparseMatrixMechanical, ClearColOnEmptyMatrix)
{
    CRSMech m;
    EXPECT_NO_THROW(m.clearCol(3));
    EXPECT_EQ(m.getRowIndex().size(), 0u);
}

TEST(CompressedRowSparseMatrixMechanical, ClearRowColOnEmptyMatrix)
{
    CRSMech m;
    EXPECT_NO_THROW(m.clearRowCol(3));
    EXPECT_EQ(m.getRowIndex().size(), 0u);
}

TEST(CompressedRowSparseMatrixMechanical, BlockAccessorsOnEmptyMatrix)
{
    CRSMech m;
    EXPECT_NO_THROW((void) m.blockGet(3, 3));
    EXPECT_NO_THROW((void) m.blockGetW(3, 3));
    EXPECT_NO_THROW((void) m.blockCreate(3, 3));
}

TEST(CompressedRowSparseMatrixMechanical, BRowIteratorsOnEmptyMatrix)
{
    CRSMech m;
    EXPECT_NO_THROW((void) m.bRowBegin(3));
    EXPECT_NO_THROW((void) m.bRowEnd(3));
    EXPECT_NO_THROW((void) m.bRowRange(3));
}

TEST(CompressedRowSparseMatrixMechanical, ClearColAfterFullRows)
{
    CRSMech m(4, 4);
    m.set(1, 1, 3.0);
    m.compress();
    m.fullRows();

    m.clearCol(1);

    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(m.element(i, 1), 0.0, kTol) << "element(" << i << ",1)";
}

TEST(CompressedRowSparseMatrixMechanical, CopyNonZerosDropsEmptyRowsByDefault)
{
    CRSMech src(4, 4);
    src.set(1, 1, 2.0);
    src.compress();

    CRSMech dst;
    dst.copyNonZeros(src);

    EXPECT_EQ(dst.getRowIndex().size(), 1u);
    EXPECT_NEAR(dst.element(1, 1), 2.0, kTol);
}

namespace
{

template<class TBlock>
class CompressedRowSparseMatrixAddMatrix : public ::testing::Test
{
public:
    using Matrix = sofa::linearalgebra::CompressedRowSparseMatrixMechanical<TBlock>;

    /// Add a dense matrix at several locations, aligned or not with the blocks
    template<sofa::Size N, class Real>
    static void compareWithFullMatrix()
    {
        static constexpr sofa::SignedIndex size = 24;

        Matrix crs;
        crs.resize(size, size);
        sofa::linearalgebra::FullMatrix<SReal> expected(size, size);
        expected.clear();

        const auto addEverywhere = [&]()
        {
            for (const sofa::SignedIndex i : {0, 1, 6, 12, 13, 18})
            {
                for (const sofa::SignedIndex j : {0, 2, 3, 6, 12, 18})
                {
                    sofa::type::Mat<N, N, Real> m;
                    for (sofa::Size r = 0; r < N; ++r)
                    {
                        for (sofa::Size c = 0; c < N; ++c)
                        {
                            m(r, c) = static_cast<Real>(100 * i + 10 * j + r * N + c + 1);
                            expected.add(i + r, j + c, static_cast<double>(m(r, c)));
                        }
                    }
                    // the matrices are added through the interface, as the accumulators do
                    static_cast<sofa::linearalgebra::BaseMatrix&>(crs).add(i, j, m);
                }
            }
            crs.compress();
        };

        const auto compare = [&]()
        {
            for (sofa::SignedIndex i = 0; i < size; ++i)
            {
                for (sofa::SignedIndex j = 0; j < size; ++j)
                {
                    ASSERT_EQ(crs.element(i, j), expected.element(i, j)) << i << " " << j << " N = " << N;
                }
            }
        };

        addEverywhere(); // the blocks are created
        compare();
        addEverywhere(); // the blocks already exist
        compare();
    }
};

using BlockTypes = ::testing::Types<
    SReal,
    sofa::type::Mat<2, 2, SReal>,
    sofa::type::Mat<3, 3, SReal>,
    sofa::type::Mat<4, 4, SReal>,
    sofa::type::Mat<6, 6, SReal>
>;
TYPED_TEST_SUITE(CompressedRowSparseMatrixAddMatrix, BlockTypes);

TYPED_TEST(CompressedRowSparseMatrixAddMatrix, sameAsFullMatrix)
{
    this->template compareWithFullMatrix<2, double>();
    this->template compareWithFullMatrix<2, float>();
    this->template compareWithFullMatrix<3, double>();
    this->template compareWithFullMatrix<3, float>();
    this->template compareWithFullMatrix<6, double>();
    this->template compareWithFullMatrix<6, float>();
}

}
