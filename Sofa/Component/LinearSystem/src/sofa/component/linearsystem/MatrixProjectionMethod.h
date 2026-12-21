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
#include <sofa/component/linearsystem/BaseMatrixProjectionMethod.h>
#include <sofa/component/linearsystem/DenseProjection.h>
#include <sofa/component/linearsystem/MappedMatrixTraits.h>
#include <sofa/component/linearsystem/MappedMatrixTraits[FullMatrix].h>
#include <optional>
#include <array>
#include <map>
#include <unordered_map>

namespace sofa::component::linearsystem
{

/**
 * Projection of a mapped matrix using the mapping Jacobian matrices
 *
 * @tparam TMatrix The type of the matrix to project. It can be any type for which
 * @MappedMatrixTraits is defined. The operations depending on this type, including the matrix
 * product, are defined in @MappedMatrixTraits.
 */
template<class TMatrix>
class MatrixProjectionMethod : public BaseMatrixProjectionMethod
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(MatrixProjectionMethod, TMatrix), BaseMatrixProjectionMethod);
    using PairMechanicalStates = BaseMatrixProjectionMethod::PairMechanicalStates;
    using Traits = MappedMatrixTraits<TMatrix>;
    using Storage = typename Traits::Storage;
    using Real = typename Traits::Real;
    using JacobianMatrix = linearalgebra::CompressedRowSparseMatrix<Real>;

    ~MatrixProjectionMethod() override;

    [[nodiscard]] std::shared_ptr<MappedMatrix> createMappedMatrix() const override;

    [[nodiscard]] bool supports(const PairMechanicalStates& pairStates) const override;

    void projectMatrixToGlobalMatrix(const core::MechanicalParams* mparams,
                                     const simulation::MappingGraph& mappingGraph,
                                     MappedMatrix& matrixToProject,
                                     linearalgebra::BaseMatrix* globalMatrix) override;

    /**
     * Compute (or reuse, if they are constant) the mapping Jacobians required to project
     * the matrix.
     *
     * @return false if the matrix to project references a DoF that does not exist in its
     * mechanical states. The matrix cannot be projected in this case.
     */
    bool computeMatrixJacobians(const core::MechanicalParams* mparams,
                                const simulation::MappingGraph& mappingGraph,
                                Storage& matrixToProject);

    void reinit() override;

    Data<bool> d_areJacobiansConstant; ///< True if mapping jacobians are considered constant over time. They are computed only the first time.

protected:
    explicit MatrixProjectionMethod(const PairMechanicalStates& states);
    MatrixProjectionMethod();

    /**
     * Project the matrix on each pair of top most mechanical states
     *
     * @param mappingGraph The mapping graph used to know the relationships between mechanical states. In particular, it
     * is used to know where in the global matrix the local matrix must be added.
     * @param matrixToProject The local matrix
     * @param globalMatrix Matrix in which the local matrix is added.
     */
    virtual void computeMatrixProduct(const simulation::MappingGraph& mappingGraph,
                          Storage& matrixToProject,
                          linearalgebra::BaseMatrix* globalMatrix);

    /**
     * Compute globalMatrix += J0^T * K * J1. A null Jacobian is the identity.
     *
     * It can be overridden to provide another product. By default, a dense product is computed if
     * the Jacobians are full. Otherwise, the product is defined in the traits.
     */
    virtual void addProjection(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix);

    /**
     * If the Jacobians are full, e.g. in model order reduction, compute
     * globalMatrix += J0^T * K * J1 with dense matrices.
     *
     * Whether the Jacobians are full is decided at the first projection, and does not change
     * afterwards. The dense product adds all the entries: the sparsity pattern of the global matrix
     * would change if the type of product changed between two time steps.
     *
     * @return false if the Jacobians are not full: nothing is computed
     */
    bool addProjectionIfDense(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix);

    enum class AffectedSide { Rows, Columns, Both };

    struct AffectedDoFs
    {
        /// Sorted, unique ids of the DoFs referenced by the matrix
        std::vector<unsigned int> dofs;
        /// Number of matrix indices referencing a DoF which does not exist in the state
        std::size_t nbOutOfRange {};
    };

    /// Given a Mechanical State and its matrix, identifies the nodes affected by the matrix.
    /// The matrix must be finalized.
    AffectedDoFs identifyAffectedDoFs(core::behavior::BaseMechanicalState* mstate, const Storage& matrix, AffectedSide side);

    /**
     * Build the jacobian matrices of mappings from a mapped state to its top most parents (in the
     * sense of mappings)
     *
     * @return std::nullopt if the matrix references a DoF that does not exist in mstate
     */
    std::optional<simulation::MappingJacobians<JacobianMatrix>> computeJacobiansFrom(core::behavior::BaseMechanicalState* mstate, const core::MechanicalParams* mparams, const simulation::MappingGraph& mappingGraph, Storage& matrix, AffectedSide side);

    core::objectmodel::BaseContext* getSolveContext();

    std::optional<sofa::type::fixed_array<simulation::MappingJacobians<JacobianMatrix>, 2>> m_mappingJacobians;

    /// Dense copies of the full Jacobians. They have the same lifetime as m_mappingJacobians: they
    /// are computed only once if the Jacobians are constant.
    std::unordered_map<const JacobianMatrix*, CompactJacobian<Real>> m_compactJacobians;

    /// Position and size of a projected matrix in the global matrix
    using ProjectionLocation = std::array<sofa::Size, 4>;

    /// For each projected matrix, true if it is computed by the dense product
    std::map<ProjectionLocation, bool> m_isProjectionDense;
};

#if !defined(SOFA_COMPONENT_LINEARSYSTEM_MATRIXPROJECTIONMETHOD_CPP)
extern template class SOFA_COMPONENT_LINEARSYSTEM_API MatrixProjectionMethod<linearalgebra::CompressedRowSparseMatrix<SReal> >;
extern template class SOFA_COMPONENT_LINEARSYSTEM_API MatrixProjectionMethod<linearalgebra::CompressedRowSparseMatrix<type::Mat<3, 3, SReal> > >;
extern template class SOFA_COMPONENT_LINEARSYSTEM_API MatrixProjectionMethod<linearalgebra::FullMatrix<SReal> >;
#endif

}
