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
#include <sofa/component/linearsystem/MatrixLinearSystem.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>

namespace sofa::component::linearsystem
{

using core::matrixaccumulator::no_check_policy;
template<core::matrixaccumulator::Contribution c, class TStrategy>
class SparsityPatternLocalMatrix;
template<core::matrixaccumulator::Contribution c, class TStrategy>
class SparsityPatternLocalMappedMatrix;

/**
 * Assembling method benefitting from the constant sparsity pattern of the linear system in order to increase the
 * performances.
 *
 * This method must not be used if the sparsity pattern changes from a time step to another.
 *
 * The method uses the first iteration to build the data structures required to accelerate the matrix assembly, based
 * on a constant sparsity pattern.
 *
 * First iteration:
 * 1) During the accumulation of matrix contributions, the local matrix stores an ordered list of matrix elements (row
 * and column) corresponding to the order of insertion. This order must not change along the simulation.
 * 2) After the matrix assembly, the global matrix is compressed so that the ordered list of matrix elements can be
 * converted into an ordered list of ids corresponding to locations in the values array of the compressed matrix.
 *
 * Second time step and after:
 * 1) The local matrices assume the order of insertion did not change. Therefore, they rely only on the ordered list of
 * ids to know where in the values array to insert the matrix contribution. The row and column ids are useless.
 *
 * If the structure of the system changes (components or mechanical states added or removed, or a change in the size of
 * a mechanical state), the data structures are computed again, as in the first iteration.
 */
template<class TMatrix, class TVector>
class SOFA_COMPONENT_LINEARSYSTEM_API ConstantSparsityPatternSystem : public MatrixLinearSystem<TMatrix, TVector >
{
public:
    SOFA_CLASS(
        SOFA_TEMPLATE2(ConstantSparsityPatternSystem, TMatrix, TVector),
        SOFA_TEMPLATE2(MatrixLinearSystem, TMatrix, TVector));

    using Matrix = TMatrix;
    using Vector = TVector;
    using Real = typename TMatrix::Real;

    void applyProjectiveConstraints(const core::MechanicalParams* mparams) override;
    void resizeSystem(sofa::Size n) override;
    void clearSystem() override;

    using ConstantCRSMapping = std::unordered_map<std::uint64_t, std::size_t>;

    bool isConstantSparsityPatternUsedYet() const;

protected:

    void preAssembleSystem(const core::MechanicalParams* /*mparams*/) override;

    void associateLocalMatrixToComponents(const core::MechanicalParams* mparams) override;

    /// A local matrix of a component on a pair of mechanical states, and the sizes of the states
    using LocalMatrixStructure = std::tuple<
        core::matrixaccumulator::Contribution,
        const void* /* component */,
        const core::behavior::BaseMechanicalState*, const core::behavior::BaseMechanicalState*,
        sofa::Size, sofa::Size>;

    /// The structure of the system: the local matrices and the sizes of the mechanical states
    sofa::type::vector<LocalMatrixStructure> computeStructure() const;

    template<core::matrixaccumulator::Contribution c>
    void appendStructure(sofa::type::vector<LocalMatrixStructure>& structure) const;

    /// True if a local matrix has been created after the computation of the sparsity pattern
    template<core::matrixaccumulator::Contribution c>
    bool hasLocalMatrixCreatedAfterThePattern() const;

    /// The structure of the system when the sparsity pattern was computed
    sofa::type::vector<LocalMatrixStructure> m_structureOfThePattern;

    bool m_isConstantSparsityPatternUsedYet { false };
    std::unique_ptr<ConstantCRSMapping> m_constantCRSMapping;
    sofa::type::vector<ConstantCRSMapping> m_constantCRSMappingMappedMatrices;


    ConstantSparsityPatternSystem();


    template<core::matrixaccumulator::Contribution c>
    void replaceLocalMatrices(const core::MechanicalParams* mparams,
                              LocalMatrixMaps<c, Real>& matrixMaps);

    template<core::matrixaccumulator::Contribution c>
    void replaceLocalMatrixMapped(const core::MechanicalParams* mparams, LocalMatrixMaps<c, Real>& matrixMaps);

    template <core::matrixaccumulator::Contribution c>
    void replaceLocalMatricesNonMapped(const core::MechanicalParams* mparams, LocalMatrixMaps<c, Real>& matrixMaps);

    template<core::matrixaccumulator::Contribution c, class TStrategy = sofa::core::matrixaccumulator::NoIndexVerification>
    void replaceLocalMatrixNonMapped(const core::MechanicalParams* mparams,
        LocalMatrixMaps<c, Real>& matrixMaps,
        sofa::core::matrixaccumulator::get_component_type<c>* component,
        BaseAssemblingMatrixAccumulator<c>*& localMatrix,
        const typename Inherit1::PairMechanicalStates& states,
        SparsityPatternLocalMatrix<c, TStrategy>* sparsityPatternMatrix);



    template<core::matrixaccumulator::Contribution c>
    void reinitLocalMatrices(LocalMatrixMaps<c, Real>& matrixMaps);


    static void buildHashTable(linearalgebra::CompressedRowSparseMatrix<SReal>& M, ConstantCRSMapping& mapping);

    void makeCreateDispatcher() override;

    std::shared_ptr<sofa::core::matrixaccumulator::IndexVerificationStrategy>
    makeIndexVerificationStrategy(sofa::core::objectmodel::BaseComponent* component) override;

private:
    template<Contribution c>
    static std::unique_ptr<CreateMatrixDispatcher<c>> makeCreateDispatcher();
};

#if !defined(SOFA_COMPONENT_LINEARSYSTEM_CONSTANTSPARSITYPATTERNSYSTEM_CPP)
extern template class SOFA_COMPONENT_LINEARSYSTEM_API ConstantSparsityPatternSystem<linearalgebra::CompressedRowSparseMatrix<SReal>, linearalgebra::FullVector<SReal> >;
#endif


}
