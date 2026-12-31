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
#include <sofa/component/mapping/linear/config.h>

#include <sofa/core/Mapping.h>
#include <sofa/defaulttype/RigidTypes.h>
#include <sofa/defaulttype/VecTypes.h>
#include <vector>
#include <sofa/type/SVector.h>
#include <sofa/core/topology/BaseMeshTopology.h>
#include <sofa/type/Mat.h>
#include <sofa/linearalgebra/EigenSparseMatrix.h>
#include <sofa/helper/OptionsGroup.h>

namespace sofa::component::mapping::linear
{

/**
 * Linear blend skinning of points on a set of rigid frames.
 *
 * The mapped position is a weighted sum of positions rigidly attached to each frame. It depends
 * on the frame orientations, so the mapping is not linear: its Jacobian changes with the rotations.
 */
template <class TIn, class TOut>
class SkinningMapping : public core::Mapping<TIn, TOut>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE2(SkinningMapping,TIn,TOut), SOFA_TEMPLATE2(core::Mapping,TIn,TOut));

    typedef core::Mapping<TIn, TOut> Inherit;
    typedef sofa::core::topology::BaseMeshTopology::SeqTriangles SeqTriangles;
    typedef SReal Real;

    // Input types
    typedef TIn In;
    typedef typename In::Coord InCoord;
    typedef typename In::Deriv InDeriv;
    typedef typename In::VecCoord InVecCoord;
    typedef typename In::VecDeriv InVecDeriv;
    typedef typename In::MatrixDeriv InMatrixDeriv;
    typedef typename In::Real InReal;

    typedef Data<InVecCoord> InDataVecCoord;
    typedef Data<InVecDeriv> InDataVecDeriv;
    typedef Data<InMatrixDeriv> InDataMatrixDeriv;

    // Output types
    typedef TOut Out;
    typedef typename Out::VecCoord OutVecCoord;
    typedef typename Out::VecDeriv OutVecDeriv;
    typedef typename Out::Coord OutCoord;
    typedef typename Out::Deriv OutDeriv;
    typedef typename Out::MatrixDeriv OutMatrixDeriv;
    typedef typename Out::Real OutReal;

    typedef Data<OutVecCoord> OutDataVecCoord;
    typedef Data<OutVecDeriv> OutDataVecDeriv;
    typedef Data<OutMatrixDeriv> OutDataMatrixDeriv;

    typedef sofa::type::Mat<OutDeriv::total_size,InDeriv::total_size,Real>     MatBlock;
    typedef linearalgebra::EigenSparseMatrix<In, Out> SparseJMatrixEigen;
    typedef linearalgebra::EigenSparseMatrix<In, In> SparseKMatrixEigen;
    typedef sofa::type::Mat<3, 3, Real> GeometricStiffnessBlock;

protected:
    Data<OutVecCoord> d_initPos; ///< initial child coordinates in the world reference frame.

    // data for linear blending
    type::vector<type::vector<OutCoord> > f_localPos; /// initial child coordinates in local frame x weight :   dp = dMa_i (w_i \bar M_i f_localPos)
    type::vector<type::vector<OutCoord> > f_rotatedPos;  /// rotated child coordinates :  dp = Omega_i x f_rotatedPos  :
    SparseJMatrixEigen   _J; /// jacobian matrix for compliant API
    type::vector<sofa::linearalgebra::BaseMatrix*> m_baseMatrices; ///< Non-owning vector returned by getJs()

    // data for dual quat blending
    Data< type::vector<unsigned int> > d_nbRef; ///< Number of primitives influencing each point.
    Data< type::vector<sofa::type::SVector<unsigned int> > > d_index; ///< parent indices for each child.
    Data< bool > d_computeWeightsFromPosition;
    Data< type::vector<sofa::type::SVector<InReal> > > d_weight; ///< influence weights of the Dofs.
    void updateWeights();

public:
    void setWeights(const type::vector<sofa::type::SVector<InReal> >& weights, const type::vector<sofa::type::SVector<unsigned int> >& indices, const type::vector<unsigned int>& nbrefs);

public:
    Data<unsigned int> d_showFromIndex; ///< Displayed From Index.
    Data<bool> d_showWeights; ///< Show influence.
    Data<helper::OptionsGroup> d_geometricStiffness; ///< Method used to compute the geometric stiffness
protected:
    SkinningMapping ();
    virtual ~SkinningMapping();
    
public:
    void init() override;
    void reinit() override;

    void apply( const sofa::core::MechanicalParams* mparams, OutDataVecCoord& out, const InDataVecCoord& in) override;
    //void apply( typename Out::VecCoord& out, const typename In::VecCoord& in );

    void applyJ( const sofa::core::MechanicalParams* mparams, OutDataVecDeriv& out, const InDataVecDeriv& in) override;
    //void applyJ( typename Out::VecDeriv& out, const typename In::VecDeriv& in );

    void applyJT( const sofa::core::MechanicalParams* mparams, InDataVecDeriv& out, const OutDataVecDeriv& in) override;
    //void applyJT( typename In::VecDeriv& out, const typename Out::VecDeriv& in );

    void applyJT( const sofa::core::ConstraintParams* cparams, InDataMatrixDeriv& out, const OutDataMatrixDeriv& in) override;
    //void applyJT( typename In::MatrixDeriv& out, const typename Out::MatrixDeriv& in );

    // additional Compliant methods
    const type::vector<sofa::linearalgebra::BaseMatrix*>* getJs() override;
    const sofa::linearalgebra::BaseMatrix* getJ() override;

    void applyDJT(const core::MechanicalParams* mparams, core::MultiVecDerivId parentForce, core::ConstMultiVecDerivId childForce) override;
    void updateK(const core::MechanicalParams* mparams, core::ConstMultiVecDerivId childForce) override;
    const sofa::linearalgebra::BaseMatrix* getK() override;
    void buildGeometricStiffnessMatrix(sofa::core::GeometricStiffnessMatrix* matrices) override;

    SeqTriangles triangles; // Topology of toModel (used for weight display)
    void draw(const core::visual::VisualParams* vparams) override;

protected:
    /// For each parent frame, the rotational block of the derivative of J^T with respect to the
    /// parent positions, applied to the given child forces: sum over children of [f]x [r]x, with
    /// r the weighted rotated offset of the child in the frame.
    template<class VecForce>
    void computeGeometricStiffnessBlocks(const VecForce& childForces, type::vector<GeometricStiffnessBlock>& blocks) const;

    SparseKMatrixEigen m_geometricStiffnessMatrix; ///< assembled geometric stiffness, used by getK
};

#if !defined(SOFA_COMPONENT_MAPPING_SKINNINGMAPPING_CPP)
extern template class SOFA_COMPONENT_MAPPING_LINEAR_API SkinningMapping< sofa::defaulttype::Rigid3Types, sofa::defaulttype::Vec3Types >;

#endif // !defined(SOFA_COMPONENT_MAPPING_SKINNINGMAPPING_CPP)



} //namespace sofa::component::mapping::linear
