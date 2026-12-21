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

#include <sofa/component/mapping/nonlinear/config.h>
#include <sofa/component/mapping/nonlinear/NonLinearMappingData.h>

#include <sofa/core/Multi2Mapping.h>
#include <sofa/linearalgebra/EigenSparseMatrix.h>

namespace sofa::component::mapping::nonlinear
{

template<class InDataTypes, class OutDataTypes>
class DeformableOnRigidFrameMappingInternalData
{
public:
};

/**
 * \brief Computes the world positions of deformable points expressed in the local frame of a rigid body.
 *
 * Inputs: one Vec3 state (local positions q_i) and one Rigid state (translation t, rotation R).
 * Output: one Vec3 state (world positions p_i), with as many points as the Vec3 input.
 *
 *     Positions:  p_i  = t + R q_i
 *     Velocities: dp_i = v + omega x (R q_i) + R dq_i
 *
 * If there is no rigid input, the mapping is the identity.
 *
 * By default, all the points are attached to the rigid frame selected by "index". Alternatively, "repartition"
 * distributes the points, in order, over all the rigid frames.
 *
 * This mapping is nonlinear: its Jacobian depends on R and q_i. Its geometric stiffness (derivative of J^T f with
 * respect to the inputs, at constant force f applied on the output) couples the rigid rotation and the local
 * positions. The exact matrix is not symmetric. See "geometricStiffness" for the available approximations.
 *
 * \note "rootLinearForceScaleFactor" and "rootAngularForceScaleFactor" are applied only on the constraints.
 */
template <class TIn, class TInRoot, class TOut>
class DeformableOnRigidFrameMapping : public core::Multi2Mapping<TIn, TInRoot, TOut>, public StabilizedNonLinearMappingData
{
 public:
    SOFA_CLASS(SOFA_TEMPLATE3(DeformableOnRigidFrameMapping, TIn, TInRoot, TOut),
        SOFA_TEMPLATE3(core::Multi2Mapping, TIn, TInRoot, TOut) );

    typedef core::Multi2Mapping<TIn, TInRoot, TOut> Inherit;

    typedef TIn In;
    typedef TInRoot InRoot;
    typedef TOut Out;

    typedef typename Out::VecCoord OutVecCoord;
    typedef typename Out::VecDeriv OutVecDeriv;
    typedef typename Out::MatrixDeriv OutMatrixDeriv;
    typedef typename Out::Coord OutCoord;
    typedef typename Out::Deriv OutDeriv;
    typedef typename OutCoord::value_type OutReal;
    typedef Data<OutVecCoord> OutDataVecCoord;
    typedef Data<OutVecDeriv> OutDataVecDeriv;
    typedef Data<OutMatrixDeriv> OutDataMatrixDeriv;

    typedef typename In::VecCoord InVecCoord;
    typedef typename In::VecDeriv InVecDeriv;
    typedef typename In::MatrixDeriv InMatrixDeriv;
    typedef typename In::Coord InCoord;
    typedef typename In::Deriv InDeriv;
    typedef typename In::Real InReal;
    typedef Data<InVecCoord> InDataVecCoord;
    typedef Data<InVecDeriv> InDataVecDeriv;
    typedef Data<InMatrixDeriv> InDataMatrixDeriv;

    typedef typename InRoot::VecCoord InRootVecCoord;
    typedef typename InRoot::VecDeriv InRootVecDeriv;
    typedef typename InRoot::MatrixDeriv InRootMatrixDeriv;
    typedef typename InRoot::Coord InRootCoord;
    typedef typename InRoot::Deriv InRootDeriv;
    typedef typename InRoot::Real InRootReal;
    typedef Data<InRootVecCoord> InRootDataVecCoord;
    typedef Data<InRootVecDeriv> InRootDataVecDeriv;
    typedef Data<InRootMatrixDeriv> InRootDataMatrixDeriv;

    typedef typename OutCoord::value_type Real;
    typedef OutCoord Coord;
    typedef OutDeriv Deriv;
    enum { N=Out::spatial_dimensions };
    typedef type::Mat<N,N,Real> Mat;
    typedef type::Vec<N,Real> Vector ;

    OutVecCoord rotatedPoints;
    DeformableOnRigidFrameMappingInternalData<In, Out> data;

    Data<unsigned int> d_index; ///< input DOF index
    Data< bool > d_indexFromEnd; ///< input DOF index starts from the end of input DOFs vector
    Data<sofa::type::vector<unsigned int> >  d_repartition; ///< number of dest dofs per entry dof

    Data< Real > d_rootAngularForceScaleFactor; ///< Scale factor applied on the angular force accumulated on the rigid model
    Data< Real > d_rootLinearForceScaleFactor; ///< Scale factor applied on the linear force accumulated on the rigid model
    core::objectmodel::lifecycle::DeprecatedData d_globalToLocalCoords {this, "v26.12", "v27.06", "globalToLocalCoords", "It never had any effect in this component: it can be safely removed from your scene."};

    void init() override;

	void handleTopologyChange(core::topology::Topology* t) override;

    /// Return true if the destination model has the same topology as the source model.
    ///
    /// This is the case for mapping keeping a one-to-one correspondence between
    /// input and output DOFs (mostly identity or data-conversion mappings).
    bool sameTopology() const override { return true; }

    using Inherit::apply;
    using Inherit::applyJ;
    using Inherit::applyJT;
    using Inherit::computeAccFromMapping;

    //Apply
    void apply( OutVecCoord& out, const InVecCoord& in, const InRootVecCoord* inroot  );
    void apply(
        const core::MechanicalParams* /* mparams */, const type::vector<OutDataVecCoord*>& dataVecOutPos,
        const type::vector<const InDataVecCoord*>& dataVecInPos ,
        const type::vector<const InRootDataVecCoord*>& dataVecInRootPos) override;

    //ApplyJ
    void applyJ( OutVecDeriv& out, const InVecDeriv& in, const InRootVecDeriv* inroot );
    void applyJ(
        const core::MechanicalParams* /* mparams */, const type::vector< OutDataVecDeriv*>& dataVecOutVel,
        const type::vector<const InDataVecDeriv*>& dataVecInVel,
        const type::vector<const InRootDataVecDeriv*>& dataVecInRootVel) override;

    //ApplyJT Force
    void applyJT( InVecDeriv& out, const OutVecDeriv& in, InRootVecDeriv* outroot );
    void applyJT(
        const core::MechanicalParams* /* mparams */, const type::vector< InDataVecDeriv*>& dataVecOutForce,
        const type::vector< InRootDataVecDeriv*>& dataVecOutRootForce,
        const type::vector<const OutDataVecDeriv*>& dataVecInForce) override;

    void applyDJT(const core::MechanicalParams* mparams, core::MultiVecDerivId inForce, core::ConstMultiVecDerivId outForce) override;

    void updateK(const core::MechanicalParams* mparams, core::ConstMultiVecDerivId outForce) override;
    const linearalgebra::BaseMatrix* getK() override;
    void buildGeometricStiffnessMatrix(core::GeometricStiffnessMatrix* matrices) override;

    const type::vector<linearalgebra::BaseMatrix*>* getJs() override;

    void computeAccFromMapping(
        const core::MechanicalParams* mparams, const type::vector<OutDataVecDeriv*>& dataVecOutAcc,
        const type::vector<const InDataVecDeriv*>& dataVecInVel,
        const type::vector<const InRootDataVecDeriv*>& dataVecInRootVel,
        const type::vector<const InDataVecDeriv*>& dataVecInAcc,
        const type::vector<const InRootDataVecDeriv*>& dataVecInRootAcc) override;

    //ApplyJT Constraint
    void applyJT( InMatrixDeriv& out, const OutMatrixDeriv& in, InRootMatrixDeriv* outroot );
    void applyJT(
        const core::ConstraintParams* /* cparams */, const type::vector< InDataMatrixDeriv*>& dataMatOutConst ,
        const type::vector< InRootDataMatrixDeriv*>&  dataMatOutRootConst ,
        const type::vector<const OutDataMatrixDeriv*>& dataMatInConst) override;

    void draw(const core::visual::VisualParams* vparams) override;

    void setRepartition ( unsigned int value );
    void setRepartition ( sofa::type::vector<unsigned int> values );

protected:
    DeformableOnRigidFrameMapping();

    virtual ~DeformableOnRigidFrameMapping()
    {}

    core::State<In>* m_fromModel;
    core::State<Out>* m_toModel;
    core::State<InRoot>* m_fromRootModel;

    using LocalJacobian = linearalgebra::EigenSparseMatrix<In, Out>;
    using RigidJacobian = linearalgebra::EigenSparseMatrix<InRoot, Out>;

    /// Contribution of a single point to the geometric stiffness. The first word refers to the force (torque on the
    /// rigid frame, or force on the local point), the second to the displacement (rotation, or local displacement).
    struct GeometricStiffnessBlocks
    {
        Mat rigidRigid, rigidLocal, localRigid, localLocal;
    };

    /// Associate a rigid frame to each point, based on index, indexFromEnd and repartition.
    /// Return false if those Data are not compatible with the sizes of the inputs.
    bool updateRigidIndices(std::size_t nbPoints, std::size_t nbRigids);

    /// Update all the quantities required by the Jacobian and its derivative
    bool updateRotations(const InVecCoord& inDeformed, const InRootVecCoord& inRigid);

    bool hasGeometricStiffness() const;
    GeometricStiffnessBlocks computeGeometricStiffness(std::size_t pointId, const OutDeriv& force) const;

    type::vector<unsigned int> m_rigidIndices; ///< for each point, index of its rigid frame
    type::vector<Mat> m_rotations; ///< for each rigid frame, its rotation matrix

    LocalJacobian m_localJacobian;
    RigidJacobian m_rigidJacobian;
    type::vector<linearalgebra::BaseMatrix*> m_jacobians; ///< used by getJs
    linearalgebra::EigenBaseSparseMatrix<OutReal> m_geometricStiffnessMatrix; ///< used by getK
};

#if !defined(SOFA_COMPONENT_MAPPING_DEFORMABLEONRIGIDFRAMEMAPPING_CPP)
extern template class SOFA_COMPONENT_MAPPING_NONLINEAR_API DeformableOnRigidFrameMapping< sofa::defaulttype::Vec3Types, sofa::defaulttype::Rigid3Types, sofa::defaulttype::Vec3Types >;

#endif

} // namespace sofa::component::mapping::nonlinear
