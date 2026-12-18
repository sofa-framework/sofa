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
#include <sofa/component/mapping/linear/SkinningMapping.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/type/RGBAColor.h>
#include <sofa/core/behavior/MechanicalState.h>
#include <sofa/helper/io/Mesh.h>
#include <sofa/helper/decompose.h>
#include <sofa/core/BaseLocalMappingMatrix.h>
#include <sofa/core/MechanicalParams.h>
#include <limits>
#include <sofa/type/Vec.h>

#include <string>
#include <iostream>

namespace sofa::component::mapping::linear
{

template <class TIn, class TOut>
SkinningMapping<TIn, TOut>::SkinningMapping ()
    : Inherit ()
    , d_initPos (initData (&d_initPos, "initPos", "initial child coordinates in the world reference frame." ) )
    , d_nbRef (initData (&d_nbRef, "nbRef", "Number of primitives influencing each point." ) )
    , d_index (initData (&d_index, "indices", "parent indices for each child." ) )
    , d_computeWeightsFromPosition (initData (&d_computeWeightsFromPosition, false, "computeWeightsFromPosition", "By default, the weights are computed w.r.t the rest positions of the input model. Set to true to compute them from the position instead." ) )
    , d_weight (initData (&d_weight, "weight", "influence weights of the Dofs." ) )
    , d_showFromIndex (initData (&d_showFromIndex, ( unsigned int ) 0, "showFromIndex", "Displayed From Index." ) )
    , d_showWeights (initData (&d_showWeights, false, "showWeights", "Show influence." ) )
    , d_geometricStiffness(initData(&d_geometricStiffness,
        helper::OptionsGroup{{"None", "Exact", "Stabilized"}}.setSelectedItem(0),
        "geometricStiffness",
        "Method used to compute the geometric stiffness:\n"
            "-None: geometric stiffness is not computed\n"
            "-Exact: the exact geometric stiffness is computed\n"
            "-Stabilized: the exact geometric stiffness is approximated in order to improve stability"))
{
    type::vector<unsigned int> defaultNbRef;
    defaultNbRef.push_back((unsigned ) 4);

    d_nbRef.setValue(defaultNbRef);
}


template <class TIn, class TOut>
SkinningMapping<TIn, TOut>::~SkinningMapping ()
{
}



template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::init()
{
    unsigned int numChildren = this->toModel->getSize();
    sofa::helper::ReadAccessor<Data<OutVecCoord> > out (*this->toModel->read(core::vec_id::read_access::position));
    sofa::helper::WriteAccessor<Data<OutVecCoord> > initPos(this->d_initPos);

    if(this->d_initPos.getValue().size() != numChildren )
    {
        initPos.resize(out.size());
        for(unsigned int i=0; i<out.size(); i++ )
            initPos[i] = out[i];
    }

    if(this->d_weight.getValue().size() != numChildren || this->d_index.getValue().size() != numChildren)
        updateWeights(); // if not defined by user -> recompute based on euclidean distances

    // triangles of the output model, used to display the weights on its surface
    triangles.clear();
    if (auto* topology = this->toModel->getContext()->getMeshTopology())
        triangles = topology->getTriangles();

    reinit();
    Inherit::init();
}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::reinit()
{
    unsigned int nbref = d_nbRef.getValue()[0];

    sofa::helper::ReadAccessor<Data<OutVecCoord> > out (*this->toModel->read(core::vec_id::read_access::position));
    sofa::helper::ReadAccessor<Data<OutVecCoord> > xto (this->d_initPos);
    sofa::helper::ReadAccessor<Data<InVecCoord> > xfrom = *this->fromModel->read(d_computeWeightsFromPosition.getValue()? core::vec_id::read_access::position : core::vec_id::read_access::restPosition);
    sofa::helper::WriteAccessor<Data<type::vector<sofa::type::SVector<InReal> > > > m_weights  (d_weight );
    const sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<unsigned int> > > > index ( this->d_index );

    msg_info() << "reinit : use d_nbRef with size = " << d_nbRef.getValue().size() << " - initpos size = " << xto.size();

    // normalize weights
    for (unsigned int i=0; i<xto.size(); i++ )
    {
        if(d_nbRef.getValue().size() == m_weights.size())
            nbref = d_nbRef.getValue()[i];

        InReal w=0;  for (unsigned int j=0; j<nbref; j++ ) w+=m_weights[i][j];
        if(w!=0) for (unsigned int j=0; j<nbref; j++ ) m_weights[i][j]/=w;
    }

    // precompute local/rotated positions
    {
        _J.resizeBlocks(out.size(), xfrom.size());
        f_localPos.resize(out.size());
        f_rotatedPos.resize(out.size());

        for(unsigned int i=0; i<out.size(); i++ )
        {
            if(d_nbRef.getValue().size() == m_weights.size())
                nbref = d_nbRef.getValue()[i];

            sofa::type::Vec<3,InReal> cto; Out::get( cto[0],cto[1],cto[2], xto[i] );
            f_localPos[i].resize(nbref);
            f_rotatedPos[i].resize(nbref);

            for (unsigned int j=0 ; j<nbref; j++ )
            {
                f_localPos[i][j]= xfrom[index[i][j]].unprojectPoint(cto) * m_weights[i][j];
                f_rotatedPos[i][j]= (cto - xfrom[index[i][j]].getCenter() ) * m_weights[i][j];
            }
        }
    }

}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::updateWeights ()
{
    msg_info() << "UPDATE WEIGHTS";

    sofa::helper::ReadAccessor<Data<OutVecCoord> > xto (this->d_initPos);
    sofa::helper::ReadAccessor<Data<InVecCoord> > xfrom = *this->fromModel->read(d_computeWeightsFromPosition.getValue()? core::vec_id::read_access::position : core::vec_id::read_access::restPosition);

    sofa::helper::WriteAccessor<Data<type::vector<sofa::type::SVector<InReal> > > > m_weights  (d_weight );
    sofa::helper::WriteAccessor<Data<type::vector<sofa::type::SVector<unsigned int> > > > index (d_index );

    index.resize( xto.size() );
    m_weights.resize ( xto.size() );
    unsigned int nbref=d_nbRef.getValue()[0];

    // compute 1/d^2 weights with Euclidean distance
    for (unsigned int i=0; i<xto.size(); i++ )
    {
        sofa::type::Vec<3,InReal> cto; Out::get( cto[0],cto[1],cto[2], xto[i] );

        // get the d_nbRef closest primitives
        index[i].resize( nbref );
        m_weights[i].resize ( nbref );
        for (unsigned int j=0; j<nbref; j++ )
        {
            m_weights[i][j]=0;
            index[i][j]=0;
        }
        for (unsigned int j=0; j<xfrom.size(); j++ )
        {
            sofa::type::Vec<3,InReal> cfrom; In::get( cfrom[0],cfrom[1],cfrom[2], xfrom[j] );
            InReal w=(cto-cfrom)*(cto-cfrom);
            if(w!=0) w=1.0f/w;
            else w=std::numeric_limits<InReal>::max();
            unsigned int m=0; while (m!=nbref && m_weights[i][m]>w) m++;
            if(m!=nbref)
            {
                for (unsigned int k=nbref-1; k>m; k--)
                {
                    m_weights[i][k]=m_weights[i][k-1];
                    index[i][k]=index[i][k-1];
                }
                m_weights[i][m]=w;
                index[i][m]=j;
            }
        }

        // normalization
        InReal w=0;  for (unsigned int j=0; j<nbref; j++ ) w+=m_weights[i][j];
        if(w!=0) for (unsigned int j=0; j<nbref; j++ ) m_weights[i][j]/=w;
    }

}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::setWeights(const type::vector<sofa::type::SVector<InReal> >& weights, const type::vector<sofa::type::SVector<unsigned int> >& indices, const type::vector<unsigned int>& nbrefs)
{
    d_index = indices;
    d_weight = weights;
    d_nbRef = nbrefs;
}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::apply( const sofa::core::MechanicalParams* mparams, OutDataVecCoord& outData, const InDataVecCoord& inData)
{
    SOFA_UNUSED(mparams);

    OutVecCoord& out = *outData.beginEdit();
    const InVecCoord& in = inData.getValue();

    unsigned int nbref=d_nbRef.getValue()[0];
    sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<InReal> > > > m_weights  ( this->d_weight );
    const sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<unsigned int> > > > index (d_index );
    MatBlock matblock;
    {
        _J.clear();
        for ( unsigned int i = 0 ; i < out.size(); i++ )
        {
            out[i] = OutCoord ();

            if(d_nbRef.getValue().size() == m_weights.size())
                nbref = d_nbRef.getValue()[i];

            _J.beginBlockRow(i);
            for ( unsigned int j=0; j<nbref; j++ )
            {
                if (m_weights[i][j] == 0)
                    continue;

                f_rotatedPos[i][j]=in[index[i][j]].rotate(f_localPos[i][j]);
                out[i] += in[index[i][j]].getCenter() * m_weights[i][j] + f_rotatedPos[i][j];

                // update the Jacobian Matrix
                //                Real w=m_weights[i][j];
                matblock(0,0) = (Real) m_weights[i][j]         ;    matblock(1,0) = (Real) 0                      ;    matblock(2,0) = (Real) 0                      ;
                matblock(0,1) = (Real) 0                       ;    matblock(1,1) = (Real) m_weights[i][j]        ;    matblock(2,1) = (Real) 0                      ;
                matblock(0,2) = (Real) 0                       ;    matblock(1,2) = (Real) 0                      ;    matblock(2,2) = (Real) m_weights[i][j]        ;
                matblock(0,3) = (Real) 0                       ;    matblock(1,3) = (Real)-f_rotatedPos[i][j][2]  ;    matblock(2,3) = (Real) f_rotatedPos[i][j][1]  ;
                matblock(0,4) = (Real) f_rotatedPos[i][j][2]   ;    matblock(1,4) = (Real) 0                      ;    matblock(2,4) = (Real)-f_rotatedPos[i][j][0]  ;
                matblock(0,5) = (Real)-f_rotatedPos[i][j][1]   ;    matblock(1,5) = (Real) f_rotatedPos[i][j][0]  ;    matblock(2,5) = (Real) 0                      ;
                _J.createBlock(index[i][j],matblock);
            }
            _J.endBlockRow();
        }
        _J.compress();
    }
    outData.endEdit();
}


template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::applyJ( const sofa::core::MechanicalParams* mparams, OutDataVecDeriv& outData, const InDataVecDeriv& inData)
{
    SOFA_UNUSED(mparams);

    OutVecDeriv& out = *outData.beginWriteOnly();
    const InVecDeriv& in = inData.getValue();

    unsigned int nbref=d_nbRef.getValue()[0];
    sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<InReal> > > > m_weights  (d_weight );
    const sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<unsigned int> > > > index (d_index );
    {
        for( size_t i=0 ; i<out.size() ; ++i)
        {
            out[i] = OutDeriv();

            if(d_nbRef.getValue().size() == m_weights.size())
                nbref = d_nbRef.getValue()[i];

            for ( unsigned int j=0; j<nbref; j++ )
            {
                if (m_weights[i][j] == 0)
                    continue;

                out[i] += getLinear( in[index[i][j]] ) * m_weights[i][j] + cross(getAngular(in[index[i][j]]), f_rotatedPos[i][j]);
            }
        }
    }

    outData.endEdit();
}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::applyJT( const sofa::core::MechanicalParams* mparams, InDataVecDeriv& outData, const OutDataVecDeriv& inData)
{
    SOFA_UNUSED(mparams);

    InVecDeriv& out = *outData.beginEdit();
    const OutVecDeriv& in = inData.getValue();

    unsigned int nbref=d_nbRef.getValue()[0];
    sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<InReal> > > > m_weights  (d_weight );
    const sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<unsigned int> > > > index (d_index );

    for( size_t i=0 ; i<index.size() ; ++i)
    {
        if(d_nbRef.getValue().size() == m_weights.size())
            nbref = d_nbRef.getValue()[i];

        for ( unsigned int j=0; j<nbref; j++ )
        {
            if (m_weights[i][j] == 0)
                continue;

            getLinear(out[index[i][j]])  += in[i] * m_weights[i][j];
            getAngular(out[index[i][j]]) += cross(f_rotatedPos[i][j], in[i]);
        }
    }

    outData.endEdit();
}



template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::applyJT ( const sofa::core::ConstraintParams* cparams, InDataMatrixDeriv& outData, const OutDataMatrixDeriv& inData)
{
    SOFA_UNUSED(cparams);

    InMatrixDeriv& parentJacobians = *outData.beginEdit();
    const OutMatrixDeriv& childJacobians = inData.getValue();

    unsigned int nbref=d_nbRef.getValue()[0];
    sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<InReal> > > > m_weights  (d_weight );
    const sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<unsigned int> > > > index (d_index );

    for (typename Out::MatrixDeriv::RowConstIterator childJacobian = childJacobians.begin(); childJacobian != childJacobians.end(); ++childJacobian)
    {
        typename In::MatrixDeriv::RowIterator parentJacobian = parentJacobians.writeLine(childJacobian.index());

        for (typename Out::MatrixDeriv::ColConstIterator childParticle = childJacobian.begin(); childParticle != childJacobian.end(); ++childParticle)
        {
            unsigned int childIndex = childParticle.index();
            const OutDeriv& childJacobianVec = childParticle.val();

            if(d_nbRef.getValue().size() == m_weights.size())
                nbref = d_nbRef.getValue()[childIndex];

            for ( unsigned int j=0; j<nbref; j++ )
            {
                if (m_weights[childIndex][j] == 0)
                    continue;

                InDeriv parentJacobianVec;
                getLinear(parentJacobianVec)  += childJacobianVec * m_weights[childIndex][j];
                getAngular(parentJacobianVec) += cross(f_rotatedPos[childIndex][j], childJacobianVec);
                parentJacobian.addCol(index[childIndex][j],parentJacobianVec);
            }
        }
    }
    outData.endEdit();
}

template <class TIn, class TOut>
const sofa::type::vector<sofa::linearalgebra::BaseMatrix*>* SkinningMapping<TIn, TOut>::getJs()
{
    m_baseMatrices.assign(1, &_J);
    return &m_baseMatrices;
}

template <class TIn, class TOut>
const  sofa::linearalgebra::BaseMatrix* SkinningMapping<TIn, TOut>::getJ()
{
    return (sofa::linearalgebra::BaseMatrix*)&_J;
}

template <class TIn, class TOut>
template <class VecForce>
void SkinningMapping<TIn, TOut>::computeGeometricStiffnessBlocks(const VecForce& childForces, type::vector<GeometricStiffnessBlock>& blocks) const
{
    blocks.assign(this->fromModel->getSize(), GeometricStiffnessBlock());

    const auto& nbRef = d_nbRef.getValue();
    const auto& weights = d_weight.getValue();
    const auto& index = d_index.getValue();
    const bool isNbRefPerPoint = nbRef.size() == weights.size();
    const std::size_t nbChildren = std::min<std::size_t>(this->toModel->getSize(), f_rotatedPos.size());

    for (std::size_t i = 0; i < nbChildren; ++i)
    {
        const unsigned int nbref = isNbRefPerPoint ? nbRef[i] : nbRef[0];
        const GeometricStiffnessBlock forceCross = type::crossProductMatrix<Real>(childForces[i]);

        for (unsigned int j = 0; j < nbref; ++j)
        {
            if (weights[i][j] == 0)
                continue;

            blocks[index[i][j]] += forceCross * type::crossProductMatrix<Real>(f_rotatedPos[i][j]);
        }
    }

    if (d_geometricStiffness.getValue().getSelectedId() == 2)
    {
        for (auto& block : blocks)
        {
            block.symmetrize();
            helper::Decompose<Real>::NSDProjection(block); // negative semi-definite projection
        }
    }
}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::applyDJT(const core::MechanicalParams* mparams, core::MultiVecDerivId parentForceId, core::ConstMultiVecDerivId childForceId)
{
    // The solvers call applyDJT with the force change as both the parent and the child vectors: the
    // geometric stiffness is computed from the child force, read from mparams.
    SOFA_UNUSED(childForceId);

    if (!d_geometricStiffness.getValue().getSelectedId())
        return;

    auto parentForces = sofa::helper::getWriteAccessor(*parentForceId[this->fromModel.get()].write());
    const auto parentDisplacements = sofa::helper::getReadAccessor(*mparams->readDx(this->fromModel.get()));
    const Real kFactor = static_cast<Real>(mparams->kFactor());

    if (m_geometricStiffnessMatrix.compressedMatrix.nonZeros()) // assembled by updateK
    {
        m_geometricStiffnessMatrix.addMult(parentForces.wref(), parentDisplacements.ref(), kFactor);
        return;
    }

    const auto childForces = sofa::helper::getReadAccessor(*mparams->readF(this->toModel.get()));
    type::vector<GeometricStiffnessBlock> blocks;
    computeGeometricStiffnessBlocks(childForces.ref(), blocks);

    const std::size_t nbParents = std::min({blocks.size(), parentForces.size(), parentDisplacements.size()});
    for (std::size_t p = 0; p < nbParents; ++p)
    {
        getAngular(parentForces[p]) += blocks[p] * getAngular(parentDisplacements[p]) * kFactor;
    }
}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::updateK(const core::MechanicalParams* mparams, core::ConstMultiVecDerivId childForceId)
{
    SOFA_UNUSED(mparams);

    if (!d_geometricStiffness.getValue().getSelectedId())
    {
        m_geometricStiffnessMatrix.resize(0, 0);
        return;
    }

    const OutVecDeriv& childForces = childForceId[this->toModel.get()].read()->getValue();

    type::vector<GeometricStiffnessBlock> blocks;
    computeGeometricStiffnessBlocks(childForces, blocks);

    m_geometricStiffnessMatrix.resizeBlocks(blocks.size(), blocks.size());
    for (std::size_t p = 0; p < blocks.size(); ++p)
    {
        const std::size_t offset = InDeriv::total_size * p + InDeriv::spatial_dimensions;
        for (unsigned int r = 0; r < 3; ++r)
        {
            for (unsigned int c = 0; c < 3; ++c)
            {
                if (blocks[p](r, c) != 0)
                {
                    m_geometricStiffnessMatrix.add(offset + r, offset + c, blocks[p](r, c));
                }
            }
        }
    }
    m_geometricStiffnessMatrix.compress();
}

template <class TIn, class TOut>
const sofa::linearalgebra::BaseMatrix* SkinningMapping<TIn, TOut>::getK()
{
    if (m_geometricStiffnessMatrix.compressedMatrix.nonZeros())
        return &m_geometricStiffnessMatrix;
    return nullptr;
}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::buildGeometricStiffnessMatrix(sofa::core::GeometricStiffnessMatrix* matrices)
{
    const unsigned int geometricStiffness = d_geometricStiffness.getValue().getSelectedId();
    if (!geometricStiffness)
        return;

    const auto* mparams = matrices->getMechanicalParams();
    msg_error_when(geometricStiffness == 1 && mparams && mparams->supportOnlySymmetricMatrix())
        << "The exact geometric stiffness of this mapping is a non-symmetric matrix, but the linear "
           "solver supports only symmetric matrices. To fix your scene, either use a linear solver "
           "supporting non-symmetric matrices, or set the Data '" << d_geometricStiffness.getName()
        << "' to 'Stabilized'";

    const auto dJdx = matrices->getMappingDerivativeIn(this->fromModel).withRespectToPositionsIn(this->fromModel);
    const auto childForces = this->toModel->readTotalForces();

    type::vector<GeometricStiffnessBlock> blocks;
    computeGeometricStiffnessBlocks(childForces, blocks);

    for (std::size_t p = 0; p < blocks.size(); ++p)
    {
        const auto offset = InDeriv::total_size * p + InDeriv::spatial_dimensions;
        dJdx(offset, offset) += blocks[p];
    }
}

template <class TIn, class TOut>
void SkinningMapping<TIn, TOut>::draw(const core::visual::VisualParams* vparams)
{
    const typename Out::VecCoord& xto = this->toModel->read(core::vec_id::read_access::position)->getValue();
    const typename In::VecCoord& xfrom = this->fromModel->read(core::vec_id::read_access::position)->getValue();
    unsigned int nbref = this->d_nbRef.getValue()[0];

    sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<InReal> > > > m_weights  (d_weight );
    const sofa::helper::ReadAccessor<Data<type::vector<sofa::type::SVector<unsigned int> > > > index (d_index );

    const auto stateLifeCycle = vparams->drawTool()->makeStateLifeCycle();
    vparams->drawTool()->disableLighting();

    std::vector<sofa::type::RGBAColor> colorVector;
    std::vector<sofa::type::Vec3> vertices;

    if ( vparams->displayFlags().getShowMappings() )
    {
        // Display mapping links between in and out elements

        for ( unsigned int i=0; i<xto.size(); i++ )
        {
            if(d_nbRef.getValue().size() == m_weights.size())
                nbref = d_nbRef.getValue()[i];

            for ( unsigned int m=0 ; m<nbref; m++ )
            {
                if (m_weights[i][m] == 0)
                    continue;

                colorVector.emplace_back( m_weights[i][m],m_weights[i][m], 0.f, 1.f );
                vertices.push_back(sofa::type::Vec3( xfrom[index[i][m]].getCenter() ));
                vertices.push_back(sofa::type::Vec3( xto[i] ));
            }
        }
        vparams->drawTool()->drawLines(vertices,1,colorVector);
        vertices.clear();
        colorVector.clear();
    }

    // Show weights
    if ( d_showWeights.getValue())
    {
        // weight of the displayed parent for each child, scaled by its maximum: from black (no
        // influence) to red (largest influence)
        const unsigned int shownIndex = d_showFromIndex.getValue();
        type::vector<InReal> shownWeights(xto.size(), 0);
        InReal maxWeight = 0;
        for ( unsigned int i = 0; i < xto.size() && i < m_weights.size() && i < index.size(); i++)
        {
            if(d_nbRef.getValue().size() == m_weights.size())
                nbref = d_nbRef.getValue()[i];

            for ( unsigned int m=0 ; m<nbref && m<m_weights[i].size() && m<index[i].size(); m++ )
                if(index[i][m] == shownIndex)
                    shownWeights[i] += m_weights[i][m];

            maxWeight = std::max(maxWeight, shownWeights[i]);
        }

        const auto weightColor = [&shownWeights, maxWeight](unsigned int i)
        {
            const float color = maxWeight > 0 ? float(shownWeights[i] / maxWeight) : 0.f;
            return sofa::type::RGBAColor(color, 0.f, 0.f, 1.f);
        };

        if ( ! triangles.empty()) // Show on mesh
        {
            std::vector< type::Vec3 > points;
            const std::vector< type::Vec3 > normals;
            std::vector<sofa::type::RGBAColor> colors;
            for ( const auto& triangle : triangles )
            {
                if (triangle[0] >= xto.size() || triangle[1] >= xto.size() || triangle[2] >= xto.size())
                    continue;

                for ( unsigned int j = 0; j < 3; j++)
                {
                    points.push_back(type::Vec3(xto[triangle[j]]));
                    colors.push_back(weightColor(triangle[j]));
                }
            }
            vparams->drawTool()->drawTriangles(points, normals, colors);
        }
        else // Show by points
        {
            for ( unsigned int i = 0; i < xto.size(); i++)
            {
                colorVector.push_back(weightColor(i));
                vertices.push_back( sofa::type::Vec3(xto[i]));
            }
            vparams->drawTool()->drawPoints(vertices,10,colorVector);
        }
    }
}



} //namespace sofa::component::mapping::linear
