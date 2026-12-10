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

#include <sofa/testing/BaseSimulationTest.h>
#include <sofa/testing/NumericTest.h>
#include <sofa/simulation/MechanicalVisitor.h>
#include <sofa/linearalgebra/EigenBaseSparseMatrix.h>
#include <sofa/core/behavior/SingleMatrixAccessor.h>
#include <SceneCreator/SceneCreator.h>
#include <SceneCreator/SceneUtils.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/behavior/BaseForceField.h>
#include <sofa/core/behavior/BaseLocalForceFieldMatrix.h>
#include <sofa/simulation/common/SceneLoaderXML.h>
#include <sofa/helper/random.h>
#include <sofa/type/Quat.h>
#include <functional>

#include <sofa/simulation/mechanicalvisitor/MechanicalComputeDfVisitor.h>
using sofa::simulation::mechanicalvisitor::MechanicalComputeDfVisitor;

#include <sofa/simulation/mechanicalvisitor/MechanicalResetForceVisitor.h>
using sofa::simulation::mechanicalvisitor::MechanicalResetForceVisitor;

#include <sofa/simulation/mechanicalvisitor/MechanicalComputeForceVisitor.h>
using sofa::simulation::mechanicalvisitor::MechanicalComputeForceVisitor;

namespace sofa {


/** @brief Helper for writing ForceField tests.
 *
 * The simplest way to test the derivatives of a force field is checkForceFieldDerivatives (see below), which does not
 * require to write a test fixture.
 *
 * For more control, derive a test fixture from this class. The public interface is:
 * - Scene setup: the constructor creates a root node with a MechanicalObject (dof) and the tested force field
 *   (force). Alternatively, loadScene replaces this scene by a scene described in XML. setupState sets the positions
 *   and velocities.
 * - Test options: errorMax, deltaRange, restShapePerturbation, initialPerturbation, randomRigidMotion, debug,
 *   checkStiffness and flags.
 * - Tests:
 *   - run_stiffness_test: checks the derivatives of the force field. No expected forces are required.
 *   - run_test: given positions, velocities and the corresponding expected forces, checks the forces (addForce), and
 *     then the derivatives.
 *
 * The derivatives are checked in two ways:
 * - Consistency between the derivative APIs (always): addDForce, addKToMatrix and buildStiffnessMatrix must represent the
 *   same linear operator, and the matrices from addKToMatrix and buildStiffnessMatrix must be equal. addKToMatrix is
 *   also checked with a non-zero offset in the matrix. This is valid even if the derivatives are an approximation of the
 *   exact tangent (e.g. corotational models).
 * - Finite differences (flag TEST_FINITE_DIFFERENCES, set by default): a small random change of positions is applied and
 *   the resulting change of force is compared to the change computed by addDForce, and to the product of the position
 *   change with the stiffness matrices. It requires the exact tangent. Optionally, the change of potential energy is
 *   also checked.
 *
 * Example of a test fixture:
 * \code{.cpp}
 * struct MyForceField_test : public ForceField_test<MyForceField> {};
 * TEST_F(MyForceField_test, stiffness)
 * {
 *     this->loadScene(R"(
 *         <Node name="root">
 *             <RequiredPlugin name="..."/>
 *             <MechanicalObject position="..."/>
 *             <MyForceField .../>
 *         </Node>)");
 *     this->initialPerturbation = 0.1; // move away from the rest configuration
 *     this->run_stiffness_test();
 * }
 * \endcode
 * @author François Faure, 2014
 *
 */
template <typename _ForceFieldType> requires std::is_base_of_v<core::behavior::BaseForceField, _ForceFieldType>
struct ForceField_test : public sofa::testing::BaseSimulationTest, public sofa::testing::NumericTest<typename _ForceFieldType::DataTypes::Real>
{
public:
    typedef _ForceFieldType ForceField;
    typedef typename ForceField::DataTypes DataTypes;

    typedef typename DataTypes::VecCoord VecCoord;
    typedef typename DataTypes::VecDeriv VecDeriv;
    typedef typename DataTypes::Coord Coord;
    typedef typename DataTypes::Deriv Deriv;
    typedef typename Coord::value_type Real;

    typedef component::statecontainer::MechanicalObject<DataTypes> DOF;

    /// @name Scene elements
    /// {
    typename DOF::SPtr dof;
    typename ForceField::SPtr force;
    simulation::Node::SPtr node;
    /// }

    /// @name Precision and control parameters
    /// {
    SReal errorMax;       ///< tolerance in precision test. The actual value is this one times the epsilon of the Real numbers (typically float or double)
    SReal errorFactorPotentialEnergy;  ///< The test for potential energy is successful if the (infinite norm of the) difference is less than  errorFactorPotentialEnergy * errorMax *epsilon (default = 1)
    /**
     * @brief Minimum/Maximum amplitudes of the random perturbation used to check the stiffness using finite differences
     * @warning Should be more than errorMax/stiffness. This is not checked automatically.
     */
    std::pair<Real,Real> deltaRange;
    bool checkStiffness;  ///< If false, stops the test after checking the force, without checking the stiffness. Default value is true.
    Real restShapePerturbation; ///< In run_stiffness_test, amplitude of a random perturbation applied to the positions before the initialization, so that the rest shape is not a particular one (e.g. a unit cube). It requires the positions to be defined in the MechanicalObject. Default is 0 (no perturbation).
    Real initialPerturbation; ///< In run_stiffness_test, amplitude of a random perturbation applied to the positions after the initialization, to test the derivatives in a configuration different from the rest configuration. Default is 0 (no perturbation).
    bool randomRigidMotion; ///< In run_stiffness_test, apply a random rotation and translation to the positions after the initialization, so that the current configuration is rotated compared to the rest configuration (important for corotational models). Only for vector types (translation only in 1D). Default is false.
    bool debug;           ///< Print debug messages. Default is false.
    /// }

    /// @name Tested API
    /// {
    static const unsigned char TEST_POTENTIAL_ENERGY = 1; ///< testing getPotentialEnergy function. The tests will only work with conservative forces (if dissipative forces such as viscosity or damping are computed, the test is wrong)
    static const unsigned char TEST_ADD_K_TO_MATRIX = 2; ///< testing addKToMatrix function (including with a non-zero offset in the matrix), and its consistency with buildStiffnessMatrix. Force fields implementing only buildStiffnessMatrix can exclude it.
    static const unsigned char TEST_FINITE_DIFFERENCES = 4; ///< testing the derivatives (addDForce, addKToMatrix, buildStiffnessMatrix) against finite differences of the forces. It requires the derivatives to be the exact tangent of the forces: it must be disabled for force fields using an approximated tangent (e.g. corotational models). The consistency between the derivative APIs is always tested.
    static const unsigned char TEST_ALL = UCHAR_MAX; ///< testing everything
    unsigned char flags; ///< testing options. (all by default). To be used with precaution.
    /// }


    /** Create a scene with a node, a state and a forcefield.;
     *
     */
    ForceField_test()
        : errorMax( 100 )
        , errorFactorPotentialEnergy(1)
        , deltaRange( 1, 1000 )
        , checkStiffness( true )
        , restShapePerturbation( 0 )
        , initialPerturbation( 0 )
        , randomRigidMotion( false )
        , debug( false )
        , flags( TEST_ALL )
    {
        using modeling::addNew;
        simulation::Simulation* simu = sofa::simulation::MainSimulation::getSimulation();
        assert(simu);

        ///  node 1
        node = simu->createNewGraph("root");
        dof = addNew<DOF>(node);
        force = addNew<ForceField>(node);
    }

     /** Create a scene from a xml file.
     *
     */
    ForceField_test(std::string filename)
        : errorMax( 100 )
        , errorFactorPotentialEnergy(1)
        , deltaRange( 1, 1000 )
        , checkStiffness( true )
        , restShapePerturbation( 0 )
        , initialPerturbation( 0 )
        , randomRigidMotion( false )
        , debug( false )
        , flags( TEST_ALL )
    {
        using modeling::addNew;
        simulation::Simulation* simu = sofa::simulation::MainSimulation::getSimulation();
        assert(simu);

        /// Load the scene
        node = simu->createNewGraph("root");
        node = sofa::simulation::node::load(filename.c_str());

        ///  Get mechanical object
        dof = node->get<DOF>(node->SearchDown);

        // Add force field
        force = addNew<ForceField>(node);
    }

    /// @name Scene setup
    /// {

    /**
     * @brief Replace the scene created by the constructor by a scene described in XML.
     * The scene must contain a MechanicalObject and a force field of the tested types. The first ones found in the
     * scene graph are tested. The scene is not initialized: it is initialized by run_stiffness_test.
     */
    void loadScene(const std::string& sceneXML)
    {
        node = simulation::SceneLoaderXML::loadFromMemory("ForceField_test", sceneXML.c_str());
        ASSERT_TRUE(node.get() != nullptr) << "Cannot load the scene";

        dof = node->get<DOF>(node->SearchDown);
        ASSERT_TRUE(dof.get() != nullptr) << "Cannot find a MechanicalObject of type " << DOF::GetClass()->className
                                << " in the scene";

        force = node->get<ForceField>(node->SearchDown);
        ASSERT_TRUE(force.get() != nullptr) << "Cannot find the tested force field in the scene";
    }

    /// Copy the given positions and velocities in the MechanicalObject
    void setupState( const VecCoord& x, const VecDeriv& v)
    {
        std::size_t n = x.size();
        this->dof->resize(static_cast<sofa::Size>(n));
        typename DOF::WriteVecCoord xdof = this->dof->writePositions();
        sofa::testing::copyToData( xdof, x );
        typename DOF::WriteVecDeriv vdof = this->dof->writeVelocities();
        sofa::testing::copyToData( vdof, v );
    }

    /// Compute the forces of the scene at the current state. The result is stored in the force vector of the MechanicalObject.
    void computeForce(core::MechanicalParams* mparams) const
    {
        MechanicalResetForceVisitor resetForce(mparams, core::vec_id::write_access::force);
        node->execute(resetForce);
        MechanicalComputeForceVisitor computeForce( mparams, core::vec_id::write_access::force,
            core::vec_id::read_access::position, core::vec_id::read_access::velocity );
        this->node->execute(computeForce);
    }

    /// }

    /// @name Tests
    /// {

    /**
     * @brief Check the derivatives of the force field (see checkDerivatives), without requiring expected forces.
     * The scene (positions, topology, parameters of the force field etc.) must be set up beforehand, for example
     * with loadScene.
     * @param initScene If true, the scene is initialized before the test.
     *
     * To avoid testing only particular configurations:
     * - if restShapePerturbation is not zero, the positions are randomly perturbed before the initialization, so that
     *   the rest shape is not a particular one.
     * - if initialPerturbation is not zero, the positions are randomly perturbed after the initialization, so that
     *   the derivatives are not only tested in the rest configuration.
     * - if randomRigidMotion is true, a random rotation and translation is applied to the positions after the
     *   initialization (translation only in 1D).
     */
    void run_stiffness_test(bool initScene = true)
    {
        if( (flags & TEST_FINITE_DIFFERENCES) && deltaRange.second / errorMax <= sofa::testing::g_minDeltaErrorRatio )
            ADD_FAILURE() << "The comparison threshold is too large for the finite difference delta";

        ASSERT_TRUE(dof.get() != nullptr);
        ASSERT_TRUE(force.get() != nullptr);

        if (initScene)
        {
            if (restShapePerturbation != 0)
            {
                // the rest shape is computed from the positions at initialization
                ASSERT_FALSE(this->dof->readPositions().empty())
                    << "restShapePerturbation requires the positions to be defined in the MechanicalObject before the initialization";
                perturbPositions(restShapePerturbation);
            }
            sofa::simulation::node::initRoot(this->node.get());
        }

        if (initialPerturbation != 0)
        {
            perturbPositions(initialPerturbation);
        }

        if (randomRigidMotion)
        {
            applyRandomRigidMotion();
        }

        core::MechanicalParams mparams;
        mparams.setKFactor(1.0);

        computeForce(&mparams);

        if(debug)
        {
            std::cout << "run_stiffness_test, x = " << this->dof->readPositions().ref() << std::endl;
            std::cout << "                    f = " << this->dof->readForces().ref() << std::endl;
        }

        checkDerivatives(&mparams);
    }

    /**
     * @brief Same as run_stiffness_test, but with the given positions and velocities copied in the scene before the
     * test.
     */
    void run_stiffness_test(const VecCoord& x, const VecDeriv& v, bool initScene = true)
    {
        ASSERT_EQ(x.size(), v.size());
        setupState(x, v);
        run_stiffness_test(initScene);
    }

    /**
     * @brief Given positions and velocities, checks that the expected forces are obtained, and that a small change of positions generates the corresponding change of forces.
     * @param x positions
     * @param v velocities
     * @param ef expected forces
     * This function first checks that the expected forces are obtained. Then, it checks the derivatives (see
     * checkDerivatives), unless member checkStiffness is set to false.
     */
    void run_test( const VecCoord& x, const VecDeriv& v, const VecDeriv& ef, bool initScene = true )
    {
        if( !(flags & TEST_POTENTIAL_ENERGY) ) msg_warning("ForceFieldTest") << "Potential energy is not tested";

        if( deltaRange.second / errorMax <= sofa::testing::g_minDeltaErrorRatio )
            ADD_FAILURE() << "The comparison threshold is too large for the finite difference delta";

        ASSERT_EQ(x.size(), v.size());
        ASSERT_EQ(x.size(), ef.size());

        // copy the position and velocities to the scene graph
        setupState(x, v);

        // init scene and compute force
        if (initScene)
        {
            sofa::simulation::node::initRoot(this->node.get());
        }

        core::MechanicalParams mparams;
        mparams.setKFactor(1.0);

        computeForce(&mparams);

        // check force
        if(debug)
        {
            typename DOF::ReadVecDeriv f= this->dof->readForces();
            std::cout << "run_test,          x = " << x << std::endl;
            std::cout << "                   v = " << v << std::endl;
            std::cout << "            expected f = " << ef << std::endl;
            std::cout << "            actual f = " <<  f.ref() << std::endl;
        }
        checkForce(ef);

        if( !checkStiffness ) return;

        checkDerivatives(&mparams);
    }

    /// }

protected:

    using AssembledMatrix = sofa::linearalgebra::EigenBaseSparseMatrix<SReal>;

    /// Random value in [-1, 1]
    static Real randomSigned()
    {
        return static_cast<Real>(2 * sofa::helper::drand() - 1);
    }

    /// Add a random vector, of amplitude at most `amplitude`, to each position
    void perturbPositions(Real amplitude)
    {
        typename DOF::WriteVecCoord xdof = this->dof->writePositions();
        for (auto& x : xdof)
        {
            // randomDeriv generates only positive values: the sign is also randomized
            const auto perturbation = DataTypes::randomDeriv(0, amplitude);
            x += (sofa::helper::drand() < 0.5) ? perturbation : perturbation * Real(-1);
        }
    }

    /// Apply a random rotation (around the barycenter) and translation to the positions.
    /// In 1D, only a translation is applied.
    void applyRandomRigidMotion()
    {
        static constexpr sofa::Size N = DataTypes::spatial_dimensions;
        if constexpr (std::is_same_v<Coord, sofa::type::Vec<N, Real>> && N >= 1 && N <= 3)
        {
            using SpatialVector = sofa::type::Vec<N, Real>;

            typename DOF::WriteVecCoord xdof = this->dof->writePositions();
            if (xdof.empty())
            {
                return;
            }

            // angle in [-pi, pi], away from zero to have a significant rotation
            const Real angle = static_cast<Real>((0.25 + 0.75 * sofa::helper::drand()) * M_PI) * (sofa::helper::drand() < 0.5 ? 1 : -1);

            // rotation of a vector: around a random axis in 3D, in the plane in 2D, none in 1D
            std::function<SpatialVector(const SpatialVector&)> rotate = [](const SpatialVector& v) { return v; };
            if constexpr (N == 3)
            {
                SpatialVector axis(randomSigned(), randomSigned(), randomSigned());
                if (axis.norm() < 1e-3)
                {
                    axis = SpatialVector(1, 0, 0);
                }
                axis.normalize();
                const sofa::type::Quat<Real> rotation(axis, angle);
                rotate = [rotation](const SpatialVector& v) { return rotation.rotate(v); };
            }
            else if constexpr (N == 2)
            {
                const Real c = std::cos(angle), s = std::sin(angle);
                rotate = [c, s](const SpatialVector& v) { return SpatialVector(c * v[0] - s * v[1], s * v[0] + c * v[1]); };
            }

            SpatialVector translation;
            for (sofa::Size i = 0; i < N; ++i)
            {
                translation[i] = randomSigned();
            }

            SpatialVector barycenter;
            for (const auto& x : xdof)
            {
                barycenter += x;
            }
            barycenter /= static_cast<Real>(xdof.size());

            for (auto& x : xdof)
            {
                x = barycenter + translation + rotate(x - barycenter);
            }
        }
        else
        {
            ADD_FAILURE() << "randomRigidMotion is only supported for vector types";
        }
    }

    void checkForce(const VecDeriv& ef, const std::string& message = "")
    {
        typename DOF::ReadVecDeriv f= this->dof->readForces();
        EXPECT_LT( this->vectorMaxDiff(f,ef), errorMax*this->epsilon() ) << message;
    }

    /**
     * @brief Check the derivatives of the force field around the current state.
     * The forces must have been computed beforehand for the current state.
     * First, the consistency between addDForce, addKToMatrix and buildStiffnessMatrix is checked (see
     * checkDerivativeAPIsConsistency). Then, if TEST_FINITE_DIFFERENCES is set, the derivatives are checked using finite
     * differences:
     * A new position is created using a small random change, and the new force is computed.
     * The change of potential energy is compared to the dot product between displacement and force.
     * The change of force is compared to the change computed by function addDForce, and to the product of the position
     * change with the stiffness matrices.
     */
    void checkDerivatives(core::MechanicalParams* mparams)
    {
        const std::size_t n = dof->getSize();

        // store current force
        VecDeriv curF;
        sofa::testing::copyFromData( curF, dof->readForces() );

        // Get potential Energy before applying a displacement to dofs
        SReal potentialEnergyBeforeDisplacement = (flags & TEST_POTENTIAL_ENERGY) ? computePotentialEnergy(mparams) : 0;

        // the derivative APIs are compared at the current state, before the change of position
        checkDerivativeAPIsConsistency(mparams);

        if( !(flags & TEST_FINITE_DIFFERENCES) ) return;

        // change position
        VecDeriv dX(n);
        {
            typename DOF::WriteVecCoord xdof = this->dof->writePositions();
            for( unsigned i=0; i<n; i++ ){
                dX[i] = DataTypes::randomDeriv( deltaRange.first * this->epsilon(), deltaRange.second * this->epsilon() );  // todo: better random, with negative values
                xdof[i] += dX[i];
            }
        }

        // compute new force and difference between previous force
        computeForce(mparams);

        VecDeriv newF;
        sofa::testing::copyFromData( newF, dof->readForces() );
        VecDeriv changeOfForce(curF);
        for( unsigned i=0; i<curF.size(); ++i){
            changeOfForce[i] = newF[i] - curF[i];
        }

        checkPotentialEnergy(mparams, potentialEnergyBeforeDisplacement, curF, dX);

        checkComputeDf(mparams, dX, changeOfForce);

        checkAddKToMatrix(mparams, dX, changeOfForce);

        checkBuildStiffnessMatrix(mparams, dX, changeOfForce);
    }

    /**
     * @brief Check that addDForce, addKToMatrix and buildStiffnessMatrix represent the same linear operator, for a
     * random dX. It does not rely on finite differences, so it is valid even if the derivatives are an approximation
     * of the exact tangent (e.g. corotational models).
     */
    void checkDerivativeAPIsConsistency(core::MechanicalParams* mparams)
    {
        const std::size_t n = dof->getSize();

        // the operator is linear in dX: the amplitude does not matter
        VecDeriv dX(n);
        for (auto& d : dX)
        {
            const auto r = DataTypes::randomDeriv(0.1, 1);
            d = (sofa::helper::drand() < 0.5) ? r : r * Real(-1);
        }

        const VecDeriv dF = computeDf(mparams, dX);

        modeling::Vector dx, df;
        sofa::testing::data_traits<DataTypes>::VecDeriv_to_Vector( dx, dX );
        sofa::testing::data_traits<DataTypes>::VecDeriv_to_Vector( df, dF );

        const auto check = [&](const AssembledMatrix& K, const std::string& apiName)
        {
            const modeling::Vector Kdx = K.compressedMatrix * dx;
            const SReal scale = std::max({ SReal(1), df.size() ? df.cwiseAbs().maxCoeff() : SReal(0), Kdx.size() ? Kdx.cwiseAbs().maxCoeff() : SReal(0) });
            EXPECT_LE( (Kdx - df).size() ? (Kdx - df).cwiseAbs().maxCoeff() : SReal(0), errorMax * this->epsilon() * scale ) <<
                "Kdx (from " << apiName << ") differs from addDForce"
                "\nFailed seed number = " << this->seed;
        };

        if (flags & TEST_ADD_K_TO_MATRIX)
        {
            check(assembleStiffnessMatrixFromAddKToMatrix(mparams), "addKToMatrix");
        }
        check(assembleStiffnessMatrixFromBuildStiffnessMatrix(mparams), "buildStiffnessMatrix");

        checkStiffnessMatricesConsistency(mparams);

        checkAddKToMatrixOffset(mparams);
    }

    /**
     * @brief Check that the stiffness matrices assembled with addKToMatrix and with buildStiffnessMatrix are equal.
     * The comparison is entry by entry, with a tolerance relative to the largest entry of the matrices.
     * It does not rely on finite differences, so it is not sensitive to the choice of the perturbation.
     */
    void checkStiffnessMatricesConsistency(core::MechanicalParams* mparams)
    {
        if( !(flags & TEST_ADD_K_TO_MATRIX) ) return;

        const AssembledMatrix K_addKToMatrix = assembleStiffnessMatrixFromAddKToMatrix(mparams);
        const AssembledMatrix K_buildStiffnessMatrix = assembleStiffnessMatrixFromBuildStiffnessMatrix(mparams);

        const typename AssembledMatrix::CompressedMatrix diff = K_addKToMatrix.compressedMatrix - K_buildStiffnessMatrix.compressedMatrix;

        const auto maxAbsCoeff = [](const typename AssembledMatrix::CompressedMatrix& m)
        {
            SReal maxValue = 0;
            for (int k = 0; k < m.outerSize(); ++k)
                for (typename AssembledMatrix::CompressedMatrix::InnerIterator it(m, k); it; ++it)
                    maxValue = std::max(maxValue, std::abs(it.value()));
            return maxValue;
        };

        // location of the largest difference, for the error message
        SReal maxDiff = 0;
        sofa::SignedIndex maxDiffRow = -1, maxDiffCol = -1;
        for (int k = 0; k < diff.outerSize(); ++k)
        {
            for (typename AssembledMatrix::CompressedMatrix::InnerIterator it(diff, k); it; ++it)
            {
                if (std::abs(it.value()) > maxDiff)
                {
                    maxDiff = std::abs(it.value());
                    maxDiffRow = static_cast<sofa::SignedIndex>(it.row());
                    maxDiffCol = static_cast<sofa::SignedIndex>(it.col());
                }
            }
        }

        const SReal scale = std::max({ SReal(1), maxAbsCoeff(K_addKToMatrix.compressedMatrix), maxAbsCoeff(K_buildStiffnessMatrix.compressedMatrix) });

        if (debug)
        {
            std::cout << "  [addKToMatrix] K = " << std::endl << Eigen::Matrix<SReal, Eigen::Dynamic, Eigen::Dynamic>(K_addKToMatrix.compressedMatrix) << std::endl;
            std::cout << "  [buildStiffnessMatrix] K = " << std::endl << Eigen::Matrix<SReal, Eigen::Dynamic, Eigen::Dynamic>(K_buildStiffnessMatrix.compressedMatrix) << std::endl;
        }

        EXPECT_LE(maxDiff, errorMax * this->epsilon() * scale)
            << "The stiffness matrices assembled with addKToMatrix and buildStiffnessMatrix differ."
            << "\nLargest difference: " << maxDiff << " at (" << maxDiffRow << ", " << maxDiffCol << ")"
            << "\naddKToMatrix: " << (maxDiffRow >= 0 ? K_addKToMatrix.compressedMatrix.coeff(maxDiffRow, maxDiffCol) : 0)
            << ", buildStiffnessMatrix: " << (maxDiffRow >= 0 ? K_buildStiffnessMatrix.compressedMatrix.coeff(maxDiffRow, maxDiffCol) : 0)
            << "\nFailed seed number = " << this->seed;
    }

    /**
     * @brief Check that addKToMatrix takes into account the offset of the matrix accessor: the contribution assembled
     * with a non-zero offset must be the same as with a zero offset, shifted by the offset, and nothing must be written
     * outside of the block of the force field.
     */
    void checkAddKToMatrixOffset(core::MechanicalParams* mparams)
    {
        if( !(flags & TEST_ADD_K_TO_MATRIX) ) return;

        // in an assembled system, the offset is a multiple of the size of the blocks
        const unsigned int offset = 2 * DataTypes::deriv_total_size;
        const auto o = static_cast<sofa::SignedIndex>(offset);
        const auto n = matrixSize();

        const AssembledMatrix K = assembleStiffnessMatrixFromAddKToMatrix(mparams);
        const AssembledMatrix K_offset = assembleStiffnessMatrixFromAddKToMatrix(mparams, offset);

        const auto isInBlock = [&](sofa::SignedIndex i) { return i >= o && i < o + n; };

        SReal maxAbsK = 0;
        SReal maxDiffInBlock = 0;
        for (int k = 0; k < K.compressedMatrix.outerSize(); ++k)
        {
            for (typename AssembledMatrix::CompressedMatrix::InnerIterator it(K.compressedMatrix, k); it; ++it)
            {
                maxAbsK = std::max(maxAbsK, std::abs(it.value()));
                maxDiffInBlock = std::max(maxDiffInBlock, std::abs(it.value() - K_offset.compressedMatrix.coeff(it.row() + o, it.col() + o)));
            }
        }

        SReal maxOutsideBlock = 0;
        sofa::SignedIndex outsideRow = -1, outsideCol = -1;
        for (int k = 0; k < K_offset.compressedMatrix.outerSize(); ++k)
        {
            for (typename AssembledMatrix::CompressedMatrix::InnerIterator it(K_offset.compressedMatrix, k); it; ++it)
            {
                const auto row = static_cast<sofa::SignedIndex>(it.row());
                const auto col = static_cast<sofa::SignedIndex>(it.col());
                if (isInBlock(row) && isInBlock(col))
                {
                    maxDiffInBlock = std::max(maxDiffInBlock, std::abs(it.value() - K.compressedMatrix.coeff(row - o, col - o)));
                }
                else if (std::abs(it.value()) > maxOutsideBlock)
                {
                    maxOutsideBlock = std::abs(it.value());
                    outsideRow = row;
                    outsideCol = col;
                }
            }
        }

        const SReal tolerance = errorMax * this->epsilon() * std::max(SReal(1), maxAbsK);

        EXPECT_LE(maxDiffInBlock, tolerance)
            << "addKToMatrix with a non-zero offset (" << offset << ") does not add the same values as with a zero offset"
            << "\nFailed seed number = " << this->seed;

        EXPECT_LE(maxOutsideBlock, tolerance)
            << "addKToMatrix with a non-zero offset (" << offset << ") writes outside of the block of the force field, "
            << "e.g. at (" << outsideRow << ", " << outsideCol << ") in a matrix of size " << n + 2 * o
            << " where the block is [" << offset << ", " << o + n << ")"
            << "\nFailed seed number = " << this->seed;
    }

    /// Potential energy of the tested force field at the current positions
    SReal computePotentialEnergy(const core::MechanicalParams* mparams) const
    {
        // called through the base class, as some force fields hide the overloads of getPotentialEnergy
        const core::behavior::BaseForceField* baseForceField = force.get();
        return baseForceField->getPotentialEnergy(mparams, mparams->x());
    }

    void checkPotentialEnergy(const core::MechanicalParams* mparams, SReal potentialEnergyBefore, const VecDeriv& curF, const VecDeriv& dX)
    {
        if( !(flags & TEST_POTENTIAL_ENERGY) ) return;

        // Get potential energy after displacement of dofs
        SReal potentialEnergyAfterDisplacement = computePotentialEnergy(mparams);

        // Check getPotentialEnergy() we should have dE = -dX.F

        // Compute dE = E(x+dx)-E(x)
        SReal differencePotentialEnergy = potentialEnergyAfterDisplacement-potentialEnergyBefore;

        // Compute the expected difference of potential energy: -dX.F (dot product between applied displacement and Force)
        SReal expectedDifferencePotentialEnergy = 0;
        for( unsigned i=0; i<dX.size(); ++i){
            expectedDifferencePotentialEnergy = expectedDifferencePotentialEnergy - dot(dX[i],curF[i]);
        }

        SReal absoluteErrorPotentialEnergy = std::abs(differencePotentialEnergy - expectedDifferencePotentialEnergy);
        if( absoluteErrorPotentialEnergy> errorFactorPotentialEnergy*errorMax*this->epsilon() )
        {
            ADD_FAILURE()<<"dPotentialEnergy differs from -dX.F (threshold=" << errorFactorPotentialEnergy*errorMax*this->epsilon() << ")" << std::endl
                        << "dPotentialEnergy is " << differencePotentialEnergy << std::endl
                        << "-dX.F is " << expectedDifferencePotentialEnergy << std::endl
                        << "Failed seed number = " << this->seed << std::endl;
        }
    }

    /// Compute the change of force df = K dX using addDForce. The result is also stored in the force vector of the state.
    VecDeriv computeDf(core::MechanicalParams* mparams, const VecDeriv& dX)
    {
        MechanicalResetForceVisitor resetForce(mparams, core::vec_id::write_access::force);
        node->execute(resetForce);
        dof->vRealloc( mparams, core::vec_id::write_access::dx); // dx is not allocated by default
        {
            typename DOF::WriteVecDeriv wdx = dof->writeDx();
            sofa::testing::copyToData ( wdx, dX );
        }
        MechanicalComputeDfVisitor computeDf( mparams, core::vec_id::write_access::force,
            core::vec_id::read_access::dx, core::vec_id::read_access::position, core::vec_id::read_access::velocity );
        node->execute(computeDf);
        VecDeriv dF;
        sofa::testing::copyFromData( dF, dof->readForces() );
        return dF;
    }

    void checkComputeDf(core::MechanicalParams* mparams, const VecDeriv& dX, const VecDeriv& changeOfForce)
    {
        const VecDeriv dF = computeDf(mparams, dX);

        EXPECT_LE(this->vectorMaxDiff(changeOfForce, dF), errorMax * this->epsilon()) <<
            "dF differs from change of force\n"
            "Failed seed number = " << this->seed;
    }

    /// Size of the assembled stiffness matrix, based on the current number of DOFs
    sofa::SignedIndex matrixSize() const
    {
        return static_cast<sofa::SignedIndex>(dof->getSize() * DataTypes::deriv_total_size);
    }

    /// Matrix accessor giving access to a single matrix, in which the contribution of the state starts at a given offset
    struct OffsetMatrixAccessor : public core::behavior::MultiMatrixAccessor
    {
        OffsetMatrixAccessor(linearalgebra::BaseMatrix* matrix, unsigned int offset)
        {
            m_matrixRef.matrix = matrix;
            m_matrixRef.offset = offset;
            m_interactionMatrixRef.matrix = matrix;
            m_interactionMatrixRef.offRow = offset;
            m_interactionMatrixRef.offCol = offset;
        }
        Index getGlobalDimension() const override { return m_matrixRef.matrix->rowSize(); }
        int getGlobalOffset(const core::behavior::BaseMechanicalState*) const override { return static_cast<int>(m_matrixRef.offset); }
        MatrixRef getMatrix(const core::behavior::BaseMechanicalState*) const override { return m_matrixRef; }
        InteractionMatrixRef getMatrix(const core::behavior::BaseMechanicalState*, const core::behavior::BaseMechanicalState*) const override { return m_interactionMatrixRef; }

    private:
        MatrixRef m_matrixRef;
        InteractionMatrixRef m_interactionMatrixRef;
    };

    /**
     * Assemble the stiffness matrix of the tested force field, using the API addKToMatrix.
     * @param offset The contribution of the force field is added in the block starting at this offset. The matrix is
     * padded with the same number of rows and columns before and after this block.
     */
    AssembledMatrix assembleStiffnessMatrixFromAddKToMatrix(core::MechanicalParams* mparams, unsigned int offset = 0)
    {
        const auto size = matrixSize() + 2 * static_cast<sofa::SignedIndex>(offset);
        AssembledMatrix K(size, size);
        OffsetMatrixAccessor accessor( &K, offset );
        mparams->setKFactor(1.0);
        // called through the base class, as some force fields hide the overloads of addKToMatrix
        core::behavior::BaseForceField* baseForceField = force.get();
        baseForceField->addKToMatrix( mparams, &accessor);
        K.compress();
        return K;
    }

    /// Assemble the stiffness matrix of the tested force field, using the API buildStiffnessMatrix
    AssembledMatrix assembleStiffnessMatrixFromBuildStiffnessMatrix(core::MechanicalParams* mparams)
    {
        AssembledMatrix K(matrixSize(), matrixSize());

        struct StiffnessMatrixAccumulatorTest : public core::behavior::StiffnessMatrixAccumulator
        {
            StiffnessMatrixAccumulatorTest(AssembledMatrix& m) : matrix(m) {}
            void add(sofa::SignedIndex row, sofa::SignedIndex col, float value) override { matrix.add(row, col, (SReal)value); }
            void add(sofa::SignedIndex row, sofa::SignedIndex col, double value) override { matrix.add(row, col, (SReal)value); }
            AssembledMatrix& matrix;
        };

        StiffnessMatrixAccumulatorTest accumulator(K);
        sofa::core::behavior::StiffnessMatrix stiffnessMatrix;
        stiffnessMatrix.setMatrixAccumulator(&accumulator, dof.get());
        stiffnessMatrix.setMechanicalParams(mparams);

        force->buildStiffnessMatrix(&stiffnessMatrix);
        K.compress();
        return K;
    }

    /// Check that the product of the stiffness matrix K with the change of position dX is equal to the change of force
    void checkStiffnessMatrix(const AssembledMatrix& K, const std::string& apiName, const VecDeriv& dX, const VecDeriv& changeOfForce)
    {
        modeling::Vector dx;
        sofa::testing::data_traits<DataTypes>::VecDeriv_to_Vector( dx, dX );

        modeling::Vector Kdx = K.compressedMatrix * dx;
        modeling::Vector df;
        sofa::testing::data_traits<DataTypes>::VecDeriv_to_Vector( df, changeOfForce );

        if( debug )
        {
            std::cout << "  [" << apiName << "] dX = " << dX << std::endl;
            std::cout << "     change of force = " << changeOfForce << std::endl;
            std::cout << "                 Kdx = " << Kdx.transpose() << std::endl;
        }

        EXPECT_LE( this->vectorMaxDiff(Kdx, df), errorMax * this->epsilon() ) <<
            "Kdx (from " << apiName << ") differs from change of force"
            "\nFailed seed number = " << this->seed;
    }

    void checkAddKToMatrix(core::MechanicalParams* mparams, const VecDeriv& dX, const VecDeriv& changeOfForce)
    {
        if( !(flags & TEST_ADD_K_TO_MATRIX) ) return;
        checkStiffnessMatrix(assembleStiffnessMatrixFromAddKToMatrix(mparams), "addKToMatrix", dX, changeOfForce);
    }

    void checkBuildStiffnessMatrix(core::MechanicalParams* mparams, const VecDeriv& dX, const VecDeriv& changeOfForce)
    {
        checkStiffnessMatrix(assembleStiffnessMatrixFromBuildStiffnessMatrix(mparams), "buildStiffnessMatrix", dX, changeOfForce);
    }
};


/// Options of checkForceFieldDerivatives
struct ForceFieldDerivativesTestOptions
{
    /// Amplitude of a random perturbation applied to the positions before the initialization, so that the rest shape
    /// is not a particular one (e.g. a unit cube). It requires the positions to be defined in the MechanicalObject.
    /// 0 means no perturbation.
    SReal restShapePerturbation = 0;

    /// Amplitude of a random perturbation applied to the positions after the initialization, to test the derivatives
    /// in a configuration different from the rest configuration. 0 means no perturbation.
    SReal initialPerturbation = 0;

    /// Apply a random rotation and translation to the positions after the initialization, so that the current
    /// configuration is rotated compared to the rest configuration (important for corotational models).
    /// Only for vector types (translation only in 1D).
    bool randomRigidMotion = false;

    /// Check the derivatives against finite differences of the forces. It requires the derivatives to be the exact
    /// tangent of the forces: disable it for force fields using an approximated tangent (e.g. corotational models).
    /// The consistency between addDForce, addKToMatrix and buildStiffnessMatrix is always checked.
    bool testFiniteDifferences = true;

    /// Check the potential energy against the work of the forces (only with testFiniteDifferences). The force field must
    /// implement getPotentialEnergy and be conservative.
    bool testPotentialEnergy = true;

    /// Check addKToMatrix, and its consistency with buildStiffnessMatrix. Disable it for force fields that implement
    /// only buildStiffnessMatrix.
    bool testAddKToMatrix = true;

    /// Tolerance, as a factor of the epsilon of the floating-point type
    SReal errorMax = 100;

    /// Minimum/maximum amplitudes, as factors of the epsilon of the floating-point type, of the change of positions
    /// used for the finite differences. The tolerance of the finite differences is absolute: the change of positions
    /// must be large enough compared to the rounding errors on the forces.
    std::pair<SReal, SReal> deltaRange { 1, 1000 };

    /// Print debug messages
    bool debug = false;
};

/**
 * @brief Check the derivatives of a force field, given a scene containing it. No expected forces are required.
 *
 * It must be called from a test (TEST, TEST_F...). The scene is described in XML, and must contain a MechanicalObject
 * and a force field of type TForceField. The first ones found in the scene graph are tested.
 * See ForceField_test for a description of the checks.
 *
 * Example:
 * \code{.cpp}
 * TEST(MyForceField, derivatives)
 * {
 *     sofa::checkForceFieldDerivatives<MyForceField<sofa::defaulttype::Vec3Types>>(R"(
 *         <Node name="root">
 *             <RequiredPlugin name="..."/>
 *             <MechanicalObject position="..."/>
 *             <MyForceField .../>
 *         </Node>)",
 *         { .restShapePerturbation = 0.2, .initialPerturbation = 0.1, .randomRigidMotion = true,
 *           .testFiniteDifferences = false });
 * }
 * \endcode
 */
template <class TForceField>
void checkForceFieldDerivatives(const std::string& sceneXML, const ForceFieldDerivativesTestOptions& options = {})
{
    struct Tester final : public ForceField_test<TForceField>
    {
        void TestBody() override {}
    };

    Tester tester;
    tester.loadScene(sceneXML);
    if (::testing::Test::HasFatalFailure())
    {
        return;
    }

    tester.restShapePerturbation = static_cast<typename Tester::Real>(options.restShapePerturbation);
    tester.initialPerturbation = static_cast<typename Tester::Real>(options.initialPerturbation);
    tester.randomRigidMotion = options.randomRigidMotion;
    tester.errorMax = options.errorMax;
    tester.deltaRange = { static_cast<typename Tester::Real>(options.deltaRange.first), static_cast<typename Tester::Real>(options.deltaRange.second) };
    tester.debug = options.debug;
    if (!options.testFiniteDifferences)
    {
        tester.flags &= ~Tester::TEST_FINITE_DIFFERENCES;
    }
    if (!options.testPotentialEnergy)
    {
        tester.flags &= ~Tester::TEST_POTENTIAL_ENERGY;
    }
    if (!options.testAddKToMatrix)
    {
        tester.flags &= ~Tester::TEST_ADD_K_TO_MATRIX;
    }

    tester.run_stiffness_test();
}


} // namespace sofa
