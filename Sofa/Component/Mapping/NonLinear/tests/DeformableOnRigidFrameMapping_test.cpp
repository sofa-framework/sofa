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
#include <sofa/component/mapping/nonlinear/DeformableOnRigidFrameMapping.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/BaseLocalMappingMatrix.h>
#include <sofa/core/ConstraintParams.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/testing/BaseSimulationTest.h>

#include <Eigen/Dense>
#include <array>

namespace sofa
{

using defaulttype::Rigid3Types;
using defaulttype::Vec3Types;
using type::Vec3;

struct DeformableOnRigidFrameMappingTest : public testing::BaseSimulationTest
{
    using Mapping = component::mapping::nonlinear::DeformableOnRigidFrameMapping<Vec3Types, Rigid3Types, Vec3Types>;
    using LocalState = component::statecontainer::MechanicalObject<Vec3Types>;
    using RigidState = component::statecontainer::MechanicalObject<Rigid3Types>;
    using Vector = Eigen::VectorXd;
    using Matrix = Eigen::MatrixXd;

    static constexpr sofa::Size NbPoints = 6;
    static constexpr sofa::Size NbRigids = 3;
    static constexpr sofa::Size LocalSize = 3 * NbPoints;
    static constexpr sofa::Size ParentSize = LocalSize + 6 * NbRigids;

    simulation::Node::SPtr root;
    LocalState::SPtr local;
    RigidState::SPtr rigid;
    LocalState::SPtr child;
    Mapping::SPtr mapping;
    core::MechanicalParams mparams;

    void createScene(const bool withRigid = true)
    {
        root = simulation::MainSimulation::getSimulation()->createNewNode("root");

        local = core::objectmodel::New<LocalState>();
        root->addObject(local);
        local->resize(NbPoints);
        {
            auto x = local->writePositions();
            x[0] = {1, 2, 3};
            x[1] = {-0.5, 0.3, 0.8};
            x[2] = {0.1, -1, 0.4};
            x[3] = {0, 0.7, -2};
            x[4] = {1.5, 0, 0.2};
            x[5] = {-1, -1, 1};
        }

        const auto rigidNode = root->createChild("rigid");
        rigid = core::objectmodel::New<RigidState>();
        rigidNode->addObject(rigid);
        rigid->resize(NbRigids);
        {
            auto x = rigid->writePositions();
            for (sofa::Size i = 0; i < NbRigids; ++i)
            {
                Vec3 axis(1, static_cast<SReal>(i) - 0.5, 2);
                axis.normalize();
                x[i].getCenter() = Vec3(static_cast<SReal>(i), 2, -1);
                x[i].getOrientation() = type::Quat<SReal>(axis, 0.7 + static_cast<SReal>(i));
            }
        }

        const auto childNode = root->createChild("child");
        child = core::objectmodel::New<LocalState>();
        childNode->addObject(child);
        mapping = core::objectmodel::New<Mapping>();
        mapping->addInputModel1(local.get());
        if (withRigid)
        {
            mapping->addInputModel2(rigid.get());
        }
        mapping->addOutputModel(child.get());
        childNode->addObject(mapping);

        mparams.setKFactor(1.);
        mparams.setSupportOnlySymmetricMatrix(false);
    }

    void init()
    {
        simulation::node::initRoot(root.get());
        local->vRealloc(&mparams, core::vec_id::write_access::dx);
        rigid->vRealloc(&mparams, core::vec_id::write_access::dx);
        child->vRealloc(&mparams, core::vec_id::write_access::force);
        local->vRealloc(&mparams, core::vec_id::write_access::force);
        rigid->vRealloc(&mparams, core::vec_id::write_access::force);

        auto f = child->writeForces();
        f.resize(NbPoints);
        f[0] = {0.3, -0.7, 0.5};
        f[1] = {1, 0.2, -0.4};
        f[2] = {-0.6, 0.1, 0.9};
        f[3] = {0.2, 0.8, 0.3};
        f[4] = {-1, 0.5, 0.1};
        f[5] = {0, 0, 0}; // degenerate case
    }

    void setGeometricStiffness(const std::string& option) const
    {
        mapping->d_geometricStiffness.read(option);
    }

    static Vector arbitraryParentVector(const SReal phase)
    {
        Vector v(ParentSize);
        for (sofa::Size i = 0; i < ParentSize; ++i)
        {
            v[i] = std::sin(phase + 1.7 * i);
        }
        return v;
    }

    template<class LocalVec, class RigidVec>
    static void write(LocalVec&& l, RigidVec&& r, const Vector& v)
    {
        l.resize(NbPoints);
        r.resize(NbRigids);
        for (sofa::Size i = 0; i < LocalSize; ++i) l[i / 3][i % 3] = v[i];
        for (sofa::Size i = 0; i < 6 * NbRigids; ++i) r[i / 6][i % 6] = v[LocalSize + i];
    }

    void setVelocity(const Vector& v) const { write(local->writeVelocities(), rigid->writeVelocities(), v); }

    Vector parentForce() const
    {
        Vector v(ParentSize);
        const auto l = local->readForces();
        const auto r = rigid->readForces();
        for (sofa::Size i = 0; i < LocalSize; ++i) v[i] = l[i / 3][i % 3];
        for (sofa::Size i = 0; i < 6 * NbRigids; ++i) v[LocalSize + i] = r[i / 6][i % 6];
        return v;
    }

    template<class VecType>
    static Vector toEigen(const VecType& x)
    {
        Vector v(3 * x.size());
        for (sofa::Size i = 0; i < v.size(); ++i) v[i] = x[i / 3][i % 3];
        return v;
    }

    void apply() const
    {
        static_cast<core::BaseMapping*>(mapping.get())->apply(&mparams, core::vec_id::write_access::position, core::vec_id::read_access::position);
    }

    Vector applyJ(const Vector& v) const
    {
        setVelocity(v);
        static_cast<core::BaseMapping*>(mapping.get())->applyJ(&mparams, core::vec_id::write_access::velocity, core::vec_id::read_access::velocity);
        return toEigen(child->readVelocities());
    }

    Vector applyJT() const
    {
        write(local->writeForces(), rigid->writeForces(), Vector::Zero(ParentSize));
        static_cast<core::BaseMapping*>(mapping.get())->applyJT(&mparams, core::vec_id::write_access::force, core::vec_id::read_access::force);
        return parentForce();
    }

    /// Evaluate a function at positions x + h * v and restore the positions
    template<class Function>
    Vector evaluateAt(const Vector& v, const SReal h, const Function& function) const
    {
        const auto localBackup = local->readPositions().ref();
        const auto rigidBackup = rigid->readPositions().ref();
        {
            auto l = local->writePositions();
            for (sofa::Size i = 0; i < LocalSize; ++i) l[i / 3][i % 3] += h * v[i];

            auto r = rigid->writePositions();
            for (sofa::Size i = 0; i < NbRigids; ++i)
            {
                const Eigen::Vector3d omega = h * v.segment<3>(LocalSize + 6 * i + 3);
                for (sofa::Size j = 0; j < 3; ++j) r[i].getCenter()[j] += h * v[LocalSize + 6 * i + j];
                const Vec3 axis(omega[0], omega[1], omega[2]);
                r[i].getOrientation() = type::Quat<SReal>(axis / axis.norm(), axis.norm()) * r[i].getOrientation();
            }
        }
        apply();
        const Vector result = function();
        local->writePositions().wref() = localBackup;
        rigid->writePositions().wref() = rigidBackup;
        apply();
        return result;
    }

    template<class Function>
    Vector centralDifference(const Vector& v, const Function& function) const
    {
        constexpr SReal h = 1e-5;
        return (evaluateAt(v, h, function) - evaluateAt(v, -h, function)) / (2 * h);
    }

    static void expectNear(const Vector& a, const Vector& b, const SReal tolerance)
    {
        ASSERT_EQ(a.size(), b.size());
        EXPECT_LT((a - b).lpNorm<Eigen::Infinity>(), tolerance) << "a = " << a.transpose() << "\nb = " << b.transpose();
    }

    static Matrix toDense(const linearalgebra::BaseMatrix* m)
    {
        Matrix dense(m->rowSize(), m->colSize());
        for (sofa::SignedIndex i = 0; i < m->rowSize(); ++i)
            for (sofa::SignedIndex j = 0; j < m->colSize(); ++j)
                dense(i, j) = m->element(i, j);
        return dense;
    }

    /// Matrix assembled by buildGeometricStiffnessMatrix
    Matrix buildK() const
    {
        struct Accumulator : core::MappingMatrixAccumulator
        {
            void add(const sofa::SignedIndex row, const sofa::SignedIndex col, const float value) override { (*matrix)(rowOffset + row, colOffset + col) += value; }
            void add(const sofa::SignedIndex row, const sofa::SignedIndex col, const double value) override { (*matrix)(rowOffset + row, colOffset + col) += value; }
            Matrix* matrix { nullptr };
            sofa::SignedIndex rowOffset { 0 }, colOffset { 0 };
        };

        Matrix K = Matrix::Zero(ParentSize, ParentSize);
        const std::array<std::pair<core::BaseState*, sofa::SignedIndex>, 2> states {{ {local.get(), 0}, {rigid.get(), LocalSize} }};
        std::array<Accumulator, 4> accumulators;
        core::GeometricStiffnessMatrix matrices;
        for (std::size_t i = 0; i < 2; ++i)
        {
            for (std::size_t j = 0; j < 2; ++j)
            {
                auto& accumulator = accumulators[2 * i + j];
                accumulator.matrix = &K;
                accumulator.rowOffset = states[i].second;
                accumulator.colOffset = states[j].second;
                matrices.setMatrixAccumulator(&accumulator, states[i].first, states[j].first);
            }
        }
        matrices.setMechanicalParams(&mparams);
        mapping->buildGeometricStiffnessMatrix(&matrices);
        return K;
    }

    Vector applyDJT(const Vector& dx, const SReal kFactor = 1)
    {
        mparams.setKFactor(kFactor);
        write(local->writeDx(), rigid->writeDx(), dx);
        write(local->writeForces(), rigid->writeForces(), Vector::Zero(ParentSize));
        mapping->applyDJT(&mparams, core::vec_id::write_access::force, core::vec_id::read_access::force);
        mparams.setKFactor(1.);
        return parentForce();
    }

    void checkPositions(const std::array<sofa::Size, NbPoints>& expectedRigid) const
    {
        const auto q = local->readPositions();
        const auto x = rigid->readPositions();
        const auto p = child->readPositions();
        ASSERT_EQ(p.size(), NbPoints);
        for (sofa::Size i = 0; i < NbPoints; ++i)
        {
            const auto& frame = x[expectedRigid[i]];
            EXPECT_LT((p[i] - (frame.getCenter() + frame.getOrientation().rotate(q[i]))).norm(), 1e-12) << "point " << i;
        }
    }

    /// Check all the methods related to the derivatives of the mapping
    void checkDerivatives()
    {
        const Vector v = arbitraryParentVector(0.3);
        const auto childForce = toEigen(child->readForces());

        // applyJ
        const Vector Jv = applyJ(v);
        expectNear(Jv, centralDifference(v, [this]{ return toEigen(child->readPositions()); }), 1e-8);

        // applyJT is the transpose of applyJ
        const Vector JTf = applyJT();
        EXPECT_NEAR(Jv.dot(childForce), v.dot(JTf), 1e-12);

        // getJs
        const auto* Js = mapping->getJs();
        ASSERT_NE(Js, nullptr);
        ASSERT_EQ(Js->size(), 2);
        Matrix J(3 * NbPoints, ParentSize);
        J << toDense((*Js)[0]), toDense((*Js)[1]);
        expectNear(J * v, Jv, 1e-12);
        expectNear(J.transpose() * childForce, JTf, 1e-12);

        // applyJT on constraints
        checkConstraints(J);

        // computeAccFromMapping: J a + dJ v
        const Vector a = arbitraryParentVector(1.1);
        const Vector dJv = centralDifference(v, [this, &v]{ return applyJ(v); });
        write(local->write(core::vec_id::write_access::dx)->beginEdit()[0], rigid->write(core::vec_id::write_access::dx)->beginEdit()[0], a);
        local->write(core::vec_id::write_access::dx)->endEdit();
        rigid->write(core::vec_id::write_access::dx)->endEdit();
        setVelocity(v);
        child->vRealloc(&mparams, core::vec_id::write_access::dx);
        static_cast<core::BaseMapping*>(mapping.get())->computeAccFromMapping(&mparams,
            core::vec_id::write_access::dx, core::vec_id::read_access::velocity, core::vec_id::read_access::dx);
        expectNear(toEigen(child->readDx()), J * a + dJv, 1e-7);

        // exact geometric stiffness
        setGeometricStiffness("Exact");
        const Matrix exactK = buildK();
        expectNear(exactK * v, centralDifference(v, [this]{ return applyJT(); }), 1e-7);
        checkGeometricStiffnessConsistency(exactK, v);

        // stabilized geometric stiffness: sum of the projections of the contribution of each point
        setGeometricStiffness("Stabilized");
        const Matrix stabilizedK = buildK();
        checkGeometricStiffnessConsistency(stabilizedK, v);

        const auto f = child->readForces().ref();
        Matrix expectedK = Matrix::Zero(ParentSize, ParentSize);
        for (sofa::Size i = 0; i < NbPoints; ++i)
        {
            child->writeForces().wref().assign(NbPoints, Vec3());
            child->writeForces()[i] = f[i];
            setGeometricStiffness("Exact");
            const Matrix pointK = buildK();
            const Eigen::SelfAdjointEigenSolver<Matrix> solver(0.5 * (pointK + pointK.transpose()));
            expectedK += solver.eigenvectors() * solver.eigenvalues().cwiseMin(0.).asDiagonal() * solver.eigenvectors().transpose();
        }
        child->writeForces().wref() = f;
        EXPECT_LT((stabilizedK - expectedK).lpNorm<Eigen::Infinity>(), 1e-10);

        setGeometricStiffness("None");
        EXPECT_EQ(buildK().norm(), 0.);
        EXPECT_EQ(applyDJT(v).norm(), 0.);
    }

    void checkGeometricStiffnessConsistency(const Matrix& K, const Vector& v)
    {
        EXPECT_GT(K.norm(), 0.1);
        expectNear(applyDJT(v), K * v, 1e-12);
        expectNear(applyDJT(v, -0.5), -0.5 * K * v, 1e-12);

        mapping->updateK(&mparams, core::vec_id::read_access::force);
        ASSERT_NE(mapping->getK(), nullptr);
        EXPECT_LT((toDense(mapping->getK()) - K).norm(), 1e-12);
    }

    void checkConstraints(const Matrix& J) const
    {
        Matrix childC = Matrix::Zero(2, 3 * NbPoints);
        core::objectmodel::Data<Vec3Types::MatrixDeriv> childData, localData;
        core::objectmodel::Data<Rigid3Types::MatrixDeriv> rigidData;
        {
            auto& c = *childData.beginEdit();
            for (sofa::Size row = 0; row < 2; ++row)
            {
                auto line = c.writeLine(row);
                for (sofa::Size i = row; i < NbPoints; ++i)
                {
                    const Vec3 value(1. + i, row - 2., 0.5 * i);
                    line.addCol(i, value);
                    for (sofa::Size j = 0; j < 3; ++j) childC(row, 3 * i + j) = value[j];
                }
            }
            c.compress();
            childData.endEdit();
        }

        mapping->applyJT(core::constraintparams::defaultInstance(), {&localData}, {&rigidData}, {&childData});

        Matrix parentC = Matrix::Zero(2, ParentSize);
        const auto toDenseConstraint = [&parentC](const auto& matrix, const sofa::Size offset, const sofa::Size blockSize)
        {
            for (auto row = matrix.begin(); row != matrix.end(); ++row)
                for (auto col = row.begin(); col != row.end(); ++col)
                    for (sofa::Size j = 0; j < blockSize; ++j)
                        parentC(row.index(), offset + blockSize * col.index() + j) += col.val()[j];
        };
        localData.beginEdit()->compress();
        rigidData.beginEdit()->compress();
        toDenseConstraint(localData.getValue(), 0, 3);
        toDenseConstraint(rigidData.getValue(), LocalSize, 6);

        EXPECT_LT((parentC - childC * J).norm(), 1e-12);
    }

    ~DeformableOnRigidFrameMappingTest() override
    {
        if (root)
        {
            simulation::node::unload(root);
        }
    }
};

TEST_F(DeformableOnRigidFrameMappingTest, isNotLinear)
{
    createScene();
    EXPECT_FALSE(mapping->isLinear());
}

TEST_F(DeformableOnRigidFrameMappingTest, deprecatedGlobalToLocalCoords)
{
    createScene();
    core::objectmodel::BaseObjectDescription description;
    description.setAttribute("globalToLocalCoords", "0");
    {
        EXPECT_MSG_NOEMIT(Error);
        EXPECT_MSG_EMIT(Deprecated);
        mapping->parse(&description);
    }
    // SofaPython3 throws an exception if an attribute has not been accessed
    EXPECT_TRUE(description.getAttributeMap().at("globalToLocalCoords").isAccessed());
}

TEST_F(DeformableOnRigidFrameMappingTest, index)
{
    createScene();
    mapping->d_index.setValue(1);
    init();
    checkPositions({1, 1, 1, 1, 1, 1});
    checkDerivatives();
}

TEST_F(DeformableOnRigidFrameMappingTest, indexFromEnd)
{
    createScene();
    mapping->d_index.setValue(0);
    mapping->d_indexFromEnd.setValue(true);
    init();
    checkPositions({2, 2, 2, 2, 2, 2});
    checkDerivatives();
}

TEST_F(DeformableOnRigidFrameMappingTest, uniformRepartition)
{
    createScene();
    mapping->setRepartition(2);
    init();
    checkPositions({0, 0, 1, 1, 2, 2});
    checkDerivatives();
}

TEST_F(DeformableOnRigidFrameMappingTest, repartition)
{
    createScene();
    mapping->setRepartition(type::vector<unsigned int>{1, 3, 2});
    init();
    checkPositions({0, 1, 1, 1, 2, 2});
    checkDerivatives();
}

TEST_F(DeformableOnRigidFrameMappingTest, forceCollinearToPoint)
{
    createScene();
    init();
    // forces in both directions along the vector from the center of the frame to the point
    const auto center = rigid->readPositions()[0].getCenter();
    {
        const auto p = child->readPositions();
        auto f = child->writeForces();
        for (sofa::Size i = 0; i < NbPoints; ++i)
        {
            f[i] = (p[i] - center) * (i % 2 ? 1. : -1.);
        }
    }
    checkDerivatives();
}

TEST_F(DeformableOnRigidFrameMappingTest, invalidRepartition)
{
    createScene();
    mapping->setRepartition(type::vector<unsigned int>{1, 3, 3});
    {
        EXPECT_MSG_EMIT(Error);
        init();
    }
    applyJ(arbitraryParentVector(0.));
}

TEST_F(DeformableOnRigidFrameMappingTest, invalidIndex)
{
    createScene();
    mapping->d_index.setValue(NbRigids);
    EXPECT_MSG_EMIT(Error);
    init();
}

TEST_F(DeformableOnRigidFrameMappingTest, exactGeometricStiffnessWithSymmetricSolver)
{
    createScene();
    init();
    mparams.setSupportOnlySymmetricMatrix(true);
    {
        EXPECT_MSG_NOEMIT(Error);
        buildK(); // the default is symmetric
    }
    setGeometricStiffness("Exact");
    {
        // the solver is known only when the matrix is assembled
        EXPECT_MSG_NOEMIT(Error);
        applyDJT(arbitraryParentVector(0.3));
    }
    EXPECT_MSG_EMIT(Error);
    buildK();
}

TEST_F(DeformableOnRigidFrameMappingTest, identityWithoutRigid)
{
    EXPECT_MSG_NOEMIT(Error);
    createScene(false);
    init();

    const Vector v = arbitraryParentVector(0.3);
    expectNear(toEigen(child->readPositions()), toEigen(local->readPositions()), 1e-15);
    expectNear(applyJ(v), v.head(LocalSize), 1e-15);
    expectNear(applyJT().head(LocalSize), toEigen(child->readForces()), 1e-15);

    // forces are accumulated
    static_cast<core::BaseMapping*>(mapping.get())->applyJT(&mparams, core::vec_id::write_access::force, core::vec_id::read_access::force);
    expectNear(parentForce().head(LocalSize), 2 * toEigen(child->readForces()), 1e-15);
}

} // namespace sofa
