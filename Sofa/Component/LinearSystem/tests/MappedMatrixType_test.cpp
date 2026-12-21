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
#include <sofa/component/linearsystem/MatrixProjectionMethod.inl>
#include <sofa/component/linearsystem/MatrixLinearSystem.h>
#include <sofa/Modules.h>
#include <sofa/core/Mapping.inl>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/ObjectFactory.h>
#include <sofa/core/behavior/BaseForceField.h>
#include <sofa/core/behavior/BaseMatrixLinearSystem.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/testing/BaseTest.h>
#include <sofa/testing/ScopedPlugin.h>
#include <sofa/testing/TestMessageHandler.h>

#include <cmath>
#include <map>

namespace
{

using sofa::linearalgebra::BaseMatrix;
using sofa::linearalgebra::FullMatrix;
using sofa::simulation::Node;
using ReferenceMatrix = FullMatrix<SReal>;

/// A matrix deriving from BaseMatrix, unknown from SOFA: it relies on the default MappedMatrixTraits
class MapMatrix : public BaseMatrix
{
public:
    using Real = SReal;

    void resize(Index nbRow, Index nbCol) override { m_size = {nbRow, nbCol}; m_values.clear(); }
    void clear() override { m_values.clear(); }
    [[nodiscard]] Index rowSize() const override { return m_size.first; }
    [[nodiscard]] Index colSize() const override { return m_size.second; }
    [[nodiscard]] SReal element(Index i, Index j) const override
    {
        const auto it = m_values.find({i, j});
        return it != m_values.end() ? it->second : 0_sreal;
    }
    void set(Index i, Index j, double v) override { m_values[{i, j}] = v; }
    using BaseMatrix::add;
    void add(Index i, Index j, double v) override { m_values[{i, j}] += v; }

    static std::string Name() { return "MapMatrix"; }

private:
    std::pair<Index, Index> m_size {};
    std::map<std::pair<Index, Index>, SReal> m_values;
};

/// A type which does not derive from BaseMatrix: it requires its own MappedMatrixTraits
struct Triplets
{
    struct Entry { sofa::SignedIndex row, col; SReal value; };
    std::vector<Entry> entries;

    static std::string Name() { return "Triplets"; }
};

/// Adapter so that Triplets can receive the contributions of the components
class TripletsAdapter : public BaseMatrix
{
public:
    void resize(Index nbRow, Index nbCol) override { m_size = {nbRow, nbCol}; triplets.entries.clear(); }
    void clear() override { triplets.entries.clear(); }
    [[nodiscard]] Index rowSize() const override { return m_size.first; }
    [[nodiscard]] Index colSize() const override { return m_size.second; }
    [[nodiscard]] SReal element(Index, Index) const override { throw std::logic_error("not supported"); }
    void set(Index, Index, double) override { throw std::logic_error("not supported"); }
    using BaseMatrix::add;
    void add(Index i, Index j, double v) override { triplets.entries.push_back({i, j, static_cast<SReal>(v)}); }

    Triplets triplets;

private:
    std::pair<Index, Index> m_size {};
};

}

namespace sofa::component::linearsystem
{

template<>
struct MappedMatrixTraits<Triplets>
{
    using Real = SReal;
    using Storage = TripletsAdapter;
    using JacobianMatrix = linearalgebra::CompressedRowSparseMatrix<Real>;
    static constexpr sofa::Size BlockSize = 1;

    static void resetValues(Storage& matrix) { matrix.clear(); }
    static void finalize(Storage&) {}
    static bool isStructurallyEmpty(const Storage& matrix) { return matrix.triplets.entries.empty(); }

    template<class Visitor>
    static void visitRows(const Storage& matrix, const Visitor& visitor)
    {
        for (const auto& entry : matrix.triplets.entries) visitor(entry.row);
    }

    template<class Visitor>
    static void visitColumns(const Storage& matrix, const Visitor& visitor)
    {
        for (const auto& entry : matrix.triplets.entries) visitor(entry.col);
    }

    static void addProjection(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        linearalgebra::BaseMatrix& globalMatrix, const type::Vec2u& position)
    {
        const auto visitJacobianRow = [](const JacobianMatrix* J, const auto row, const auto& visitor)
        {
            if (!J)
            {
                visitor(row, 1_sreal);
                return;
            }
            for (auto e = J->rowBegin[row]; e < J->rowBegin[row + 1]; ++e)
            {
                visitor(J->colsIndex[e], J->colsValue[e]);
            }
        };

        for (const auto& entry : K.triplets.entries)
        {
            visitJacobianRow(J0, entry.row, [&](const auto row, const SReal w0)
            {
                visitJacobianRow(J1, entry.col, [&](const auto col, const SReal w1)
                {
                    globalMatrix.add(row + position[0], col + position[1], w0 * entry.value * w1);
                });
            });
        }
    }
};

}

namespace
{

using namespace sofa;
using simpleapi::createChild;
using simpleapi::createObject;

/// Declare how the type of the mapped matrices is chosen
struct MatrixChoice
{
    std::string mappedMatrixTemplate; ///< Data of the linear system
    /// To add projection methods in the scene for each pair of mechanical states
    std::function<core::behavior::StateAccessor::SPtr(core::behavior::BaseMechanicalState*, core::behavior::BaseMechanicalState*)> createProjectionMethod {};
};

template<class TMatrix>
MatrixChoice explicitProjectionMethod()
{
    using Method = component::linearsystem::MatrixProjectionMethod<TMatrix>;
    return { "", [](auto* a, auto* b)
    {
        const auto method = core::objectmodel::New<Method>();
        method->setPairStates({a, b});
        return core::behavior::StateAccessor::SPtr(method);
    }};
}

/**
 * Two rigid bodies, each one carrying points. The scene contains:
 * - contributions on a single mapped state (body0/points)
 * - contributions on a pair of mapped states (body0/points, body1/points)
 * - contributions on a pair where only one state is mapped (body1/points, particles)
 * - points mapped by two consecutive mappings (body1/points/copy)
 * - a mass on points linearly mapped from the particles: it is precomputed
 *
 * The Jacobian of RigidMapping is not symmetric: the products detect a missing transposition.
 */
void createScene(const Node::SPtr& root)
{
    static const std::string points = "0.5 0.1 0.2  -0.3 0.4 0.1  0.2 -0.6 0.7  0.1 0.2 -0.9";

    for (const std::string id : {"0", "1"})
    {
        const auto body = createChild(root, "body" + id);
        createObject(body, "MechanicalObject", {{"name", "dofs"}, {"template", "Rigid3"},
            {"position", id == "0" ? "0 0 0 0 0 0 1" : "3 1 0 0.18257419 0.36514837 0.54772256 0.73029674"}});
        const auto mapped = createChild(body, "points");
        createObject(mapped, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"}, {"position", points}});
        createObject(mapped, "RigidMapping", {});
    }

    const auto copy = createChild(root->getChild("body1")->getChild("points"), "copy");
    createObject(copy, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"}, {"position", points}});
    createObject(copy, "IdentityMapping", {});

    const auto particles = createChild(root, "particles");
    createObject(particles, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"},
        {"position", "5 1 0  5 2 1  6 0 1"}});
    const auto mappedParticles = createChild(particles, "mapped");
    createObject(mappedParticles, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"},
        {"position", "5 1 0  5 2 1  6 0 1"}});
    createObject(mappedParticles, "IdentityMapping", {});
    createObject(mappedParticles, "UniformMass", {{"totalMass", "3"}});

    const auto addSpring = [&root](const std::string& a, const std::string& b, const std::string& springs)
    {
        static int id = 0;
        createObject(root, "SpringForceField", {{"name", "spring" + std::to_string(id++)},
            {"object1", "@/" + a + "/dofs"}, {"object2", "@/" + b + "/dofs"}, {"spring", springs}});
    };
    addSpring("body0/points", "body0/points", "0 1 100 0 0.5  1 2 50 0 0.3  0 3 20 0 0.1");
    addSpring("body0/points", "body1/points", "0 0 80 0 1  2 3 70 0 1");
    addSpring("body1/points", "particles", "1 0 60 0 1  2 2 40 0 1");
    addSpring("body0/points", "body1/points/copy", "3 1 30 0 1  0 2 10 0 1");
}

/// Linear mapping such that each mapped DoF depends on all the parent DoFs, as in model order
/// reduction. The Jacobian matrix is full.
class ModesMapping : public sofa::core::Mapping<sofa::defaulttype::Vec1Types, sofa::defaulttype::Vec3Types>
{
public:
    SOFA_CLASS(ModesMapping, SOFA_TEMPLATE2(sofa::core::Mapping, sofa::defaulttype::Vec1Types, sofa::defaulttype::Vec3Types));
    using In = sofa::defaulttype::Vec1Types;
    using Out = sofa::defaulttype::Vec3Types;

    static SReal mode(const std::size_t row, const std::size_t i)
    {
        return std::cos(0.37 * static_cast<SReal>(row + 1) * static_cast<SReal>(i + 1));
    }

    void apply(const sofa::core::MechanicalParams*, sofa::Data<Out::VecCoord>& dOut, const sofa::Data<In::VecCoord>& dIn) override
    {
        const auto rest = this->toModel->readRestPositions();
        auto out = sofa::helper::getWriteAccessor(dOut);
        const auto in = sofa::helper::getReadAccessor(dIn);
        for (std::size_t n = 0; n < out.size(); ++n)
        {
            out[n] = rest[n];
            for (std::size_t i = 0; i < in.size(); ++i)
                for (std::size_t d = 0; d < 3; ++d)
                    out[n][d] += mode(3 * n + d, i) * in[i][0];
        }
    }
    void applyJ(const sofa::core::MechanicalParams*, sofa::Data<Out::VecDeriv>& dOut, const sofa::Data<In::VecDeriv>& dIn) override
    {
        auto out = sofa::helper::getWriteAccessor(dOut);
        const auto in = sofa::helper::getReadAccessor(dIn);
        for (std::size_t n = 0; n < out.size(); ++n)
        {
            out[n].clear();
            for (std::size_t i = 0; i < in.size(); ++i)
                for (std::size_t d = 0; d < 3; ++d)
                    out[n][d] += mode(3 * n + d, i) * in[i][0];
        }
    }
    void applyJT(const sofa::core::MechanicalParams*, sofa::Data<In::VecDeriv>& dOut, const sofa::Data<Out::VecDeriv>& dIn) override
    {
        auto out = sofa::helper::getWriteAccessor(dOut);
        const auto in = sofa::helper::getReadAccessor(dIn);
        for (std::size_t n = 0; n < in.size(); ++n)
            for (std::size_t i = 0; i < out.size(); ++i)
                for (std::size_t d = 0; d < 3; ++d)
                    out[i][0] += mode(3 * n + d, i) * in[n][d];
    }
    void applyJT(const sofa::core::ConstraintParams*, sofa::Data<In::MatrixDeriv>& dOut, const sofa::Data<Out::MatrixDeriv>& dIn) override
    {
        auto out = sofa::helper::getWriteAccessor(dOut);
        const auto& in = dIn.getValue();
        const std::size_t nbModes = this->fromModel->getSize();
        for (auto rowIt = in.begin(); rowIt != in.end(); ++rowIt)
        {
            if (rowIt.begin() == rowIt.end()) continue;
            auto o = out->writeLine(rowIt.index());
            for (auto colIt = rowIt.begin(); colIt != rowIt.end(); ++colIt)
            {
                for (std::size_t i = 0; i < nbModes; ++i)
                {
                    In::Deriv value;
                    for (std::size_t d = 0; d < 3; ++d)
                        value[0] += mode(3 * colIt.index() + d, i) * colIt.val()[d];
                    o.addCol(i, value);
                }
            }
        }
    }
};

/**
 * Two sets of points, each one depending on a few modes. The scene contains:
 * - contributions on a single mapped state
 * - contributions on a pair of states with full Jacobians
 * - contributions on a pair of states where only one Jacobian is full
 * Some of the points do not have any contribution.
 */
void createSceneWithFullJacobians(const Node::SPtr& root)
{
    static const std::string points = "0 0 0  1 0 0  2 1 0  3 1 1  4 0 1";

    for (const std::string id : {"0", "1"})
    {
        const auto modes = createChild(root, "modes" + id);
        createObject(modes, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec1"},
            {"position", id == "0" ? "0 0 0 0" : "0 0"}});
        const auto mapped = createChild(modes, "points");
        createObject(mapped, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"}, {"position", points}});

        const auto mapping = core::objectmodel::New<ModesMapping>();
        mapping->setModels(
            dynamic_cast<core::State<defaulttype::Vec1Types>*>(modes->getMechanicalState()),
            dynamic_cast<core::State<defaulttype::Vec3Types>*>(mapped->getMechanicalState()));
        mapped->addObject(mapping);
    }
    const auto particles = createChild(root, "particles");
    createObject(particles, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"}, {"position", "5 1 0  5 2 1"}});

    const auto addSpring = [&root](const std::string& name, const std::string& a, const std::string& b, const std::string& springs)
    {
        createObject(root, "SpringForceField", {{"name", name},
            {"object1", "@/" + a + "/dofs"}, {"object2", "@/" + b + "/dofs"}, {"spring", springs}});
    };
    addSpring("internal", "modes0/points", "modes0/points", "0 1 100 0 0.5  1 3 50 0 0.3");
    addSpring("coupling", "modes0/points", "modes1/points", "0 4 80 0 1  3 2 70 0 1");
    addSpring("particles", "modes1/points", "particles", "4 0 60 0 1  2 1 40 0 1");
}

void loadPlugins()
{
    for (const std::string& plugin : std::initializer_list<std::string>{
        Sofa.Component.LinearSystem, Sofa.Component.Mapping.Linear, Sofa.Component.Mapping.NonLinear,
        Sofa.Component.Mass, Sofa.Component.SolidMechanics.Spring, Sofa.Component.StateContainer})
    {
        simpleapi::importPlugin(plugin);
    }
}

/// Assemble the matrix several times: some algorithms are different after the first assembly
std::vector<ReferenceMatrix> assemble(const std::function<void(const Node::SPtr&)>& create,
    const std::string& linearSystem, const std::string& globalMatrix, const MatrixChoice& choice)
{
    loadPlugins();

    const Node::SPtr root = simulation::getSimulation()->createNewGraph("root");
    const auto systemObject = createObject(root, linearSystem,
        {{"template", globalMatrix}, {"mappedMatrixTemplate", choice.mappedMatrixTemplate}});
    create(root);

    if (choice.createProjectionMethod)
    {
        sofa::type::vector<core::behavior::BaseMechanicalState*> mstates;
        root->getTreeObjects<core::behavior::BaseMechanicalState>(&mstates);
        for (auto* a : mstates)
        {
            for (auto* b : mstates)
            {
                root->addObject(choice.createProjectionMethod(a, b));
            }
        }
    }

    simulation::node::initRoot(root.get());

    auto mparams = *core::MechanicalParams::defaultInstance();
    mparams.setKFactor(-1_sreal);
    mparams.setMFactor(1_sreal);

    auto* system = dynamic_cast<core::behavior::BaseMatrixLinearSystem*>(systemObject.get());

    std::vector<ReferenceMatrix> results(3);
    for (auto& result : results)
    {
        sofa::type::vector<core::behavior::BaseForceField*> forceFields;
        root->getTreeObjects<core::behavior::BaseForceField>(&forceFields);
        for (auto* forceField : forceFields)
        {
            forceField->addForce(&mparams, core::vec_id::write_access::force);
        }

        system->buildSystemMatrix(&mparams);
        const auto* matrix = system->getSystemBaseMatrix();
        result.resize(matrix->rowSize(), matrix->colSize());
        for (BaseMatrix::Index i = 0; i < matrix->rowSize(); ++i)
        {
            for (BaseMatrix::Index j = 0; j < matrix->colSize(); ++j)
            {
                result.set(i, j, matrix->element(i, j));
            }
        }
    }
    simulation::node::unload(root);
    return results;
}

void expectSameMatrices(const std::vector<ReferenceMatrix>& expected, const std::vector<ReferenceMatrix>& actual)
{
    ASSERT_EQ(expected.size(), actual.size());
    for (std::size_t assembly = 0; assembly < expected.size(); ++assembly)
    {
        const auto& a = expected[assembly];
        const auto& b = actual[assembly];
        ASSERT_GT(a.rowSize(), 0);
        ASSERT_EQ(a.rowSize(), b.rowSize());
        ASSERT_EQ(a.colSize(), b.colSize());

        SReal norm = 0;
        for (BaseMatrix::Index i = 0; i < a.rowSize(); ++i)
        {
            for (BaseMatrix::Index j = 0; j < a.colSize(); ++j)
            {
                norm += std::abs(a.element(i, j));
                EXPECT_NEAR(a.element(i, j), b.element(i, j), 1e-10_sreal)
                    << "at (" << i << ", " << j << ") of assembly " << assembly;
            }
        }
        EXPECT_GT(norm, 0_sreal);
    }
}

struct MappedMatrixTypeParameters
{
    std::string name;
    MatrixChoice choice;
};

class MappedMatrixType : public ::testing::TestWithParam<MappedMatrixTypeParameters> {};

/// The type of the mapped matrices must not have any influence on the global matrix
TEST_P(MappedMatrixType, sameGlobalMatrixAsScalarCRS)
{
    for (const std::string linearSystem : {"MatrixLinearSystem", "ConstantSparsityPatternSystem"})
    {
        for (const std::string globalMatrix : {"CompressedRowSparseMatrixd", "CompressedRowSparseMatrixMat3x3d"})
        {
            if (linearSystem == "ConstantSparsityPatternSystem" && globalMatrix != "CompressedRowSparseMatrixd")
            {
                continue; // it only exists for the scalar CRS format
            }
            SCOPED_TRACE(linearSystem + " " + globalMatrix);
            for (const auto& scene : {createScene, createSceneWithFullJacobians})
            {
                // Triplets does not provide visitEntries: the full Jacobians are not processed
                // by the dense product
                const auto expected = assemble(scene, "MatrixLinearSystem", "CompressedRowSparseMatrixd", explicitProjectionMethod<Triplets>());
                const auto actual = assemble(scene, linearSystem, globalMatrix, GetParam().choice);
                expectSameMatrices(expected, actual);
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(MatrixProjectionMethod, MappedMatrixType,
    ::testing::Values(
        MappedMatrixTypeParameters{"Default", {}},
        MappedMatrixTypeParameters{"ScalarCRS", {"CompressedRowSparseMatrixd"}},
        MappedMatrixTypeParameters{"BlockCRS", {"CompressedRowSparseMatrixMat3x3d"}},
        MappedMatrixTypeParameters{"FullMatrix", {"FullMatrix"}},
        MappedMatrixTypeParameters{"BlockCRSInScene", explicitProjectionMethod<linearalgebra::CompressedRowSparseMatrix<type::Mat<3, 3, SReal> > >()},
        MappedMatrixTypeParameters{"FullMatrixInScene", explicitProjectionMethod<FullMatrix<SReal> >()},
        MappedMatrixTypeParameters{"UnknownBaseMatrix", explicitProjectionMethod<MapMatrix>()},
        MappedMatrixTypeParameters{"NotABaseMatrix", explicitProjectionMethod<Triplets>()}),
    [](const auto& info) { return info.param.name; });

/// An unknown type is reported, and the default type is used
TEST(MappedMatrixTypeSelection, unknownTemplate)
{
    const auto expected = assemble(createScene, "MatrixLinearSystem", "CompressedRowSparseMatrixd", {});

    helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance());
    EXPECT_MSG_EMIT(Warning);
    const auto actual = assemble(createScene, "MatrixLinearSystem", "CompressedRowSparseMatrixd", {"NotAMatrix"});
    expectSameMatrices(expected, actual);
}

/// A parent with DoFs of size 1 is compatible with 3x3 blocks, but not a mapped state
void createSceneWithScalarStates(const Node::SPtr& root)
{
    const auto parent = createChild(root, "parent");
    createObject(parent, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec1"}, {"position", "0 1 2 3"}});
    const auto mapped = createChild(parent, "mapped");
    createObject(mapped, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec1"}, {"position", "0 1 2 3"}});
    createObject(mapped, "IdentityMapping", {{"template", "Vec1,Vec1"}});
    createObject(mapped, "RestShapeSpringsForceField", {{"stiffness", "10"}, {"points", "0 1 2 3"}});
}

/// The states whose DoFs are not compatible with the size of the blocks fall back to the default type
TEST(MappedMatrixTypeSelection, incompatibleBlockSizeFromLinearSystem)
{
    const auto expected = assemble(createSceneWithScalarStates, "MatrixLinearSystem", "CompressedRowSparseMatrixd", {});

    helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance());
    EXPECT_MSG_EMIT(Warning);
    const auto actual = assemble(createSceneWithScalarStates, "MatrixLinearSystem", "CompressedRowSparseMatrixd",
        {"CompressedRowSparseMatrixMat3x3d"});
    expectSameMatrices(expected, actual);
}

TEST(MappedMatrixTypeSelection, incompatibleBlockSizeFromScene)
{
    const auto expected = assemble(createSceneWithScalarStates, "MatrixLinearSystem", "CompressedRowSparseMatrixd", {});

    helper::logging::MessageDispatcher::addHandler(sofa::testing::MainGtestMessageHandler::getInstance());
    EXPECT_MSG_EMIT(Error);
    const auto actual = assemble(createSceneWithScalarStates, "MatrixLinearSystem", "CompressedRowSparseMatrixd",
        explicitProjectionMethod<linearalgebra::CompressedRowSparseMatrix<type::Mat<3, 3, SReal> > >());
    expectSameMatrices(expected, actual);
}

/// Provides its own product. It is similar to the projection methods dedicated to model order reduction.
class CustomProjectionMethod : public component::linearsystem::MatrixProjectionMethod<linearalgebra::CompressedRowSparseMatrix<SReal> >
{
public:
    using Matrix = linearalgebra::CompressedRowSparseMatrix<SReal>;
    SOFA_CLASS(CustomProjectionMethod, SOFA_TEMPLATE(component::linearsystem::MatrixProjectionMethod, Matrix));

    inline static int nbProjectionsWithFullJacobians = 0;

protected:
    void addProjection(Storage& K, const JacobianMatrix* J0, const JacobianMatrix* J1,
        BaseMatrix& globalMatrix, const type::Vec2u& positionInGlobalMatrix) override
    {
        nbProjectionsWithFullJacobians += J0 && J1
            && component::linearsystem::isMostlyDense(*J0) && component::linearsystem::isMostlyDense(*J1);
        Traits::addProjection(K, J0, J1, globalMatrix, positionInGlobalMatrix);
    }
};

TEST(MappedMatrixTypeFullJacobians, productCanBeOverridden)
{
    const auto expected = assemble(createSceneWithFullJacobians, "MatrixLinearSystem", "CompressedRowSparseMatrixd", {});

    CustomProjectionMethod::nbProjectionsWithFullJacobians = 0;
    const auto actual = assemble(createSceneWithFullJacobians, "MatrixLinearSystem", "CompressedRowSparseMatrixd",
        {"", [](auto* a, auto* b)
        {
            const auto method = core::objectmodel::New<CustomProjectionMethod>();
            method->setPairStates({a, b});
            return core::behavior::StateAccessor::SPtr(method);
        }});
    expectSameMatrices(expected, actual);
    EXPECT_GT(CustomProjectionMethod::nbProjectionsWithFullJacobians, 0);
}

template<class TMatrix>
void compareConstantJacobians()
{
    const auto expected = assemble(createSceneWithFullJacobians, "MatrixLinearSystem", "CompressedRowSparseMatrixd",
        explicitProjectionMethod<Triplets>());
    const auto actual = assemble(createSceneWithFullJacobians, "MatrixLinearSystem", "CompressedRowSparseMatrixd",
        {"", [](auto* a, auto* b)
        {
            const auto method = core::objectmodel::New<component::linearsystem::MatrixProjectionMethod<TMatrix>>();
            method->setPairStates({a, b});
            method->d_areJacobiansConstant.setValue(true);
            return core::behavior::StateAccessor::SPtr(method);
        }});
    expectSameMatrices(expected, actual);
}

TEST(MappedMatrixTypeFullJacobians, constantJacobians)
{
    compareConstantJacobians<linearalgebra::CompressedRowSparseMatrix<SReal> >();
    compareConstantJacobians<linearalgebra::CompressedRowSparseMatrix<type::Mat<3, 3, SReal> > >();
    compareConstantJacobians<FullMatrix<SReal> >();
}

/// The Jacobian is sparse during the first assembly, and mostly full after. The last parent DoF never has any influence.
class DensifyingMapping : public ModesMapping
{
public:
    SOFA_CLASS(DensifyingMapping, ModesMapping);
    using ModesMapping::applyJT;

    void applyJT(const core::ConstraintParams*, Data<In::MatrixDeriv>& dOut, const Data<Out::MatrixDeriv>& dIn) override
    {
        const bool isFirstAssembly = m_nbAssemblies++ == 0;
        const std::size_t nbInfluences = this->fromModel->getSize() - 1;

        auto out = sofa::helper::getWriteAccessor(dOut);
        const auto& in = dIn.getValue();
        for (auto rowIt = in.begin(); rowIt != in.end(); ++rowIt)
        {
            if (rowIt.begin() == rowIt.end()) continue;
            auto o = out->writeLine(rowIt.index());
            for (auto colIt = rowIt.begin(); colIt != rowIt.end(); ++colIt)
            {
                for (std::size_t i = 0; i < nbInfluences; ++i)
                {
                    if (isFirstAssembly && (i + colIt.index()) % 2 == 0) continue;
                    In::Deriv value;
                    for (std::size_t d = 0; d < 3; ++d)
                    {
                        value[0] += mode(3 * colIt.index() + d, i) * colIt.val()[d];
                    }
                    o.addCol(i, value);
                }
            }
        }
    }

private:
    int m_nbAssemblies = 0;
};

void createSceneWithDensifyingJacobian(const Node::SPtr& root)
{
    const auto parent = createChild(root, "parent");
    createObject(parent, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec1"}, {"position", "0 0 0 0 0"}});
    const auto mapped = createChild(parent, "mapped");
    createObject(mapped, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"}, {"position", "0 0 0  1 0 0  2 1 0  3 1 1"}});
    const auto mapping = core::objectmodel::New<DensifyingMapping>();
    mapping->setModels(
        dynamic_cast<core::State<defaulttype::Vec1Types>*>(parent->getMechanicalState()),
        dynamic_cast<core::State<defaulttype::Vec3Types>*>(mapped->getMechanicalState()));
    mapped->addObject(mapping);
    createObject(mapped, "SpringForceField", {{"spring", "0 1 100 0 0.5  1 2 50 0 0.3  2 3 70 0 0.2"}});

    // contributes directly to the global matrix, after the entries of the previous states
    const auto notMapped = createChild(root, "notMapped");
    createObject(notMapped, "MechanicalObject", {{"name", "dofs"}, {"template", "Vec3"}, {"position", "0 0 0  1 0 1"}});
    createObject(notMapped, "SpringForceField", {{"spring", "0 1 100 0 0.5"}});
}

/// The sparsity pattern must not change when the Jacobian becomes full
TEST(MappedMatrixTypeFullJacobians, densityChangesWithConstantSparsityPattern)
{
    const auto expected = assemble(createSceneWithDensifyingJacobian, "MatrixLinearSystem", "CompressedRowSparseMatrixd",
        explicitProjectionMethod<Triplets>());
    const auto actual = assemble(createSceneWithDensifyingJacobian, "ConstantSparsityPatternSystem", "CompressedRowSparseMatrixd", {});
    expectSameMatrices(expected, actual);
}

/// The structure of the matrix must be empty until it receives a contribution
template<class TMatrix>
void checkStructurallyEmpty()
{
    component::linearsystem::TypedMappedMatrix<TMatrix> matrix;
    for (const int size : {6, 9})
    {
        matrix.resize(size, size);
        matrix.finalize();
        EXPECT_TRUE(matrix.isStructurallyEmpty());

        matrix.getAssemblyTarget()->add(3, 3, type::Mat<3, 3, SReal>::Identity());
        matrix.finalize();
        EXPECT_FALSE(matrix.isStructurallyEmpty());
        EXPECT_EQ(matrix.getAssemblyTarget()->element(3, 3), 1_sreal);
        EXPECT_EQ(matrix.getAssemblyTarget()->element(0, 0), 0_sreal);
        EXPECT_EQ(matrix.getAssemblyTarget()->rowSize(), size);
        EXPECT_EQ(matrix.getAssemblyTarget()->colSize(), size);

        // the structure is preserved, not the values
        matrix.resetValues();
        EXPECT_FALSE(matrix.isStructurallyEmpty());
        EXPECT_EQ(matrix.getAssemblyTarget()->element(3, 3), 0_sreal);
    }
}

TEST(MappedMatrixTypeStructure, isEmptyWithoutContribution)
{
    checkStructurallyEmpty<linearalgebra::CompressedRowSparseMatrix<SReal> >();
    checkStructurallyEmpty<linearalgebra::CompressedRowSparseMatrix<type::Mat<3, 3, SReal> > >();
    checkStructurallyEmpty<FullMatrix<SReal> >();
}

}
