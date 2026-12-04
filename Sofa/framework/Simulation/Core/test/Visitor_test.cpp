#include <gtest/gtest.h>
#include <sofa/core/behavior/BaseForceField.h>
#include <sofa/core/behavior/BaseInteractionForceField.h>
#include <sofa/core/behavior/BaseMass.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/MechanicalVisitor.h>
#include <sofa/simulation/Node.h>

namespace sofa
{

namespace
{
/**
 * A visitor counting the number of force fields, mappings and masses visited.
 * This visitor considers interaction force fields as BaseForceField, so they are counted as force
 * fields.
 */
class TestVisitorWithoutInteractionForceField : public simulation::MechanicalVisitor
{
public:
    using simulation::MechanicalVisitor::MechanicalVisitor;

    Result fwdMechanicalMapping(simulation::Node* /*node*/, sofa::core::BaseMapping* map) override
    {
        SOFA_UNUSED(map);
        ++m_mappingCount;
        return Result::RESULT_CONTINUE;
    }

    Result fwdForceField(simulation::Node*, sofa::core::behavior::BaseForceField*) override
    {
        ++m_forceFieldCount;
        return Result::RESULT_CONTINUE;
    }

    Result fwdMass(simulation::Node*, sofa::core::behavior::BaseMass*) override
    {
        ++m_massCount;
        return Result::RESULT_CONTINUE;
    }

    std::size_t m_forceFieldCount {};
    std::size_t m_interactionForceFieldCount {};
    std::size_t m_massCount {};
    std::size_t m_mappingCount {};
};

/**
 * A visitor counting the number of force fields, interaction force fields, mappings and masses visited.
 * This visitor considers interaction force fields as BaseInteractionForceField, so they are counted
 * as interaction force fields, not force fields.
 */
class TestVisitorWithInteractionForceField : public simulation::MechanicalVisitor
{
public:
    using simulation::MechanicalVisitor::MechanicalVisitor;

    Result fwdMechanicalMapping(simulation::Node*, sofa::core::BaseMapping* map) override
    {
        SOFA_UNUSED(map);
        ++m_mappingCount;
        return Result::RESULT_CONTINUE;
    }

    Result fwdForceField(simulation::Node*, sofa::core::behavior::BaseForceField*) override
    {
        ++m_forceFieldCount;
        return Result::RESULT_CONTINUE;
    }

    Result fwdInteractionForceField(simulation::Node*, sofa::core::behavior::BaseInteractionForceField*) override
    {
        ++m_interactionForceFieldCount;
        return Result::RESULT_CONTINUE;
    }

    Result fwdMass(simulation::Node*, sofa::core::behavior::BaseMass*) override
    {
        ++m_massCount;
        return Result::RESULT_CONTINUE;
    }

    std::size_t m_forceFieldCount {};
    std::size_t m_interactionForceFieldCount {};
    std::size_t m_massCount {};
    std::size_t m_mappingCount {};
};

class TestForceField : public core::behavior::BaseForceField
{
public:
    void addForce(const core::MechanicalParams* mparams, core::MultiVecDerivId fId, core::ConstMultiVecCoordId xId, core::ConstMultiVecDerivId vId) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(fId);
    }
    void addDForce(const core::MechanicalParams* mparams, core::MultiVecDerivId dfId,
                   core::ConstMultiVecDerivId dxId, core::ConstMultiVecCoordId xId,
                   core::ConstMultiVecDerivId vId) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(dfId);
        SOFA_UNUSED(dxId);
        SOFA_UNUSED(xId);
        SOFA_UNUSED(vId);
    }
    SReal getPotentialEnergy(const core::MechanicalParams* mparams, core::ConstMultiVecCoordId dxId) const override
    {
        SOFA_UNUSED(mparams);
        return {};
    }
    void addKToMatrix(const core::MechanicalParams* mparams, const sofa::core::behavior::MultiMatrixAccessor* matrix) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(matrix);
    }
};

class TestMass : public core::behavior::BaseMass
{
public:
    void addMDx(const core::MechanicalParams* mparams, core::MultiVecDerivId fid, SReal factor) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(fid);
        SOFA_UNUSED(factor);
    }
    void solveLinearSystem(const core::MechanicalParams* mparams, core::MultiVecDerivId xId, core::ConstMultiVecDerivId bId) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(xId);
        SOFA_UNUSED(bId);
    }
    void addGravityToV(const core::MechanicalParams* mparams, core::MultiVecDerivId vid) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(vid);
    }
    SReal getKineticEnergy(const core::MechanicalParams* mparams) const override
    {
        SOFA_UNUSED(mparams);
        return {};
    }
    SReal getPotentialEnergy(const core::MechanicalParams* mparams, core::ConstMultiVecCoordId x) const override
    {
        SOFA_UNUSED(mparams);
        return {};
    }
    type::Vec6 getMomentum(const core::MechanicalParams* mparams) const override
    {
        SOFA_UNUSED(mparams);
        return {};
    }
    void addMToMatrix(const core::MechanicalParams* mparams, const sofa::core::behavior::MultiMatrixAccessor* matrix) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(matrix);
    }
    void initGnuplot(const std::string path) override
    {
        SOFA_UNUSED(path);
    }
    void exportGnuplot(const core::MechanicalParams* mparams, SReal time) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(time);
    }
    SReal getElementMass(sofa::Index index) const override
    {
        SOFA_UNUSED(index);
        return {};
    }
    void getElementMass(sofa::Index index, linearalgebra::BaseMatrix* m) const override
    {
        SOFA_UNUSED(index);
        SOFA_UNUSED(m);
    }
    bool isDiagonal() const override { return {}; }
};

class TestInteractionForceField : public core::behavior::BaseInteractionForceField
{
public:
    void addForce(const core::MechanicalParams* mparams, core::MultiVecDerivId fId, core::ConstMultiVecCoordId xId, core::ConstMultiVecDerivId vId) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(fId);
    }
    void addDForce(const core::MechanicalParams* mparams, core::MultiVecDerivId dfId,
                   core::ConstMultiVecDerivId dxId, core::ConstMultiVecCoordId xId,
                   core::ConstMultiVecDerivId vId) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(dfId);
        SOFA_UNUSED(dxId);
        SOFA_UNUSED(xId);
        SOFA_UNUSED(vId);
    }
    SReal getPotentialEnergy(const core::MechanicalParams* mparams, core::ConstMultiVecCoordId) const override
    {
        SOFA_UNUSED(mparams);
        return {};
    }
};

class TestMapping : public core::BaseMapping
{
public:
    void apply(const core::MechanicalParams* mparams, core::MultiVecCoordId outPos, core::ConstMultiVecCoordId inPos) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(outPos);
        SOFA_UNUSED(inPos);
    }
    void applyJacobianVectorProduct(
        const core::MechanicalParams* mparams,
        core::MultiVecDerivId tangentOutId,
        core::ConstMultiVecDerivId tangentInId,
        core::ConstMultiVecCoordId positionInId) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(tangentOutId);
        SOFA_UNUSED(tangentInId);
        SOFA_UNUSED(positionInId);
    }
    type::vector<core::BaseState*> getFrom() override { return {} ;}
    type::vector<core::BaseState*> getTo() override { return {} ;}
    void applyJT(const core::MechanicalParams* mparams, core::MultiVecDerivId inForce, core::ConstMultiVecDerivId outForce) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(inForce);
        SOFA_UNUSED(outForce);
    }
    void applyDJT(const core::MechanicalParams* mparams, core::MultiVecDerivId inForce, core::ConstMultiVecDerivId outForce) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(inForce);
        SOFA_UNUSED(outForce);
    }
    void applyJT(const core::ConstraintParams* mparams, core::MultiMatrixDerivId inConst, core::ConstMultiMatrixDerivId outConst) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(inConst);
        SOFA_UNUSED(outConst);
    }
    void computeAccFromMapping(const core::MechanicalParams* mparams, core::MultiVecDerivId outAcc, core::ConstMultiVecDerivId inVel, core::ConstMultiVecDerivId inAcc) override
    {
        SOFA_UNUSED(mparams);
        SOFA_UNUSED(outAcc);
        SOFA_UNUSED(inVel);
        SOFA_UNUSED(inAcc);
    }
    type::vector<core::behavior::BaseMechanicalState*> getMechFrom() override { return {} ;}
    type::vector<core::behavior::BaseMechanicalState*> getMechTo() override { return {} ;}
    void disable() override {}
};

sofa::simulation::Node::SPtr makeSceneGraph()
{
    const sofa::simulation::Node::SPtr root = sofa::simpleapi::createRootNode(sofa::simulation::MainSimulation::getSimulation(), "root");

    const auto ff_0 = sofa::core::objectmodel::New<TestForceField>();
    root->addObject(ff_0);

    const auto mass_0 = sofa::core::objectmodel::New<TestMass>();
    root->addObject(mass_0);

    const auto iff_0 = sofa::core::objectmodel::New<TestInteractionForceField>();
    root->addObject(iff_0);

    const auto mapping_0 = sofa::core::objectmodel::New<TestMapping>();
    root->addObject(mapping_0);

    auto child_0 = root->createChild("child_0");

    // mapping_0 is in two different nodes
    child_0->addObject(mapping_0);

    auto child_1 = root->createChild("child_1");

    auto child_2 = child_1->createChild("child_2");
    // diamond graph
    child_0->addChild(child_2);

    // the two components are in a Node with two parents. We need to check that they are visited
    // only once
    const auto mass_1 = sofa::core::objectmodel::New<TestMass>();
    child_2->addObject(mass_1);

    const auto iff_1 = sofa::core::objectmodel::New<TestInteractionForceField>();
    child_2->addObject(iff_1);

    return root;
}

}

TEST(Visitor, ComplexGraph_visitorWithoutInteractionForceField)
{
    const auto root = makeSceneGraph();

    TestVisitorWithoutInteractionForceField visitor(
        sofa::core::MechanicalParams::defaultInstance());

    static constexpr bool precomputedOrder = false;
    root->executeVisitor(&visitor, precomputedOrder);

    // the visitor considers the interaction force field as a BaseForceField
    EXPECT_EQ(visitor.m_forceFieldCount, 3);
    EXPECT_EQ(visitor.m_interactionForceFieldCount, 0);
    EXPECT_EQ(visitor.m_massCount, 2);
    EXPECT_EQ(visitor.m_mappingCount, 1);
}

TEST(Visitor, ComplexGraph_visitorWithInteractionForceField)
{
    const auto root = makeSceneGraph();

    TestVisitorWithInteractionForceField visitor(sofa::core::MechanicalParams::defaultInstance());

    static constexpr bool precomputedOrder = false;
    root->executeVisitor(&visitor, precomputedOrder);

    EXPECT_EQ(visitor.m_forceFieldCount, 1);
    EXPECT_EQ(visitor.m_interactionForceFieldCount, 2);
    EXPECT_EQ(visitor.m_massCount, 2);
    EXPECT_EQ(visitor.m_mappingCount, 1);
}

}
