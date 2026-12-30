cmake_minimum_required(VERSION 3.22)

project(Sofa.Component.SolidMechanics.FEM.Elastic_test)

set(SOURCE_FILES
    BaseTetrahedronFEMForceField_test.h
    BeamFEMForceField_test.cpp
    CorotationalFEMForceField_test.cpp
    ElasticForceFieldsStiffness_test.cpp
    FastTetrahedralCorotationalForceField_test.cpp
    FEMSourceTermIntegrator_test.cpp
    HexahedralFEMForceField_test.cpp
    HexahedronFEMForceField_test.cpp
    LinearSmallStrainFEMForceField_test.cpp
    RotationMethods_test.cpp
    StrainDisplacement_test.cpp
    TetrahedralCorotationalFEMForceField_test.cpp
    TetrahedronFEMForceField_stepTest.cpp
    TetrahedronFEMForceField_test.cpp
    TriangleFEMForceField_stepTest.cpp
    TriangleFEMForceField_test.cpp
    TriangularFEMForceField_test.cpp
)

add_executable(${PROJECT_NAME} ${SOURCE_FILES})
add_definitions("-DSOFA_COMPONENT_SOLIDMECHANICS_FEM_ELASTIC_TEST_SCENES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/scenes\"")
target_link_libraries(${PROJECT_NAME} Sofa.Testing Sofa.Component.SolidMechanics.Testing)
target_link_libraries(${PROJECT_NAME} Sofa.Component.SolidMechanics.FEM.Elastic Sofa.Component.StateContainer Sofa.Component.Topology.Container.Dynamic)

add_test(NAME ${PROJECT_NAME} COMMAND ${PROJECT_NAME})
