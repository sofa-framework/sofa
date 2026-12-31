cmake_minimum_required(VERSION 3.22)

project(Sofa.Component.LinearSystem_test)

set(SOURCE_FILES
    MappedMatrixType_test.cpp
    MatrixLinearSystem_test.cpp
    MatrixProjectionMethod_test.cpp
)

add_executable(${PROJECT_NAME} ${SOURCE_FILES})
# dependencies are managed directly in the target_link_libraries pass
target_link_libraries(${PROJECT_NAME} Sofa.Testing
    Sofa.Component.LinearSystem
    Sofa.Component.IntegrationScheme.Backward
    Sofa.Component.LinearSolver.Direct
    Sofa.Component.StateContainer
    Sofa.Component.Mapping.Linear
    Sofa.Component.Mapping.NonLinear
    Sofa.Component.Mass
    Sofa.Component.SolidMechanics.Spring
    Sofa.Component.Topology.Container.Constant
    Sofa.Simulation.Graph
)
