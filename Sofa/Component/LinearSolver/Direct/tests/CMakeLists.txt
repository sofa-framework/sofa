cmake_minimum_required(VERSION 3.22)

project(Sofa.Component.LinearSolver.Direct_test)

set(SOURCE_FILES
    AsyncSparseLDLSolver_test.cpp
    ComplianceMatrix_test.cpp
    EigenDirectSparseSolver_test.cpp
    SparseLDLSolver_test.cpp
)

add_executable(${PROJECT_NAME} ${SOURCE_FILES})
# dependencies are managed directly in the target_link_libraries pass
target_link_libraries(${PROJECT_NAME} Sofa.Testing
    Sofa.Component.LinearSolver.Direct
    Sofa.Component.StateContainer
)
