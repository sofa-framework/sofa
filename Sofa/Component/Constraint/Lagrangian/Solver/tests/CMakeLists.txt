cmake_minimum_required(VERSION 3.22)

project(Sofa.Component.Constraint.Lagrangian.Solver_test)

set(SOURCE_FILES
    NNCGConstraintSolver_test.cpp
)

add_executable(${PROJECT_NAME} ${SOURCE_FILES})
target_link_libraries(${PROJECT_NAME} Sofa.Testing)
target_link_libraries(${PROJECT_NAME} Sofa.Component.Constraint.Lagrangian.Solver Sofa.Component.Constraint.Lagrangian.Model)

add_test(NAME ${PROJECT_NAME} COMMAND ${PROJECT_NAME})
