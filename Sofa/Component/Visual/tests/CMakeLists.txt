cmake_minimum_required(VERSION 3.22)

project(Sofa.Component.Visual_test)

set(SOURCE_FILES 
    BaseCamera_test.cpp
    VisualModelImpl_test.cpp
)

add_executable(${PROJECT_NAME} ${SOURCE_FILES})
target_link_libraries(${PROJECT_NAME} Sofa.Testing Sofa.Component.Visual)

add_test(NAME ${PROJECT_NAME} COMMAND ${PROJECT_NAME})
