cmake_minimum_required(VERSION 3.22)
project(SofaCHOLMOD LANGUAGES CXX)

find_package(Sofa.Config REQUIRED)

# CHOLMOD only supports double precision, so this plugin requires SOFA to be
# configured with SOFA_FLOATING_POINT_TYPE=double.
if(NOT "${SOFA_FLOATING_POINT_TYPE}" STREQUAL "double")
    message(FATAL_ERROR
        "SofaCHOLMOD requires SOFA_FLOATING_POINT_TYPE=double (CHOLMOD only "
        "supports double precision), but it is currently set to "
        "'${SOFA_FLOATING_POINT_TYPE}'. Set SOFA_FLOATING_POINT_TYPE=double or "
        "disable this plugin (PLUGIN_SOFACHOLMOD=OFF).")
endif()

sofa_find_package(Sofa.Simulation.Core REQUIRED)
sofa_find_package(Sofa.Component.LinearSolver.Direct REQUIRED)
sofa_find_package(Eigen3 REQUIRED)
sofa_find_package(CHOLMOD REQUIRED)

set(SOFACHOLMOD_SOURCE_DIR "src/${PROJECT_NAME}")

set(HEADER_FILES
    ${SOFACHOLMOD_SOURCE_DIR}/config.h.in
    ${SOFACHOLMOD_SOURCE_DIR}/init.h
    ${SOFACHOLMOD_SOURCE_DIR}/EigenCholmodSupernodalLLT.h
)

set(SOURCE_FILES
    ${SOFACHOLMOD_SOURCE_DIR}/init.cpp
    ${SOFACHOLMOD_SOURCE_DIR}/EigenCholmodSupernodalLLT.cpp
)

set(TARGET_NAME ${PROJECT_NAME})

add_library(${TARGET_NAME} SHARED ${HEADER_FILES} ${SOURCE_FILES})
target_link_libraries(${TARGET_NAME} PUBLIC Sofa.Config Sofa.Simulation.Core)
target_link_libraries(${TARGET_NAME} PUBLIC Sofa.Component.LinearSolver.Direct)
target_link_libraries(${PROJECT_NAME} PUBLIC ${CHOLMOD_LIBRARIES})
# Build-tree only: the installed package gets the include directories from the
# CHOLMOD imported target (see SofaCHOLMODConfig.cmake.in)
target_include_directories(${PROJECT_NAME} SYSTEM PUBLIC "$<BUILD_INTERFACE:${CHOLMOD_INCLUDE_DIRS}>")

# Needed to resolve the BLAS backend's runtime thread-count setter via dlsym
# (empty on Windows, where GetProcAddress from kernel32 is used instead).
target_link_libraries(${PROJECT_NAME} PRIVATE ${CMAKE_DL_LIBS})

if(SOFA_BUILD_RELEASE_PACKAGE OR CMAKE_SYSTEM_NAME STREQUAL Windows)
    # Ship CHOLMOD and the libraries it links (SuiteSparse_config, AMD, CAMD,
    # COLAMD, CCOLAMD, BLAS/LAPACK, OpenMP runtime...) along with the plugin:
    # the plugin is relocatable, so they end up in plugins/SofaCHOLMOD/lib
    # (plugins/SofaCHOLMOD/bin on Windows), where the plugin RPATH
    # ($ORIGIN/../lib, @loader_path/../lib) resolves them.
    # The run-time only dependencies of those libraries (Fortran/OpenMP
    # runtimes, symbolic link chains such as libblas.so.3 -> libopenblas.so.0)
    # are not described by any CMake target: on Linux and macOS they are
    # collected by tools/postinstall-fixup (ldd / otool), which also fixes the
    # RPATH and install names.
    sofa_install_libraries(RECURSIVE TARGETS ${CHOLMOD_LIBRARIES})

    if(WIN32)
        # No tool to list DLL dependencies in the post-install scripts:
        # pick up the usual BLAS/LAPACK backends and their Fortran/OpenMP
        # runtimes next to the CHOLMOD DLL (conda "Library/bin", vcpkg "bin").
        sofa_get_runtime_libraries(cholmod_targets cholmod_paths ${CHOLMOD_LIBRARIES})
        set(cholmod_runtime_dirs "")
        foreach(cholmod_target ${cholmod_targets})
            first_target_property(cholmod_location ${cholmod_target}
                IMPORTED_LOCATION IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_MINSIZEREL
                IMPORTED_LOCATION_RELWITHDEBINFO IMPORTED_LOCATION_DEBUG IMPORTED_LOCATION_NOCONFIG
                IMPORTED_IMPLIB IMPORTED_IMPLIB_RELEASE IMPORTED_IMPLIB_DEBUG)
            if(cholmod_location)
                list(APPEND cholmod_paths "${cholmod_location}")
            endif()
        endforeach()
        foreach(cholmod_path ${cholmod_paths})
            get_filename_component(cholmod_dir "${cholmod_path}" DIRECTORY)
            list(APPEND cholmod_runtime_dirs "${cholmod_dir}" "${cholmod_dir}/../bin")
        endforeach()
        list(REMOVE_DUPLICATES cholmod_runtime_dirs)
        set(blas_runtime_dlls "")
        foreach(cholmod_runtime_dir ${cholmod_runtime_dirs})
            file(GLOB dlls
                "${cholmod_runtime_dir}/libopenblas*.dll" "${cholmod_runtime_dir}/openblas*.dll"
                "${cholmod_runtime_dir}/libblas*.dll" "${cholmod_runtime_dir}/liblapack*.dll"
                "${cholmod_runtime_dir}/libcblas*.dll" "${cholmod_runtime_dir}/blas.dll"
                "${cholmod_runtime_dir}/lapack.dll"
                "${cholmod_runtime_dir}/libgfortran*.dll" "${cholmod_runtime_dir}/libquadmath*.dll"
                "${cholmod_runtime_dir}/libgcc_s*.dll" "${cholmod_runtime_dir}/libwinpthread*.dll"
                "${cholmod_runtime_dir}/libgomp*.dll" "${cholmod_runtime_dir}/libomp*.dll"
                "${cholmod_runtime_dir}/libiomp5md.dll" "${cholmod_runtime_dir}/flang*.dll"
            )
            list(APPEND blas_runtime_dlls ${dlls})
        endforeach()
        if(blas_runtime_dlls)
            list(REMOVE_DUPLICATES blas_runtime_dlls)
            message(STATUS "${PROJECT_NAME}: packaging BLAS/LAPACK runtime: ${blas_runtime_dlls}")
            sofa_install_libraries(PATHS ${blas_runtime_dlls})
        else()
            message(WARNING "${PROJECT_NAME}: no BLAS/LAPACK runtime DLL found next to CHOLMOD "
                "(looked in: ${cholmod_runtime_dirs}); the packaged plugin may not load.")
        endif()
    endif()
endif()

sofa_create_package_with_targets(
    PACKAGE_NAME ${PROJECT_NAME}
    PACKAGE_VERSION ${Sofa_VERSION}
    TARGETS ${PROJECT_NAME} AUTO_SET_TARGET_PROPERTIES
    INCLUDE_SOURCE_DIR "src"
    INCLUDE_INSTALL_DIR "${PROJECT_NAME}"
)

include(CMakeDependentOption)
cmake_dependent_option(SOFACHOLMOD_BUILD_TESTS "Compile the automatic tests" ON "SOFA_BUILD_TESTS OR NOT DEFINED SOFA_BUILD_TESTS" OFF)
if(SOFACHOLMOD_BUILD_TESTS)
    add_subdirectory(tests)
endif()
