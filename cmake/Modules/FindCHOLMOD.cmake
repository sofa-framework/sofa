# Find the CHOLMOD library from SuiteSparse
#
# Behavior: first tries to find SuiteSparse CMake config files (SuiteSparse >= 7),
# then falls back to manual header/library search.
#
# Defines:
#   CHOLMOD_FOUND : True if CHOLMOD is found
#   CHOLMOD_INCLUDE_DIRS : CHOLMOD include directories
#   CHOLMOD_LIBRARIES : CHOLMOD libraries to link against. This is always an
#                       imported target, so that it can be exported as-is and
#                       so that the libraries to package can be found from it
#                       (see sofa_install_libraries(RECURSIVE ...)).
#
# Provides target SuiteSparse::CHOLMOD when using SuiteSparse config files,
# or a manual CHOLMOD::CHOLMOD imported target otherwise (linking
# CHOLMOD::SUITESPARSE_CONFIG, CHOLMOD::AMD, CHOLMOD::CAMD, CHOLMOD::COLAMD
# and CHOLMOD::CCOLAMD when they are found).

# Try SuiteSparse >= 7 CMake config first
find_package(SuiteSparse CONFIG QUIET COMPONENTS CHOLMOD)
if(TARGET SuiteSparse::CHOLMOD)
    set(CHOLMOD_FOUND TRUE)
    get_target_property(CHOLMOD_INCLUDE_DIRS SuiteSparse::CHOLMOD INTERFACE_INCLUDE_DIRECTORIES)
    set(CHOLMOD_LIBRARIES SuiteSparse::CHOLMOD)
    return()
endif()

# Try CHOLMOD standalone config: upstream SuiteSparse >= 7.4 installs
# CHOLMODConfig.cmake, which defines SuiteSparse::CHOLMOD (conda-forge, vcpkg,
# brew, ...). Older forks define CHOLMOD::CHOLMOD.
find_package(CHOLMOD CONFIG QUIET)
foreach(config_target SuiteSparse::CHOLMOD CHOLMOD::CHOLMOD)
    if(TARGET ${config_target})
        set(CHOLMOD_FOUND TRUE)
        get_target_property(CHOLMOD_INCLUDE_DIRS ${config_target} INTERFACE_INCLUDE_DIRECTORIES)
        set(CHOLMOD_LIBRARIES ${config_target})
        return()
    endif()
endforeach()

# Fallback: manual search
find_path(CHOLMOD_INCLUDE_DIR
    NAMES cholmod.h
    PATH_SUFFIXES suitesparse SuiteSparse
)

find_library(CHOLMOD_LIBRARY
    NAMES cholmod
)

# CHOLMOD also needs SuiteSparse_config and AMD at minimum; the other ordering
# libraries are needed by the shared library at run time (they are linked when
# found so that they are packaged along with CHOLMOD).
find_library(SUITESPARSE_CONFIG_LIBRARY
    NAMES suitesparseconfig
)

find_library(AMD_LIBRARY
    NAMES amd
)

find_library(CAMD_LIBRARY
    NAMES camd
)

find_library(COLAMD_LIBRARY
    NAMES colamd
)

find_library(CCOLAMD_LIBRARY
    NAMES ccolamd
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CHOLMOD
    REQUIRED_VARS CHOLMOD_LIBRARY CHOLMOD_INCLUDE_DIR
)

# Create an imported target for a library found by find_library.
# On Windows, find_library returns the import library (.lib): the DLL is looked
# up next to it (<prefix>/bin or <prefix>/lib) so that the imported target
# knows the file to package (IMPORTED_LOCATION) in addition to the file to
# link (IMPORTED_IMPLIB).
function(_cholmod_add_imported_library target library)
    if(TARGET ${target})
        return()
    endif()
    set(dll "")
    if(WIN32 AND "${library}" MATCHES "\\.lib$")
        get_filename_component(lib_dir "${library}" DIRECTORY)
        get_filename_component(lib_name "${library}" NAME_WE)
        file(GLOB dll_candidates
            "${lib_dir}/../bin/${lib_name}.dll"
            "${lib_dir}/../bin/lib${lib_name}.dll"
            "${lib_dir}/${lib_name}.dll"
            "${lib_dir}/lib${lib_name}.dll"
        )
        if(dll_candidates)
            list(GET dll_candidates 0 dll)
            get_filename_component(dll "${dll}" ABSOLUTE)
        endif()
    endif()
    if(dll)
        add_library(${target} SHARED IMPORTED)
        set_target_properties(${target} PROPERTIES
            IMPORTED_LOCATION "${dll}"
            IMPORTED_IMPLIB "${library}"
        )
    else()
        add_library(${target} UNKNOWN IMPORTED)
        set_target_properties(${target} PROPERTIES
            IMPORTED_LOCATION "${library}"
        )
    endif()
endfunction()

if(CHOLMOD_FOUND)
    set(CHOLMOD_INCLUDE_DIRS ${CHOLMOD_INCLUDE_DIR})

    _cholmod_add_imported_library(CHOLMOD::CHOLMOD "${CHOLMOD_LIBRARY}")
    set_target_properties(CHOLMOD::CHOLMOD PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${CHOLMOD_INCLUDE_DIR}"
    )

    set(cholmod_dependencies "")
    foreach(dependency SUITESPARSE_CONFIG AMD CAMD COLAMD CCOLAMD)
        if(${dependency}_LIBRARY)
            _cholmod_add_imported_library(CHOLMOD::${dependency} "${${dependency}_LIBRARY}")
            list(APPEND cholmod_dependencies CHOLMOD::${dependency})
        endif()
    endforeach()
    if(cholmod_dependencies)
        set_target_properties(CHOLMOD::CHOLMOD PROPERTIES
            INTERFACE_LINK_LIBRARIES "${cholmod_dependencies}"
        )
    endif()
    unset(cholmod_dependencies)

    set(CHOLMOD_LIBRARIES CHOLMOD::CHOLMOD)
endif()

mark_as_advanced(CHOLMOD_INCLUDE_DIR CHOLMOD_LIBRARY SUITESPARSE_CONFIG_LIBRARY AMD_LIBRARY CAMD_LIBRARY COLAMD_LIBRARY CCOLAMD_LIBRARY)
