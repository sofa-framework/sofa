#!/bin/bash
# set -o errexit # Exit on error

usage() {
    echo "Usage: macos-postinstall-fixup.sh <script-dir> <install-dir>"
}

if [ "$#" -ge 1 ]; then
    SCRIPT_DIR="$(cd $1 && pwd)"
    INSTALL_DIR="$(cd $2 && pwd)"
else
    usage; exit 1
fi

if [[ $INSTALL_DIR == *".app" ]]; then
    BUNDLE_DIR=$INSTALL_DIR
    INSTALL_DIR=$INSTALL_DIR/Contents/MacOS
fi

echo "SCRIPT_DIR = $SCRIPT_DIR"
echo "INSTALL_DIR = $INSTALL_DIR"
echo "BUNDLE_DIR = $BUNDLE_DIR"

source $SCRIPT_DIR/common.sh
clean_default_plugins "$INSTALL_DIR/lib"

# Make sure the bin folder exists and contains runSofa
if [ ! -d "$INSTALL_DIR/bin" ]; then
    mkdir -p $INSTALL_DIR/bin
fi
if [ -e "$INSTALL_DIR/runSofa" ]; then
    echo "Moving executable to bin ..."
    mv -f $INSTALL_DIR/runSofa* $INSTALL_DIR/bin/
fi


move_metis "$INSTALL_DIR"


echo "Fixing up libs manually ..."

# Libraries to ship in the package and to reference through @rpath/<name>: each entry is the
# beginning of a library file name, matched as "/<prefix>[^/]*.dylib" in the dependencies
# listed by otool.
FIXUP_LIB_PREFIXES="libboost_ libicu libGLEW libjpeg libpng libtinyxml2 libtiff libzstd liblzma"
# Third-party libraries shipped in a plugin directory (plugins/<plugin>/lib) by CMake, e.g.
# SuiteSparse/CHOLMOD and its BLAS/LAPACK backend for SofaCHOLMOD, and their run-time only
# dependencies (Fortran and OpenMP runtimes), which CMake cannot know about.
FIXUP_LIB_PREFIXES="$FIXUP_LIB_PREFIXES libcholmod libamd libcamd libcolamd libccolamd libsuitesparseconfig"
FIXUP_LIB_PREFIXES="$FIXUP_LIB_PREFIXES libblas liblapack libopenblas libgfortran libquadmath libgcc_s libomp libgomp"

# Directories where the original file of a library referenced as @rpath/<name> is looked up
# (conda-forge/pixi libraries reference each other through @rpath, Homebrew ones by absolute path)
LIB_SEARCH_DIRS="$INSTALL_DIR/lib"
if [ -n "$CONDA_PREFIX" ]; then
    LIB_SEARCH_DIRS="$LIB_SEARCH_DIRS $CONDA_PREFIX/lib"
fi
LIB_SEARCH_DIRS="$LIB_SEARCH_DIRS ${DYLD_LIBRARY_PATH//:/ } ${DYLD_FALLBACK_LIBRARY_PATH//:/ } /usr/local/lib /opt/homebrew/lib"

# Print the file name of the library to fixup if the dependency matches one of FIXUP_LIB_PREFIXES
fixup-lib-name() {
    local dep="$1"
    local prefix name
    for prefix in $FIXUP_LIB_PREFIXES; do
        name="$(echo "$dep" | egrep -o "/${prefix}[^/]*\.dylib$" | cut -c2-)"
        if [ -n "$name" ]; then
            echo "$name"
            return 0
        fi
    done
    return 1
}

# Print the original file of a dependency: its absolute path, or <dir>/<name> for @rpath/<name>
find-lib-origin() {
    local dep="$1"
    local name="$2"
    local dir
    if [[ "$dep" == /* ]] && [ -e "$dep" ]; then
        echo "$dep"
        return 0
    fi
    for dir in $LIB_SEARCH_DIRS; do
        if [ -e "$dir/$name" ]; then
            echo "$dir/$name"
            return 0
        fi
    done
    return 1
}

check-all-deps() {
    mode="$1"
    pass="$2"

    (
    find "$INSTALL_DIR" -type f -name "*.dylib"
    find "$INSTALL_DIR" -type f -name "*.so"
    find "$INSTALL_DIR" -type f -name "runSofa*" -path "*/bin/*"
    ) | while read lib; do
        echo "  Checking (pass $pass) $lib"

        dependencies="$( otool -L $lib | tail -n +2 | perl -p -e 's/^[\t ]+(.*) \(.*$/\1/g' )"

        # The dependencies of a plugin library are copied next to it (plugins/<plugin>/lib),
        # which its RPATH (@loader_path/../lib) resolves; the others go to $INSTALL_DIR/lib.
        # At run time, dyld resolves @rpath/<name> with the RPATHs of the whole chain of
        # libraries that led to the load (runSofa, plugin library, ...).
        libdir="$(dirname "$lib")"
        destdir="$INSTALL_DIR/lib"
        if [[ "$libdir" == "$INSTALL_DIR/plugins/"*"/lib" ]]; then
            destdir="$libdir"
        fi

        (echo "$dependencies") | while read dep; do
            libpython=""
            libname=""
            if libpython="$(echo $dep | egrep -o "/Python.framework.*"  | cut -c2-)" && [ -n "$libpython" ]; then
                libname="$libpython"
            elif libname="$(fixup-lib-name "$dep")" && [ -n "$libname" ]; then
                : # third-party library to ship and to reference through @rpath
            else
                if [[ "$dep" == "/usr/local/"* ]]; then
                    echo "WARNING: no fixup rule set for: $dep"
                fi
                # this dep is not a lib to fixup
                continue
            fi

            if [[ "$mode" == "copy" ]]; then
                if [ -n "$libpython" ]; then
                    continue # the Python framework is not shipped
                fi
                if [ -e "$destdir/$libname" ] || [ -e "$INSTALL_DIR/lib/$libname" ]; then
                    continue # already shipped (e.g. installed by CMake with sofa_install_libraries)
                fi
                originlib="$(find-lib-origin "$dep" "$libname")"
                if [ -n "$originlib" ]; then
                    echo "    copying $originlib to $destdir"
                    copy_lib_with_links "$originlib" "$destdir"
                else
                    echo "    WARNING: $dep (needed by $lib) not found, it will not be shipped"
                fi
            elif [[ "$mode" == "fixup" ]]; then
                if [  -n "$libpython" ]; then
                    rpathlib="$libpython"
                else
                    rpathlib="$libname"
                fi
                libbasename="$(basename $lib)"
                if [[ "$dep" != "@rpath/$rpathlib" ]]; then
                    echo "install_name_tool -change $dep @rpath/$rpathlib $libbasename"
                    install_name_tool -change $dep @rpath/$rpathlib $lib
                fi

                if [  -n "$libpython" ]; then
                    echo "install_name_tool -add_rpath \"/usr/local/Frameworks/\" $libbasename"
                    install_name_tool -add_rpath "/usr/local/Frameworks/" $lib
                    install_name_tool -add_rpath "/opt/homebrew/Frameworks/" $lib
                fi
            fi
        done
    done
}

if [ -d "$BUNDLE_DIR" ]; then
    chmod -R 755 $BUNDLE_DIR/Contents/Frameworks
    chmod -R 755 $BUNDLE_DIR/Contents/MacOS/lib

    INSTALL_DIR=$BUNDLE_DIR

    # remove duplicated libs
    find "$BUNDLE_DIR/Contents/MacOS" -type f -name "*.dylib" | while read lib; do
        libname="$(basename $lib)"
        # libs in all dirs should not be in Frameworks/*
        rm -rf $BUNDLE_DIR/Contents/Frameworks/$libname*
        if [[ "$lib" == *"Contents/MacOS/plugins/"* ]]; then
            # libs in plugins/* should not be in lib/*
            rm -rf $BUNDLE_DIR/Contents/Contents/MacOS/lib/$libname*
        fi
    done

    check-all-deps "fixup" "1/1"
else
    check-all-deps "copy" "1/4"
    check-all-deps "copy" "2/4"
    check-all-deps "copy" "3/4"
    chmod -R 755 $INSTALL_DIR/lib
    chmod -R u+w "$INSTALL_DIR"/plugins/*/lib 2> /dev/null || true # third-party libs shipped in plugins
    check-all-deps "fixup" "4/4"
fi

if [ -d "$BUNDLE_DIR" ]; then
    # Adding default RPATH to all libs and to runSofa
    rm -f install_name_tool.errors.log
    (
    find "$BUNDLE_DIR/Contents/MacOS" -type f -name "*.dylib"
    find "$BUNDLE_DIR/Contents/MacOS" -type f -name "*.so"
    find "$BUNDLE_DIR" -type f -name "runSofa*" -path "*/bin/*"
    ) | while read lib; do
        install_name_tool -add_rpath "@loader_path/../lib" $lib 2>> install_name_tool.errors.log
        install_name_tool -add_rpath "@executable_path/../lib" $lib 2>> install_name_tool.errors.log
        if [[ "$lib" == *"Contents/MacOS/plugins/"* ]]; then
            install_name_tool -add_rpath "@loader_path/../../../../Frameworks" $lib 2>> install_name_tool.errors.log
            install_name_tool -add_rpath "@executable_path/../../../../Frameworks" $lib 2>> install_name_tool.errors.log
        else
            install_name_tool -add_rpath "@loader_path/../../Frameworks" $lib 2>> install_name_tool.errors.log
            install_name_tool -add_rpath "@executable_path/../../Frameworks" $lib 2>> install_name_tool.errors.log
        fi
    done
    ls -d $BUNDLE_DIR/Contents/MacOS/plugins/*/ | while read plugin; do
        pluginname="$(basename $plugin)"
        install_name_tool -add_rpath "@loader_path/../plugins/$pluginname/lib" "$BUNDLE_DIR/Contents/MacOS/bin/runSofa" 2>> install_name_tool.errors.log
        install_name_tool -add_rpath "@executable_path/../plugins/$pluginname/lib" "$BUNDLE_DIR/Contents/MacOS/bin/runSofa" 2>> install_name_tool.errors.log
    done
    cat install_name_tool.errors.log | grep -v 'file already has LC_RPATH for' >&2
fi

echo "Done."
