#!/bin/bash

usage() {
    echo "Usage: linux-postinstall-fixup.sh <script-dir> <build-dir> <install-dir>"
}

if [ "$#" -ge 3 ]; then
    SCRIPT_DIR="$(cd $1 && pwd)"
    BUILD_DIR="$(cd $2 && pwd)"
    INSTALL_DIR="$(cd $3 && pwd)"
else
    usage; exit 1
fi


echo "SCRIPT_DIR = $SCRIPT_DIR"
echo "BUILD_DIR = $BUILD_DIR"
echo "INSTALL_DIR = $INSTALL_DIR"


# Adapt INSTALL_DIR to IFW install
if [ -d "$INSTALL_DIR/packages/Runtime/data" ]; then
    INSTALL_DIR="$INSTALL_DIR/packages/Runtime/data"
fi

source $SCRIPT_DIR/common.sh
clean_default_plugins "$INSTALL_DIR/lib"

echo "Fixing up libs..."

# Why are these folders installed in plugins?
rm -rf "$INSTALL_DIR/plugins/iconengines"
rm -rf "$INSTALL_DIR/plugins/imageformats"
rm -rf "$INSTALL_DIR/plugins/platforms"
rm -rf "$INSTALL_DIR/plugins/styles"
rm -rf "$INSTALL_DIR/plugins/xcbglintegrations"


echo_debug() {
    if [ -n "$DEBUG" ] && [ "$DEBUG" -gt 0 ]; then
        echo $*
    fi
}

get-lib-deps-assoc() {
    local base_dir="$1"
    local output="$2"
    local build_deps_file="$3"
    local libs="$(
        find "$base_dir" -type f -name "*.so*" -path "$base_dir/lib/*";
        find "$base_dir" -type f -name "*.so*" -path "$base_dir/bin/*";
        find "$base_dir" -type f -name "runSofa*" -path "$base_dir/bin/*";
        )"
    libs="$(echo "$libs" | tr -s '\n' ' ')"

    printf "" > "$output" # create empty output

    ldd $libs | # get all deps from libs in build_dir/[bin,lib] and install_dir/[bin,lib]
        grep " => [^ \.].* " | # remove unneeded results
        grep -v "$base_dir" | # remove deps already satisfied locally
        cut -c2- | # remove tabulation at beginning of each line
        sed -e 's/ (.*//g' | # keep only "libname => libpath"
        sort | uniq > "$output"

    # Try to fix "not found" dependencies
    grep "not found" "$output" | while read line; do
        libname="$(echo $line | sed -e 's/ => .*//g')"
        found="false"
        # try with ldd
        for lib in $libs; do
            #echo "RUN CMD: ldd $lib | grep \"$libname\" | head -n 1 | cut -c2- | sed -e 's/ (.*//g' | sed -e 's/.* => //g'"
            libpath="$( ldd $lib | grep "$libname" | sed -e 's/ (.*//g' | sort | head -n 1 | cut -c2- | sed -e 's/.* => //g' )"
            #echo "[ldd] libpath = $libpath"
            if [ -e "$libpath" ]; then
                echo_debug "      $libname found by ldd at $libpath"
                sed -i 's:'"$libname"'.* not found.*:'"$libname"' => '"$libpath"':g' "$output"
                found="true"
                break
            fi
        done
        if [[ "$found" == "false" ]] && [[ -n "$build_deps_file" ]]; then
            # try in build_deps_file
            libpath="$(grep "$libname" "$build_deps_file" | head -n 1 | sed -e 's/.* => //g')"
            #echo "[build_deps_file] libpath = $libpath"
            if [ -e "$libpath" ]; then
                echo_debug "      $libname found by build_deps_file at $libpath"
                sed -i 's:'"$libname"'.* not found.*:'"$libname"' => '"$libpath"':g' "$output"
                found="true"
            fi
        fi
        if [[ "$found" == "false" ]]; then
            echo "      $libname was not found"
        fi
    done

    # Prefer the library found at build time (the one actually linked against) over the one
    # resolved from the install tree, where RPATHs may fall back to a system library of the
    # same name (e.g. a reference BLAS instead of the OpenBLAS CHOLMOD was built with)
    if [[ -n "$build_deps_file" ]]; then
        grep -v "not found" "$output" | while read line; do
            libname="$(echo $line | sed -e 's/ => .*//g')"
            libpath="$(grep "^$libname => " "$build_deps_file" | head -n 1 | sed -e 's/.* => //g')"
            if [ -e "$libpath" ]; then
                echo_debug "      $libname taken from build tree at $libpath"
                sed -i 's:^'"$libname"' => .*:'"$libname"' => '"$libpath"':g' "$output"
            fi
        done
    fi
}


# Write dependencies to OUTPUT_TMP as "<lib-name> => <lib-path>" (from ldd output)
echo "  Listing dependencies of:"
echo "    - SOFA"
get-lib-deps-assoc "$BUILD_DIR" "postinstall_deps_SOFA-build.tmp"
get-lib-deps-assoc "$INSTALL_DIR" "postinstall_deps_SOFA.tmp" "postinstall_deps_SOFA-build.tmp"
for plugin in $INSTALL_DIR/plugins/*; do
    if [ -d "$plugin" ]; then
        plugin_name="$(basename "$plugin")"
        echo "    - $plugin_name"
        get-lib-deps-assoc "$plugin" "postinstall_deps_plugin_${plugin_name}.tmp" "postinstall_deps_SOFA-build.tmp"
    fi
done
echo "  Done."


# Copy libs
for deps_file in postinstall_deps_SOFA.tmp postinstall_deps_plugin_*.tmp; do
    target="lib"
    if [[ "$deps_file" == "postinstall_deps_plugin_"* ]]; then
        plugin_name="$(echo $deps_file | sed -e 's/postinstall_deps_plugin_\(.*\).tmp/\1/g')"
        target="plugins/$plugin_name/lib"
    fi
    echo_debug "-------------------------------"
    echo_debug "target = $target"

    groups="libpng libicu libmng libxcb libxkb libpcre2 libjbig libwebp libjpeg libsnappy libtiff"
    # Third-party libraries shipped in a plugin directory (plugins/<plugin>/lib) by CMake, e.g.
    # SuiteSparse/CHOLMOD and its BLAS/LAPACK backend for SofaCHOLMOD, and their run-time only
    # dependencies (Fortran and OpenMP runtimes), which CMake cannot know about
    groups="$groups libcholmod libamd\.so libcamd libcolamd libccolamd libsuitesparseconfig"
    groups="$groups libblas liblapack libopenblas libgfortran libquadmath libgomp libomp"
    for group in $groups; do
        echo_debug "    group = $group"

        # read all dep lib names matching the group
        lib_names="$(cat $deps_file | grep "${group}.* =>" | sed -e 's/ => .*//g' | sort | uniq)"
        echo_debug "    lib_names = $lib_names"
        group_dirname=""
        for lib_name in $lib_names; do
            echo_debug "    lib_name = $lib_name"
            if [[ "$target" != "lib" ]] && [[ -e "$INSTALL_DIR/lib/$lib_name" ]]; then
                # do not copy into plugins the libs that are already in SOFA/lib
                echo_debug "    $lib_name is already in $INSTALL_DIR/lib"
                continue
            fi
            # take first path found for the dep lib (paths are sorted so "/a/b/c" comes before "not found")
            lib_path="$(cat $deps_file | grep "${lib_name} =>" | sed -e 's/.* => //g' | sort | uniq | head -n 1)"

            echo_debug "    lib_path = $lib_path"
            lib_path_to_copy=""
            if [[ -e "$lib_path" ]]; then
                lib_basename="$(basename $lib_path)"
                group_dirname="$(dirname $lib_path)"
                echo_debug "    group_dirname = $group_dirname"
                lib_path_to_copy="$lib_path"
            elif [[ -n "$group_dirname" ]] && [[ -e "$group_dirname/$lib_name" ]]; then
                lib_basename="$lib_name"
                lib_path_to_copy="$group_dirname/$lib_name"
            fi
            if [[ -e "$lib_path_to_copy" ]]; then
                echo "  Copying $lib_basename from $lib_path_to_copy to $target"
                cp -Rf "$lib_path_to_copy"* "$INSTALL_DIR/$target"
                # complete symbolic link chains crossing library names (libblas.so.3 -> libopenblas.so.0)
                # or pointing outside the package (/etc/alternatives/...), see common.sh
                copy_lib_with_links "$lib_path_to_copy" "$INSTALL_DIR/$target"
            fi
        done
    done
done

move_metis "$INSTALL_DIR"

# Fixup RPATH/RUNPATH
# Third-party libraries shipped in plugins/<plugin>/lib (e.g. CHOLMOD for SofaCHOLMOD) resolve
# each other with the same default RPATH: $ORIGIN/../lib is their own directory, which the
# plugin library reaches through its own RPATH ($ORIGIN/../lib) as well.
echo "  Fixing RPATH..."
if [ -x "$(command -v patchelf)" ]; then
    defaultRPATH='$ORIGIN/../lib:$$ORIGIN/../lib'
    (
    find "$INSTALL_DIR" -type f -name "*.so.*"
    find "$INSTALL_DIR" -type f -name "runSofa" -path "*/bin/*"
    ) | while read lib; do
        if [[ "$(patchelf --print-rpath $lib)" == "" ]]; then
            echo "    $lib: RPATH = $defaultRPATH"
            patchelf --set-rpath $defaultRPATH $lib
        fi
        patchelf --shrink-rpath $lib
    done
else
    echo "    WARNING: patchelf command not found, RPATH fixing skipped."
fi
echo "  Fixing RPATH: done."

echo "Fixing up libs: done."
rm -f postinstall_deps_*

exit 0
