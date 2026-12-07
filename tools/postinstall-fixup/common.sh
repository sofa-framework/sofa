#!/bin/bash

function clean_default_plugins()
{
  # Keep plugin_list as short as possible
  echo "" > "$1/plugin_list.conf"
  disabled_plugins='plugins_ignored_by_default'
  for plugin in \
          ArticulatedSystemPlugin   \
          Geomagic                  \
          BeamAdapter               \
          CGALPlugin                \
          CImgPlugin                \
          CollisionOBBCapsule       \
          CSparseSolvers            \
          DiffusionSolver           \
          image                     \
          InvertibleFVM             \
          ManifoldTopologies        \
          ModelOrderReduction       \
          PluginExample             \
          Registration              \
          SceneCreator              \
          SensableEmulation         \
          ShapeMatchingPlugin       \
          SofaAssimp                \
          SofaCarving               \
          SofaDistanceGrid          \
          SofaDistanceGrid.CUDA     \
          SofaEulerianFluid         \
          SofaImplicitField         \
          SofaMatrix                \
          SoftRobots                \
          SofaSimpleGUI             \
          SofaSphFluid              \
          SofaValidation            \
          Sofa.Component.ODESolver            \
          Sofa.Component.ODESolver.Backward   \
          Sofa.Component.ODESolver.Forward    \
          STLIB                     \
          VolumetricRendering       \
          CUDA                      \
      ; do
      disabled_plugins=$disabled_plugins'\|'$plugin
  done
  grep -v $disabled_plugins "$1/plugin_list.conf.default" >> "$1/plugin_list.conf"
}

function move_metis()
{
  INSTALL_DIR=$1

  cd $INSTALL_DIR
  echo "Starting metis relocation..."
  if [[ "$(uname)" != "Darwin" && "$(uname)" != "Linux" ]]; then
    echo " - moving $(find ~+ -type f -name "metis.dll" | head -n 1) into $INSTALL_DIR/bin/"
    mv $(find ~+ -type f -name "metis.dll" | head -n 1) $INSTALL_DIR/bin/ || true
    echo " - moving $(find ~+ -type f -name "metis.lib" | head -n 1) into $INSTALL_DIR/lib/"
    mv $(find ~+ -type f -name "metis.lib" | head -n 1) $INSTALL_DIR/lib/ || true
  elif [[ "$(uname)" == "Darwin" ]]; then
    echo " - moving $( find ~+ -type d -name "metis.framework" | head -n 1) into $INSTALL_DIR/lib/"
      mv $( find ~+ -type d -name "metis.framework" | head -n 1 ) $INSTALL_DIR/lib/
  else
    echo " - moving $( find ~+ -type f -name "libmetis*" | head -n 1) into $INSTALL_DIR/lib/"
    mv $( find ~+ -type f -name "libmetis*" | head -n 1) $INSTALL_DIR/lib/
  fi
  echo " - moving $(find ~+ -type d -name "metis" | grep lib/cmake/metis | head -n 1) into $INSTALL_DIR/lib/cmake/"
  mv $(find ~+ -type d -name "metis" | grep lib/cmake/metis | head -n 1) $INSTALL_DIR/lib/cmake/ || true
  echo " - moving $(find ~+ -type f -name "metis.h" | head -n 1) into $INSTALL_DIR/include/"
  mv $(find ~+ -type f -name "metis.h" | head -n 1) $INSTALL_DIR/include/ || true
}

# copy_lib_with_links <library> <destination dir>
# Copy a library file into a directory together with the chain of symbolic links it is made of,
# so that the copied link is neither dangling nor pointing outside the package:
#   libblas.so.3 -> libopenblas.so.0 -> libopenblasp-r0.3.34.so   (conda-forge)
#   libblas.so.3 -> /etc/alternatives/libblas.so.3-x86_64-linux-gnu -> .../openblas-pthread/libblas.so.3   (apt)
# Links are re-created relative to their target (same directory) and the final file is copied.
# When the chain ends on a file of the same name (apt alternatives), the file is simply copied.
function copy_lib_with_links()
{
  local lib="$1"
  local dest_dir="$2"
  local name target final
  # resolve the final file of the chain (portable readlink -f)
  final="$lib"
  while [ -L "$final" ]; do
    target="$(readlink "$final")"
    if [[ "$target" != /* ]]; then
      target="$(dirname "$final")/$target"
    fi
    final="$target"
  done
  name="$(basename "$lib")"
  rm -f "$dest_dir/$name"
  if [[ "$(basename "$final")" == "$name" ]]; then
    cp -f "$final" "$dest_dir/$name"
    return
  fi
  while [ -L "$lib" ]; do
    target="$(readlink "$lib")"
    if [[ "$target" != /* ]]; then
      target="$(dirname "$lib")/$target"
    fi
    name="$(basename "$lib")"
    rm -f "$dest_dir/$name"
    ln -s "$(basename "$target")" "$dest_dir/$name"
    lib="$target"
  done
  name="$(basename "$lib")"
  rm -f "$dest_dir/$name"
  cp -f "$lib" "$dest_dir/$name"
}
