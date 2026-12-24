# radiance-mesh's NemoChonk (arch/mistrallarge5) as a standalone plugin home (UPSTREAM.md, STATUS.md).
#
# Builds <build>/radiance_home_mesh (share\radiance-mesh in a package):
#
#   architectures/mistrallarge5.dll  upstream's arch/mistrallarge5: junction-fused wide residual, expert
#                                    split by width, a width per layer, FP8 KV, MTP with a draft shortlist
#   kernels/libr4d_mesh.dll          the libr4d units that architecture needs, RDNA4 only
#
# The architecture keeps upstream's file name, so it shadows plugin/nemochonk's mistrallarge5.dll when this
# home comes first on the search path. Only a profile with `# brilliance-plugin: mesh` (or -Plugin mesh)
# puts it there; every other NemoChonk container keeps plugin/nemochonk. libr4d is unchanged.
set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home_mesh)
set(RAD_PLUGIN_INSTALL_HOME ${CMAKE_INSTALL_DATADIR}/radiance-mesh)
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/architectures ${RAD_PLUGIN_OUT}/kernels)

add_subdirectory(arch/mistrallarge5)
if(RAD_HIP_FOUND)
  add_subdirectory(libr4d)
endif()
add_custom_target(radiance_home_mesh ALL DEPENDS mistrallarge5_mesh)
if(TARGET libr4d_mesh)
  add_dependencies(radiance_home_mesh libr4d_mesh)
endif()
