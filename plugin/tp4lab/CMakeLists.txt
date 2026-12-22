# Pearcenator's RadianceTP4-Lab NemoChonk Flash architecture as a standalone plugin home
# (plugin/tp4lab/UPSTREAM.md, docs/NEMOCHONK.md).
#
# This directory builds a second plugin home, <build>/radiance_home_tp4lab (share\radiance-tp4lab in a
# package), holding one file:
#
#   architectures/mistrallarge5.dll  plugin/nemochonk's arch/mistrallarge5 plus what the Flash IQ3R-S
#                                    container needs: a scale group per int8 linear and trellis-coded
#                                    experts. Its mixers, wide residual, MTP head and chat grammar are
#                                    plugin/nemochonk's own headers, included from its directory.
#
# It keeps upstream's file name, so this DLL shadows plugin/nemochonk's mistrallarge5.dll when
# its home comes first on the radiance-home search path (core/plugin/loader.cpp, load_dirs). Only a
# profile with `# brilliance-plugin: tp4lab` (or an explicit -Plugin tp4lab) puts it there
# (the model plugin resolver in win/dashboard). A server started without it loads exactly the stock home, so
# every other NemoChonk container keeps plugin/nemochonk. The kernels are the stock home's
# (nano_r4d, libr4d, libgeneric, libavx, libref); nothing is copied here.

set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home_tp4lab)
set(RAD_PLUGIN_INSTALL_HOME ${CMAKE_INSTALL_DATADIR}/radiance-tp4lab)
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/architectures)

# The target is mistrallarge5_tp4lab, the file mistrallarge5.dll.
set(_tp4_ml5 ${CMAKE_CURRENT_SOURCE_DIR}/arch/mistrallarge5)
rad_add_plugin(mistrallarge5_tp4lab architectures SOURCES ${_tp4_ml5}/mistrallarge5.cpp)
set_target_properties(mistrallarge5_tp4lab PROPERTIES OUTPUT_NAME mistrallarge5)
target_include_directories(mistrallarge5_tp4lab PRIVATE ${_tp4_ml5})

add_custom_target(radiance_home_tp4lab ALL DEPENDS mistrallarge5_tp4lab)
