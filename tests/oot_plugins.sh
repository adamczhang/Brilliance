#!/bin/sh
# oot_plugins.sh BUILD SOURCE WORK [HIP_COMPILER HIP_TARGETS [VOPD_REPEATABLE [CXX_COMPILER
#                 [BUILD_TYPE]]]]
#
# THE PLUGINS RADIANCE SHIPS, BUILT THE WAY A THIRD PARTY BUILDS THEIRS. The tree's build is
# installed into a prefix; then every plugin directory -- the kernel libraries, the quantisers,
# every architecture, the plugins under plugin/ -- is configured ON ITS OWN against that prefix with find_package(radiance),
# built, and installed into a home of its own. Nothing in the tree's build is reused: what is
# tested is the installed package a stranger would have.
#
# What has to hold afterwards:
#   1. the out-of-tree home holds the same plugins, file for file, as the tree's own build put in
#      its home -- no plugin needs the tree to be built;
#   2. every kernel library declares exactly the vocabulary its in-tree twin declares;
#   3. the search path registers the same plugins, in the same order, with the same declarations
#      (rad-info --plugins), from the out-of-tree home alone;
#   4. the installed rad-kbench replays part of the recorded fixture through the host libraries
#      from that home, and every check passes. The kbench test replays all of it in tree; this
#      replay proves the installed tools serve from the out-of-tree home, so three cheap ops that
#      every host library implements (a norm, the fp8 activation quantiser, a gated activation)
#      are enough;
#   5. with HIP_COMPILER given, the device libraries the tree built (libr4d, libr3d, libhalo)
#      are built out of tree too, for HIP_TARGETS and at the
#      tree's RAD_HIP_VOPD_REPEATABLE (VOPD_REPEATABLE, default OFF; on LLVM 24 it decides whether
#      VOPD pairs, so it changes the code), and compile to the tree's device code. A replay of a
#      device library needs a card, and this test must not touch one a server is using; the same
#      instructions mean the tree's own GPU suite (ctest -L gpu) has already checked what the
#      out-of-tree build produced.
set -eu
B=$1; S=$2; W=$3
HIPC=${4:-}; HIPT=${5:-}; VOPD=${6:-OFF}; CXXC=${7:-}; BT=${8:-}
# Brilliance: under Git for Windows' sh a plugin is a .dll, an object file is a .obj, and a path
# rad-info prints starts with a drive letter. SO, OBJ and ABS are what this script matches plugin
# files, object files and printed paths with; on Linux they are upstream's .so, .o and /.
case $(uname -s) in
  MINGW*|MSYS*) WIN=1; SO=dll; OBJ=obj; ABS='[A-Za-z]:[/\]' ;;
  *) WIN=; SO=so; OBJ=o; ABS=/ ;;
esac
# Brilliance: the ROCm root the out-of-tree builds are given. ctest's registration exports it as
# both ROCM_PATH and HIP_PATH (tests/CMakeLists.txt, win/cmake/BrillianceTests.cmake), but the build
# shell (win/env.ps1) unsets ROCM_PATH on purpose and names the root in HIP_PATH alone, and a run
# from that shell died on an unbound ROCM_PATH. Read the two in the order an installed radiance
# does (radiance-config.cmake). Windows needs one for the SDK check below; elsewhere it stays
# optional, as upstream's. A Windows path is given to CMake with forward slashes.
ROCM=${ROCM_PATH:-${HIP_PATH:-}}
if [ -n "$WIN" ]; then
  if [ -z "$ROCM" ]; then
    printf '%s\n' "FAIL: neither ROCM_PATH nor HIP_PATH names the ROCm root; run this test from ctest or from the build shell (win/env.ps1)"
    exit 1
  fi
  ROCM=$(printf '%s' "$ROCM" | tr '\\' '/')
fi
# The tree's own C++ compiler, so the out-of-tree build does not depend on the host's default
# (`c++` may be a different GCC than the one the installed ABI headers require).
CCXX=""
if [ -n "$WIN" ]; then
  # Brilliance: the compiler's path can hold a space (a checkout in a folder such as "Brilliance 2"), which the
  # unquoted $extra below splits apart. CMake takes a new build's C++ compiler from CXX as well, and
  # takes an existing file's path there whole.
  [ -n "$CXXC" ] && { CXX=$CXXC; export CXX; }
  # The HIP compiler is the same clang++ at the same path, and the unquoted -DCMAKE_HIP_COMPILER
  # below split there too: CMake took the path's first half as the compiler, could not identify
  # it, and stopped at enable_language(HIP) with "Failed to find a default HIP architecture" (glm,
  # the first plugin with device rows). CMake takes a new build's HIP compiler from HIPCXX instead.
  [ -n "$HIPC" ] && { HIPCXX=$HIPC; export HIPCXX; }
else
  [ -n "$CXXC" ] && CCXX="-DCMAKE_CXX_COMPILER=$CXXC"
fi
# The tree's build type too: a plugin configured without one takes RelWithDebInfo
# (rad_plugin_defaults), and a tree configured as anything else would then be compared with device
# code compiled at other flags.
[ -n "$BT" ] && CCXX="$CCXX -DCMAKE_BUILD_TYPE=$BT"
GEN=${CMAKE_GENERATOR:-Ninja}
# Not plain nproc: GNU nproc honours OMP_NUM_THREADS and OMP_THREAD_LIMIT, which the test's own
# environment sets (4, RAD_TEST_OMP_ENV), and that would build every library four jobs wide.
J=${CMAKE_BUILD_PARALLEL_LEVEL:-$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 4)}

rm -rf "$W"
mkdir -p "$W/b" "$W/logs"
P="$W/prefix"
H="$W/home"

say() { printf '%s\n' "$*"; }
fail() { say "FAIL: $*"; exit 1; }
run() {   # run LOG CMD... -- quiet unless it fails
  log=$1; shift
  if ! "$@" > "$log" 2>&1; then tail -40 "$log"; fail "$* (log: $log)"; fi
}

say "installing $B into $P"
run "$W/logs/install.log" cmake --install "$B" --prefix "$P"
sdk_dir=
if [ -n "$WIN" ]; then
  run "$W/logs/sdk.log" cmake -S "$S/tests/oot_sdk" -B "$W/sdk" -G "$GEN" -DSDK_PREFIX="$P" -DCMAKE_PREFIX_PATH="$P;$ROCM"
  sdk_dir=$(cat "$W/sdk/sdk-dir.txt")
  mkdir -p "$W/vanilla"
  if cmake -S "$S/tests/oot_sdk" -B "$W/sdk" -G "$GEN" -DSDK_PREFIX="$W/vanilla" > "$W/logs/stale-sdk.log" 2>&1 ||
     ! grep -q 'Expected Brilliance SDK ABI 2 (Radiance 52)' "$W/logs/stale-sdk.log"; then
    fail "cached radiance_DIR outside the requested prefix was accepted"
  fi
  cp "$sdk_dir/radiance-config-version.cmake" "$W/vanilla/"
  echo 'set(RADIANCE_ABI_VERSION 52)' > "$W/vanilla/radiance-config.cmake"
  if cmake -S "$S/tests/oot_sdk" -B "$W/bad-sdk" -G "$GEN" -DSDK_PREFIX="$W/vanilla" > "$W/logs/bad-sdk.log" 2>&1 ||
     ! grep -q 'Expected Brilliance SDK ABI 2 (Radiance 52)' "$W/logs/bad-sdk.log"; then
    fail "vanilla Radiance 52 prefix did not trigger Brilliance SDK refusal"
  fi
fi

# The libraries have many sources and build one at a time at the build's full width. An
# architecture or a bundled plugin is one or two large translation units, which no -j speeds up, and
# there are dozens of them: those are built several at a time (`small`, below).
dirs="libref libquant"
[ -d "$S/libavx" ] && [ -f "$B/radiance_home/kernels/libavx.$SO" ] && dirs="$dirs libavx"
# The device libraries: built out of tree only with the tree's HIP compiler, and left out of every
# comparison below without it. Each declares the family it serves, so a tree built for one family
# produces one of them: libr3d returns without a target when RAD_GPU_TARGETS holds no gfx11,
# libcdna without gfx908, and the checks below compare the two builds of the same list, not a fixed
# list.
# A device library by name; dir_of gives its directory under the source and build trees.
# Brilliance: libgeneric (Radiance 2.5's hardware-neutral kernel library, built for every GPU target)
# is one too; without it the tree's home held libgeneric and the out-of-tree home did not.
dir_of() {
  case "$1" in
    nano_r4d) echo plugin/nemochonk/libr4d ;;
    pearce_r4d) echo plugin/pearcenator/libr4d ;;
    *) echo "$1" ;;
  esac
}
devlibs=""
for d in libr4d libr3d libr2d libhalo libcdna libv20 libgeneric nano_r4d pearce_r4d; do
  [ -f "$S/$(dir_of $d)/CMakeLists.txt" ] && [ -f "$B/radiance_home/kernels/$d.$SO" ] && devlibs="$devlibs $d"
done
is_dev() { case " $devlibs " in *" $1 "*) return 0 ;; esac; return 1; }
in_tree_home() {   # in_tree_home NAME -- the tree's build made plugin NAME, of any of the three kinds
  for k in kernels architectures quantizers; do
    [ -f "$B/radiance_home/$k/$1.$SO" ] && return 0
  done
  return 1
}

small=""
for d in "$S"/arch/*/ "$S"/plugin/*/; do
  [ -f "$d/CMakeLists.txt" ] || continue
  # A plugin under plugin/ that the tree's build does not make (a source drop, built by hand) is
  # not compared: the tree's home has no copy of it. A device library there is built with the
  # others below.
  case "$d" in
    # Brilliance: Radiance 2.11's stock NemoChonk stays unbuilt in the tree (arch/CMakeLists.txt);
    # plugin/nemochonk's mistrallarge5 is the one built, below.
    "$S"/arch/mistrallarge5/)
      continue ;;
    # The KTQ bundle (radiance-ktq, plugin/ktq: named for the project, not a plugin) makes ktqi,
    # qwen4_ktq and bailing_ktq. A host build makes qwen4_ktq, where ktqi itself is absent.
    # Install the two stock GGUF plugins together. The device DLL goes
    # into a sibling home and is compared separately below.
    "$S"/plugin/gguf-on-radiance/)
      in_tree_home qwen4exp_gguf || continue ;;
    "$S"/plugin/ktq/)
      in_tree_home ktqi || in_tree_home qwen4_ktq || continue ;;
    "$S"/plugin/*)
      name=$(basename "$d")
      if ! in_tree_home "$name"; then
        # The KTQ directory also builds the Qwen4 architecture on host-only configurations.
        [ "$name" = ktq ] && in_tree_home qwen4_ktq || continue
      fi
      is_dev "$name" && continue ;;
  esac
  small="$small $(basename "$(dirname "$d")")/$(basename "$d")"
done
# Standalone SDK entry points for the bundled stock architectures. Never
# compare alternate homes (e.g. Looper) against a stock plugin of the same name.
# Relic-Y2K's architecture is the stock arch/relicy2k since 2.11, built in the glob above.
# plugin/nemotronnano keeps its architecture one level down, as freqmodn's patch has it.
for d in plugin/nemochonk/arch/mistrallarge5 plugin/nemotronnano/arch/nemotronnano; do
  if in_tree_home "$(basename "$d")"; then small="$small $d"; fi
done

# Each plugin installs its plugin file under $H and anything else it ships (libr4d's r4d_selftest)
# under the package's prefix, as a third party installing into that radiance would.
#
# The ROCm the environment names (the test sets ROCM_PATH to the one the tree links; ROCM, above)
# goes on the prefix path beside the package: CMake otherwise takes the HIP runtime from wherever
# the HIP compiler sits, and a tree whose compiler comes from another ROCm build than its runtime
# would get a libr4d linked against that build's runtime, which then fails to load.
PP="$P"
[ -n "$ROCM" ] && PP="$P;$ROCM"
# Brilliance: on Windows the HIP compiler arrives through HIPCXX (above), not on the command line.
HIPX=""
[ -n "$HIPC" ] && [ -z "$WIN" ] && HIPX="-DCMAKE_HIP_COMPILER=$HIPC"
build_one() {   # build_one DIR JOBS [HOME] -- configure and build one plugin directory (installed under HOME, default $H)
  d=$1; n=${4:-$(basename "$d")}; home=${3:-$H}
  extra="$CCXX"
  is_dev "$n" && extra="$extra $HIPX -DRAD_GPU_TARGETS=$HIPT
                        -DRAD_HIP_VOPD_REPEATABLE=$VOPD"
  # A bundled plugin under plugin/ may carry device rows beside its host ones; it gets the tree's
  # HIP compiler as a third party would pass theirs.
  case "$d" in plugin/*) [ -n "$HIPC" ] && extra="$extra $HIPX" ;; esac
  # shellcheck disable=SC2086
  run "$W/logs/$n.configure.log" cmake -S "$S/$d" -B "$W/b/$n" -G "$GEN" \
      -DCMAKE_PREFIX_PATH="$PP" -DCMAKE_INSTALL_PREFIX="$P" -DRAD_PLUGIN_INSTALL_HOME="$home" \
      ${sdk_dir:+"-Dradiance_DIR=$sdk_dir"} $extra
  run "$W/logs/$n.build.log" cmake --build "$W/b/$n" -j "$2"
}
install_one() {   # install_one DIR
  n=${2:-$(basename "$1")}
  # --prefix for the same reason as the tree install above: a plugin's own CMakeLists may install
  # companions (libr4d ships r4d_selftest) to relative destinations under CMAKE_INSTALL_PREFIX, and
  # the test must not need root. The plugins themselves ignore the prefix -- rad_add_plugin installs
  # them under the absolute RAD_PLUGIN_INSTALL_HOME given at configure time -- so the checks below,
  # which look in $H, are unaffected.
  run "$W/logs/$n.install.log" cmake --install "$W/b/$n" --prefix "$W/i"
}
# Brilliance: every out-of-tree build runs in one rolling pool, heaviest first, and the installs
# follow in upstream's order. Upstream builds the libraries one at a time, the small ones in batches
# that each wait for their slowest member, then the device libraries one at a time. A few single
# translation units take minutes on their own (q4g_kernels.hip about 8-10, r4d_ds41_ggml.hip about
# 8, r4d_hc_bf16.hip about 2 in each of the ERNIE-5.5 and Qwen4 homes), so the HIP tree's run sat at
# 7-16% CPU for over 40 minutes on the Windows build host (2026-12-20). No build reads another's output: each needs only
# the installed package. The pool starts each build as soon as its compile jobs fit OOT_JOBS
# (default one and a half times the build's width): the libraries, device libraries and separate
# homes at half the width, a bundled plugin under plugin/ at four, an architecture at two. The
# separate homes (ERNIE-5.5, Qwen4, OpenCast) build here and install where upstream's sections do.
JB=$((J / 2)); [ "$JB" -lt 1 ] && JB=1
PB=${OOT_JOBS:-$((J + J / 2))}
[ "$PB" -lt "$JB" ] && PB=$JB
pool=""
pool_add() {   # pool_add DIR JOBS HOME NAME
  pool="$pool$1|$2|$3|$4
"
}
pool_reap() {   # return the compile jobs of each build that has finished; note a failed one
  still=""
  for r in $running; do
    if [ -f "$W/logs/${r%:*}.done" ]; then
      used=$((used - ${r##*:}))
      [ -f "$W/logs/${r%:*}.built" ] || pool_bad="$pool_bad ${r%:*}"
    else
      still="$still $r"
    fi
  done
  running=$still
}
pool_run() {   # build every pooled directory; fail, once the running ones end, if any did not build
  used=0; running=; pool_bad=; t0=$(date +%s)
  while IFS='|' read -r pd pj ph pn; do
    [ -n "$pd" ] || continue
    pool_reap
    while [ -z "$pool_bad" ] && [ "$used" -gt 0 ] && [ $((used + pj)) -gt "$PB" ]; do
      sleep 1; pool_reap
    done
    [ -z "$pool_bad" ] || break
    ( ( build_one "$pd" "$pj" "$ph" "$pn" ) && : > "$W/logs/$pn.built"; : > "$W/logs/$pn.done" ) < /dev/null &
    used=$((used + pj)); running="$running $pn:$pj"
  done <<POOL
$pool
POOL
  while [ -n "$running" ]; do sleep 1; pool_reap; done
  wait
  for pn in $pool_bad; do
    pd=$(printf '%s' "$pool" | awk -F'|' -v n="$pn" '$4 == n { print $1; exit }')
    fail "$pd did not build out of tree (logs: $W/logs/$pn.*.log)"
  done
  say "   the pool built them in $(( $(date +%s) - t0 )) s"
}
pool_built() {   # pool_built NAME DIR -- fail unless the pool built it
  [ -f "$W/logs/$1.built" ] || fail "$2 did not build out of tree (logs: $W/logs/$1.*.log)"
}
EH="$W/ernie55home"; QH="$W/qwen4home"; cast_oot="$W/opencasthome"
if [ -n "$HIPC" ] && is_dev libr4d; then pool_add libr4d "$JB" "$H" libr4d; fi
for d in $small; do
  case "$d" in plugin/*) pool_add "$d" 4 "$H" "$(basename "$d")" ;; esac
done
if [ -n "$HIPC" ] && [ -f "$B/radiance_home_ernie55/kernels/libr4d_ernie55.$SO" ]; then
  pool_add plugin/ernie55/libr4d_ernie55 "$JB" "$EH" libr4d_ernie55
fi
if [ -n "$WIN" ]; then
  if [ -n "$HIPC" ] && [ -f "$B/radiance_home_qwen4/kernels/libr4d_qwen4.dll" ]; then
    pool_add plugin/qwen4/libr4d_qwen4 "$JB" "$QH" libr4d_qwen4
  fi
  pool_add plugin/opencast "$JB" "$cast_oot" opencast
fi
if [ -n "$HIPC" ]; then
  # Multiple projects use a directory called libr4d. Key builds by target.
  for lib in $devlibs; do
    if [ "$lib" != libr4d ]; then pool_add "$(dir_of "$lib")" "$JB" "$H" "$lib"; fi
  done
fi
for d in $dirs; do pool_add "$d" "$JB" "$H" "$d"; done
for d in $small; do
  case "$d" in plugin/*) ;; *) pool_add "$d" 2 "$H" "$(basename "$d")" ;; esac
done
say "building $(printf '%s' "$pool" | grep -c .) plugin directories against the installed package, at most $PB compile jobs at once"
pool_run
for d in $dirs $small; do install_one "$d"; done
if [ -n "$HIPC" ]; then
  for lib in $devlibs; do install_one "$(dir_of "$lib")" "$lib"; done
fi

# 1. The same plugins, file for file.
sets() {
  for k in kernels architectures quantizers; do
    [ -d "$1/$k" ] && (cd "$1/$k" && ls *.$SO 2>/dev/null | sed "s|^|$k/|")
  done | sort
}
want=$(sets "$B/radiance_home")
if [ -z "$HIPC" ]; then
  for d in $devlibs; do want=$(printf '%s\n' "$want" | grep -v "^kernels/$d\.$SO\$" || true); done
fi
have=$(sets "$H")
if [ "$want" != "$have" ]; then
  say "in-tree:"; say "$want"; say "out of tree:"; say "$have"
  fail "the out-of-tree home does not hold the plugins the tree's build does"
fi
say "1. same plugins: $(printf '%s\n' "$have" | wc -l | tr -d ' ') files"

# 2. The same vocabulary, op for op.
for so in "$H"/kernels/*.$SO; do
  n=$(basename "$so")
  "$B/bin/rad-schemas" "$B/radiance_home/kernels/$n" > "$W/schemas.tree.$n.txt"
  "$B/bin/rad-schemas" "$so" > "$W/schemas.oot.$n.txt"
  cmp -s "$W/schemas.tree.$n.txt" "$W/schemas.oot.$n.txt" ||
    fail "$n declares a different vocabulary out of tree (diff $W/schemas.*.$n.txt)"
done
say "2. same schemas"

if [ -n "$HIPC" ] && [ -f "$B/radiance_home_q4g/kernels/q4g_kernels.$SO" ]; then
  q4g="kernels/q4g_kernels.$SO"
  [ "$(sets "$H-q4g")" = "$q4g" ] || fail "unexpected standalone Qwen GGUF home"
  "$B/bin/rad-schemas" "$B/radiance_home_q4g/$q4g" > "$W/schemas.tree.q4g.txt"
  "$B/bin/rad-schemas" "$H-q4g/$q4g" > "$W/schemas.oot.q4g.txt"
  cmp -s "$W/schemas.tree.q4g.txt" "$W/schemas.oot.q4g.txt" ||
    fail "q4g_kernels declares a different vocabulary out of tree"
fi

# Brilliance: libr4d_ernie55 (plugin/ernie55, RadianceErnie55's ERNIE-5.5 library) ships in a plugin home of its
# own (radiance_home_ernie55 in the tree, share/radiance-ernie55 in a package), never in the stock one compared
# above. With the tree's HIP compiler it is built against the installed package into a home of its own here,
# and that home must hold the same files as the tree's, each declaring the same vocabulary.
E="$B/radiance_home_ernie55"
if [ -n "$HIPC" ] && [ -f "$E/kernels/libr4d_ernie55.$SO" ]; then
  # Brilliance: built by the pool above, into a home of its own.
  pool_built libr4d_ernie55 plugin/ernie55/libr4d_ernie55
  install_one plugin/ernie55/libr4d_ernie55
  [ "$(sets "$E")" = "$(sets "$EH")" ] ||
    fail "the ERNIE-5.5 home differs out of tree: in-tree $(sets "$E" | tr '\n' ' '); out of tree $(sets "$EH" | tr '\n' ' ')"
  for so in "$EH"/kernels/*.$SO; do
    n=$(basename "$so")
    "$B/bin/rad-schemas" "$E/kernels/$n" > "$W/schemas.tree.$n.txt"
    "$B/bin/rad-schemas" "$so" > "$W/schemas.oot.$n.txt"
    cmp -s "$W/schemas.tree.$n.txt" "$W/schemas.oot.$n.txt" ||
      fail "$n declares a different vocabulary out of tree (diff $W/schemas.*.$n.txt)"
  done
  say "2b. the ERNIE-5.5 home: the same plugins and schemas out of tree"
fi

if [ -n "$WIN" ]; then
  Q="$B/radiance_home_qwen4"
  if [ -n "$HIPC" ] && [ -f "$Q/kernels/libr4d_qwen4.dll" ]; then
    pool_built libr4d_qwen4 plugin/qwen4/libr4d_qwen4
    install_one plugin/qwen4/libr4d_qwen4
    [ "$(sets "$Q")" = "$(sets "$QH")" ] || fail "Qwen4 home differs out of tree"
    "$B/bin/rad-schemas" "$Q/kernels/libr4d_qwen4.dll" > "$W/qwen4.tree.schemas"
    "$B/bin/rad-schemas" "$QH/kernels/libr4d_qwen4.dll" > "$W/qwen4.oot.schemas"
    cmp -s "$W/qwen4.tree.schemas" "$W/qwen4.oot.schemas" || fail "Qwen4 schemas differ out of tree"
    say "2c. the Qwen4 home: the same plugins and schemas out of tree"
  fi
  cast_home="$B/radiance_home_opencast"
  pool_built opencast plugin/opencast
  install_one plugin/opencast
  [ "$(sets "$cast_home")" = "$(sets "$cast_oot")" ] || fail "OpenCast home differs out of tree"
  "$B/bin/rad-schemas" "$cast_home/kernels/opencast.dll" > "$W/opencast.tree.schemas"
  "$B/bin/rad-schemas" "$cast_oot/kernels/opencast.dll" > "$W/opencast.oot.schemas"
  cmp -s "$W/opencast.tree.schemas" "$W/opencast.oot.schemas" || fail "OpenCast schemas differ out of tree"
  # Looper keeps its replacement architecture outside the stock home.
  L="$P/share/radiance-looper"
  [ -f "$L/kernels/loopk.dll" ] && [ -f "$L/architectures/qwen4exp_fp8.dll" ] || fail "incomplete installed Looper home"
  [ "$(sets "$B/radiance_home_looper")" = "$(sets "$L")" ] || fail "installed Looper home differs"
  "$P/bin/rad-schemas" "$L/kernels/loopk.dll" > "$W/loopk.schemas"
  run "$W/logs/looper.log" env HIP_VISIBLE_DEVICES=-1 "$P/bin/rad-info" --plugins --home "$L;$P/share/radiance"
  grep -q 'qwen4exp_fp8.*+looper' "$W/logs/looper.log" || fail "installed Looper architecture did not shadow stock"
  say "2d. installed Looper home: loopk and the shadowing Qwen4 architecture"
fi

# 3. The same registration, from each home alone. No card: the test must not depend on one, and
# must not touch one a server is using.
listing() {
  HIP_VISIBLE_DEVICES=-1 "$P/bin/rad-info" --plugins --home "$1" 2>/dev/null |
    grep -v '^plugins on' | grep -v "^     $ABS"
}
tree_list=$(listing "$B/radiance_home")
if [ -z "$HIPC" ]; then
  for d in $devlibs; do tree_list=$(printf '%s\n' "$tree_list" | grep -v " $d " || true); done
fi
oot_list=$(listing "$H")
# The in-tree list numbers a device library's position when it is left out above; compare without the order
# column and check the order separately by name.
strip() { printf '%s\n' "$1" | sed 's/^ *[0-9]* //'; }
if [ "$(strip "$tree_list")" != "$(strip "$oot_list")" ]; then
  say "in-tree:"; say "$tree_list"; say "out of tree:"; say "$oot_list"
  fail "the plugins register differently out of tree"
fi
say "3. same registration:"
say "$oot_list"

# 4. The installed tools serve from the out-of-tree home. The replay runs every library its home
# holds, so it is given the out-of-tree home less its device libraries, which have no card here.
HH="$W/hosthome"
mkdir -p "$HH/kernels"
if [ -n "$WIN" ]; then
  # Brilliance: copies. A symbolic link on Windows needs Developer Mode or an elevated process, and
  # Git for Windows' ln -s copies anyway unless MSYS=winsymlinks asks for one, then fails without
  # the privilege. The replay reads the same files either way.
  for k in architectures quantizers; do [ -d "$H/$k" ] && cp -R "$H/$k" "$HH/$k"; done
  for so in "$H"/kernels/*.$SO; do
    is_dev "$(basename "$so" .$SO)" || cp "$so" "$HH/kernels/"
  done
else
for k in architectures quantizers; do [ -d "$H/$k" ] && ln -s "$H/$k" "$HH/$k"; done
for so in "$H"/kernels/*.so; do
  is_dev "$(basename "$so" .so)" || ln -s "$so" "$HH/kernels/"
done
fi
# A fixed --max-bytes, so which cases run does not depend on the memory free at the start.
run "$W/logs/kbench.log" env HIP_VISIBLE_DEVICES=-1 RADIANCE_HOME="$HH" \
    "$P/bin/rad-kbench" --fixture "$P/share/radiance/kernels.rkb" --max-cases 1 \
    --max-bytes 2048 --op rmsnorm --op quant_act_fp8 --op silu_mul
grep -E "passed|failed" "$W/logs/kbench.log" | tail -3
# rad-kbench fails only on a case that ran and failed, so a replay that skipped every case would
# pass unseen: its summary must name at least one passed case and no failed one.
sum=$(grep -E '^[0-9]+ checked, [0-9]+ passed, [0-9]+ failed' "$W/logs/kbench.log" | tail -1)
n_pass=$(printf '%s\n' "$sum" | sed -nE 's/^[0-9]+ checked, ([0-9]+) passed, ([0-9]+) failed.*/\1/p')
n_fail=$(printf '%s\n' "$sum" | sed -nE 's/^[0-9]+ checked, ([0-9]+) passed, ([0-9]+) failed.*/\2/p')
[ -n "$n_pass" ] && [ "$n_pass" -gt 0 ] && [ "$n_fail" -eq 0 ] ||
  fail "the installed rad-kbench replay checked nothing or failed: '$sum' (log: $W/logs/kbench.log)"
say "4. the installed rad-kbench replays fixture ops from the out-of-tree home: $(ls "$HH/kernels" | tr '\n' ' ')"

# 5. The device library's machine code, against the tree's, object by object. A code object also
# carries its compilation unit's ID, which rad_add_plugin names from the plugin and the source's
# path inside it rather than leaving clang to hash the build directory into it
# (cmake/RadAddPlugin.cmake) -- so the instructions (.text), the kernel descriptors and the rest of
# the read-only data agree between the two builds wherever each was made, unless the flags that
# reach the device compiler differ.
#
# THE DESCRIPTORS ARE COMPARED BY NAME, NOT AS .rodata's BYTES. The compiler lays them out in an
# order that changes from one run of the same command to the next -- ROCm 7's clang does it to the
# eight instances of the template in r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip -- and each holds
# its kernel's entry as an offset from itself, so the section's bytes differ while every kernel and
# every descriptor is the same. Each descriptor is read by its symbol, its entry resolved to the
# address in .text it names, and the rest of .rodata is compared with the descriptors blanked.
if [ -n "$HIPC" ]; then
  L=$(dirname "$HIPC")
  for t in llvm-objcopy llvm-readelf clang-offload-bundler; do
    [ -x "$L/$t" ] || fail "no $t beside $HIPC"
  done
  mkdir -p "$W/co"
  fatbin() {   # fatbin OBJ -- its fat binary into $W/co/fb; false for a source with no kernels
    "$L/llvm-objcopy" --dump-section .hip_fatbin="$W/co/fb" "$1" /dev/null 2>/dev/null
  }
  # Brilliance: upstream's descriptors(), unchanged but for its name. descriptors() below gives the
  # same text and blanks the same bytes with a fixed number of processes an object; this one is
  # kept to check that on the first object of each library that has descriptors (crosscheck).
  descriptors_each() {   # descriptors_each CO RODATA -- each descriptor by name; blanks it in RODATA
    set -- "$1" "$2" $("$L/llvm-readelf" -SW "$1" |
                       awk '{ for (i = 1; i < NF; ++i) if ($i == ".rodata") print $(i + 2), $(i + 3) }')
    [ $# -eq 4 ] || return 0
    base=$((0x$3)); foff=$((0x$4))
    "$L/llvm-readelf" -sW "$1" | awk '$4 == "OBJECT" && $8 ~ /\.kd$/ { print $2, $3, $8 }' |
      sort -u -k3 |
      while read -r val size name; do
        a=$((0x$val)); o=$((foff + a - base))
        e=$(od -An -t d8 -j $((o + 16)) -N 8 "$1" | tr -d ' ')
        printf '%s %s entry=%x %s %s\n' "$name" "$size" $((a + e)) \
          "$(od -An -v -t x1 -j "$o" -N 16 "$1" | tr -d ' \n')" \
          "$(od -An -v -t x1 -j $((o + 24)) -N $((size - 24)) "$1" | tr -d ' \n')"
        dd if=/dev/zero of="$2" bs=1 seek=$((a - base)) count="$size" conv=notrunc 2>/dev/null
      done
  }
  descriptors() {   # descriptors CO RODATA -- each descriptor by name; blanks it in RODATA
    set -- "$1" "$2" $("$L/llvm-readelf" -SW "$1" |
                       awk '{ for (i = 1; i < NF; ++i) if ($i == ".rodata") print $(i + 2), $(i + 3) }')
    [ $# -eq 4 ] || return 0
    base=$((0x$3)); foff=$((0x$4))
    # Brilliance: one od for all of an object's descriptors, cut apart by one awk, and one dd per
    # run of adjacent descriptors, where upstream spawns three od, three tr and a dd for each one.
    # Git for Windows' sh takes tens of milliseconds to start a process, and the device libraries
    # hold over 13,000 descriptors: upstream's loop took about 0.2 s a descriptor there, an hour
    # and a half a HIP tree (2026-12-20). The fields, their order, the text and the blanked bytes
    # are upstream's.
    "$L/llvm-readelf" -sW "$1" | awk '$4 == "OBJECT" && $8 ~ /\.kd$/ { print $2, $3, $8 }' |
      sort -u -k3 > "$W/co/kd"
    klo=; khi=0
    while read -r val size name; do   # each one's file offset, size, name, address, .rodata offset
      ka=$((0x$val)); ko=$((foff + ka - base))
      { [ -z "$klo" ] || [ "$ko" -lt "$klo" ]; } && klo=$ko
      [ $((ko + size)) -gt "$khi" ] && khi=$((ko + size))
      printf '%s %s %s %s %s\n' "$ko" "$size" "$name" "$ka" $((ka - base))
    done < "$W/co/kd" > "$W/co/kd2"
    [ -n "$klo" ] || return 0
    od -An -v -t x1 -j "$klo" -N $((khi - klo)) "$1" |
      awk -v lo="$klo" '
        NR == FNR { n++; at[n] = $1 - lo; sz[n] = $2; nm[n] = $3; ad[n] = $4; rel[n] = $5; next }
        { for (i = 1; i <= NF; ++i) b[nb++] = $i }
        END {   # "D name size address entry-word head tail" each, then "Z offset count" each run
          for (k = 1; k <= n; ++k) {
            r = at[k]; h = ""; e = ""; t = ""
            for (i = 0; i < 16; ++i) h = h b[r + i]
            for (i = 23; i >= 16; --i) e = e b[r + i]
            for (i = 24; i < sz[k]; ++i) t = t b[r + i]
            print "D", nm[k], sz[k], ad[k], e, h, t
            for (i = 0; i < sz[k]; ++i) z[rel[k] + i] = 1
            if (k == 1 || rel[k] < zlo) zlo = rel[k]
            if (k == 1 || rel[k] + sz[k] > zhi) zhi = rel[k] + sz[k]
          }
          for (i = zlo; i < zhi; ++i)
            if ((i in z) && !((i - 1) in z)) s = i
            else if (!(i in z) && ((i - 1) in z)) print "Z", s, i - s
          if ((zhi - 1) in z) print "Z", s, zhi - s
        }' "$W/co/kd2" - |
      while read -r tag f1 f2 f3 f4 f5 f6; do
        if [ "$tag" = Z ]; then
          dd if=/dev/zero of="$2" bs=1 seek="$f1" count="$f2" conv=notrunc 2>/dev/null
          continue
        fi
        # The entry's offset is a signed 64-bit word (upstream's od -t d8), here in big-endian hex.
        keh=$((0x${f4%????????})); kel=$((0x${f4#????????}))
        if [ "$keh" -ge 2147483648 ]; then
          ke=$((-((4294967295 - keh) * 4294967296 + (4294967295 - kel) + 1)))
        else
          ke=$((keh * 4294967296 + kel))
        fi
        printf '%s %s entry=%x %s %s\n' "$f1" "$f2" $((f3 + ke)) "$f5" "$f6"
      done
  }
  code() {     # code OBJ TARGET -- checksums of that target's instructions, its descriptors by
               # name, and the rest of its read-only data
    fatbin "$1"
    "$L/clang-offload-bundler" --type=o --input="$W/co/fb" --unbundle --targets="$2" \
        --output="$W/co/co"
    for sec in .text .rodata; do
      "$L/llvm-objcopy" --dump-section "$sec=$W/co/$sec" "$W/co/co" /dev/null 2>/dev/null ||
        : > "$W/co/$sec"
    done
    cksum < "$W/co/.text"
    descriptors "$W/co/co" "$W/co/.rodata" | cksum
    cksum < "$W/co/.rodata"
  }
  crosscheck() {   # crosscheck OBJ TARGET -- Brilliance: descriptors() against upstream's loop on that
                   # code object, text and blanked bytes; prints how many descriptors it holds
    fatbin "$1"
    "$L/clang-offload-bundler" --type=o --input="$W/co/fb" --unbundle --targets="$2" \
        --output="$W/co/xco"
    "$L/llvm-objcopy" --dump-section ".rodata=$W/co/x1" "$W/co/xco" /dev/null 2>/dev/null ||
      : > "$W/co/x1"
    cp "$W/co/x1" "$W/co/x2"
    descriptors_each "$W/co/xco" "$W/co/x1" > "$W/co/x1.txt"
    descriptors "$W/co/xco" "$W/co/x2" > "$W/co/x2.txt"
    cmp -s "$W/co/x1.txt" "$W/co/x2.txt" && cmp -s "$W/co/x1" "$W/co/x2" || return 1
    wc -l < "$W/co/x1.txt" | tr -d ' '
  }
  for lib in $devlibs; do
    td="$B/$(dir_of $lib)/CMakeFiles/$lib.dir"
    od="$W/b/$lib/CMakeFiles/$lib.dir"
    [ "$(find "$td" -name "*.hip.$OBJ" | wc -l)" = "$(find "$od" -name "*.hip.$OBJ" | wc -l)" ] ||
      fail "$lib compiles a different set of HIP sources out of tree"
    n=0; xc=
    # One path a line, read whole: a checkout path with a space ("Brilliance 2") must not split.
    # A here-document, not a pipe, so `n` counts in this shell.
    while IFS= read -r o; do
      [ -n "$o" ] || continue
      rel="${o#$td/}"
      f=$(basename "$o")
      # Brilliance: a source outside the library's directory (pearce_r4d builds ../../../libr4d/r4d_ds41_elem.hip)
      # is named in the tree from its path under the tree's top (__/__/__/libr4d/...), but out of tree, where it
      # lies outside the project, from its absolute path (C_/Users/.../libr4d/...). Its twin is the one object
      # whose path ends in the same directories past the __ segments.
      orel=$rel
      case "$rel" in
        __/*)
          orel=$(cd "$od" && find . -path "*/$(printf '%s' "$rel" | sed 's|^\(__/\)*||')" | sed 's|^\./||')
          [ -n "$orel" ] && [ "$(printf '%s\n' "$orel" | wc -l)" -eq 1 ] || orel=$rel ;;
      esac
      [ -f "$od/$orel" ] || fail "$lib's $rel has no out-of-tree twin"
      if ! fatbin "$o"; then
        if fatbin "$od/$orel"; then fail "$lib's $rel has device code out of tree only"; fi
        continue
      fi
      for t in $("$L/clang-offload-bundler" --type=o --input="$W/co/fb" --list | grep -v '^host-'); do
        if [ -z "$xc" ]; then
          x=$(crosscheck "$o" "$t") ||
            fail "$lib's $rel: descriptors() and upstream's loop disagree (cmp $W/co/x1.txt $W/co/x2.txt)"
          [ "$x" -gt 0 ] && xc="$x descriptors in $rel"
        fi
        [ "$(code "$o" "$t")" = "$(code "$od/$orel" "$t")" ] ||
          fail "$lib's $rel compiles to different device code for $t out of tree"
        n=$((n + 1))
      done
    done <<FINDS
$(find "$td" -name "*.hip.$OBJ" | sort)
FINDS
    say "5. $lib's device code is the tree's: $n code objects, the same instructions and descriptors"
    # Brilliance: which object checked descriptors() against upstream's loop.
    [ -z "$xc" ] || say "   descriptors() matches upstream's loop on $xc"
  done
fi
say "PASS"
