# Each invocation must finish during bootstrap or argument processing.
cmake_minimum_required(VERSION 3.20)
if(NOT EXE OR NOT "$ENV{HIP_VISIBLE_DEVICES}" STREQUAL "-1" OR
   NOT "$ENV{BRILLIANCE_DEVICE}" STREQUAL "host")
  message(FATAL_ERROR "Expected a host-only radiance invocation with HIP hidden")
endif()

function(expect_exit code stream fragment)
  execute_process(COMMAND "${EXE}" ${ARGN} RESULT_VARIABLE rc WORKING_DIRECTORY "${workdir}"
                  OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 10)
  string(FIND "${${stream}}" "${fragment}" found)
  if(NOT "${rc}" STREQUAL "${code}" OR found EQUAL -1 OR
     (stream STREQUAL "err" AND NOT out STREQUAL ""))
    message(FATAL_ERROR "${ARGN} returned ${rc}, expected ${code} with '${fragment}' on ${stream}\n"
                        "stdout: ${out}\nstderr: ${err}")
  endif()
endfunction()

set(workdir "${CMAKE_CURRENT_BINARY_DIR}")

# Either marker must block even an early verb, before the list-cards host
# or the normal host could report the deliberately invalid selector.
unset(ENV{BRL_BRT_PPC_BOUND})
unset(ENV{BRL_BRT_PPC_GENERATION})
set(ENV{BRL_BRT_PRIVATE_IMPL} "invalid")
foreach(marker BRL_BRT_PPC_BOUND BRL_BRT_PPC_GENERATION)
  set(ENV{${marker}} "1")
  foreach(verb --send-ctrl-break --list-cards --service-config --help)
    expect_exit(2 err "bound launch requires --config FILE --ppc-rank N" "${verb}")
  endforeach()
  unset(ENV{${marker}})
endforeach()
expect_exit(2 err "radiance --list-cards: BRL_BRT_PRIVATE_IMPL is retired" --list-cards)
expect_exit(2 err "radiance: BRL_BRT_PRIVATE_IMPL is retired" --help)
unset(ENV{BRL_BRT_PRIVATE_IMPL})

# A successful early return is distinct from continuing with a profile.
set(usage "usage: radiance --config FILE")
set(refused "radiance takes its settings from a YAML file")
expect_exit(2 err "${usage}")
expect_exit(0 out "${usage}" --help --unknown)
expect_exit(0 out "${usage}" --machine-report --json -h)
expect_exit(2 err "${refused}" --json --machine-report)
expect_exit(2 err "${refused}" --config a --config b)
expect_exit(2 err "--ppc-rank takes a rank number" --ppc-rank 64)
expect_exit(2 err "--ppc-advise DIR needs --config FILE" --ppc-advise dir --json)
expect_exit(2 err "--plan-only is a YAML setting" --plan-only --config unused)
expect_exit(2 err "usage: radiance --estimate-gpu-memory" --estimate-gpu-memory 256 --config unused)
expect_exit(2 err "GPU memory estimate requires a single-device HIP visibility mask"
            --estimate-gpu-memory 1 --config unused)

# A good DLL in both the working directory and PATH cannot rescue an isolated
# launcher. Conversely, a bad DLL in the working directory cannot shadow its
# real sibling. All writes stay in this invocation's own scratch directory.
function(check_sibling)
  get_filename_component(bin "${EXE}" DIRECTORY)
  set(original "${EXE}")
  string(RANDOM LENGTH 16 nonce)
  set(scratch "${CMAKE_CURRENT_BINARY_DIR}/entry dispatch-${nonce}")
  file(MAKE_DIRECTORY "${scratch}")
  set(EXE "${scratch}/radiance.exe")
  configure_file("${original}" "${EXE}" COPYONLY)
  set(workdir "${bin}")
  set(saved_path "$ENV{PATH}")
  set(ENV{PATH} "${bin};${saved_path}")
  expect_exit(2 err "brl_engine.dll beside radiance.exe: cannot open sibling" --help)
  file(STRINGS "${MODULES}" names)
  file(WRITE "${scratch}/brl_engine.dll" "invalid engine")
  foreach(name IN LISTS names)
    expect_exit(2 err "brl_${name}.dll beside radiance.exe: cannot open sibling" --help)
    configure_file("${bin}/brl_${name}.dll" "${scratch}/brl_${name}.dll" COPYONLY)
  endforeach()
  expect_exit(2 err "brl_engine.dll beside radiance.exe: build mismatch" --help)
  foreach(name IN LISTS names)
    set(path "${scratch}/brl_${name}.dll")
    file(WRITE "${path}" "mixed build")
    expect_exit(2 err "brl_${name}.dll beside radiance.exe: build mismatch" --help)
    configure_file("${bin}/brl_${name}.dll" "${path}" COPYONLY)
  endforeach()
  set(ENV{PATH} "${saved_path}")
  set(EXE "${original}")
  set(workdir "${scratch}")
  expect_exit(0 out "${usage}" --help)
  file(REMOVE_RECURSE "${scratch}")
endfunction()
check_sibling()
