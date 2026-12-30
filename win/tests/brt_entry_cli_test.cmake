# Brilliance (BRT W1): the entry classes of win/brt/entry-classes.tsv, run on the real executables
# of a host build (no HIP runtime in it, every device hidden). One process a case; the private
# selector (BRL_BRT_PRIVATE_IMPL) is set per case and cleared otherwise.
#   host  radiance (the console, --ppc-probe, a --ppc-rank command line, --service in a console with
#         the selector from its --env-from-file) and rad-convert reject a nonempty selector,
#         including the retired reference value, before reading the command line.
#   gate  rad-info --plugins, rad-kbench and rad-sidecar with a recipe: on a command line that
#         reaches the device (the unset run proves it: the plugin list, the no-card skip, the
#         quantizer load), `candidate` and an unknown value end the process with exit 2 and the
#         gate's "E brt:" line, and nothing of the tool's own answer.
#   none  rad-yaml, rad-info on a container, rad-tokcheck, rad-schemas, rad-sidecar --mmproj and,
#         when built, rad-warm-bench and rad-gbnf-check: the same command line answers identically
#         with the selector unset, `candidate` and `bogus`, with its own recorded exit, and says
#         nothing of it.
# Every run must end by exiting: a crash (a Windows exception status such as 0xC0000409), a launch
# failure or the timeout fails the test whatever the case expects, even when every selector ends
# the same way.
# radiance --list-cards, --send-ctrl-break and --service-config are list_cards_selector_cli_test's.
# Refused in a HIP build: run there, the unset cases would start the HIP runtime.
#   cmake -DRADIANCE=<exe> -DRAD_CONVERT=<exe> -DRAD_INFO=<exe> -DRAD_KBENCH=<exe>
#         -DRAD_SIDECAR=<exe> -DRAD_YAML=<exe> -DRAD_TOKCHECK=<exe> -DRAD_SCHEMAS=<exe>
#         [-DRAD_WARM_BENCH=<exe>] [-DRAD_GBNF_CHECK=<exe>] -DPLUGINS=<plugin home> -DWORK=<folder>
#         -DHIP=<ON|OFF> -P brt_entry_cli_test.cmake
cmake_minimum_required(VERSION 3.24)
set(required RADIANCE RAD_CONVERT RAD_INFO RAD_KBENCH RAD_SIDECAR RAD_YAML RAD_TOKCHECK RAD_SCHEMAS)
foreach(v ${required} PLUGINS WORK)
  if(NOT ${v})
    message(FATAL_ERROR "usage: cmake -D<TOOL>=<exe> ... -DPLUGINS=<plugin home> -DWORK=<folder> "
                        "-DHIP=<ON|OFF> -P brt_entry_cli_test.cmake (no ${v})")
  endif()
endforeach()
if(NOT DEFINED HIP)
  message(FATAL_ERROR "-DHIP=<ON|OFF> is required")
endif()
if(HIP)
  message(FATAL_ERROR "a host build only (HIP=${HIP}): the unset cases would start the HIP runtime")
endif()
if(NOT "$ENV{HIP_VISIBLE_DEVICES}" STREQUAL "-1")
  message(FATAL_ERROR "HIP_VISIBLE_DEVICES must be -1 (the test's ENVIRONMENT): this test uses no card")
endif()
set(optional RAD_WARM_BENCH RAD_GBNF_CHECK)
foreach(v ${required} ${optional})
  if(NOT ${v})
    continue()
  endif()
  if(NOT EXISTS "${${v}}")
    message(FATAL_ERROR "no ${${v}}")
  endif()
  # A host build has no HIP runtime beside its executables; one that does is a HIP build.
  get_filename_component(dir "${${v}}" DIRECTORY)
  if(EXISTS "${dir}/amdhip64_7.dll")
    message(FATAL_ERROR "${dir} carries amdhip64_7.dll, so this is a HIP build whatever HIP says: "
                        "this test runs in a host build only")
  endif()
endforeach()
if(NOT EXISTS "${PLUGINS}/kernels/libref.dll" OR NOT IS_DIRECTORY "${PLUGINS}/quantizers")
  message(FATAL_ERROR "${PLUGINS} has no kernels/libref.dll or no quantizers folder: the gate cases "
                      "need a plugin and a quantizer to load")
endif()

string(RANDOM LENGTH 12 run_id)
set(WORK "${WORK}/${run_id}")
file(MAKE_DIRECTORY "${WORK}")
# The test's ENVIRONMENT points RADIANCE_HOME at an empty folder of its own: nothing but what a case
# names (--home, a file) is loaded.
if(NOT "$ENV{RADIANCE_HOME}" STREQUAL "")
  file(MAKE_DIRECTORY "$ENV{RADIANCE_HOME}")
endif()
set(sel BRL_BRT_PRIVATE_IMPL)
set(why_candidate "BRL_BRT_PRIVATE_IMPL is retired")
set(why_bogus "BRL_BRT_PRIVATE_IMPL is retired")
set(passed 0)

# One run with the selector set to `value` (UNSET: not in the environment). Sets rc, out and err
# (carriage returns dropped) in the caller's scope.
function(run exe value)
  if(value STREQUAL "UNSET")
    unset(ENV{${sel}})
  else()
    set(ENV{${sel}} "${value}")
  endif()
  execute_process(COMMAND "${exe}" ${ARGN} WORKING_DIRECTORY "${WORK}" TIMEOUT 120
                  RESULT_VARIABLE code OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
  unset(ENV{${sel}})
  string(REPLACE "\r" "" stdout "${stdout}")
  string(REPLACE "\r" "" stderr "${stderr}")
  # These commands have a small set of defined exits. Reject launch errors, timeouts,
  # aborts and exception statuses even if every selector produces the same failure.
  if(NOT code MATCHES "^(0|1|2|77)$")
    set(rc "${code}")
    set(out "${stdout}")
    set(err "${stderr}")
    string(REPLACE ";" " " args "${ARGN}")
    fail("${exe} ${args}, selector ${value}: did not exit (a crash, a launch failure or the timeout)")
  endif()
  set(rc "${code}" PARENT_SCOPE)
  set(out "${stdout}" PARENT_SCOPE)
  set(err "${stderr}" PARENT_SCOPE)
endfunction()

function(fail what)
  message(FATAL_ERROR "${what}\n  exit: ${rc}\n  stdout:\n${out}\n  stderr:\n${err}")
endfunction()

function(pass what)
  math(EXPR n "${passed} + 1")
  set(passed ${n} PARENT_SCOPE)
  message(STATUS "pass: ${what}")
endfunction()

function(has text part out)
  string(FIND "${text}" "${part}" at)
  if(at EQUAL -1)
    set(${out} FALSE PARENT_SCOPE)
  else()
    set(${out} TRUE PARENT_SCOPE)
  endif()
endfunction()

# The selector's reason for `value` as `who` gives it ("E brt: " for the gate).
function(reason who value out)
  if(value STREQUAL "candidate")
    set(${out} "${who}${why_candidate}" PARENT_SCOPE)
  else()
    set(${out} "${who}${why_bogus}" PARENT_SCOPE)
  endif()
endfunction()

# Nothing of the selector anywhere in the run's output.
function(silent what)
  has("${out}${err}" "BRL_BRT" a)
  has("${out}${err}" "E brt:" b)
  if(a OR b)
    fail("${what}: the selector was mentioned")
  endif()
endfunction()

# A host entry refuses `value`: exit 2, nothing on stdout, its own reason on stderr, never the lazy
# gate's line and never the usage text given.
function(host_refuses what who usage exe)
  foreach(value reference candidate bogus)
    reason("${who}: " ${value} why)
    run("${exe}" ${value} ${ARGN})
    has("${err}" "${why}" has_why)
    has("${err}" "E brt:" has_gate)
    set(has_usage FALSE)
    if(NOT usage STREQUAL "")
      has("${out}${err}" "${usage}" has_usage)
    endif()
    if(NOT rc STREQUAL "2" OR NOT out STREQUAL "" OR NOT has_why OR has_gate OR has_usage)
      fail("${what}, selector ${value}: expected exit 2, nothing on stdout and [${why}] on stderr, "
           "without the gate's E brt: line or the usage")
    endif()
    pass("${what}, selector ${value}: refused at entry")
  endforeach()
  set(passed ${passed} PARENT_SCOPE)
endfunction()

# A gate tool stops at its first device call for `value`: exit 2, the gate's line, and none of
# `answer` (the tool's own output when it gets past the gate).
function(gate_refuses what answer exe)
  foreach(value reference candidate bogus)
    reason("E brt: " ${value} why)
    run("${exe}" ${value} ${ARGN})
    has("${err}" "${why}" has_why)
    has("${out}${err}" "${answer}" has_answer)
    if(NOT rc STREQUAL "2" OR NOT has_why OR has_answer)
      fail("${what}, selector ${value}: expected exit 2 with [${why}] and nothing of [${answer}]")
    endif()
    pass("${what}, selector ${value}: refused at the gate")
  endforeach()
  set(passed ${passed} PARENT_SCOPE)
endfunction()

# A host-only helper answers the same whatever the selector says, and never of it. `stop_text`
# must not appear (its usage: the command line is meant to get past it). The unset run must exit
# `expect` exactly and, when `say` is not empty, write it on stderr.
function(same what stop_text expect say exe)
  run("${exe}" UNSET ${ARGN})
  set(rc0 "${rc}")
  set(out0 "${out}")
  set(err0 "${err}")
  silent("${what}, selector unset")
  has("${out}${err}" "${stop_text}" stopped)
  if(stopped)
    fail("${what}: the command line stopped at [${stop_text}], which proves nothing")
  endif()
  if(NOT rc STREQUAL "${expect}")
    fail("${what}, selector unset: expected exit ${expect}")
  endif()
  if(NOT say STREQUAL "")
    has("${err}" "${say}" said)
    if(NOT said)
      fail("${what}, selector unset: expected [${say}] on stderr")
    endif()
  endif()
  foreach(value reference candidate bogus)
    run("${exe}" ${value} ${ARGN})
    silent("${what}, selector ${value}")
    if(NOT rc STREQUAL rc0 OR NOT out STREQUAL out0 OR NOT err STREQUAL err0)
      fail("${what}, selector ${value}: answered differently from the selector unset (exit ${rc0})\n"
           "  unset stdout:\n${out0}\n  unset stderr:\n${err0}")
    endif()
  endforeach()
  pass("${what}: the same answer (exit ${rc0}) with the selector unset, reference, candidate and bogus")
  set(passed ${passed} PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------- host: radiance
set(flags_usage "radiance takes its settings")
foreach(value UNSET)
  run("${RADIANCE}" ${value} --help)
  silent("radiance --help, selector ${value}")
  if(NOT rc STREQUAL "0" OR out STREQUAL "")
    fail("radiance --help, selector ${value}: expected exit 0 and the key reference on stdout")
  endif()
  pass("radiance --help, selector ${value}")
endforeach()
host_refuses("radiance --help" radiance "" "${RADIANCE}" --help)
# A command line radiance does not take: its own refusal unset, the selector's reason first otherwise.
run("${RADIANCE}" UNSET --no-such-flag)
has("${err}" "${flags_usage}" ok)
if(NOT rc STREQUAL "2" OR NOT ok)
  fail("radiance --no-such-flag, selector unset: expected exit 2 with [${flags_usage}]")
endif()
silent("radiance --no-such-flag, selector unset")
pass("radiance --no-such-flag, selector unset: its own refusal")
host_refuses("radiance --no-such-flag" radiance "${flags_usage}" "${RADIANCE}" --no-such-flag)

# --ppc-probe counts the cards through dispatch (the host backend here, HIP absent).
run("${RADIANCE}" UNSET --ppc-probe)
has("${out}" "ppc-probe total=" ok)
if(NOT ok OR NOT rc MATCHES "^[01]$")
  fail("radiance --ppc-probe, selector unset: expected its ppc-probe line")
endif()
silent("radiance --ppc-probe, selector unset")
pass("radiance --ppc-probe, selector unset")
host_refuses("radiance --ppc-probe" radiance "" "${RADIANCE}" --ppc-probe)

# A rank's command line (the supervisor's form); its profile is not there, so the reference stops
# at reading it, and a refused selection stops before.
set(no_profile "${WORK}/no-such-profile.yaml")
run("${RADIANCE}" UNSET --ppc-rank 1 --config "${no_profile}")
silent("radiance --ppc-rank 1, selector unset")
if(NOT rc STREQUAL "2")
  fail("radiance --ppc-rank 1 with no profile, selector unset: expected a refusal")
endif()
pass("radiance --ppc-rank 1, selector unset: stops at its profile (exit ${rc})")
host_refuses("radiance --ppc-rank 1" radiance "" "${RADIANCE}" --ppc-rank 1 --config "${no_profile}")

# --service from a console runs as the service would: its --env-from-file sets the variable, then the
# engine's entry decides the selection. The selector is not in the parent's environment here: only
# the file names it. Everything the service says goes to its --log.
file(MAKE_DIRECTORY "${WORK}/service")
foreach(value reference candidate bogus)
  set(value_file "${WORK}/service/${value}.txt")
  set(log "${WORK}/service/${value}.log")
  file(WRITE "${value_file}" "${value}")
  run("${RADIANCE}" UNSET --service brt-entry-cli --config "${no_profile}" --log "${log}"
      --env-from-file "${sel}=${value_file}")
  set(text "")
  if(EXISTS "${log}")
    file(READ "${log}" text)
  endif()
  has("${text}" "${sel} set from" set_from)
  set(what "radiance --service in a console, selector ${value} from --env-from-file")
  if(NOT set_from)
    fail("${what}: the service did not set ${sel} from its file\n  log:\n${text}")
  endif()
  reason("radiance: " ${value} why)
  has("${text}" "${why}" has_why)
  if(NOT rc STREQUAL "2" OR NOT has_why)
    fail("${what}: expected exit 2 and [${why}] in its log\n  log:\n${text}")
  endif()
  pass("${what}: refused at entry")
endforeach()

# ---------------------------------------------------------------- host: rad-convert
set(missing "${WORK}/no-such-checkpoint")
set(converted "${WORK}/converted.rad")
run("${RAD_CONVERT}" UNSET "${missing}" -o "${converted}")
silent("rad-convert on a missing checkpoint, selector unset")
has("${out}${err}" "usage: rad-convert" ok)
if(NOT rc STREQUAL "1" OR ok OR EXISTS "${converted}")
  fail("rad-convert on a missing checkpoint, selector unset: expected its own failure, no usage, no output")
endif()
pass("rad-convert on a missing checkpoint, selector unset: fails on the input (exit ${rc})")
host_refuses("rad-convert on a missing checkpoint" rad-convert "usage: rad-convert"
             "${RAD_CONVERT}" "${missing}" -o "${converted}")
if(EXISTS "${converted}")
  fail("rad-convert wrote ${converted}")
endif()

# ---------------------------------------------------------------- gate tools
set(listing "plugins on ")
foreach(value UNSET)
  run("${RAD_INFO}" ${value} --plugins --home "${PLUGINS}")
  has("${out}" "${listing}" ok)
  silent("rad-info --plugins, selector ${value}")
  if(NOT rc STREQUAL "0" OR NOT ok)
    fail("rad-info --plugins, selector ${value}: expected exit 0 and the plugin list")
  endif()
  pass("rad-info --plugins, selector ${value}: the plugin list")
endforeach()
gate_refuses("rad-info --plugins" "${listing}" "${RAD_INFO}" --plugins --home "${PLUGINS}")

set(skip_line "rad-kbench: no card is visible")
run("${RAD_KBENCH}" UNSET --home "${PLUGINS}" --skip-without-card)
has("${out}" "${skip_line}" ok)
silent("rad-kbench --skip-without-card, selector unset")
if(NOT rc STREQUAL "77" OR NOT ok)
  fail("rad-kbench --skip-without-card, selector unset: expected the host backend's skip, exit 77")
endif()
pass("rad-kbench --skip-without-card, selector unset: asked the device, skipped (77)")
gate_refuses("rad-kbench --skip-without-card" "${skip_line}" "${RAD_KBENCH}"
             --home "${PLUGINS}" --skip-without-card)

# rad-sidecar with a rule loads the quantizers (the gate) before it opens the model, which is not
# there. The refused runs are the proof that the gate was reached: only device_gate says "E brt:".
set(sidecar "${WORK}/sidecar.rad")
set(sidecar_args "${WORK}/no-such-model.rad" -o "${sidecar}" --home "${PLUGINS}" --quant "*=ggml:type=q8_0")
run("${RAD_SIDECAR}" UNSET ${sidecar_args})
silent("rad-sidecar --quant, selector unset")
has("${out}${err}" "usage: rad-sidecar" ok)
has("${err}" "no-such-model.rad" missing_input)
if(NOT rc STREQUAL "1" OR NOT missing_input OR ok OR EXISTS "${sidecar}")
  fail("rad-sidecar --quant on a missing model, selector unset: expected a failure past its command "
       "line (no usage, no output)")
endif()
pass("rad-sidecar --quant on a missing model, selector unset: fails past its command line (exit ${rc})")
gate_refuses("rad-sidecar --quant" "usage: rad-sidecar" "${RAD_SIDECAR}" ${sidecar_args})
if(EXISTS "${sidecar}")
  fail("rad-sidecar wrote ${sidecar}")
endif()

# ---------------------------------------------------------------- host-only helpers
# Check each helper's documented or observed exit, including the missing tokenizer error.
same("rad-yaml --model m.rad --port 8001" "usage: rad-yaml" 0 "" "${RAD_YAML}"
     --model "${WORK}/m.rad" --port 8001)
same("rad-info on a missing container" "usage: rad-info" 1 "" "${RAD_INFO}" "${WORK}/no-such.rad")
same("rad-tokcheck on a missing tokenizer" "usage: rad-tokcheck" 1 "" "${RAD_TOKCHECK}"
     "${WORK}/no-such-tokenizer.json" "${WORK}/no-such-corpus.txt")
same("rad-schemas on libref" "usage: rad-schemas" 0 "" "${RAD_SCHEMAS}" "${PLUGINS}/kernels/libref.dll")
same("rad-sidecar --mmproj on a missing model" "usage: rad-sidecar" 1 "" "${RAD_SIDECAR}"
     "${WORK}/no-such-model.rad" --mmproj "${WORK}/no-such-mmproj.gguf" -o "${WORK}/mmproj.rad")
# Six more checks reject the retired reference selector at entry.
set(expected 40)
if(RAD_WARM_BENCH)
  same("rad-warm-bench on a missing container" "usage: rad-warm-bench" 1 "" "${RAD_WARM_BENCH}"
       "${WORK}/no-such.rad")
  math(EXPR expected "${expected} + 1")
endif()
if(RAD_GBNF_CHECK)
  # Its tokenizer is read first: exit 2 and its own line for that path, before any report.
  set(gbnf_tok "${WORK}/no-such-tokenizer.json")
  same("rad-gbnf-check on a missing tokenizer" "usage: rad-gbnf-check" 2
       "rad-gbnf-check: cannot read ${gbnf_tok}" "${RAD_GBNF_CHECK}"
       --tokenizer "${gbnf_tok}" --template "${WORK}/no-such-template.jinja")
  math(EXPR expected "${expected} + 1")
endif()

file(REMOVE_RECURSE "${WORK}")
message(STATUS "brt_entry_cli_test: ${passed} passed")
if(passed EQUAL 0)
  message(FATAL_ERROR "no case ran")
endif()
if(NOT passed EQUAL expected)
  message(FATAL_ERROR "brt_entry_cli_test: ${passed} cases passed, ${expected} expected")
endif()
