# Brilliance (BRT W1): every executable this build makes against win/brt/entry-classes.tsv, the
# table of how each one meets the runtime host's private selector (BRL_BRT_PRIVATE_IMPL,
# win/brt/brt.h). Files are read, never run: no executable is started, no card or HIP runtime is
# asked, and the same check serves the host and the HIP build.
#
#   - The table: eight fields a row, a known class and install status, nothing empty, no entry
#     twice; each row's source exists and holds its anchor; a host row's source calls
#     process_bootstrap; an exempt-hip row's source has no brl::brt and is its executable's only row.
#   - The sources the binary check relies on: dispatch.cpp uses the gated device binding, and runtime.cpp's
#     gate prints "E brt: %s", the text found in every executable that carries the gate.
#   - The test-only accessors (win/tests/brt_test_access.h): outside win/tests, no C or C++ source
#     names HostTestAccess, LedgerTestAccess or brt_test_access.h in its code (comments are fine).
#     The one exception is a forward and a friend declaration of each, in the header of the class
#     it reaches (win/brt/brt.h, win/brt/ledger.h), and those must be there. Built-in fixtures
#     prove the check still rejects and accepts what it should. A text check, not a compiler: its
#     limits are listed at the check.
#   - The binaries: the build's own executable targets (MANIFEST, written at configure time), and
#     any other .exe beside them, never a folder below. For each, its import and delay-import tables
#     (parsed here: the HIP runtime is amdhip64*.dll) and whether it carries the gate. Then:
#       * not in the table, but imports the HIP runtime or carries the gate: fails (classify it);
#       * a host or gate row, but no gate in the binary: fails;
#       * only none rows, and the HIP runtime imported without the gate: fails (direct HIP);
#       * exempt-hip, but the gate is carried: fails (it is not exempt); in a HIP build, an
#         exempt-hip executable that no longer imports HIP fails too (a stale exemption);
#       * a host build (HIP=OFF) whose executable imports the HIP runtime fails;
#       * a packaged executable (install `package`) the build names but did not build fails.
#   Executables of the table that this build does not make (the other flavour, an option off) are
#   listed and not checked.
#
#   cmake -DTABLE=<entry-classes.tsv> -DSRC=<source root> -DMANIFEST=<brt-entry-executables.tsv>
#         -DHIP=<ON|OFF> -P brt_entry_inventory_test.cmake
cmake_minimum_required(VERSION 3.24)
if(NOT TABLE OR NOT SRC OR NOT MANIFEST OR NOT DEFINED HIP)
  message(FATAL_ERROR "usage: cmake -DTABLE=<entry-classes.tsv> -DSRC=<source root> "
                      "-DMANIFEST=<brt-entry-executables.tsv> -DHIP=<ON|OFF> "
                      "-P brt_entry_inventory_test.cmake")
endif()
foreach(f "${TABLE}" "${MANIFEST}")
  if(NOT EXISTS "${f}")
    message(FATAL_ERROR "no ${f}")
  endif()
endforeach()

set(errors "")
function(problem text)
  set(errors "${errors}  ${text}\n" PARENT_SCOPE)
endfunction()

# The text of a source file, read once.
function(source_text rel out)
  string(MD5 key "${rel}")
  set(key "brt_src_${key}")
  get_property(have GLOBAL PROPERTY "${key}" SET)
  if(NOT have)
    set(text "")
    if(EXISTS "${SRC}/${rel}" AND NOT IS_DIRECTORY "${SRC}/${rel}")
      file(READ "${SRC}/${rel}" text)
    endif()
    set_property(GLOBAL PROPERTY "${key}" "${text}")
  endif()
  get_property(text GLOBAL PROPERTY "${key}")
  set(${out} "${text}" PARENT_SCOPE)
endfunction()

function(has text part out)
  string(FIND "${text}" "${part}" at)
  if(at EQUAL -1)
    set(${out} FALSE PARENT_SCOPE)
  else()
    set(${out} TRUE PARENT_SCOPE)
  endif()
endfunction()

# ---------------------------------------------------------------- what the binary check relies on
set(marker "E brt: %s")
source_text("core/device/dispatch.cpp" dispatch)
has("${dispatch}" "return brl::brt::device().ops;" uses_binding)
source_text("win/brt/device_binding.cpp" binding)
has("${binding}" "static const DeviceBinding binding = bind();" binds_once)
has("${binding}" "DeviceBinding bind() {\n    device_gate();" gated)
if(NOT uses_binding OR NOT binds_once OR NOT gated)
  problem("Windows device dispatch must use the gated Brilliance Runtime binding")
endif()
source_text("win/brt/runtime.cpp" runtime)
has("${runtime}" "\"${marker}" ok)
if(NOT ok)
  problem("win/brt/runtime.cpp's device_gate no longer prints \"${marker}\\n\", the text this check "
          "finds the gate by: change the marker here with it")
endif()

# ---------------------------------------------------------------- the test-only accessors
# HostTestAccess reaches Host's private snapshot grant (brt.h) and LedgerTestAccess the ledger
# grant's allocation points (ledger.h). Each is defined only in win/tests/brt_test_access.h, and
# the compiler stops every caller but a friend, so production stays out as long as it never
# defines, names or includes them. This makes that rule a check. Every C and C++ source under SRC
# is read, except:
#   - win/tests, the test tree that the header serves;
#   - build output and scratch: the top-level artifacts, dist and build* folders, any folder whose
#     name starts with a dot (.git, .toolchain) and any node_modules.
# No other folder, file or line is exempt; top-level tests and vendor are read like core, win and
# plugin. In a file's code (its comments taken out, its string and character literals kept):
#   - brt_test_access.h never appears (an #include of it, whatever the path or brackets);
#   - neither name appears as a whole identifier, except in win/brt/brt.h `struct HostTestAccess;`
#     and `friend struct HostTestAccess;`, and in win/brt/ledger.h the same of LedgerTestAccess,
#     exactly one of each (fewer means the check no longer reads the header it guards).
# A text check, not a compiler. It does not expand macros (a name pasted with ## or an #include
# through a macro), skip #if 0 text (it counts, so it can only refuse more), see generated sources
# in a build folder, or check that the friend sits in the right class. Raw string literals, a
# line splice ending a // comment and a prefixed character literal such as L'"' are read as plain
# text. Its file types are the lower-case extensions in brt_access_types.

# `text` with its comments taken out: each /* */ comment leaves its newlines and a space, each //
# comment a space before its newline, so line numbers stay. String and character literals are kept
# whole, so a comment marker inside one stays text; an apostrophe right after a letter, digit or _
# is a digit separator (1'000), not a character literal.
function(brt_code_text text out)
  set(code "")
  set(rest "${text}")
  while(NOT rest STREQUAL "")
    string(REGEX MATCH "^[^/\"']+" head "${rest}")
    if(NOT head STREQUAL "")
      string(LENGTH "${head}" n)
      string(APPEND code "${head}")
      string(SUBSTRING "${rest}" ${n} -1 rest)
      continue()
    endif()
    string(SUBSTRING "${rest}" 0 2 two)
    string(SUBSTRING "${rest}" 0 1 one)
    if(two STREQUAL "//")
      string(FIND "${rest}" "\n" nl)
      if(nl EQUAL -1)
        set(rest "")
      else()
        string(SUBSTRING "${rest}" ${nl} -1 rest)
      endif()
      string(APPEND code " ")
    elseif(two STREQUAL "/*")
      string(SUBSTRING "${rest}" 2 -1 body)
      string(FIND "${body}" "*/" end)
      if(end EQUAL -1)
        set(comment "${body}")
        set(rest "")
      else()
        string(SUBSTRING "${body}" 0 ${end} comment)
        math(EXPR end "${end} + 2")
        string(SUBSTRING "${body}" ${end} -1 rest)
      endif()
      string(REGEX REPLACE "[^\n]+" "" comment "${comment}")
      string(APPEND code " ${comment}")
    else()
      set(lit "")
      if(one STREQUAL "\"")
        string(REGEX MATCH "^\"([^\"\\\\\n]|\\\\.)*\"" lit "${rest}")
      elseif(one STREQUAL "'")
        string(LENGTH "${code}" n)
        set(last "")
        if(n GREATER 0)
          math(EXPR n "${n} - 1")
          string(SUBSTRING "${code}" ${n} 1 last)
        endif()
        if(NOT last MATCHES "^[A-Za-z0-9_]$")
          string(REGEX MATCH "^'([^'\\\\\n]|\\\\.)+'" lit "${rest}")
        endif()
      endif()
      if(lit STREQUAL "")
        set(lit "${one}")   # a lone /, or a quote that opens no literal on its line
      endif()
      string(LENGTH "${lit}" n)
      string(APPEND code "${lit}")
      string(SUBSTRING "${rest}" ${n} -1 rest)
    endif()
  endwhile()
  set(${out} "${code}" PARENT_SCOPE)
endfunction()

# The line of each match of `re` in `code` (which starts with a newline, so the count of newlines
# before a position is its line number); `lead` is how many characters of a match come before the
# part that names its line. A match's last character may begin the next match.
function(brt_match_lines code re lead out)
  set(lines "")
  set(base 0)
  set(scan "${code}")
  while(TRUE)
    string(REGEX MATCH "${re}" m "${scan}")
    if(m STREQUAL "")
      break()
    endif()
    string(FIND "${scan}" "${m}" at)
    math(EXPR abs "${base} + ${at} + ${lead}")
    string(SUBSTRING "${code}" 0 ${abs} before)
    string(REGEX MATCHALL "\n" nls "${before}")
    list(LENGTH nls line)
    list(APPEND lines ${line})
    string(LENGTH "${m}" n)
    math(EXPR skip "${at} + ${n} - 1")
    if(skip LESS 1)
      set(skip 1)
    endif()
    string(SUBSTRING "${scan}" ${skip} -1 scan)
    math(EXPR base "${base} + ${skip}")
  endwhile()
  set(${out} "${lines}" PARENT_SCOPE)
endfunction()

# What is wrong with source file `rel` (a path under SRC) holding `text`, one "rel:line: why"
# a line; "" when nothing is.
function(brt_access_problems rel text out)
  set(found "")
  string(REPLACE "\r" "" text "${text}")
  brt_code_text("${text}" code)
  set(code "\n${code}\n")
  brt_match_lines("${code}" "brt_test_access\\.h" 0 lines)
  foreach(line IN LISTS lines)
    string(APPEND found "${rel}:${line}: names brt_test_access.h, which only win/tests include\n")
  endforeach()
  string(ASCII 1 mark)
  foreach(pair "HostTestAccess=win/brt/brt.h" "LedgerTestAccess=win/brt/ledger.h")
    string(REPLACE "=" ";" pair "${pair}")
    list(GET pair 0 name)
    list(GET pair 1 home)
    if(rel STREQUAL home)
      # Its two declarations, each exactly once, taken out before the names are looked for.
      foreach(form "friend" "forward")
        if(form STREQUAL "friend")
          set(re "friend[ \t\n]+struct[ \t\n]+${name}[ \t\n]*;")
          set(with "${mark}")
          set(decl "friend struct ${name};")
        else()
          set(re "\n[ \t]*struct[ \t\n]+${name}[ \t\n]*;")
          set(with "\n${mark}")
          set(decl "struct ${name};")
        endif()
        string(REGEX REPLACE "${re}" "${with}" code "${code}")
        string(REGEX MATCHALL "${mark}" n "${code}")
        list(LENGTH n n)
        string(REPLACE "${mark}" " " code "${code}")
        if(NOT n EQUAL 1)
          string(APPEND found "${rel}: ${n} ${form} declarations `${decl}`, not 1 "
                              "(the friend inside the class, the forward one before it)\n")
        endif()
      endforeach()
    endif()
    brt_match_lines("${code}" "[^A-Za-z0-9_]${name}[^A-Za-z0-9_]" 1 lines)
    foreach(line IN LISTS lines)
      string(APPEND found "${rel}:${line}: names ${name} outside a comment: only win/tests may "
                          "(and ${home} its forward and friend declarations)\n")
    endforeach()
  endforeach()
  set(${out} "${found}" PARENT_SCOPE)
endfunction()

# The fixtures: each a path, the text of a source file at it, and what the check must say of it
# (a part of a problem it reports, or "" for none).
set(fx_rels "")
function(fixture rel expect text)
  list(LENGTH fx_rels n)
  set(fx_expect_${n} "${expect}" PARENT_SCOPE)
  set(fx_text_${n} "${text}" PARENT_SCOPE)
  list(APPEND fx_rels "${rel}")
  set(fx_rels "${fx_rels}" PARENT_SCOPE)
endfunction()
fixture("core/fx_include.cpp" "core/fx_include.cpp:2: names brt_test_access.h" [==[
#include <cstdint>
#include "brt_test_access.h"
]==])
fixture("plugin/fx/fx_include.h" "plugin/fx/fx_include.h:3: names brt_test_access.h" [==[
// The test accessors: not here.
#pragma once
#include <win/tests/brt_test_access.h>   /* refused */
]==])
fixture("win/brt/runtime.cpp" "win/brt/runtime.cpp:3: names HostTestAccess" [==[
/* The snapshot grant: win/tests only, through HostTestAccess. */
static brl::brt::Admission grab(brl::brt::Host& h) {
    return brl::brt::HostTestAccess::reserve(h, 1, {}, {});
}
]==])
fixture("core/fx_define.h" "core/fx_define.h:3: names LedgerTestAccess" [==[
#pragma once
namespace brl::brt {
struct LedgerTestAccess {
    static void set_counters(Ledger&) {}
};
}
]==])
fixture("win/os/fx_markers.cpp" "win/os/fx_markers.cpp:2: names LedgerTestAccess" [==[
// A string holding comment markers does not hide the code after it.
const char* u = "http://x/*"; brl::brt::LedgerTestAccess::set_counters(l, 1, 2, 3); // */
]==])
fixture("win/os/fx_quote.cpp" "win/os/fx_quote.cpp:1: names HostTestAccess" [==[
char q = '"'; auto f = &brl::brt::HostTestAccess::reserve; /* " */
]==])
fixture("win/brt/brt.h" "win/brt/brt.h:6: names HostTestAccess" [==[
struct HostTestAccess;
class Host {
    friend struct HostTestAccess;
    friend struct LedgerTestAccess;
};
using Grant = HostTestAccess;
]==])
fixture("win/brt/brt.h" "win/brt/brt.h:4: names LedgerTestAccess" [==[
struct HostTestAccess;
class Host {
    friend struct HostTestAccess;
    friend struct LedgerTestAccess;
};
]==])
fixture("win/brt/ledger.h" "win/brt/ledger.h: 2 friend declarations" [==[
struct LedgerTestAccess;
class Ledger {
    friend struct LedgerTestAccess;
    friend
        struct LedgerTestAccess;
};
]==])
fixture("win/brt/brt.h" "win/brt/brt.h: 0 friend declarations" [==[
struct HostTestAccess;
class Host {
};
]==])
fixture("win/brt/brt.h" "" [==[
/* A grant on a caller's Capacity is private: win/tests reach it only through
 * HostTestAccess (below), which only win/tests/brt_test_access.h defines.
   A line of the comment with no star: HostTestAccess, LedgerTestAccess. */
#pragma once
namespace brl::brt {
// The test-only accessor; production never names HostTestAccess.
struct HostTestAccess;
class Host {
private:
    friend struct HostTestAccess;   /* win/tests only: the grant's snapshot below */
    Admission reserve_on_snapshot();   // tests reach this through HostTestAccess
};
}
]==])
fixture("win/brt/ledger.h" "" [==[
/* The test-only accessor to the grant's allocation points, like HostTestAccess (brt.h). */
struct LedgerTestAccess;
class Ledger {
    friend struct LedgerTestAccess;   // win/tests only
};
]==])
fixture("win/brt/ledger.cpp" "" [==[
    /* A probe that throws stands for that allocation failing (LedgerTestAccess).
     * Production passes no probe. */
    const char* why = "a probe: // not a comment";   // see brt_test_access.h
    long sep = 1'000'000;   /* HostTestAccess */
    char q = '\'';   // LedgerTestAccess
]==])
fixture("core/fx_alike.cpp" "" [==[
// #include "brt_test_access.h" (commented out)
#include "brt_test_access_notes.h"
struct FleetHostFillTestAccess;
struct HostTestAccessor;
int LedgerTestAccessCount = 0;
]==])
set(fx_refused 0)
set(fx_accepted 0)
list(LENGTH fx_rels fx_n)
math(EXPR fx_last "${fx_n} - 1")
foreach(i RANGE 0 ${fx_last})
  list(GET fx_rels ${i} rel)
  brt_access_problems("${rel}" "${fx_text_${i}}" said)
  if(fx_expect_${i} STREQUAL "")
    if(said STREQUAL "")
      math(EXPR fx_accepted "${fx_accepted} + 1")
    else()
      problem("the test-only access check refuses its accepted fixture ${i} (${rel}):\n${said}")
    endif()
  else()
    has("${said}" "${fx_expect_${i}}" ok)
    if(ok)
      math(EXPR fx_refused "${fx_refused} + 1")
    else()
      problem("the test-only access check does not report [${fx_expect_${i}}] for its fixture ${i} "
              "(${rel}); it said:\n${said}")
    endif()
  endif()
endforeach()

# The tree.
set(brt_access_types "c|cc|cpp|cxx|h|hh|hpp|hxx|inl|ipp|tpp|ixx|cppm|cu|cuh|hip|m|mm")
file(GLOB tops LIST_DIRECTORIES true RELATIVE "${SRC}" "${SRC}/*")
set(access_files "")
foreach(top IN LISTS tops)
  if(IS_DIRECTORY "${SRC}/${top}")
    if(top MATCHES "^(\\.|artifacts$|dist$|build|node_modules$)")
      continue()
    endif()
    file(GLOB_RECURSE found LIST_DIRECTORIES false RELATIVE "${SRC}" "${SRC}/${top}/*")
    list(APPEND access_files ${found})
  elseif(top MATCHES "\\.(${brt_access_types})$")
    list(APPEND access_files "${top}")
  endif()
endforeach()
list(FILTER access_files INCLUDE REGEX "\\.(${brt_access_types})$")
list(FILTER access_files EXCLUDE REGEX "^win/tests/|(^|/)(\\.[^/]*|node_modules)/")
set(access_read 0)
set(access_named 0)
set(access_homes "")
foreach(rel IN LISTS access_files)
  file(READ "${SRC}/${rel}" text)
  math(EXPR access_read "${access_read} + 1")
  if(rel STREQUAL "win/brt/brt.h" OR rel STREQUAL "win/brt/ledger.h")
    list(APPEND access_homes "${rel}")
  else()
    string(FIND "${text}" "HostTestAccess" h)
    string(FIND "${text}" "LedgerTestAccess" l)
    string(FIND "${text}" "brt_test_access" t)
    if(h EQUAL -1 AND l EQUAL -1 AND t EQUAL -1)
      continue()
    endif()
  endif()
  math(EXPR access_named "${access_named} + 1")
  brt_access_problems("${rel}" "${text}" said)
  if(NOT said STREQUAL "")
    string(REGEX REPLACE "\n$" "" said "${said}")
    string(REPLACE "\n" "\n  " said "${said}")
    problem("${said}")
  endif()
endforeach()
foreach(home "win/brt/brt.h" "win/brt/ledger.h")
  if(NOT home IN_LIST access_homes)
    problem("${home} was not read: the test-only access check guards nothing it declares")
  endif()
endforeach()
message(STATUS "brt_entry_inventory_test: test-only accessors: ${access_read} sources read, "
               "${access_named} looked at closely; of ${fx_n} fixtures, ${fx_refused} refused and "
               "${fx_accepted} accepted as they should be")

# ---------------------------------------------------------------- the table
# Read whole, with list-breaking characters set aside: anchors hold ';', '[' and ']', and a
# backslash ending a line would join it to the next.
file(READ "${TABLE}" table)
string(REPLACE "\r" "" table "${table}")
string(REPLACE "\\" "<bs>" table "${table}")
string(REPLACE ";" "<semi>" table "${table}")
string(REPLACE "[" "<lb>" table "${table}")
string(REPLACE "]" "<rb>" table "${table}")
string(REPLACE "\n" ";" lines "${table}")
set(classes host gate none exempt-hip)
set(installs package hip-package not-packaged build-tree)
set(header "executable;entry;class;install;owner;source;anchor;reason")
set(seen_header FALSE)
set(listed "")
set(nrows 0)
foreach(line IN LISTS lines)
  if(line STREQUAL "" OR line MATCHES "^#")
    continue()
  endif()
  string(REPLACE "\t" ";" row "${line}")
  if(NOT seen_header)
    if(NOT row STREQUAL header)
      problem("the table's first row is not its header (${header}, tab-separated)")
    endif()
    set(seen_header TRUE)
    continue()
  endif()
  math(EXPR nrows "${nrows} + 1")
  list(LENGTH row n)
  if(NOT n EQUAL 8)
    problem("row ${nrows} has ${n} fields, not 8: ${line}")
    continue()
  endif()
  list(GET row 0 exe)
  list(GET row 1 entry)
  list(GET row 2 cls)
  list(GET row 3 install)
  list(GET row 5 src)
  list(GET row 6 anchor)
  set(empty FALSE)
  foreach(field IN LISTS row)
    if(field STREQUAL "")
      set(empty TRUE)
    endif()
  endforeach()
  if(empty)
    problem("row ${nrows} has an empty field: ${line}")
  endif()
  if(NOT exe MATCHES "^[A-Za-z0-9_.+-]+$")
    problem("row ${nrows}: '${exe}' is not an executable name (no folder, no .exe)")
    continue()
  endif()
  if(NOT cls IN_LIST classes)
    problem("${exe} ${entry}: class '${cls}' is not one of ${classes}")
  endif()
  if(NOT install IN_LIST installs)
    problem("${exe} ${entry}: install '${install}' is not one of ${installs}")
  endif()
  string(MD5 id "${exe}")
  if("${entry}" IN_LIST entries_${id})
    problem("${exe} ${entry} is listed twice")
  endif()
  list(APPEND entries_${id} "${entry}")
  list(APPEND classes_${id} "${cls}")
  list(APPEND installs_${id} "${install}")
  if(NOT exe IN_LIST listed)
    list(APPEND listed "${exe}")
  endif()
  # The source and its anchor, with the set-aside characters put back.
  source_text("${src}" text)
  if(text STREQUAL "")
    problem("${exe} ${entry}: its source ${src} is not there (or is empty)")
    continue()
  endif()
  string(REPLACE "<semi>" ";" anchor "${anchor}")
  string(REPLACE "<lb>" "[" anchor "${anchor}")
  string(REPLACE "<rb>" "]" anchor "${anchor}")
  string(REPLACE "<bs>" "\\" anchor "${anchor}")
  if(anchor STREQUAL "-")
    if(NOT cls STREQUAL "gate" OR NOT install MATCHES "^(build-tree|hip-package)$")
      problem("${exe} ${entry}: only a test (a gate row that is not packaged for everyone) "
              "may have no anchor")
    endif()
  else()
    has("${text}" "${anchor}" ok)
    if(NOT ok)
      problem("${exe} ${entry}: ${src} no longer holds its anchor [${anchor}]: find the entry "
              "and update the row")
    endif()
  endif()
  if(cls STREQUAL "host")
    has("${text}" "brl::brt::process_bootstrap(" ok)
    if(NOT ok)
      problem("${exe} ${entry}: a host entry, but ${src} never calls brl::brt::process_bootstrap")
    endif()
  elseif(cls STREQUAL "exempt-hip")
    has("${text}" "brl::brt::" ok)
    if(ok)
      problem("${exe}: exempt-hip, but ${src} uses brl::brt: give it its class")
    endif()
  endif()
endforeach()
if(nrows EQUAL 0)
  problem("the table has no rows")
endif()
foreach(exe IN LISTS listed)
  string(MD5 id "${exe}")
  if("exempt-hip" IN_LIST classes_${id})
    list(LENGTH classes_${id} n)
    if(NOT n EQUAL 1)
      problem("${exe}: an exempt-hip executable has one row (*), not ${n}")
    endif()
  endif()
endforeach()

# ---------------------------------------------------------------- reading an executable
# `n` bytes at byte `at` of the hex string `hex`, little-endian, as a number; "" past its end.
function(le hex at n out)
  math(EXPR pos "${at} * 2")
  math(EXPR len "${n} * 2")
  math(EXPR stop "${pos} + ${len}")
  string(LENGTH "${hex}" have)
  if(stop GREATER have)
    set(${out} "" PARENT_SCOPE)
    return()
  endif()
  string(SUBSTRING "${hex}" ${pos} ${len} raw)
  set(be "")
  math(EXPR last "${len} - 2")
  foreach(i RANGE 0 ${last} 2)
    string(SUBSTRING "${raw}" ${i} 2 byte)
    string(PREPEND be "${byte}")
  endforeach()
  math(EXPR v "0x${be}")
  set(${out} "${v}" PARENT_SCOPE)
endfunction()

# The file offset of an image address, through the section table in `sections` (va:size:ptr each).
function(rva_offset rva out)
  foreach(s IN LISTS sections)
    string(REPLACE ":" ";" s "${s}")
    list(GET s 0 va)
    list(GET s 1 size)
    list(GET s 2 ptr)
    math(EXPR end "${va} + ${size}")
    if(rva GREATER_EQUAL va AND rva LESS end)
      math(EXPR off "${rva} - ${va} + ${ptr}")
      set(${out} "${off}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  set(${out} "" PARENT_SCOPE)
endfunction()

# The NUL-ended ASCII name at an image address, in lower case; "" if unreadable.
function(dll_name file rva out)
  set(${out} "" PARENT_SCOPE)
  rva_offset(${rva} off)
  if(off STREQUAL "")
    return()
  endif()
  file(READ "${file}" hex OFFSET ${off} LIMIT 256 HEX)
  set(name "")
  string(LENGTH "${hex}" have)
  set(i 0)
  while(i LESS have)
    string(SUBSTRING "${hex}" ${i} 2 byte)
    if(byte STREQUAL "00")
      break()
    endif()
    math(EXPR c "0x${byte}")
    if(c LESS 33 OR c GREATER 126)
      return()
    endif()
    string(ASCII ${c} ch)
    string(APPEND name "${ch}")
    math(EXPR i "${i} + 2")
  endwhile()
  string(TOLOWER "${name}" name)
  set(${out} "${name}" PARENT_SCOPE)
endfunction()

# The DLLs `file` imports, directly and delay-loaded, into `out`; a reason into `why` when the
# file cannot be read as a Windows executable (which then counts as unreadable, never as clean).
function(pe_imports file out why)
  set(${out} "" PARENT_SCOPE)
  set(${why} "" PARENT_SCOPE)
  file(READ "${file}" dos LIMIT 64 HEX)
  if(NOT dos MATCHES "^4d5a")
    set(${why} "no MZ header" PARENT_SCOPE)
    return()
  endif()
  le("${dos}" 60 4 pe)
  if(pe STREQUAL "")
    set(${why} "a short MZ header" PARENT_SCOPE)
    return()
  endif()
  file(READ "${file}" nt OFFSET ${pe} LIMIT 24 HEX)
  if(NOT nt MATCHES "^50450000")
    set(${why} "no PE header" PARENT_SCOPE)
    return()
  endif()
  le("${nt}" 6 2 nsec)
  le("${nt}" 20 2 optsz)
  if(nsec STREQUAL "" OR optsz STREQUAL "" OR optsz LESS 96)
    set(${why} "a short PE header" PARENT_SCOPE)
    return()
  endif()
  math(EXPR opt "${pe} + 24")
  math(EXPR span "${optsz} + ${nsec} * 40")
  file(READ "${file}" oh OFFSET ${opt} LIMIT ${span} HEX)
  le("${oh}" 0 2 magic)
  if(magic EQUAL 523)       # PE32+
    set(dd 112)
    set(count_at 108)
  elseif(magic EQUAL 267)   # PE32
    set(dd 96)
    set(count_at 92)
  else()
    set(${why} "optional header magic ${magic}" PARENT_SCOPE)
    return()
  endif()
  le("${oh}" ${count_at} 4 ndirs)
  if(ndirs STREQUAL "")
    set(${why} "a short optional header" PARENT_SCOPE)
    return()
  endif()
  set(sections "")
  if(nsec GREATER 0)
    math(EXPR last "${nsec} - 1")
    foreach(k RANGE 0 ${last})
      math(EXPR base "${optsz} + ${k} * 40")
      math(EXPR a "${base} + 8")
      le("${oh}" ${a} 4 vsize)
      math(EXPR a "${base} + 12")
      le("${oh}" ${a} 4 va)
      math(EXPR a "${base} + 16")
      le("${oh}" ${a} 4 raw)
      math(EXPR a "${base} + 20")
      le("${oh}" ${a} 4 ptr)
      if(va STREQUAL "" OR ptr STREQUAL "")
        set(${why} "a short section table" PARENT_SCOPE)
        return()
      endif()
      if(raw GREATER vsize)
        set(vsize ${raw})
      endif()
      list(APPEND sections "${va}:${vsize}:${ptr}")
    endforeach()
  endif()
  set(names "")
  # Directory 1, the import table: 20-byte descriptors, the name's address at +12, ended by zeros.
  # Directory 13, the delay-load table: 32-byte descriptors, attributes at +0 (bit 0: addresses are
  # image-relative, as every current linker writes them) and the name's address at +4.
  foreach(d 1 13)
    if(ndirs LESS_EQUAL d)
      continue()
    endif()
    math(EXPR a "${dd} + ${d} * 8")
    le("${oh}" ${a} 4 rva)
    math(EXPR a "${a} + 4")
    le("${oh}" ${a} 4 size)
    if(rva STREQUAL "" OR rva EQUAL 0)
      continue()
    endif()
    rva_offset(${rva} off)
    if(off STREQUAL "")
      set(${why} "directory ${d} lies outside every section" PARENT_SCOPE)
      return()
    endif()
    if(d EQUAL 1)
      set(step 20)
      set(name_at 12)
    else()
      set(step 32)
      set(name_at 4)
    endif()
    # The table's own size, and one descriptor more for its ending zeros; a size no linker writes
    # is replaced by a generous read. Running out before the zeros is unreadable, never the end.
    if(size STREQUAL "" OR size LESS step OR size GREATER 1048576)
      set(size 65536)
    endif()
    math(EXPR size "${size} + ${step}")
    file(READ "${file}" tab OFFSET ${off} LIMIT ${size} HEX)
    set(k 0)
    while(TRUE)
      math(EXPR base "${k} * ${step}")
      math(EXPR a "${base} + ${name_at}")
      le("${tab}" ${a} 4 name_rva)
      if(name_rva STREQUAL "")
        set(${why} "directory ${d} runs past what was read" PARENT_SCOPE)
        return()
      endif()
      if(name_rva EQUAL 0)
        break()
      endif()
      if(d EQUAL 13)
        le("${tab}" ${base} 4 attrs)
        math(EXPR rel "${attrs} % 2")
        if(NOT rel EQUAL 1)
          set(${why} "a delay-load descriptor with absolute addresses" PARENT_SCOPE)
          return()
        endif()
      endif()
      dll_name("${file}" ${name_rva} name)
      if(name STREQUAL "")
        set(${why} "an unreadable DLL name in directory ${d}" PARENT_SCOPE)
        return()
      endif()
      list(APPEND names "${name}")
      math(EXPR k "${k} + 1")
    endwhile()
  endforeach()
  set(${out} "${names}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------- the build's executables
# The manifest: one target a line, `target<TAB>file`. Beside them, any other .exe in the same
# folders (never below: tmp, home and fixture folders hold copies and work files, not the build's
# output). An executable is known by its file name, without .exe, as in the table.
file(STRINGS "${MANIFEST}" manifest)
set(keys "")
set(paths "")
set(dirs "")
foreach(line IN LISTS manifest)
  string(REPLACE "\t" ";" pair "${line}")
  list(LENGTH pair n)
  if(NOT n EQUAL 2)
    problem("manifest line is not target<TAB>file: ${line}")
    continue()
  endif()
  list(GET pair 1 file)
  file(TO_CMAKE_PATH "${file}" file)
  string(TOLOWER "${file}" key)
  if(NOT key IN_LIST keys)
    list(APPEND keys "${key}")
    list(APPEND paths "${file}")
  endif()
  get_filename_component(dir "${file}" DIRECTORY)
  list(APPEND dirs "${dir}")
endforeach()
list(REMOVE_DUPLICATES dirs)
set(strays "")
foreach(dir IN LISTS dirs)
  file(GLOB found LIST_DIRECTORIES false "${dir}/*.exe")
  foreach(file IN LISTS found)
    file(TO_CMAKE_PATH "${file}" file)
    string(TOLOWER "${file}" key)
    if(NOT key IN_LIST keys)
      list(APPEND keys "${key}")
      list(APPEND paths "${file}")
      list(APPEND strays "${file}")
    endif()
  endforeach()
endforeach()
set(names "")
foreach(file IN LISTS paths)
  get_filename_component(name "${file}" NAME_WLE)
  list(APPEND names "${name}")
endforeach()
foreach(must radiance rad-convert)
  if(NOT must IN_LIST names)
    problem("${must} is not an executable of this build: the inventory would check nothing that matters")
  endif()
endforeach()

set(checked 0)
set(not_built "")
foreach(file IN LISTS paths)
  get_filename_component(name "${file}" NAME_WLE)
  string(MD5 id "${name}")
  set(rows "${classes_${id}}")
  if(NOT EXISTS "${file}")
    if("package" IN_LIST installs_${id})
      problem("${name} is packaged (install package) but this build did not make ${file}")
    endif()
    list(APPEND not_built "${name}")
    continue()
  endif()
  math(EXPR checked "${checked} + 1")
  pe_imports("${file}" imports why)
  if(NOT why STREQUAL "")
    problem("${name}: ${file} cannot be read as a Windows executable (${why}); it counts as unknown")
    continue()
  endif()
  # The rank is one process. Its launcher must be free of direct device
  # imports and the runtime gate must be present in its sibling engine.
  set(gate_image "${file}")
  if(name STREQUAL "radiance")
    foreach(dll IN LISTS imports)
      if(dll MATCHES "^(amdhip64(_[0-9]+)?|brl_.*)\\.dll$")
        problem("radiance: unexpected launcher import ${dll}")
      endif()
    endforeach()
    get_filename_component(bin "${file}" DIRECTORY)
    set(gate_image "${bin}/brl_engine.dll")
    if(NOT EXISTS "${gate_image}" OR IS_SYMLINK "${gate_image}")
      problem("radiance: missing or redirected ${gate_image}")
      continue()
    endif()
    pe_imports("${gate_image}" imports why)
    if(NOT why STREQUAL "")
      problem("radiance: invalid engine (${why})")
      continue()
    endif()
    file(STRINGS "${SRC}/win/cmake/rank-modules.txt" leaves)
    foreach(leaf IN LISTS leaves)
      set(dll "brl_${leaf}.dll")
      set(image "${bin}/${dll}")
      if(NOT dll IN_LIST imports OR NOT EXISTS "${image}" OR IS_SYMLINK "${image}")
        problem("radiance: missing import or invalid module ${dll}")
        continue()
      endif()
      pe_imports("${image}" dependencies why)
      if(NOT why STREQUAL "")
        problem("radiance: invalid module ${dll} (${why})")
      endif()
      foreach(dep IN LISTS dependencies)
        if(dep MATCHES "^(amdhip64(_[0-9]+)?|brl_.*|radiance|brilliance_host)\\.(dll|exe)$")
          problem("radiance: unexpected dependency ${dll} -> ${dep}")
        endif()
      endforeach()
      file(STRINGS "${image}" duplicate_gate REGEX "E brt: %s" LENGTH_MINIMUM 9)
      if(duplicate_gate)
        problem("radiance: ${dll} carries a second runtime gate")
      endif()
    endforeach()
  endif()
  set(hip FALSE)
  foreach(dll IN LISTS imports)
    if(dll MATCHES "^amdhip64(_[0-9]+)?\\.dll$")
      set(hip TRUE)
    endif()
  endforeach()
  # LENGTH_MINIMUM: only runs at least as long as the marker are tried against it.
  file(STRINGS "${gate_image}" hits REGEX "E brt: %s" LENGTH_MINIMUM 9)
  set(gate FALSE)
  if(hits)
    set(gate TRUE)
  endif()
  set(stray "")
  if(file IN_LIST strays)
    set(stray " (not a target of this build: a file left by an earlier one?)")
  endif()
  message(STATUS "${name}: gate ${gate}, HIP import ${hip}, table [${rows}]${stray}")

  if(NOT HIP AND hip)
    problem("${name}${stray}: this is a host build (HIP=OFF), but it imports the HIP runtime")
  endif()
  if(rows STREQUAL "")
    if(gate OR hip)
      set(what "")
      set(suggest "gate")
      if(gate)
        set(what "carries the runtime gate")
      endif()
      if(hip AND gate)
        string(APPEND what " and imports the HIP runtime")
      elseif(hip)
        set(what "imports the HIP runtime without the runtime gate")
        set(suggest "exempt-hip")
      endif()
      problem("${name}${stray}: not in win/brt/entry-classes.tsv, but it ${what}. Classify it; a "
              "row to start from (tab-separated):\n"
              "    ${name}\t*\t${suggest}\tbuild-tree\t<owner>\t<source>\t<anchor>\t<reason>")
    endif()
    continue()
  endif()
  if("exempt-hip" IN_LIST rows)
    if(gate)
      problem("${name}: listed exempt-hip, but it carries the runtime gate, so it is not exempt: "
              "give it its class")
    endif()
    if(HIP AND NOT hip)
      problem("${name}: listed exempt-hip, but it no longer imports the HIP runtime: remove its exemption")
    endif()
    continue()
  endif()
  if(("host" IN_LIST rows OR "gate" IN_LIST rows) AND NOT gate)
    problem("${name}: listed [${rows}], but it carries no runtime gate (no \"${marker}\"), so a "
            "selection would go unchecked")
  endif()
  if(hip AND NOT gate)
    problem("${name}: listed none, but it imports the HIP runtime without the runtime gate (direct HIP)")
  endif()
endforeach()

set(absent "")
foreach(exe IN LISTS listed)
  if(NOT exe IN_LIST names)
    list(APPEND absent "${exe}")
  endif()
endforeach()
list(LENGTH listed n_listed)
list(LENGTH absent n_absent)
list(LENGTH not_built n_not_built)
message(STATUS "brt_entry_inventory_test: ${nrows} rows for ${n_listed} executables; ${checked} "
               "executables read (HIP=${HIP}); ${n_not_built} named by the build but not built; "
               "${n_absent} in the table but not made by this build: ${absent}")
if(checked EQUAL 0)
  problem("no executable was read")
endif()
if(NOT errors STREQUAL "")
  message(FATAL_ERROR "the runtime entry inventory disagrees with this build:\n${errors}")
endif()
