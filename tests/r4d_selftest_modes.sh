#!/bin/sh
# r4d_selftest_modes.sh SELFTEST SOURCE -- every timing flag of r4d_selftest, given alone, selects its
# timing mode and never the default catalogue. Host only: `--which` names the selected mode and exits
# before the plugin is loaded, and the cards are hidden besides (HIP_VISIBLE_DEVICES=-1).
#
# Why (Brilliance, 2026-12-06): --perfar4 sat inside --perfmoe's mode body, so given alone it fell
# through to the catalogue, whose device smoke tests run many children a card; on the test machine one of them
# page-faulted a GPU and Windows' scheduler bugchecked. Every flag the source parses is either a case
# below or a named modifier; a new flag fails this test until it is added to one or the other.
#
# Brilliance (bugs-041): with no named mode r4d_selftest runs nothing ("none") and prints what
# --catalogue would run; the catalogue runs only with --catalogue, one child a card by default.
set -u
SELF="$1"
SRC="$2"
export HIP_VISIBLE_DEVICES=-1
export ROCR_VISIBLE_DEVICES=99
fail=0

# One timing flag a line, with the arguments its mode needs to be selected.
CASES='--perfwpa 64 256 1
--perfiqr 64 256 1 8
--perfmxd 64 256 1
--perfbf16 64 256 1
--perff32 64 256 1
--perfvocab spec 256 1
--perfq 64 256 1
--perfw4 64 256 1
--perfw4bf16 64 256 1
--perfw8 64 256 1
--perfw2 64 256 1
--perfdsa 1024
--perfidx 1024
--perfqsa 1024
--bench 64 128
--perfmla 1 8 8
--mrcheck
--q4check
--perfbw
--perfmr
--perfhyv3moe 8
--perfmoe 8
--perfw6nl 8
--perfmoeiqr 8
--perfmoe16 8
--perflora 8 256 256 16 4 pat
--perfar8 12288
--perfar4 12288
--perfmhcpre 8
--perfrouter 8
--perfmoefuse 8
--perfkda 8
--perfproject 8
--perflogits 8
--perfmtp 8
--perfgqchain
--perfhc 8
--perfpaged 8 1024
--perfernie 8 1024
--perfusel 8 1024
--perfkvsink
--perfattn 8 8
--perfvideo
--perfconv
--perfvsa
--perfops 8 256
--perfx12 file 0 64 256 1
--tunex12 file 0 64 256'

# Flags that modify a mode or the catalogue, and select none themselves.
MODIFIERS='--mr-shapes --cold --timeline --ar8-weights --which --jobs --case --help --catalogue'

listed=$(printf '%s\n' "$CASES" | awk '{print $1}')
for f in $(grep -o 'strcmp(argv\[i\], "--[a-z0-9-]*")' "$SRC" | sed 's/.*"\(--[a-z0-9-]*\)".*/\1/' | sort -u); do
    case " $MODIFIERS " in *" $f "*) continue ;; esac
    if ! printf '%s\n' "$listed" | grep -qx -- "$f"; then
        echo "FAIL  $f is parsed by r4d_selftest but has no case here (add it to CASES or MODIFIERS)"
        fail=1
    fi
done

printf '%s\n' "$CASES" | while read -r line; do
    # shellcheck disable=SC2086
    out=$("$SELF" libr4d-not-loaded.dll --which $line 2>&1)
    rc=$?
    mode=$(printf '%s\n' "$out" | sed -n 's/^r4d_selftest: mode //p')
    if [ $rc -ne 0 ] || [ -z "$mode" ] || [ "$mode" = "catalogue" ] || [ "$mode" = "none" ]; then
        echo "FAIL  '$line' selects '${mode:-nothing}' (exit $rc): $out"
        echo x >> "${TMPDIR:-/tmp}/r4d_selftest_modes.$$"
    else
        echo "ok    $line -> $mode"
    fi
done
if [ -f "${TMPDIR:-/tmp}/r4d_selftest_modes.$$" ]; then rm -f "${TMPDIR:-/tmp}/r4d_selftest_modes.$$"; fail=1; fi

# The controls: no flag selects nothing, and only --catalogue selects the catalogue.
mode=$("$SELF" libr4d-not-loaded.dll --which 2>&1 | sed -n 's/^r4d_selftest: mode //p')
if [ "$mode" != "none" ]; then echo "FAIL  no flag selects '$mode', not none"; fail=1
else echo "ok    (no flag) -> none"; fi
mode=$("$SELF" libr4d-not-loaded.dll --jobs 4 --which 2>&1 | sed -n 's/^r4d_selftest: mode //p')
if [ "$mode" != "none" ]; then echo "FAIL  --jobs alone selects '$mode', not none"; fail=1
else echo "ok    --jobs 4 -> none"; fi
mode=$("$SELF" libr4d-not-loaded.dll --catalogue --which 2>&1 | sed -n 's/^r4d_selftest: mode //p')
if [ "$mode" != "catalogue" ]; then echo "FAIL  --catalogue selects '$mode', not the catalogue"; fail=1
else echo "ok    --catalogue -> catalogue"; fi

# Without --which and without a mode: nothing runs, the plugin is not even loaded (it does not
# exist here), exit 2, and the plan names one child a card by default and --jobs when given.
out=$("$SELF" libr4d-not-loaded.dll 2>&1); rc=$?
if [ $rc -ne 2 ] || ! printf '%s\n' "$out" | grep -q 'no mode named, so nothing runs' ||
   ! printf '%s\n' "$out" | grep -q '1 at a time on each card' ||
   printf '%s\n' "$out" | grep -q 'device smoke tests ('; then
    echo "FAIL  no mode (exit $rc): $out"; fail=1
else echo "ok    (no mode) runs nothing, exit 2, one child a card by default"; fi
out=$("$SELF" libr4d-not-loaded.dll --jobs 3 2>&1); rc=$?
if [ $rc -ne 2 ] || ! printf '%s\n' "$out" | grep -q '3 at a time on each card'; then
    echo "FAIL  --jobs 3 without --catalogue (exit $rc): $out"; fail=1
else echo "ok    --jobs 3 without --catalogue runs nothing"; fi

exit $fail
