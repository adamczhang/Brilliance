/* Brilliance (issue #7): `radiance --list-cards [--out FILE --for-pid PID]`, the card probe
 * win\serve.ps1 runs to map a PCI bus to a HIP ordinal (-Bus). It asks the HIP runtime for its
 * devices and nothing else -- no backend, no stream, no kernel, no allocation -- and prints, as the
 * PowerShell probe it replaces did:
 *
 *   count N
 *   device D <PCI address> <integrated: 1, 0, or -1 when the runtime would not say>
 *   ... one line a device, in HIP's numbering (HIP_VISIBLE_DEVICES applies, as for any HIP process)
 *
 * or one line `error hipGetDeviceCount N` when the runtime answers with an error; no device
 * (hipErrorNoDevice) is `count 0`. Exit 0 either way: the lines are the answer.
 *
 * With --out FILE the lines go to FILE.part and, once written, the part becomes FILE, so a reader
 * never sees half an answer; with --for-pid PID too, a probe that answers after PID has gone (the
 * launch gave up waiting) deletes its answer instead of leaving it behind. A build without HIP
 * says so (`error no HIP runtime in this build`). Exit 2 for a command line it does not take. */
#pragma once

namespace rad {
int list_cards_main(int argc, char** argv);
}
