# libr4d_heph (upstream ktqi_heph)

Output plugin: `kernels/libr4d_heph.dll` on Windows, `kernels/ktqi_heph.so` upstream (Plugin ABI 53). RDNA 4 (`gfx1201`) kernels for routed experts whose MXFP4 weights are stored as trellis labels (HEPH): the record in [`common/heph/heph_record.h`](../../common/heph/heph_record.h), scheme `heph.d1/mxfp4/e2s2048`.

**The record is fixed.** Released files use `heph.d1`, so it stays readable as it is. A better record gets a new name, and a build that does not know a record refuses its files by name.

**The codes are compiled in.** A weight names its code (`tcq.<tag>` in its encoding, the full line in the file's metadata as `heph.code.<tag>`), and the kernels have the codes of `heph_code.h` built in as circuits. So a new code is a new tag and a plugin update; a build without it refuses the file by that name.

A decoded weight is exact MXFP4 (E2M1 codes, one E8M0 scale a 32 columns), and the kernels take and give the native path's activations, routing and outputs. So an expert can be stored either way without any other part of a layer noticing.

The idea of storing MXFP4 experts as a grid-aligned trellis is from "HEPH: 3-bit grid-aligned trellis quantization of MXFP4 mixture-of-experts" (anonymous OpenReview submission, ICLR 2027). No code or text of it is used. What differs here:

- **Codes without tables.** Every bit of a weight is a few XORs and one or two gates over label bits (`heph_code.h`), so 32 weights decode at once in registers, inside the GEMM.
- **Rates** from 2 to 3.75 bits a weight in quarter steps, by changing the label width from position to position.
- **Rings.** The trellis closes over 4 neighbouring rows (up) or 2 (down) of 64 columns, so any block decodes from itself and one neighbour.
- **Exponents** at 2 bits a group under a byte a row and 2,048 columns.

## Ops

| Op | Rows (tokens) | Kernel |
|---|---|---|
| `moe_heph_up_relu2_fp8` | 1 to 64 | reads bf16, weights decoded in registers, chained |
| | above 64 | reads the E4M3 pair; radiance's staged WMMA GEMM, decoding on the way into LDS; jobs of up to 4 rows decode in registers |
| `moe_heph_down` | 1 to 64 | weights decoded in registers, chained |
| | above 64 | as up |

Operands and parameters: [`common/heph/heph_abi.h`](../../common/heph/heph_abi.h). Weights are 768 or 1,536 columns wide (up: NemoChonk-Nano-95B and NemoChonk-Flash-422B) and 896, 1,024, 1,792, 2,048, 3,584, 4,096 or 7,168 (down: whole-expert EP and TP2/TP4/TP8 width slices of both models).

- **Width slicing without format change:** exponents have one byte a row and 2,048 columns in the `heph.d1/mxfp4/e2s2048` file. A Nano-95B quarter slice (`1,024`) extracts its segment byte and 8 field bytes (`heph_exps_slice`); Flash-422B slices (`3,584`, `1,792`, `896` out of `7,168`) repack into lossless 256- or 128-column device sub-segments (`heph_exps_subseg_slice`) in the down op's layout hook so straddling 2,048-column boundaries never loses precision and the file does not change.
- **Every row is written.** Rows of dropped slots and past the last expert's are zero.
- **NaN:** an E8M0 byte of 255 gives NaN in the outputs that use it, as in MXFP4.
- **Rates:** `HEPH_UP_SETS`, `HEPH_DOWN_SETS` and `HEPH_PREFILL_RATES` in `heph_dev.h` list what is built: all 9 quarter-step rates K 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75 and 4 (raw) for both up and down across decode and prefill. An entry with several rates is a kernel that serves a layer mixing them in one launch (to 64 rows; prefill launches once a rate). A launch without a kernel is refused.

## Usage

Without a `kernels:` entry radiance loads every library in `kernels/`, this one included. A config that lists its kernels has to name it, anywhere before `libref`:

```yaml
server:
  kernels: "libr4d_nemochonk,libr4d_heph,libr4d,libgeneric,libavx,ktqi,spechub"
```

Brilliance on Windows retains the V1-Next preview name `libr4d_heph` so M382 profiles and the package keep working. Upstream calls the same plugin `ktqi_heph`.

## Build and test

```bash
ctest --test-dir build -R heph -L host        # record against a decoder written from its definition; the kernels' decoder against the record's
ctest --test-dir build -R libr4d_heph_gpu_test
```

The card test checks single weights exactly and random sums against the exact sum computed in integers. `libr4d_heph_gpu_test LIB --bench` times the kernels, with `--native` next to the MXFP4 ones; see the head of `tests/heph_gpu_test.cpp`.
