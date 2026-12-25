# libr4d_heph

**Draft.** Output plugin: `kernels/libr4d_heph.so` (Plugin ABI 53). RDNA 4 (`gfx1201`) kernels for routed experts whose MXFP4 weights are stored as trellis labels: the record in [`common/heph/heph_record.h`](../../common/heph/heph_record.h), scheme `heph.d1/mxfp4/e2s2048`. The draft number is part of the scheme's name and any part of the format may still change; a build that does not know a draft refuses its files by name.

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
| | above 64 | reads the E4M3 pair; radiance's staged WMMA GEMM, decoding on the way into LDS |
| `moe_heph_down` | 1 to 64 | weights decoded in registers, chained |
| | above 64 | as up |

Operands and parameters: [`common/heph/heph_abi.h`](../../common/heph/heph_abi.h). Weights are 768 columns wide (up) and 2,048 or 4,096 (down).

- **Every row is written.** Rows of dropped slots and past the last expert's are zero.
- **NaN:** an E8M0 byte of 255 gives NaN in the outputs that use it, as in MXFP4.
- **Rates:** `HEPH_UP_SETS`, `HEPH_DOWN_SETS` and `HEPH_PREFILL_RATES` in `heph_dev.h` list what is built, now K 2.25, 2.5, 3, 3.25, 3.5, 3.75 and 4 (raw) for up and K 2, 2.5, 2.75, 3, 3.25, 3.5, 3.75 and 4 for down. An entry with several rates is a kernel that serves a layer mixing them in one launch (to 64 rows; prefill launches once a rate). A launch without a kernel is refused.

## Usage

Put it in the kernel list of a model with such experts, anywhere before `libref`:

```yaml
server:
  kernels: "libr4d_nemochonk,libr4d_heph,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and test

`-DKTQ_BUILD_HEPH=ON` (the default with HIP).

```bash
ctest --test-dir build -R heph -L host        # record against a decoder written from its definition; the kernels' decoder against the record's
ctest --test-dir build -R libr4d_heph_gpu_test
```

The card test checks single weights exactly and random sums against the exact sum computed in integers. `libr4d_heph_gpu_test LIB --bench` times the kernels, with `--native` next to the MXFP4 ones; see the head of `tests/heph_gpu_test.cpp`.
