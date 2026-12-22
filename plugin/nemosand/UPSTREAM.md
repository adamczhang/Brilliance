# NemoSand

This Windows implementation follows [RNA4219/NemoSand](https://github.com/RNA4219/NemoSand)
at 35dce27f992ad457e1e25479c3fb25f7f99a99ab, adapter v0.1.0. Its MITNC-1.0 notice
and Section 2 exclusion are in LICENSE.NemoSand and ship as NemoSand.LICENSE.
Do not remove the notice from copies or derivatives. See win/model-licenses/nemosand.txt
for the separate Mistral, DeepSeek and RNA4219 model terms.

The generated architecture uses keptn42's nemochonk_ktq from plugin/ktq. Its
Apache-2.0 credits and headers stay in the generated translation unit. Update KTQ together.
Review each exact source match in overlay.py and the block-zero write fusion before rebasing.
Slot 14 is disabled by the original M4-Sparse design. Stream 2 receives the residual
between blocks zero and one. The G128 backbone and Q8_0 donor are unchanged on disk.

Run sand_check against the joined model, then check sequences, disabled controls,
the two TP2 profiles, the MTP counters and log probabilities against the CPU reference.
The cache is bounded to 1,048,576 packed rows. Device projection buffers are allocated
at kernel initialization. No table is copied to VRAM. The registry binds the table to
the engine's own file and releases the worker and mapping on shutdown.
