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

## The token window

The adapter looks a token up with the seven before it. Those seven are an engine KV group,
`kv_sand_tokens`: a `RAD_KV_CONV` group of i32 tokens, conv_width 8, one channel, declared by overlay.py only
when BRL_SAND_MODE is on. The engine clears its slot for a new sequence, copies it with every
prefix checkpoint and restores it with the KTQ states, so nothing in the plugin keeps a history
between steps. `sand_window` (history.h, sand_roll) reads the seven tokens and writes the step's
own on each card before `sand_prepare`, in the two layouts of `ngram_ids` (docs/OPS.md): a verify step
stores all its rows and the next step reads past the rejected ones. A missing window is refused.

Context length is bounded by the container (1,048,576) and by the KV memory left on the cards. The
plugin sets no limit of its own.

A saved prefix cache (`prefix-cache-save`) names every KV group in its identity, so a file written
with the adapter off, or by a build without the window, is refused and the server starts cold. The saved cache is supported: a new process that reads a file
with the window resumes from it with the same tokens and log probabilities.

One change lies outside this directory: core/engine_bringup.cpp refused the prefix cache for this
architecture when it reads the container, before any plugin is loaded, so the plugin could not lift
that by itself. tests/nemosand_test.cpp covers that, the window against full histories (past
position 32,768, restores, reused slots, rejected drafts) and the refused cache file.

## Shutdown

The engine destroys its streams before it closes the kernel instances. The adapter's destructor
therefore must not wait on an event recorded on the engine's stream: `settle()` in fast.h reads
the last report, which the drained stream has completed, and `consume()` waits first for live steps. Builds up to 2026.12.22 waited
there. nemosand_test closes an instance after its stream and counts the waits.

## Two or four ranks

Every rank holds the whole three-stream residual, so each one projects the full key and value and
writes the same injection. Rank 0 gathers the rows once on the host. Four ranks change the count
the start barrier waits for (dispatch.h), the world checks in overlay.py and sand.cpp, and nothing in
the arithmetic.

With one process per card (`process-per-card`) each process holds one rank and gathers for it alone:
the token window and the step's metadata are on every card, so nothing has to cross. The table is one
file mapping, so its pages are shared; the row cache (at most 276 MiB), the tokenizer pieces and the
gather thread are each process's own. Host tests cover the rendezvous; no card has run it. Any other world, and a tensor-parallel group that mixes adapter files, is refused.

With BRL_SAND_VALIDATE=1 each rank also hashes the injected residual, the last rank to commit compares
them, and shutdown prints `Sand ranks world=.. held=.. compared=.. different=.. chain=..`. Under one
process per card nothing compares the ranks; the `chain` values of the processes' logs must be equal. That adds a device copy, a wait
and a hash to every step on every rank. It is a proof tool: no shipped profile sets it.

The G128 file has no `mtp.draft_vocab_parts` entry, so at four ranks the engine drafts without the
shortlist rerank it uses at two. That comes from the backbone file, not from this plugin.

## Checks

Run nemosand_test and nemosand_ranks_test on the host. Run sand_check against the joined model, then check sequences, disabled controls,
the two-card and four-card profiles, the MTP counters and log probabilities against the CPU reference.
The cache is bounded to 1,048,576 packed rows. Device projection buffers are allocated
at kernel initialization. No table is copied to VRAM. The registry binds the table to
the engine's own file and releases the worker and mapping on shutdown.
