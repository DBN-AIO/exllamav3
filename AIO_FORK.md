# DBN-AIO fork of ExLlamaV3

This is DBN-AIO's fork of [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3). ExLlamaV3 is turboderp's work. We use it every day, and this fork holds the small changes we carry on top of it. Everything not listed here is upstream, unchanged.

## At a glance

| Question | Answer |
|---|---|
| Upstream | https://github.com/turboderp-org/exllamav3 |
| Where we work | Our own Git server. This GitHub repo, `DBN-AIO/exllamav3`, is the public mirror. |
| License | MIT, the same as upstream. `LICENSE` is unchanged: "Copyright (c) 2025 Turboderp". Our changes are offered under the same license. |
| `master` | A copy of upstream `master`. We do not commit to it. |
| `aio-main` | `master` plus this file and a note at the top of `README.md`. It is at upstream commit `1a572759` ("Update build actions/setup.py (link cublasLt on Windows)"), version 1.7.0. It has no code changes. |
| `aio/*` branches | Our patches: one commit each on top of an upstream release (table below), plus `aio/qwen4-loop` on upstream `dev` |

We do not maintain a long-running fork of the code. Each patch branch in the table below is a single commit on one upstream release (the exception is `aio/qwen4-loop`, described further down: two commits on upstream `dev`), so it is easy to read, easy to re-apply to the next release, and easy to drop when upstream does the same thing.

## Branches

All of these change Python files only. No CUDA or C++ source is touched, so there is nothing extra to compile beyond what upstream needs.

| Branch | Base | What it changes |
|---|---|---|
| `aio/1.6.0-patches` | v1.6.0 | DFlash2 draft model with a tensor-parallel target, plus a context-aware verify window |
| `aio/1.6.1-patches` | v1.6.1 | The same patch as 1.6.0, applied to v1.6.1 |
| `aio/1.6.2-patches` | v1.6.2 | Context-aware verify window only |
| `aio/1.6.3-patches` | v1.6.3 | The same patch as 1.6.2, applied to v1.6.3 |
| `aio/1.6.4-patches` | v1.6.4 | The same patch as 1.6.2, applied to v1.6.4 |
| `aio/1.6.7-dspine` | v1.6.7 | DSpine draft-model support |

Each branch is one commit on its upstream tag. To see exactly what it changes: `git diff v1.6.4 aio/1.6.4-patches`.

### DFlash2 with a tensor-parallel target (`aio/1.6.0-patches`, `aio/1.6.1-patches`)

Speculative decoding uses a small draft model to guess several tokens ahead, and the big model checks the guesses. DFlash2 is a draft model whose selector needs the top-k candidate tokens from the big model's output layer. When the big model is split across GPUs with tensor parallelism, that output layer is split too, and upstream 1.6.0 and 1.6.1 refuse the combination ("DFlash2 does not support tensor-parallel targets").

This patch lifts the refusal. It adds `Model.lm_head_topk`, which takes the top-k from each GPU's share of the output layer and merges them exactly, and a `walk_topk` entry on the selector that uses the merged result. The output of the big model is unchanged, because the big model still verifies every drafted token.

It also adds the verify-window rule below.

How to use: check out the branch for your version, install as usual (see "Installation" in the README), and load a DFlash2 draft model next to a tensor-parallel target.

### Context-aware verify window (all `aio/1.6.x-patches` branches)

Checking a drafted token costs attention over the whole cache. At long context, fewer drafted tokens are accepted, so a long block costs more than it returns. In our measurements on a tensor-parallel pair of GPUs (a 27B model at 5.0 bits per weight), verifying 7 tokens beat 4 at an 88K-token prompt (112 and 119 against 107 and 110 tokens per second, write and edit tasks), and 4 beat 7 at 131K (92 against 72 tokens per second).

So when the longest active sequence reaches a set length, the generator verifies a shorter window. The draft model still runs its full block.

| Environment variable | Default | Meaning |
|---|---|---|
| `EXL3_DFLASH_LONGCTX_TOKENS` | `100000` | Context length at which the short window starts. `0` turns the rule off. |
| `EXL3_DFLASH_LONGCTX_WINDOW` | `4` | Number of drafted tokens verified past that length |

The rule only has an effect when the draft block is longer than the window.

### DSpine drafter (`aio/1.6.7-dspine`)

Adds support for the DSpine draft model: a DFlash backbone with causal attention inside the block and a small "code bridge" between the drafted positions. It adds a `DSpineDraftModel` architecture next to DFlash2 and registers it in `architectures.py`.

What you need: a DSpine draft checkpoint converted to this format. The converter is not part of this repo. The draft is lossless in the same way as every draft model here: the big model verifies each token.

Status: carried as a single commit on v1.6.7. It has not been sent upstream.

## Qwen4-35B-A3B results with ExLlamaV3 1.7.0

Full setup guide (install, converting, TabbyAPI config, quirks): **[doc/aio/QWEN4_SETUP.md](doc/aio/QWEN4_SETUP.md)**.


Measured with ExLlamaV3 1.7.0 on one RTX 3090 (24 GB), with the model quantized to 4.0 bits per weight (EXL3) and a Q8 cache of 131,072 tokens.

| Load | ExLlamaV3 4.0 bpw (tokens/s) | llama.cpp UD-IQ4_XS (tokens/s) |
|---|---|---|
| 1 request | 128 | 112 |
| 4 requests at once (total) | 124 | 139 |
| 8 requests at once (total) | 136 | 164 |

| Other numbers | Result |
|---|---|
| Prompt processing, one request | 4,141 tokens/s |
| 20-task coding exam | 17 of 20 passed, the same as llama.cpp with UD-IQ4_XS |
| 5.0 bits per weight | Does not fit on one 24 GB card with a 64K-token cache |

Reading the table: on one card, ExLlamaV3 is faster for a single request, llama.cpp is faster when several requests run at once, and the two pass the same number of coding tasks. These are our numbers on our setup; yours will differ with the card, driver, prompt mix and settings.

## Looped recurrent depth for Qwen4 (branch `aio/qwen4-loop`)

Runs Qwen4-35B-A3B's middle layers (12-27) two or three times per token with the published 22.8 MB loop adapter (method and adapter by Jason Titus, MIT). It works and is tested: with an all-zero adapter, 2 and 3 passes reproduce stock logits exactly, and loop off is bit-identical to stock. Speed on one RTX 3090: 0.71x (2 passes), 0.55x (3 passes). On our coding exam it did not improve a 4-bit EXL3 model (14/20 vs 17/20, 2x slower); see the guide.

Setup, limits and results: **[doc/aio/QWEN4_LOOPING.md](doc/aio/QWEN4_LOOPING.md)**.

## Moving a patch to a new release

Each patch in the branch table is one commit, so to carry it forward, make a branch from the new upstream tag and `git cherry-pick` the commit from the closest `aio/*` branch. If it does not apply cleanly, the code it patches has changed upstream and the patch needs a fresh look. When a release does the same thing, stop carrying the patch.

## Credit

ExLlamaV3 is written by turboderp and its contributors. EXL3 quantization is based on QTIP. See the README for the full acknowledgements.
