# Looped (recurrent-depth) Qwen4-35B-A3B in ExLlamaV3

Branch: **`aio/qwen4-loop`** (based on upstream `dev` e8c77500). Status: works and is tested for correctness;
the quality benefit on quantized EXL3 models is still being measured (see "Results").

## What looping is

Normally each token passes through the model's 40 layers once. A looped model runs the middle 16 layers
(12-27) two or three times per token. A tiny adapter (22.8 MB: one "workspace entry" and four "cross-pass mixers")
teaches those unchanged layers to refine their own previous pass. The base weights are not modified; with looping off
the model is exactly stock Qwen4.

Credit: the method, training and adapter are by Jason Titus
([blog post](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/),
[jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen), MIT; adapter
[sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)).
Their published results (FP8 model, vLLM) include LiveCodeBench v6 48.3% -> 66.7% at 3 passes.
This branch is an independent ExLlamaV3 port.

## How it works in ExLlamaV3

- ExLlamaV3 can already run a layer more than once with a separate cache per pass (`config.layer_map`, also used by
  `architecture/inkling2_loop.py`). The loop repeats layers 12..27 T times; every pass gets its own K/V cache and its
  own linear-attention (GDN) state, so passes never overwrite each other.
- The adapter runs as `pre` modules: the entry on block 12, the mixers on blocks 15, 19, 23 and 27.
- One fix to relayering was needed: the per-layer n-gram embedding module has a negative layer index and was dropped by
  the layer map (commit "Relayering: keep negative-index modules (PLE) attached to the following block").

## Setup

1. Install ExLlamaV3 **1.7.0** (see [QWEN4_SETUP.md](QWEN4_SETUP.md)) and convert/download a Qwen4-35B-A3B EXL3 model.
2. Get this branch's Python code. The branch only changes Python files, so the 1.7.0 compiled extension works as-is:

```sh
git clone -b aio/qwen4-loop https://github.com/DBN-AIO/exllamav3.git exllamav3-loop
export PYTHONPATH=/path/to/exllamav3-loop      # this branch's Python over the installed 1.7.0 extension
```

3. Download the adapter pack for the number of passes you want (each pack is folded for one T):

```sh
hf download sliderforthewin/Looped-Qwen4-35B-A3B --include "mlx/default_t3/*" --local-dir looped-qwen4-adapter
```

4. Turn it on, either with environment variables (works under TabbyAPI with no code change):

```sh
export EXL3_LOOP_ADAPTER=/path/to/looped-qwen4-adapter/mlx/default_t3
export EXL3_LOOP_PASSES=3
```

or in Python, `Config.from_directory(model_dir, loop_adapter=..., loop_passes=3)`, or with the example scripts'
`-loop_adapter` / `-loop_passes` arguments (`exllamav3/model_init.py`).

## Rules and limits

- The pack must match T: use `default_t2` with 2 passes and `default_t3` with 3. A mismatched pack is refused.
  The adapter was trained for up to 3 passes.
- Use the `mlx/default_tT` pack (its gates are stored with `*_tanh` keys and are applied once). The adapter's norm
  weights are zero-centred and applied as `1 + w`.
- Single card or layer split only: tensor parallel is not supported with a layer map.
- Turn off MTP / draft models when looping (the drafter does not follow the layer map).
- LoopCD (`loop_cd_omega != 0`) is not implemented; the published packs ship 0.0, so this does not matter for them.
- Budget extra cache: every extra pass adds K/V for the 4 full-attention layers in the looped range plus extra GDN
  state (about +2.3 GiB at 131,072 tokens for 3 passes).

## Correctness tests

`tests/e2e/test_qwen4_loop.py` (needs the model; set its path by environment variable) plus CPU-only tests for the
layer map, the adapter math and the adapter file loading.
- With an all-zero adapter, 2 and 3 passes reproduce stock logits exactly (max abs difference 0.0) in a cache-less
  forward, prefill + 12 decode steps, and two concurrent sequences in the dynamic generator. This proves the per-pass
  caches are isolated.
- Loop off (T=1) is bit-identical to unmodified 1.7.0 and to unmodified `dev`.
- With the real adapter, outputs stay coherent; per-token KL against stock is about 0.02 nats.

## Results (one RTX 3090, 4.0 bpw EXL3)

| | Decode, one request | vs stock | Prefill (2,048 tokens) |
|---|---|---|---|
| stock (T=1) | 138 tok/s | 1.00 | ~21,300 tok/s |
| T=2 | 98 tok/s | 0.71 | ~15,100 tok/s |
| T=3 | 76 tok/s | 0.55 | ~11,600 tok/s |

### Quality on our 20-task coding exam (4.0 bpw EXL3, one RTX 3090)

| | Passed | First try | Minutes |
|---|---|---|---|
| stock | 17 / 20 | 13 | 30 |
| looped, T=3 | 14 / 20 (3 of the 6 misses were harness errors, not model failures) | 12 | 64 |

On our exam, looping at T=3 did **not** improve results on this 4-bit EXL3 model and took about twice as long. Strata's
own loop option on its own build showed the same picture (16/20 vs 17/20, 2.3x slower). The published gains were
measured on an FP8 model with different benchmarks (LiveCodeBench, AIME); quantization to 4 bits may remove the small
improvement the adapter adds (about 0.0075 nats of validation loss). Our exam may also be too easy to show it: every
Qwen4 build we tried scores 17/20. We plan to re-test on a harder problem set and at higher bits per weight; until
then, treat looping on quantized EXL3 models as experimental.
