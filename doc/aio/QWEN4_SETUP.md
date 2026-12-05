# Running Qwen4-35B-A3B with ExLlamaV3 (and TabbyAPI)

What we learned getting Qwen4-35B-A3B (35B total, ~3B active per token, MoE) running on consumer NVIDIA cards with ExLlamaV3.
Numbers are our own measurements; your hardware will differ.

## 1. Which ExLlamaV3

- **ExLlamaV3 1.7.0** (2026-12-04) is the first release that supports Qwen4 (`Qwen4ForConditionalGeneration`,
  `Qwen4MoeForConditionalGeneration` and the model's MTP draft head). Older releases refuse the model.
- Prebuilt wheels are on the upstream release page (turboderp-org/exllamav3, v1.7.0): Linux `cu128` for torch 2.8-2.11
  (Python 3.11/3.12), `cu132` for newer torch, and Windows `cu128.torch2.10.0-cp311`. They include Blackwell (sm_120,
  RTX 50xx) and Ampere (sm_86). Check the SHA256 against the release before installing.
- Install into your TabbyAPI virtual environment (copy the venv first if a server is running from it):

```sh
cp -a venv venv170
venv170/bin/python -m pip install --no-deps --force-reinstall exllamav3-1.7.0+cu128.torch2.11.0-cp312-cp312-linux_x86_64.whl
venv170/bin/python -c "import importlib.metadata as m; print(m.version('exllamav3'))"
```

`exllamav3.__version__` does not exist in this build; use `importlib.metadata` as above.

## 2. Converting the model to EXL3

```sh
python -m exllamav3.conversion.convert_model \
  -i  <qwen4-input-folder> -w <work-dir> -o <out>/Qwen4-35B-A3B-4.0bpw-exl3 \
  -b 4.0 -hb 6 -d 0,1            # -d: cards to quantize on; -dr 2,1,1,1 to split unevenly
# interrupted? the same command with -r resumes from the work dir's checkpoint
```

Quirks we hit:
- **Tokenizer location.** The official repo keeps `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json`
  and `chat_template.jinja` in a `tokenizer-compat/` subfolder. The converter (dev branch, early December) looked for
  `tokenizer.json` at the top level and failed with a bare `No such file or directory (os error 2)` that names no file.
  Workaround: make an input folder of links with the model files plus the `tokenizer-compat/*` files at the top level.
- **Work-dir space.** The work dir needs roughly the size of the output plus checkpoints (about 50 GB for 4.0 bpw).
  A full disk crashes the job; `-r` resumes after you move the work dir.
- **Speed of the conversion** depends heavily on PCIe bandwidth: on cards behind PCIe x1 risers it crawled
  (minutes per block), while a single card on a full x16 slot was many times faster.
- The output carries a separate `ngram_embedding.safetensors` (the per-layer n-gram embedding table).

Sizes we got:

| Build | On disk | Fits |
|---|---|---|
| 4.0 bpw (`-hb 6`) | 29 GB | one 24 GB card: 21.7 GB with a Q8 cache of 131,072 tokens |
| 5.0 bpw | 36 GB | NOT one 24 GB card, even with a 64K cache ("Insufficient VRAM in split"); two cards: yes |
| 2.5 bpw | (in progress) | aimed at 16 GB cards |

## 3. TabbyAPI config (one 24 GB card, 4.0 bpw)

```yaml
model:
  model_dir: /path/to/models
  model_name: Qwen4-35B-A3B-4.0bpw-exl3
  inline_model_loading: false
  cache_mode: Q8
  cache_size: 131072        # shared by all requests
  max_seq_len: 32768        # per request; 4 requests x 32K fill the cache
  gpu_split_auto: true
# optional: Qwen4's own MTP head as the drafter (speed only; output is verified by the model)
# draft_model:
#   draft_mode: mtp
```

## 4. Speed (one RTX 3090, 4.0 bpw, Q8 cache 131,072, greedy-ish sampling)

| Concurrent requests | Total output tok/s | Per request |
|---|---|---|
| 1 | 128 | 128 |
| 4 | 124 | ~44 |
| 8 | 136 | ~49 |

Prompt processing, one request: about 4,100 tok/s. For comparison, llama.cpp with the UD-IQ4_XS GGUF on the same card:
112 / 139 / 164 tok/s for 1 / 4 / 8 requests, ~1,500 tok/s prompt. On our 20-task coding exam both scored 17/20.

## 5. Quirks worth knowing

- **Windows + a card that also drives the desktop:** the desktop and apps can hold several GB. When the model fills the
  rest, the Windows driver silently spills into system RAM and speed collapses (we saw ~9 tok/s instead of ~130).
  Leave headroom, or use a card that does not drive a display.
- **Context per request** is `cache_size / concurrent requests`; a smaller window does not make decoding faster,
  it only frees VRAM.
- The KV cache is small for this model (only the full-attention layers keep K/V), so long contexts are cheap in memory.
- Looped inference (running the middle layers 2-3 times) is on a separate branch: see [QWEN4_LOOPING.md](QWEN4_LOOPING.md).
