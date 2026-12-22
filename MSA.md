# MSA: architecture of this fork

Checked on 2026-12-21 against `aio-main` at `22f8f3b1`.

## What it is

A fork of [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), an inference library for running large language models on GPUs. ExLlamaV3 is turboderp's work (MIT license, unchanged). This fork carries a few small patches and some notes.

`aio-main` is upstream `master` at `1a572759` (version 1.7.0) plus documentation only: `AIO_FORK.md`, a note at the top of `README.md`, `doc/aio/`, and this file. It has no code changes. To run a patch you check out its branch.

## Parts and where each runs

| Part | What it is | Where it runs |
|---|---|---|
| `exllamav3/` | The Python package and the CUDA / HIP / C++ extension (`exllamav3/exllamav3_ext`) | On the user's machine, inside their Python environment |
| `examples/`, `eval/`, `util/`, `convert.py` | Upstream's example scripts, benchmarks and model converter | Run by hand |
| `tests/` | Upstream's pytest suite | Run by hand |
| `.github/workflows/` | Upstream's wheel build and compiler cache workflows, both started by hand only | A CI service |

The fork is a library. It has no service and no hosted deployment.

## Branches

| Branch | Base | Difference from the base |
|---|---|---|
| `aio-main` (default) | upstream `master` `1a572759` | Documentation only |
| `master`, `dev`, `dev_rocm_test` | upstream | Copies of upstream branches |
| `aio/1.6.0-patches`, `aio/1.6.1-patches` | tags `v1.6.0`, `v1.6.1` | One commit: a DFlash2 draft model with a tensor-parallel target, and a shorter verify window at long context |
| `aio/1.6.2-patches` to `aio/1.6.4-patches` | tags `v1.6.2` to `v1.6.4` | One commit: the shorter verify window at long context |
| `aio/1.6.7-dspine` | tag `v1.6.7` | One commit: DSpine draft model support |
| `aio/qwen4-loop` | upstream `dev` `e8c77500` | Two commits: looped (recurrent depth) inference for Qwen4, and a relayering fix it needs |

`AIO_FORK.md` says each patch branch is a single commit on one upstream release. That does not hold for `aio/qwen4-loop`: it has two commits and sits on upstream `dev`.

Work happens on a separate Git server. The GitHub repository is the public copy.

## How to build

The same as upstream; see "Installation" in `README.md`. In a Python environment that already has `torch`:

```sh
pip install --no-build-isolation .
```

`pip install .` without that option installs the extension sources and compiles them on first import. Setting `EXLLAMA_NOCOMPILE` skips the compile step. Building needs the CUDA toolkit, or ROCm for AMD.

Not verified: no build was run while writing this file.

## How to test

```sh
pytest tests                    # everything this machine can run; missing models or GPUs skip
pytest tests -m "not model"     # only tests that need no model files
```

Most tests need a GPU. `tests/README.md` describes the markers, options and model registry. The looped Qwen4 tests are in `tests/e2e/test_qwen4_loop.py` on `aio/qwen4-loop`. The other patch branches add no test files.

Not verified: no tests were run while writing this file.

## How to release

The fork publishes no releases and no wheels. The version tags are upstream's. `.github/workflows/build.yml` can build wheels and attach them to a release, but only when started by hand, and the public copy has no recorded runs of it.

To move a patch to a newer upstream release: branch from the new tag, `git cherry-pick` the commit from the closest `aio/*` branch, run the tests, and add the branch to the table above and in `AIO_FORK.md`.

## How to recover

- Any clone of the public copy holds `aio-main` and every `aio/*` branch. On 2026-12-21 those branch heads matched the working server.
- Upstream code and prebuilt wheels can be fetched again from turboderp-org/exllamav3.
- A bad patch branch is dropped by checking out its base tag.

## What is unfinished

- Upstream's latest release on 2026-12-21 was v1.7.5. `aio-main` is at 1.7.0 and the patches have not been moved past it.
- Not verified: whether a later upstream release makes any patch unnecessary.
- DSpine: the checkpoint converter is not in this repository, and the patch has not been sent upstream.
- Looped Qwen4: correctness is tested; a quality gain on 4-bit models has not been shown (`doc/aio/QWEN4_LOOPING.md`). Tensor parallel is not supported with it.

## Keeping this file true

Change the code, change this file in the same pull request. No automated check enforces this.
