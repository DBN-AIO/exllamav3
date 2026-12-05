"""
Qwen4 recurrent-depth ("looped") inference: relayering with a PLE layer, and the loop adapter.

CPU tests (no model): the layer map with attached (negative-index) modules, the adapter math against an
independent numpy implementation of the published formulas, adapter file handling.

Model tests need a Qwen4 EXL3 model directory in $EXL3_QWEN4_LOOP_MODEL (they skip otherwise) and run on one GPU:

    EXL3_QWEN4_LOOP_MODEL=/path/to/Qwen4-35B-A3B-exl3 pytest tests/e2e/test_qwen4_loop.py

With a zero adapter (every gate closed) each extra pass must recompute exactly what the stock model computes, so
T = 2 and T = 3 reproduce the T = 1 logits. That only holds if every pass keeps its own KV, QSA and GDN state, and
if the hooks leave the hyper-connection fusion state consistent, in prefill and in decode, with concurrent
sequences. $EXL3_QWEN4_LOOP_ADAPTER (directory with default_t2 / default_t3) adds a run of the real adapter.
"""

import json
import os
import types

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from exllamav3.model.model import Model
from exllamav3.modules.loop_adapter import LoopAdapterSpec, loop_entry_math, loop_mixer_math

HC, D, RANK = 4, 2048, 128
CORE_START, CORE_END = 12, 28
MIXERS = [15, 19, 23, 27]


# ------------------------------------------------------------------------------------------------------------
# Layer map with attached modules (PLE)
# ------------------------------------------------------------------------------------------------------------

class _Mod:
    def __init__(self, name, layer_idx):
        self.name = name
        self.layer_idx = layer_idx

    def __repr__(self):
        return self.name


def _stub_model(layer_map, n = 6, ple_before = 1):
    """embed, expand, blocks with a PLE module (layer_idx = -(block + 1)) in front of block ple_before, final, head"""
    cls = type("Stub", (Model,), {})
    cls.__abstractmethods__ = frozenset()
    m = object.__new__(cls)
    m.config = types.SimpleNamespace(layer_map = layer_map, layer_map_str = None)
    m.modules = [_Mod("embed", None), _Mod("expand", None)]
    for i in range(n):
        if i == ple_before:
            m.modules.append(_Mod("ple", -(i + 1)))
        m.modules.append(_Mod(f"b{i}", i))
    m.last_kv_module_idx = len(m.modules) - 1
    m.modules += [_Mod("final", None), _Mod("head", None)]
    m.fwd_modules = []
    return m


@pytest.mark.nogpu
def test_layer_map_none():
    m = _stub_model(None)
    m.prepare_layer_map()
    assert [(x.name, i) for x, i, _ in m.fwd_modules] == [(x.name, 0) for x in m.modules]
    assert m.last_kv_module_idx_instance == (m.last_kv_module_idx, 0)


@pytest.mark.nogpu
def test_layer_map_identity_equals_none():
    a = _stub_model(None)
    a.prepare_layer_map()
    b = _stub_model(list(range(6)))
    b.prepare_layer_map()
    assert [(x.name, i, j) for x, i, j in a.fwd_modules] == [(x.name, i, j) for x, i, j in b.fwd_modules]
    assert a.last_kv_module_idx_instance == b.last_kv_module_idx_instance
    assert b.num_unmapped_layers() == 6


@pytest.mark.nogpu
def test_layer_map_loop_with_ple():
    # blocks 2..4 run twice; the PLE module in front of block 1 stays where it was and runs once
    m = _stub_model([0, 1, 2, 3, 4, 2, 3, 4, 5])
    m.prepare_layer_map()
    names = [(x.name, i) for x, i, _ in m.fwd_modules]
    assert names == [
        ("embed", 0), ("expand", 0), ("b0", 0), ("ple", 0), ("b1", 0),
        ("b2", 0), ("b3", 0), ("b4", 0), ("b2", 1), ("b3", 1), ("b4", 1), ("b5", 0),
        ("final", 0), ("head", 0),
    ]
    # the module index of each entry is the module's place in the unmapped list, and the prefill ends on the last
    # block's only instance
    assert all(m.modules[j] is x for x, _, j in m.fwd_modules)
    assert m.last_kv_module_idx_instance == (m.modules.index(next(x for x in m.modules if x.name == "b5")), 0)
    assert m.get_layer_instances(-2) == [(-2, 0)]
    assert m.get_layer_instances(3) == [(3, 0), (3, 1)]


@pytest.mark.nogpu
def test_layer_map_last_block_repeated():
    m = _stub_model([0, 1, 2, 3, 4, 5, 4, 5])
    m.prepare_layer_map()
    assert m.last_kv_module_idx_instance == (m.last_kv_module_idx, 1)
    assert [(x.name, i) for x, i, _ in m.fwd_modules if x.name == "b5"] == [("b5", 0), ("b5", 1)]


# ------------------------------------------------------------------------------------------------------------
# Adapter file and math
# ------------------------------------------------------------------------------------------------------------

def make_adapter(directory, passes, gates = 0.0, seed = 0, tables = 0.02):
    """Write an adapter in the published layout. gates = 0 closes every gate (entry returns the anchor, mixers are the
    identity), whatever the tables hold"""
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape, s = 1.0: (torch.randn(*shape, generator = g) * s)
    t = {
        "workspace_entry.entry_a_t": r(2 * HC * D, RANK, s = tables).bfloat16(),
        "workspace_entry.entry_b_t": r(RANK, HC * D, s = tables * 10).bfloat16(),
        "workspace_entry.norm_s.weight": r(HC, D, s = 1e-3),
        "workspace_entry.norm_a.weight": r(HC, D, s = 1e-3),
    }
    for L in MIXERS:
        t[f"mixer.{L}.mix_a_t"] = r(HC * D, RANK, s = tables).bfloat16()
        t[f"mixer.{L}.mix_b_t"] = r(RANK, HC * D, s = tables * 10).bfloat16()
        t[f"mixer.{L}.norm.weight"] = r(HC, D, s = 1e-3)
    for p in range(1, passes):
        t[f"pass.{p}.workspace_entry.gs_tanh"] = r(HC, D, s = gates)
        t[f"pass.{p}.workspace_entry.gm"] = r(HC, D, s = gates)
        t[f"pass.{p}.workspace_entry.gm_tanh"] = torch.tanh(t[f"pass.{p}.workspace_entry.gm"])
        for L in MIXERS:
            gam = r(HC, D, s = gates)
            dk = r(HC, D, s = gates)
            t[f"pass.{p}.mixer.{L}.gamma"] = gam
            t[f"pass.{p}.mixer.{L}.gamma_tanh"] = torch.tanh(gam)
            t[f"pass.{p}.mixer.{L}.one_plus_dkappa"] = 1 + dk
            t[f"pass.{p}.mixer.{L}.one_plus_dkappa_tanh"] = 1 + torch.tanh(dk)
    os.makedirs(directory, exist_ok = True)
    save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(directory, "loop_adapter_mlx.safetensors"))
    meta = {
        "format": "mlx_serve_looped_qwen4_exp_v1", "num_passes": passes, "core_start": CORE_START,
        "core_end": CORE_END, "hc_count": HC, "hidden_size": D, "mixer_layers": MIXERS,
        "mixer_source": "core_exit", "s_hat_mode": "rms_match", "delta_rms_match": True, "sushi_compat": False,
        "strip_zero_loras": True, "max_trained_passes": 3, "coda_lora_layers": 0, "loop_cd_omega": 0.0,
        "loop_cd_ref": "first", "dtype": "bfloat16",
    }
    with open(os.path.join(directory, "loop_adapter_mlx.json"), "w") as f:
        json.dump(meta, f)
    return directory


def _np_rms_norm_one_plus(x, w):
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims = True) + 1e-6)) * (1.0 + w)


def _np_rms_match(src, ref):
    s = np.sqrt((src * src).mean(-1, keepdims = True) + 1e-6)
    r = np.sqrt((ref * ref).mean(-1, keepdims = True) + 1e-6)
    return src * (r / s)


@pytest.mark.nogpu
def test_adapter_math_matches_reference_formulas(tmp_path):
    """The entry and mixer against the published numpy/MLX formulas, in fp32 with fp32 tables"""
    d = make_adapter(str(tmp_path / "t3"), 3, gates = 0.05, tables = 0.01)
    spec = LoopAdapterSpec(d, 3)
    names = [k for k in ["workspace_entry.entry_a_t", "workspace_entry.entry_b_t", "workspace_entry.norm_s.weight",
                         "workspace_entry.norm_a.weight", "pass.2.workspace_entry.gs_tanh",
                         "pass.2.workspace_entry.gm", "pass.2.workspace_entry.gm_tanh", "mixer.19.mix_a_t",
                         "mixer.19.mix_b_t", "mixer.19.norm.weight", "pass.2.mixer.19.gamma",
                         "pass.2.mixer.19.one_plus_dkappa", "pass.2.mixer.19.gamma_tanh",
                         "pass.2.mixer.19.one_plus_dkappa_tanh"]]
    w = {k: v.float().numpy() for k, v in spec.read(names).items()}
    rng = np.random.default_rng(1)
    R = 5
    anchor = rng.standard_normal((R, HC, D)).astype(np.float32) * 3.0
    s_prev = rng.standard_normal((R, HC, D)).astype(np.float32) * 2.0
    x = rng.standard_normal((R, HC, D)).astype(np.float32)

    # reference entry (mlx_sidecar.apply_workspace_entry, raw gm with tanh applied once)
    ns = _np_rms_norm_one_plus(s_prev, w["workspace_entry.norm_s.weight"])
    na = _np_rms_norm_one_plus(anchor, w["workspace_entry.norm_a.weight"])
    s_hat = _np_rms_match(ns, anchor)
    cat = np.concatenate([ns.reshape(R, -1), na.reshape(R, -1)], -1)
    delta = ((cat @ w["workspace_entry.entry_a_t"]) @ w["workspace_entry.entry_b_t"]).reshape(R, HC, D)
    delta = _np_rms_match(delta, anchor)
    ref = anchor + w["pass.2.workspace_entry.gs_tanh"] * (s_hat - anchor) + np.tanh(w["pass.2.workspace_entry.gm"]) * delta
    got = loop_entry_math(
        torch.from_numpy(anchor), torch.from_numpy(s_prev),
        1 + torch.from_numpy(w["workspace_entry.norm_s.weight"]), 1 + torch.from_numpy(w["workspace_entry.norm_a.weight"]),
        torch.from_numpy(w["workspace_entry.entry_a_t"]), torch.from_numpy(w["workspace_entry.entry_b_t"]),
        torch.from_numpy(w["pass.2.workspace_entry.gs_tanh"]), torch.from_numpy(w["pass.2.workspace_entry.gm_tanh"]),
    ).numpy()
    np.testing.assert_allclose(got, ref, rtol = 1e-3, atol = 1e-4)
    # the gates are small but not negligible: the entry really moves the stream
    assert np.abs(ref - anchor).max() > 1e-2

    # reference mixer (apply_mixer: raw one_plus_dkappa - 1 and gamma through tanh once)
    u = _np_rms_norm_one_plus(s_prev, w["mixer.19.norm.weight"]).reshape(R, -1)
    delta = ((u @ w["mixer.19.mix_a_t"]) @ w["mixer.19.mix_b_t"]).reshape(R, HC, D)
    delta = _np_rms_match(delta, x)
    ref = (1.0 + np.tanh(w["pass.2.mixer.19.one_plus_dkappa"] - 1.0)) * x + np.tanh(w["pass.2.mixer.19.gamma"]) * delta
    got = loop_mixer_math(
        torch.from_numpy(x), torch.from_numpy(s_prev), 1 + torch.from_numpy(w["mixer.19.norm.weight"]),
        torch.from_numpy(w["mixer.19.mix_a_t"]), torch.from_numpy(w["mixer.19.mix_b_t"]),
        torch.from_numpy(w["pass.2.mixer.19.one_plus_dkappa_tanh"]), torch.from_numpy(w["pass.2.mixer.19.gamma_tanh"]),
    ).numpy()
    np.testing.assert_allclose(got, ref, rtol = 1e-3, atol = 1e-4)
    assert np.abs(ref - x).max() > 1e-3


@pytest.mark.nogpu
def test_zero_gates_are_identity(tmp_path):
    spec = LoopAdapterSpec(make_adapter(str(tmp_path / "z"), 2, gates = 0.0), 2)
    w = spec.read(["workspace_entry.entry_a_t", "workspace_entry.entry_b_t", "pass.1.workspace_entry.gs_tanh",
                   "pass.1.workspace_entry.gm_tanh", "mixer.15.mix_a_t", "mixer.15.mix_b_t",
                   "pass.1.mixer.15.one_plus_dkappa_tanh", "pass.1.mixer.15.gamma_tanh"])
    anchor = torch.randn(7, HC, D) * 5
    s_prev = torch.randn(7, HC, D)
    one = torch.ones(HC, D)
    out = loop_entry_math(anchor, s_prev, one, one, w["workspace_entry.entry_a_t"].float(), w["workspace_entry.entry_b_t"].float(),
                          w["pass.1.workspace_entry.gs_tanh"], w["pass.1.workspace_entry.gm_tanh"])
    assert torch.equal(out, anchor)
    out = loop_mixer_math(anchor, s_prev, one, w["mixer.15.mix_a_t"].float(), w["mixer.15.mix_b_t"].float(),
                          w["pass.1.mixer.15.one_plus_dkappa_tanh"], w["pass.1.mixer.15.gamma_tanh"])
    assert torch.equal(out, anchor)


@pytest.mark.nogpu
def test_adapter_resolution_and_pass_count(tmp_path):
    make_adapter(str(tmp_path / "mlx" / "default_t2"), 2)
    make_adapter(str(tmp_path / "mlx" / "default_t3"), 3)
    assert LoopAdapterSpec(str(tmp_path), 3).num_passes == 3
    assert LoopAdapterSpec(str(tmp_path / "mlx" / "default_t2")).num_passes == 2
    # the per-pass gates are folded for one pass count
    with pytest.raises(ValueError):
        LoopAdapterSpec(str(tmp_path / "mlx" / "default_t2"), 3)
    with pytest.raises(FileNotFoundError):
        LoopAdapterSpec(str(tmp_path), 4)
    spec = LoopAdapterSpec(str(tmp_path), 3)
    lm = spec.layer_map(40)
    assert len(lm) == 12 + 16 * 3 + 12
    assert lm[:12] == list(range(12)) and lm[-12:] == list(range(28, 40))
    assert lm[12:44] == list(range(12, 28)) * 2


# ------------------------------------------------------------------------------------------------------------
# Model tests
# ------------------------------------------------------------------------------------------------------------

MODEL_DIR = os.environ.get("EXL3_QWEN4_LOOP_MODEL")
REAL_ADAPTER = os.environ.get("EXL3_QWEN4_LOOP_ADAPTER")
needs_model = pytest.mark.skipif(not MODEL_DIR, reason = "EXL3_QWEN4_LOOP_MODEL not set")

PROMPT_TOKENS = 192
DECODE_STEPS = 12
_cache = {}


def _run(device, key, *args):
    """Load the model with extra model_init arguments, return teacher-forced logits: cache-less, prefill + decode of
    one sequence, and two concurrent sequences. Results are kept per key (a load takes a while)"""
    if key in _cache:
        return _cache[key]
    from testlib.e2e import load_model, forward_logits, prefill_decode_logits
    with load_model(MODEL_DIR, device, *args, cache_tokens = 8192) as lm:
        ids = lm.encode(max_tokens = PROMPT_TOKENS + DECODE_STEPS)
        ids2 = lm.encode("def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\n" * 12,
                         max_tokens = PROMPT_TOKENS + DECODE_STEPS)
        res = {
            "forward": forward_logits(lm, ids)[0],
            "single": prefill_decode_logits(lm, ids, DECODE_STEPS),
            "batch": prefill_decode_logits(lm, [ids, ids2], DECODE_STEPS),
        }
    _cache[key] = res
    return res


def _maxdiff(a, b):
    return (a - b).abs().max().item()


@needs_model
def test_identity_layer_map_is_bit_identical(device):
    stock = _run(device, "stock")
    ident = _run(device, "ident", "-layer_map", "0..39")
    assert torch.equal(stock["forward"], ident["forward"])
    assert torch.equal(stock["single"], ident["single"])
    for a, b in zip(stock["batch"], ident["batch"]):
        assert torch.equal(a, b)


@needs_model
def test_repeated_range_loads_and_runs(device):
    # layers 12..27 twice with the PLE layer in front of block 1: no adapter, the second pass sees the first one's output
    res = _run(device, "dup", "-layer_map", "0..27,12..27,28..39")
    assert torch.isfinite(res["forward"]).all()
    assert torch.isfinite(res["single"]).all()


@needs_model
@pytest.mark.parametrize("passes", [2, 3])
def test_zero_adapter_reproduces_stock(device, tmp_path_factory, passes):
    d = make_adapter(str(tmp_path_factory.mktemp(f"zero{passes}")), passes, gates = 0.0)
    stock = _run(device, "stock")
    looped = _run(device, f"zero{passes}", "-loop_adapter", d, "-loop_passes", str(passes))
    diffs = {
        "forward": _maxdiff(stock["forward"], looped["forward"]),
        "single": _maxdiff(stock["single"], looped["single"]),
        "batch0": _maxdiff(stock["batch"][0], looped["batch"][0]),
        "batch1": _maxdiff(stock["batch"][1], looped["batch"][1]),
    }
    print(f"zero adapter T={passes}: max |logit diff| vs stock:", diffs)
    # greedy tokens agree everywhere
    for k in ("single",):
        assert torch.equal(stock[k].argmax(-1), looped[k].argmax(-1))
    assert max(diffs.values()) < 5e-3, diffs


@needs_model
@pytest.mark.skipif(not REAL_ADAPTER, reason = "EXL3_QWEN4_LOOP_ADAPTER not set")
@pytest.mark.parametrize("passes", [2, 3])
def test_real_adapter_runs(device, passes):
    stock = _run(device, "stock")
    looped = _run(device, f"real{passes}", "-loop_adapter", REAL_ADAPTER, "-loop_passes", str(passes))
    assert torch.isfinite(looped["single"]).all()
    # the adapter perturbs the model slightly, it does not replace it
    kl = torch.nn.functional.kl_div(
        torch.log_softmax(looped["single"], -1), torch.log_softmax(stock["single"], -1),
        log_target = True, reduction = "batchmean",
    ).item()
    print(f"real adapter T={passes}: KL(stock || looped) per decode position = {kl:.5f}")
    assert kl < 1.0
