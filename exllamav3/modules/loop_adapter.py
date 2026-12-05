from __future__ import annotations
from typing_extensions import override
import json
import os
import torch
from safetensors import safe_open
from .module import Module
from .hyperconnections import hc_flush
from ..util.device_copy import to_device

# Recurrent-depth ("looped") inference for hyper-connection models whose middle layers can be run more than
# once, e.g. Qwen4 with a core of layers [core_start, core_end) and the published loop adapter:
#
#   embed -> layers [0, core_start) -> anchor
#   pass 0: core layers as they are
#   pass p > 0: x = entry_p(anchor, exit of pass p-1); core layers, with a cross-pass mixer in front of each
#               mixer layer; the stream leaving the last pass goes on to layers [core_end, N)
#
# Every pass is a separate instance of the core layers (config.layer_map), so each pass keeps its own KV cache,
# QSA indexer planes and recurrent state while sharing all weights. The adapter adds the entry and mixer
# modules, which are attached to the first core block and to the mixer layers as "pre" modules of the block.
# All of it is token-local. A zero adapter (entry returns the anchor, mixers are identities) makes every pass
# recompute the stock model, which is the correctness test of the state handling.
#
# Streams are (bsz, seq, hc, hidden) fp32. Norm weights in the adapter are zero-centered, applied as (1 + w).

LOOP_EPS = 1e-6


def _norm_one_plus(x: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    """x (R, hc, D) fp32, w1 (hc, D) = 1 + w"""
    ms = x.square().mean(dim = -1, keepdim = True)
    return x * torch.rsqrt(ms + LOOP_EPS) * w1


def _rms_match(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Scale src per stream to the rms of ref"""
    s = torch.rsqrt(src.square().mean(dim = -1, keepdim = True) + LOOP_EPS)
    r = torch.sqrt(ref.square().mean(dim = -1, keepdim = True) + LOOP_EPS)
    return src * (r * s)


def loop_entry_math(
    anchor: torch.Tensor,
    s_prev: torch.Tensor,
    norm_s1: torch.Tensor,
    norm_a1: torch.Tensor,
    entry_a: torch.Tensor,
    entry_b: torch.Tensor,
    gs_tanh: torch.Tensor,
    gm_tanh: torch.Tensor,
) -> torch.Tensor:
    """
    Workspace entry of one extra pass. anchor and s_prev (R, hc, D) fp32; entry_a (2 * hc * D, rank),
    entry_b (rank, hc * D) low-rank tables (fp16 or fp32); gates (hc, D) fp32 with tanh already applied.
    """
    R, H, D = anchor.shape
    ns = _norm_one_plus(s_prev, norm_s1)
    na = _norm_one_plus(anchor, norm_a1)
    s_hat = _rms_match(ns, anchor)
    cat = torch.cat((ns.reshape(R, H * D), na.reshape(R, H * D)), dim = -1).to(entry_a.dtype)
    delta = torch.matmul(torch.matmul(cat, entry_a), entry_b).float().view(R, H, D)
    delta = _rms_match(delta, anchor)
    return anchor + gs_tanh * (s_hat - anchor) + gm_tanh * delta


def loop_mixer_math(
    x: torch.Tensor,
    m_prev: torch.Tensor,
    norm1: torch.Tensor,
    mix_a: torch.Tensor,
    mix_b: torch.Tensor,
    one_plus_dkappa: torch.Tensor,
    gamma_tanh: torch.Tensor,
) -> torch.Tensor:
    """
    Cross-pass mixer in front of a mixer layer of an extra pass. x (the stream entering the layer) and m_prev (the
    exit stream of the previous pass) (R, hc, D) fp32; mix_a (hc * D, rank), mix_b (rank, hc * D).
    """
    R, H, D = x.shape
    u = _norm_one_plus(m_prev, norm1).reshape(R, H * D).to(mix_a.dtype)
    delta = torch.matmul(torch.matmul(u, mix_a), mix_b).float().view(R, H, D)
    delta = _rms_match(delta, x)
    return one_plus_dkappa * x + gamma_tanh * delta


class LoopAdapterSpec:
    """A loop adapter on disk: loop_adapter_mlx.json + loop_adapter_mlx.safetensors (the "mlx" pack, which stores
    the gates with tanh already applied under the *_tanh keys)"""

    JSON_NAME = "loop_adapter_mlx.json"
    ST_NAME = "loop_adapter_mlx.safetensors"

    def __init__(self, directory: str, passes: int | None = None):
        self.directory = self.resolve(directory, passes)
        with open(os.path.join(self.directory, self.JSON_NAME), encoding = "utf8") as f:
            self.meta = json.load(f)
        self.st_file = os.path.join(self.directory, self.ST_NAME)
        m = self.meta
        self.num_passes = int(m["num_passes"])
        self.core_start = int(m["core_start"])
        self.core_end = int(m["core_end"])
        self.hc_count = int(m["hc_count"])
        self.hidden_size = int(m["hidden_size"])
        self.mixer_layers = [int(i) for i in m["mixer_layers"]]
        if passes is not None and passes != self.num_passes:
            raise ValueError(
                f"Loop adapter {self.directory} is folded for {self.num_passes} passes, {passes} requested. "
                f"The per-pass gates depend on the pass count, use the adapter for the same number of passes."
            )
        # What this implementation covers
        for key, val in (
            ("mixer_source", "core_exit"),
            ("s_hat_mode", "rms_match"),
            ("delta_rms_match", True),
            ("strip_zero_loras", True),
            ("coda_lora_layers", 0),
        ):
            if m.get(key, val) != val:
                raise NotImplementedError(f"Loop adapter option {key} = {m.get(key)!r} is not supported")
        if m.get("loop_cd_omega", 0.0) != 0.0:
            raise NotImplementedError("Loop adapter with LoopCD (loop_cd_omega != 0) is not supported")

    @classmethod
    def resolve(cls, directory: str, passes: int | None) -> str:
        """The directory holding the adapter files: directory itself, or default_t{passes} under it (or mlx/)"""
        cands = [directory]
        if passes is not None:
            cands += [
                os.path.join(directory, f"default_t{passes}"),
                os.path.join(directory, "mlx", f"default_t{passes}"),
            ]
        for c in cands:
            if os.path.isfile(os.path.join(c, cls.JSON_NAME)) and os.path.isfile(os.path.join(c, cls.ST_NAME)):
                return c
        raise FileNotFoundError(f"No loop adapter ({cls.JSON_NAME}) found in {directory}")

    def layer_map(self, num_layers: int) -> list[int]:
        core = list(range(self.core_start, self.core_end))
        return list(range(self.core_start)) + core * self.num_passes + list(range(self.core_end, num_layers))

    def read(self, names: list[str]) -> dict[str, torch.Tensor]:
        """Named tensors of the adapter, on the CPU in their stored dtype"""
        with safe_open(self.st_file, framework = "pt", device = "cpu") as f:
            return {k: f.get_tensor(k) for k in names}


class LoopHook(Module):
    """Base of the "pre" modules of a looped block"""

    def __init__(self, config, key: str, spec: LoopAdapterSpec, table_dtype: torch.dtype = torch.half):
        super().__init__(config, key, None)
        self.spec = spec
        self.table_dtype = table_dtype
        self.loaded = False

    @override
    def optimizer_targets(self):
        return []

    @override
    def get_tensors(self):
        return {}

    def _enter(self, x: torch.Tensor, params: dict, replaces: bool) -> torch.Tensor:
        # A deferred hyper-connection apply_ and a deferred residual add are still owed to this stream
        hc_flush(params)
        pending = params.pop("resid_pending", None)
        if pending is not None:
            x += pending
        if replaces:
            # The weighted stream copy the previous site handed over is for the stream this hook replaces
            # (it would be refused as the tensor differs, this just does not leave it lying around)
            params.pop("gr_weighted", None)
        return x

    def _state(self, params: dict) -> dict:
        st = params.get("loop")
        if st is None:
            st = params["loop"] = {}
        return st

    @staticmethod
    def _on(st: dict, name: str, device) -> torch.Tensor:
        t = st[name]
        if t.device != device:
            cache = st.setdefault("_dev", {})
            ck = (name, device)
            if ck not in cache:
                cache[ck] = to_device(t, device)
            t = cache[ck]
        return t


class LoopEntry(LoopHook):
    """Pre module of the first core block: pass 0 records the anchor, later passes restart from it"""

    def __init__(self, config, key: str, spec: LoopAdapterSpec, **kwargs):
        super().__init__(config, key, spec, **kwargs)

    @override
    def weights_numel(self):
        s = self.spec
        return 3 * s.hc_count * s.hidden_size * 128 * 2

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        s = self.spec
        names = [
            "workspace_entry.entry_a_t", "workspace_entry.entry_b_t",
            "workspace_entry.norm_s.weight", "workspace_entry.norm_a.weight",
        ]
        for p in range(1, s.num_passes):
            names += [f"pass.{p}.workspace_entry.gs_tanh", f"pass.{p}.workspace_entry.gm_tanh"]
        t = s.read(names)
        td = self.table_dtype
        self.entry_a = t["workspace_entry.entry_a_t"].to(device, td)
        self.entry_b = t["workspace_entry.entry_b_t"].to(device, td)
        self.norm_s1 = (1.0 + t["workspace_entry.norm_s.weight"].float()).to(device)
        self.norm_a1 = (1.0 + t["workspace_entry.norm_a.weight"].float()).to(device)
        self.gs = {}
        self.gm = {}
        for p in range(1, s.num_passes):
            self.gs[p] = t[f"pass.{p}.workspace_entry.gs_tanh"].float().to(device)
            self.gm[p] = t[f"pass.{p}.workspace_entry.gm_tanh"].float().to(device)
        self.loaded = True

    @override
    def unload(self):
        super().unload()
        self.entry_a = self.entry_b = None
        self.gs = self.gm = None
        self.loaded = False

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None) -> torch.Tensor:
        inst = params.get("layer_instance", 0) or 0
        x = self._enter(x, params, inst > 0)
        st = self._state(params)
        st.pop("_dev", None)
        if inst == 0:
            # The stream is updated in place by the layers that follow
            st["anchor"] = x.clone()
            st["s_prev"] = None
            return x
        s_prev = x
        st["s_prev"] = s_prev
        st.pop("_dev", None)
        anchor = self._on(st, "anchor", x.device)
        shape = x.shape
        H, D = shape[-2:]
        out = loop_entry_math(
            anchor.reshape(-1, H, D), s_prev.reshape(-1, H, D),
            self.norm_s1, self.norm_a1, self.entry_a, self.entry_b,
            self.gs[inst], self.gm[inst],
        )
        return out.view(shape)


class LoopMixer(LoopHook):
    """Pre module of a mixer layer: in extra passes mixes the previous pass's exit stream into the stream"""

    def __init__(self, config, key: str, spec: LoopAdapterSpec, layer: int, **kwargs):
        super().__init__(config, key, spec, **kwargs)
        self.layer = layer

    @override
    def weights_numel(self):
        s = self.spec
        return 2 * s.hc_count * s.hidden_size * 128

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        s = self.spec
        L = self.layer
        names = [f"mixer.{L}.mix_a_t", f"mixer.{L}.mix_b_t", f"mixer.{L}.norm.weight"]
        for p in range(1, s.num_passes):
            names += [f"pass.{p}.mixer.{L}.one_plus_dkappa_tanh", f"pass.{p}.mixer.{L}.gamma_tanh"]
        t = s.read(names)
        td = self.table_dtype
        self.mix_a = t[f"mixer.{L}.mix_a_t"].to(device, td)
        self.mix_b = t[f"mixer.{L}.mix_b_t"].to(device, td)
        self.norm1 = (1.0 + t[f"mixer.{L}.norm.weight"].float()).to(device)
        self.opd = {}
        self.gamma = {}
        for p in range(1, s.num_passes):
            self.opd[p] = t[f"pass.{p}.mixer.{L}.one_plus_dkappa_tanh"].float().to(device)
            self.gamma[p] = t[f"pass.{p}.mixer.{L}.gamma_tanh"].float().to(device)
        self.loaded = True

    @override
    def unload(self):
        super().unload()
        self.mix_a = self.mix_b = None
        self.opd = self.gamma = None
        self.loaded = False

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None) -> torch.Tensor:
        inst = params.get("layer_instance", 0) or 0
        if inst == 0:
            return x
        x = self._enter(x, params, True)
        st = params["loop"]
        m_prev = self._on(st, "s_prev", x.device)
        shape = x.shape
        H, D = shape[-2:]
        out = loop_mixer_math(
            x.reshape(-1, H, D), m_prev.reshape(-1, H, D),
            self.norm1, self.mix_a, self.mix_b, self.opd[inst], self.gamma[inst],
        )
        return out.view(shape)
