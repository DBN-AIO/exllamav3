"""
DFlash2-specific modules: grouped dynamic convolutions, the conv-wrapped
transformer block, and the top-k candidate selector.

Reference: the ``DFlash2DraftModel`` implementation in the ``dflash`` package.

The residual stream stays in fp32, matching the standard transformer path.
RMSNorm and convolution prepare outputs are fp16; convolution finish returns
fp32 before the residual add.
"""

from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F

from ...model.config import Config
from .. import Module, Linear, RMSNorm, Attention, GatedMLP
from ...util.tensor import to2

from ...ext import exllamav3_ext as ext


def _grouped_dynamic_convolve_torch(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.float().view(batch, length, groups, group_size)
    dynamic = dynamic.float().view(batch, length, base.shape[0], groups, 1)
    output = torch.zeros_like(blocks)
    for offset in range(min(base.shape[0], length)):
        values = blocks[:, : length - offset]
        kernel = base[offset].float().view(1, 1, groups, group_size)
        weights = kernel + dynamic[:, offset:, offset]
        output[:, offset:] += weights * values
    output = output.view(batch, length, hidden_size)
    if residual is not None:
        residual += output
        return residual
    return output.to(hidden.dtype)


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transcribed from dflash.model._grouped_dynamic_convolve.

    hidden  [b, l, H]; dynamic [b, l, taps, H//group_size] (any strides); base [taps, H].
    output[t] = sum_taps  base[tap] * x[t - tap] + dyn[tap][t] * x[t - tap]
    (causal; tap 0 = current position). Result has hidden's dtype, or, with residual (fp32
    [b, l, H]), is added into residual in place and residual is returned (the finish()
    variant's residual add, fused into the kernel).
    """
    # TODO: HIP version
    if not hidden.is_cuda or not ext.HAS_DFLASH2:
        return _grouped_dynamic_convolve_torch(hidden, dynamic, base, group_size, residual)
    hidden = hidden.contiguous()
    if residual is not None:
        ext.dflash2_dynconv(hidden, dynamic, base, residual, group_size, True)
        return residual
    output = torch.empty_like(hidden)
    ext.dflash2_dynconv(hidden, dynamic, base, output, group_size, False)
    return output


class DFlash2DynConv(Module):
    """Two-tap grouped dynamic conv (dflash ``GroupedDynamicCausalConv``).

    Checkpoint tensors (raw, unquantized, bf16):
      {key}.base_kernel        [2, kernel_size, hidden]   (prepare base, finish base)
      {key}.kernel_projection  Linear(hidden -> 2 * kernel_size * groups)

    prepare() uses fp16 input/output. finish() adds the fp32 result into the block's
    fp32 residual stream in place (one kernel, no separate add).
    """

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        kernel_size: int,
        group_size: int,
        qmap: str | None = None,
    ):
        super().__init__(config, key, None)
        self.module_name = "DFlash2DynConv"
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.groups = hidden_size // group_size

        self.proj = Linear(
            config = config,
            key = f"{key}.kernel_projection",
            in_features = hidden_size,
            out_features = 2 * kernel_size * self.groups,
            qmap = qmap,
            trim_padded_out = True,
        )
        self.register_submodule(self.proj)

        self.base_kernel = None
        self.key_base_kernel = f"{key}.base_kernel"
        self.base_kernel_numel = 2 * kernel_size * hidden_size
        self.caps.update({"x_cpu": True})

    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return self.base_kernel_numel + super().weights_numel()

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.base_kernel = self.config.stc.get_tensor(
            self.key_base_kernel, self.device, optional = False, allow_bf16 = True
        )
        expected_shape = (2, self.kernel_size, self.hidden_size)
        if self.base_kernel.shape != expected_shape:
            raise ValueError(
                f"Expected {self.key_base_kernel} shape {expected_shape}, "
                f"got {tuple(self.base_kernel.shape)}"
            )

    @override
    def unload(self):
        self.base_kernel = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.base_kernel is not None:
            t[self.key_base_kernel] = self.base_kernel.contiguous()
        return t

    def prepare(self, x: torch.Tensor, params: dict):
        """x [b, l, H] (post-norm) -> (convolved half, finish-time dynamic half)"""
        x = x.half()
        dyn = self.proj.forward(x, params)
        dyn = dyn.view(*x.shape[:-1], 2, self.kernel_size, self.groups)
        y = _grouped_dynamic_convolve(
            x, dyn[..., 0, :, :], self.base_kernel[0], self.group_size)
        return y, dyn[..., 1, :, :]

    def finish(self, x: torch.Tensor, dynamic: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        """Sublayer output x [b, l, H] (fp16 or fp32) -> conv result in fp32, or, with residual
        (fp32 [b, l, H]), residual += conv result in place (returned)"""
        if residual is not None:
            return _grouped_dynamic_convolve(
                x, dynamic, self.base_kernel[1], self.group_size, residual = residual)
        return _grouped_dynamic_convolve(
            x.float(), dynamic, self.base_kernel[1], self.group_size)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None):
        y, dyn = self.prepare(x, params)
        return to2(self.finish(y, dyn), out_dtype, torch.float)


class DFlash2Block(Module):
    """Reference DFlash2 decoder layer (Qwen3DFlashDecoderLayer):

        r = x; x = attn_norm(x); x, k = attn_conv.prepare(x); x = attn(x);
        x = attn_conv.finish(x, k); x = r + x
        r = x; x = mlp_norm(x);  x, k = mlp_conv.prepare(x);  x = mlp(x);
        x = mlp_conv.finish(x, k); x = r + x

    Residual stream fp32; normed sub-ops fp16. The residual adds are fused into the
    finish() convolutions.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        attn: Attention,
        mlp: GatedMLP,
        attn_norm: RMSNorm,
        mlp_norm: RMSNorm,
        attn_conv: DFlash2DynConv,
        mlp_conv: DFlash2DynConv,
    ):
        super().__init__(config, key, None)
        self.module_name = "DFlash2Block"
        self.layer_idx = layer_idx
        self.attn = attn
        self.mlp = mlp
        self.attn_norm = attn_norm
        self.mlp_norm = mlp_norm
        self.attn_conv = attn_conv
        self.mlp_conv = mlp_conv
        for m in (attn, mlp, attn_norm, mlp_norm, attn_conv, mlp_conv):
            self.register_submodule(m)

    def optimizer_targets(self):
        return [self.attn.optimizer_targets(), self.mlp.optimizer_targets()]

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype = None):
        x = x.float() if x.dtype != torch.float else x
        y = self.attn_norm.forward(x, params, out_dtype = torch.half)
        y, kernel = self.attn_conv.prepare(y, params)
        y = self.attn.forward(y, params)
        x = self.attn_conv.finish(y, kernel, residual = x)

        y = self.mlp_norm.forward(x, params, out_dtype = torch.half)
        y, kernel = self.mlp_conv.prepare(y, params)
        y = self.mlp.forward(y, params)
        x = self.mlp_conv.finish(y, kernel, residual = x)

        return to2(x, out_dtype, torch.float)


class DFlash2Selector(Module):
    """Top-k candidate selector (dflash ``CandidateSelector``).

    Checkpoint tensors (raw, unquantized, BARE keys — no .weight suffix):
      candidate_selector.predecessor_codebook  [vocab, rank]
      candidate_selector.successor_codebook    [vocab, rank]
      candidate_selector.hidden_projection     Linear(hidden -> rank, no bias)

    walk(): top-k(16) per row from draft logits, then greedy chained walk
      S_t(a, b) = U_t(b) + <A(a) ⊙ H(h_t), B(b)>,  a = previous path token
    """

    def __init__(
        self,
        config: Config,
        key: str,
        vocab_size: int,
        hidden_size: int,
        rank: int,
        top_k: int,
    ):
        super().__init__(config, key, None)
        self.module_name = "DFlash2Selector"
        self.vocab_size = vocab_size
        self.rank = rank
        self.top_k = top_k

        self.hidden_proj = Linear(
            config = config,
            key = f"{key}.hidden_projection",
            in_features = hidden_size,
            out_features = rank,
            trim_padded_out = True,
        )
        self.register_submodule(self.hidden_proj)

        self.key_pred = f"{key}.predecessor_codebook"
        self.key_succ = f"{key}.successor_codebook"
        self.pred_codebook = None
        self.succ_codebook = None
        self.caps.update({"x_cpu": True})

    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return 2 * self.vocab_size * self.rank + super().weights_numel()

    def forward(self, x: torch.Tensor, params: dict, out_dtype = None):
        # The selector is part of the module list so loading, autosplit and compilation account
        # for its tensors. Proposal generation invokes walk() after the shared target LM head.
        return to2(x, out_dtype, None)

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        # Older trainers append .weight to the bare codebook keys;
        # try bare first, fall back to suffixed (same bytes either way).
        self.pred_codebook = self.config.stc.get_tensor(
            self.key_pred, self.device, optional = True, allow_bf16 = True)
        if self.pred_codebook is None:
            self.pred_codebook = self.config.stc.get_tensor(
                self.key_pred + ".weight", self.device, optional = False, allow_bf16 = True)
        self.succ_codebook = self.config.stc.get_tensor(
            self.key_succ, self.device, optional = True, allow_bf16 = True)
        if self.succ_codebook is None:
            self.succ_codebook = self.config.stc.get_tensor(
                self.key_succ + ".weight", self.device, optional = False, allow_bf16 = True)
        expected_shape = (self.vocab_size, self.rank)
        if self.pred_codebook.shape != expected_shape:
            raise ValueError(
                f"Expected {self.key_pred} shape {expected_shape}, "
                f"got {tuple(self.pred_codebook.shape)}"
            )
        if self.succ_codebook.shape != expected_shape:
            raise ValueError(
                f"Expected {self.key_succ} shape {expected_shape}, "
                f"got {tuple(self.succ_codebook.shape)}"
            )

    @override
    def unload(self):
        self.pred_codebook = None
        self.succ_codebook = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.pred_codebook is not None:
            t[self.key_pred] = self.pred_codebook.contiguous()
            t[self.key_succ] = self.succ_codebook.contiguous()
        return t

    def walk(
        self,
        hidden: torch.Tensor,        # [b, rows, H] post-norm draft state
        logits: torch.Tensor,        # [b, rows, V] float draft logits
        anchor_ids: torch.Tensor,    # [b]
        return_confidence: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Greedily rerank each row's top-k tokens, conditioned on the preceding token.
        Returns the path [b, rows] (and per-row winning scores [b, rows])."""
        out, conf = self.walk_block(hidden, logits, anchor_ids, return_confidence)
        if return_confidence:
            return out[:, 1:], conf[:, 1:]
        return out[:, 1:]


    def walk_block(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        return_confidence: bool = False,
        vocab_size: int | None = None,
        scale: float = 1.0,
        softcap: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """walk() in the generator's block layout: ids [b, rows + 1] = [anchor, path...] and,
        when requested, confidence [b, rows + 1] = [0, winning score...]. logits may be wider
        than vocab_size (padded head) and are scaled / softcapped on the fly. On CUDA the top-k
        and the whole chain run as two kernels (no per-row host round trip, no torch
        intermediates)."""
        vocab_size = vocab_size or logits.shape[-1]
        # The generator passes state[:, 1:], a strided view for more than one row, and .half() on
        # an fp16 state returns that view as is
        gate = self.hidden_proj.forward(hidden.half().contiguous(), params = {})
        anchor_ids = anchor_ids.long()
        bsz, rows = logits.shape[:2]
        cuda = ext.HAS_DFLASH2 and hidden.is_cuda and self.pred_codebook.dtype in (torch.half, torch.bfloat16)
        if cuda and self.top_k in (8, 16, 32) and logits.stride(-1) == 1:
            unary = torch.empty((bsz, rows, self.top_k), dtype = torch.float, device = hidden.device)
            cands = torch.empty((bsz, rows, self.top_k), dtype = torch.long, device = hidden.device)
            ext.dflash2_topk(logits, vocab_size, scale, softcap, unary, cands)
        else:
            logits = logits[..., :vocab_size].float() * scale
            if softcap > 0.0:
                logits = torch.tanh(logits / softcap) * softcap
            unary, cands = torch.topk(logits, self.top_k, dim = -1, sorted = False)
        return self._walk(hidden, gate, unary, cands, anchor_ids, return_confidence, cuda)


    def walk_candidates(
        self,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        cands: torch.Tensor,
        anchor_ids: torch.Tensor,
        return_confidence: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """walk_block from candidates already selected: unary [b, rows, top_k] scores (scaled and
        softcapped as walk_block would) and cands [b, rows, top_k] vocabulary ids. The tensor-parallel
        target computes these per shard and merges them, so no full-width logits ever leave the ranks."""
        gate = self.hidden_proj.forward(hidden.half().contiguous(), params = {})
        cuda = ext.HAS_DFLASH2 and hidden.is_cuda and self.pred_codebook.dtype in (torch.half, torch.bfloat16)
        return self._walk(hidden, gate, unary, cands, anchor_ids.long(), return_confidence, cuda)


    def _walk(self, hidden, gate, unary, cands, anchor_ids, return_confidence, cuda):
        bsz, rows = unary.shape[:2]
        if cuda:
            out = torch.empty((bsz, rows + 1), dtype = torch.long, device = hidden.device)
            conf = torch.empty((bsz, rows + 1), dtype = torch.float, device = hidden.device) if return_confidence else None
            ext.dflash2_selector_walk(
                unary.float().contiguous(), cands.long().contiguous(), gate.contiguous(),
                self.pred_codebook, self.succ_codebook, anchor_ids.to(hidden.device, non_blocking = anchor_ids.is_pinned()).contiguous(), out, conf,
            )
            return out, conf
        return self._walk_torch(unary.float(), cands.long(), gate.float(), anchor_ids, return_confidence)


    def _walk_torch(self, unary, cands, gate, anchor_ids, return_confidence):
        pred = anchor_ids
        path = [pred]
        confidence = [torch.zeros_like(pred, dtype = torch.float)]
        for i in range(unary.shape[1]):
            a_emb = F.embedding(pred, self.pred_codebook).float()
            b_emb = F.embedding(cands[:, i], self.succ_codebook).float()
            scores = unary[:, i] + torch.einsum("br,bkr->bk", a_emb * gate[:, i], b_emb)
            score, idx = torch.max(scores, dim = -1)
            pred = cands[:, i].gather(-1, idx[:, None])[:, 0]
            path.append(pred)
            confidence.append(score)
        out = torch.stack(path, dim = 1)
        return out, (torch.stack(confidence, dim = 1) if return_confidence else None)


# DSPINE-PATCH: bridge math (pure torch; CPU-testable). Reconciled against Tencent/DSpine, see our DSpine port notes
import math
import torch
import torch.nn.functional as F

DSPINE_TINY = float(torch.finfo(torch.float32).tiny)


class DSpineWeights:
    """The code-bridge tensors of one checkpoint. Shapes (Qwen3.8-27B-DSpine-b16): codebook [V, C], early_read [L-1, C, H],
    read_last [C, H], write [L, H, R], gate_w [R, C], gate_b [R], pred_gate_w [R, C], prev_w [R, C], norm_w [H]."""

    def __init__(self, codebook, early_read, read_last, write, gate_w, gate_b, pred_gate_w, prev_w, norm_w):
        self.codebook, self.early_read, self.read_last, self.write = codebook, early_read, read_last, write
        self.gate_w, self.gate_b, self.pred_gate_w, self.prev_w, self.norm_w = gate_w, gate_b, pred_gate_w, prev_w, norm_w
        self.layers = write.shape[0]
        self.code_size = codebook.shape[1]
        self.rank = write.shape[2]
        self.hidden = write.shape[1]


def dspine_expected_shapes(hidden, vocab, layers, code, rank):
    return {
        "codebook": (vocab, code), "early_read_weights": (layers - 1, code, hidden), "read_weight": (code, hidden),
        "feature_write_weights": (layers, hidden, rank), "gate.weight": (rank, code), "gate.bias": (rank,),
        "predecessor_gate.weight": (rank, code), "prev.weight": (rank, code),
    }


def dspine_load_weights(get, norm_w, hidden, vocab, layers, code, rank):
    """get(name) -> tensor for the names of dspine_expected_shapes (checkpoint key minus the `selected_prefix_bridge.` prefix).
    Refuses a wrong shape; the tensors are kept as shipped (bf16)."""
    got = {}
    for name, shape in dspine_expected_shapes(hidden, vocab, layers, code, rank).items():
        t = get(name)
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"DSpine bridge tensor {name}: expected shape {tuple(shape)}, got {tuple(t.shape)}")
        got[name] = t
    if tuple(norm_w.shape) != (hidden,):
        raise ValueError(f"DSpine norm.weight: expected shape {(hidden,)}, got {tuple(norm_w.shape)}")
    return DSpineWeights(got["codebook"], got["early_read_weights"], got["read_weight"], got["feature_write_weights"],
                         got["gate.weight"], got["gate.bias"], got["predecessor_gate.weight"], got["prev.weight"], norm_w)


def dspine_read_codes(raw, w, layer, anchors, eps):
    """raw [B,T,H] residual stream before the write of `layer`; anchors [B] token ids.
    Returns (rms [B,T] fp32, codes [B,T,C] fp32). Row 0's code is the ANCHOR TOKEN's codebook row (times sqrt(C)), not a read.
    Note the epsilons sit OUTSIDE the square root: u = x / (rms + eps), code = sqrt(C) * p / (|p| + eps)."""
    f = raw.float()
    rms = f.square().mean(-1).clamp_min(DSPINE_TINY).sqrt()
    u = f / (rms.unsqueeze(-1) + eps)
    read = w.read_last if layer == w.layers - 1 else w.early_read[layer]
    proj = u @ read.float().t()
    codes = math.sqrt(w.code_size) * proj / (proj.norm(dim=-1, keepdim=True) + eps)
    anchor_code = math.sqrt(w.code_size) * w.codebook[anchors].float()
    return rms, torch.cat([anchor_code.unsqueeze(1), codes[:, 1:]], dim=1)


def dspine_layer_write(raw, layer, w, anchors, eps):
    """One bridge write. Returns (new residual stream [B,T,H] fp32, rms [B,T], q [B,T,R]).
    Row t >= 1 receives gate_t * v_{t-1} with gate_t = sigmoid(q_t + s_{t-1} + gate_bias); row 0 receives nothing.
    The update is scaled by the row's pre-write rms."""
    f = raw.float()
    rms, codes = dspine_read_codes(f, w, layer, anchors, eps)
    q = codes @ w.gate_w.float().t()
    s = codes @ w.pred_gate_w.float().t()
    v = codes @ w.prev_w.float().t()
    gate = torch.sigmoid(q[:, 1:] + s[:, :-1] + w.gate_b.float())
    msg = torch.cat([torch.zeros_like(q[:, :1]), gate * v[:, :-1]], dim=1)
    delta = msg @ w.write[layer].float().t()
    out = torch.cat([f[:, :1], f[:, 1:] + rms[:, 1:].unsqueeze(-1) * delta[:, 1:]], dim=1)
    return out, rms, q


def dspine_topk_ascending(logits, k):
    """Top-k candidate ids per row, ordered ASCENDING BY TOKEN ID (the reference's lane order; it decides ties)."""
    ids = torch.topk(logits, k, dim=-1).indices
    return ids.sort(dim=-1).values


def dspine_refine_table(raw, rms, q, anchors, cand, head_rows, w, norm_eps):
    """The 16 x 16 table of every draft row, from the stash of the LAST layer's write.
    raw [B,T,H] / rms [B,T] / q [B,T,R]: pre-write state of the last write; cand [B,T-1,K] candidate ids of rows 1..T-1;
    head_rows [B,T-1,K,H]: the target LM-head row of each candidate. Returns table [B,T-1,K,K] fp32 with
    table[b,t,j,c] = score of candidate c of row t+1 when the previous row emitted candidate lane j
    (row 1's predecessor is the anchor for every j). The last write is redone with the exact predecessor code and the
    result goes through the final RMSNorm (norm_w) before the head, so the entries are true head logits."""
    B, T, H = raw.shape
    K = cand.shape[-1]
    sc = math.sqrt(w.code_size)
    senders = torch.cat([anchors.view(B, 1, 1).expand(B, 1, K), cand[:, :-1]], dim=1)          # [B,T-1,K]
    e = sc * w.codebook[senders].float()                                                         # [B,T-1,K,C]
    gate = torch.sigmoid(q[:, 1:].unsqueeze(2) + e @ w.pred_gate_w.float().t() + w.gate_b.float())
    msg = gate * (e @ w.prev_w.float().t())                                                      # [B,T-1,K,R]
    xr = raw[:, 1:].float().unsqueeze(2) + rms[:, 1:].unsqueeze(-1).unsqueeze(-1) * (msg @ w.write[-1].float().t())
    y = xr / torch.sqrt(xr.square().mean(-1, keepdim=True) + norm_eps) * w.norm_w.float()
    return torch.einsum("btjh,btch->btjc", y, head_rows.float())


def dspine_greedy_chain(table, cand):
    """Greedy walk: row 1 reads sender lane 0 (all lanes are equal there), every next row reads the lane the previous row
    picked; argmax ties go to the lowest lane. Returns the chosen token ids [B,T-1]."""
    B, Tm1 = table.shape[:2]
    rows = torch.arange(B, device=table.device)
    sender = torch.zeros(B, dtype=torch.long, device=table.device)
    out = []
    for t in range(Tm1):
        lane = table[rows, t, sender].argmax(dim=-1)
        out.append(cand[rows, t, lane])
        sender = lane
    return torch.stack(out, dim=1)


# DSPINE-PATCH: the module that owns the code-bridge tensors (appended after the math above)
class DSpineBridge(Module):
    """Owns `selected_prefix_bridge.*` (raw bf16, never quantized) and the draft's final `norm.weight`. Sits at the end of the
    module list like DFlash2Selector (identity in the walk) so loading, autosplit and compilation account for its tensors.
    Layer blocks call write() after their own forward; sample_from_state() reads the stash the LAST write leaves in params."""

    def __init__(self, config, key, hidden_size, vocab_size, num_layers, code_size, rank, eps, norm_eps):
        super().__init__(config, key, None)
        self.module_name = "DSpineBridge"
        self.hidden_size, self.vocab_size, self.num_layers = hidden_size, vocab_size, num_layers
        self.code_size, self.rank, self.eps, self.norm_eps = code_size, rank, eps, norm_eps
        self.w = None
        self.caps.update({"x_cpu": True})

    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        H, C, R, L = self.hidden_size, self.code_size, self.rank, self.num_layers
        return self.vocab_size * C + L * C * H + L * H * R + 3 * R * C + R + H + super().weights_numel()

    def forward(self, x: torch.Tensor, params: dict, out_dtype = None):
        return to2(x, out_dtype, None)

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc

        def get(name):
            return stc.get_tensor(f"{self.key}.{name}", self.device, optional = False, allow_bf16 = True)

        norm_w = stc.get_tensor("norm.weight", self.device, optional = False, allow_bf16 = True)
        self.w = dspine_load_weights(get, norm_w, self.hidden_size, self.vocab_size, self.num_layers,
                                     self.code_size, self.rank)

    @override
    def unload(self):
        self.w = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.w is not None:
            w = self.w
            for name, tensor in (("codebook", w.codebook), ("early_read_weights", w.early_read), ("read_weight", w.read_last),
                                 ("feature_write_weights", w.write), ("gate.weight", w.gate_w), ("gate.bias", w.gate_b),
                                 ("predecessor_gate.weight", w.pred_gate_w), ("prev.weight", w.prev_w)):
                t[f"{self.key}.{name}"] = tensor.contiguous()
        return t

    def write(self, layer: int, cur: torch.Tensor, params: dict) -> torch.Tensor:
        """Residual stream after draft layer `layer` -> the stream with that layer's bridge write added. The last layer also
        leaves (raw, rms, q) in params["dspine_stash"] for the 16 x 16 refinement."""
        anchors = params["dspine_anchor_ids"].reshape(-1).to(cur.device)
        out, rms, q = dspine_layer_write(cur, layer, self.w, anchors, self.eps)
        if layer == self.num_layers - 1:
            params["dspine_stash"] = {"raw": cur.float(), "rms": rms, "q": q}
        return out
