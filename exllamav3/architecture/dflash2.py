from __future__ import annotations
from typing_extensions import override
import torch
import weakref

from ..cache import Cache
from ..model.config import no_default
from ..model.model import Model
from ..modules import RMSNorm, Attention, SlidingAttention, SWAState, GatedMLP
from ..modules.arch_specific.dflash import DFlashInputLayer
from ..modules.arch_specific.dflash2 import DFlash2Block, DFlash2DynConv, DFlash2Selector
from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence
from .dflash import DFlashConfig, dflash_update_kv_from_target
from ..util.tensor import get_for_device
from ..util.device_copy import to_device

# DFlash2 draft model: the DFlash encoder (fc + hidden_norm over the concatenated target taps)
# and SWA/GQA layers, with grouped dynamic convolutions around every attention/MLP sublayer and
# a top-k candidate selector in place of row-wise argmax.
#
# Conventions:
#   - Block input = [anchor, mask x (block_size-1)]; each remaining row predicts
#     its own position and the selector walks candidates starting from the anchor.
#   - Taps: reference reads HF hidden_states[target_layer_ids[i] + 1] = output
#     of target layer id  =>  tap_shift 0 (exl3 export index = layer output).
#   - Block attention direction: the checkpoint's "is_causal" decides whether block rows
#     see later rows (reference default: causal only on sliding-window layers); windowed
#     layers express it through (left, right) window bounds, see DFlashConfig.block_window.
#   - Draft cache ctx K/V come from the shared DFlash K/V update (fc+hidden_norm
#     projected tap stream); per-round writes at the new cache position overwrite
#     the transient noise-block K/V, reproducing the reference's crop semantics.
#   - Proposals are the greedy selector path (T-independent), verified by the
#     stock accept-while-match rule — trivially lossless at every temperature
#     (per-position output marginal equals the target distribution).


class DFlash2Config(DFlashConfig):

    arch_string = "DFlash2DraftModel"

    # Reference extract uses hidden_states[id + 1] == output of layer id
    tap_shift = 0

    def __init__(
        self,
        directory: str,
        model_classes: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            model_classes or {"text": DFlash2Model},
            **kwargs
        )

        self.conv_kernel_size = self.read_cfg(
            int, ["dflash_config->conv_kernel_size", "conv_kernel_size"], 2)
        self.conv_group_size = self.read_cfg(
            int, ["dflash_config->conv_group_size", "conv_group_size"], 16)
        self.selector_rank = self.read_cfg(
            int, ["dflash_config->selector_rank", "selector_rank"], no_default)
        self.selector_top_k = self.read_cfg(
            int, ["dflash_config->selector_top_k", "selector_top_k"], no_default)
        self.input_embedding_scale = float(self.read_cfg(
            [float, int], ["dflash_config->input_embedding_scale", "input_embedding_scale"], 1.0))
        self.output_multiplier = float(self.read_cfg(
            [float, int], ["dflash_config->output_multiplier", "output_multiplier"], 1.0))
        self.final_logit_softcapping = float(self.read_cfg(
            [float, int], ["dflash_config->final_logit_softcapping", "final_logit_softcapping"], 0.0))
        assert 0 < self.conv_kernel_size <= self.block_size, \
            "DFlash2 conv_kernel_size must be positive and no larger than block_size"
        assert self.conv_group_size > 0 and self.hidden_size % self.conv_group_size == 0, \
            "DFlash2 hidden_size must be divisible by a positive conv_group_size"
        assert self.selector_rank > 0, \
            "DFlash2 selector_rank must be positive"
        assert 0 < self.selector_top_k <= self.vocab_size, \
            "DFlash2 selector_top_k must be between 1 and vocab_size"


class DFlash2Model(Model):
    config_class = DFlash2Config

    # Encoder tensor keys
    key_fc = "fc"
    key_fc_norm = "hidden_norm"

    def __init__(
        self,
        config: DFlash2Config,
        swa_full: bool = False,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        self.swa_full = swa_full

        self.input_layer = DFlashInputLayer(
            config = config,
            key = self.key_fc,
            key_norm = self.key_fc_norm,
            hidden_size = config.hidden_size,
            target_state_size = config.hidden_size * len(config.target_layer_ids),
            mask_token_id = config.mask_token_id,
            rms_norm_eps = config.rms_norm_eps,
            native_draft_len = config.block_size,
            qmap = "target_hidden",
            input_embedding_scale = config.input_embedding_scale,
        )
        self.modules += [self.input_layer]

        self.first_block_idx = len(self.modules)
        self.attn_modules = []

        for idx in range(config.num_hidden_layers):
            window_left, window_right = config.block_window(idx)

            # Sliding-window layers keep a window ring per sequence (see DFlashModel); -swa_full
            # keeps the paged cache
            swa = config.layer_types[idx] == "sliding_attention" and not swa_full
            attn = (SlidingAttention if swa else Attention)(
                config = config,
                key = f"layers.{idx}.self_attn",
                layer_idx = idx,
                hidden_size = config.hidden_size,
                head_dim = config.head_dim,
                num_q_heads = config.num_q_heads,
                num_kv_heads = config.num_kv_heads,
                rope_settings = config.rope_settings,
                key_q = "q_proj",
                key_k = "k_proj",
                key_v = "v_proj",
                key_o = "o_proj",
                qmap = "block.attn",
                sliding_window = window_left,
                window_right = window_right,
                q_norm = RMSNorm(
                    config = config,
                    key = f"layers.{idx}.self_attn.q_norm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                k_norm = RMSNorm(
                    config = config,
                    key = f"layers.{idx}.self_attn.k_norm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                out_dtype = torch.float,
            )
            self.attn_modules.append(attn)

            def dynconv(name: str, qmap: str):
                return DFlash2DynConv(
                    config = config,
                    key = f"layers.{idx}.{name}",
                    hidden_size = config.hidden_size,
                    kernel_size = config.conv_kernel_size,
                    group_size = config.conv_group_size,
                    qmap = qmap,
                )

            self.modules += [
                DFlash2Block(
                    config = config,
                    key = f"layers.{idx}",
                    layer_idx = idx,
                    attn_norm = RMSNorm(
                        config = config,
                        key = f"layers.{idx}.input_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                    ),
                    attn = attn,
                    mlp_norm = RMSNorm(
                        config = config,
                        key = f"layers.{idx}.post_attention_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                    ),
                    mlp = GatedMLP(
                        config = config,
                        key = f"layers.{idx}.mlp",
                        hidden_size = config.hidden_size,
                        intermediate_size = config.intermediate_size,
                        key_up = "up_proj",
                        key_gate = "gate_proj",
                        key_down = "down_proj",
                        qmap = "block.mlp",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                    ),
                    attn_conv = dynconv("attention_conv", "block.attn"),
                    mlp_conv = dynconv("mlp_conv", "block.mlp"),
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        self.selector = DFlash2Selector(
            config = config,
            key = "candidate_selector",
            vocab_size = config.vocab_size,
            hidden_size = config.hidden_size,
            rank = config.selector_rank,
            top_k = config.selector_top_k,
        )

        self.modules += [
            RMSNorm(
                config = config,
                key = f"norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            # Identity in the module walk; part of the list so loading, autosplit and compilation
            # account for its tensors. sample_from_state runs its walk after the target's head
            self.selector,
        ]

        # Logits come from the attached target's head
        self.logit_layer_idx = None
        self.caps.update({
            "uncalibrated_quantize": True,
            "supports_tp": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": config.block_size - 1,
            "autosplit_load_fwd": False,
        })
        self.recurrent_state_cls = None
        if any(isinstance(m, SlidingAttention) for m in self.attn_modules):
            self.caps.update({
                "recurrent_states": True,
                "default_recurrent_checkpoint_interval": 2048,
            })
            self.recurrent_state_cls = SWAState

        self.attached_model = None

        self.draft_verifier_params.update({
            "export_state_layers": set(config.target_layer_ids),
        })


    def attach_to(self, target):
        if target.config.vocab_size != self.config.vocab_size:
            raise ValueError(
                f"DFlash2 vocabulary size {self.config.vocab_size} does not match "
                f"target vocabulary size {target.config.vocab_size}"
            )
        if target.config.hidden_size != self.config.hidden_size:
            raise ValueError(
                f"DFlash2 hidden size {self.config.hidden_size} does not match "
                f"target hidden size {target.config.hidden_size}"
            )
        if not 0 <= self.config.mask_token_id < target.config.vocab_size:
            raise ValueError("DFlash2 mask_token_id is outside the target vocabulary")
        if target.logit_layer_idx is None:
            raise ValueError("DFlash2 target has no compatible LM head")
        if any(not 0 <= layer_id < target.config.num_hidden_layers
               for layer_id in self.config.target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids contains a layer outside the target model")
        self.attached_model = weakref.ref(target)
        self.input_layer.attached_model = weakref.ref(target)


    def update_kv_from_target(
        self,
        target_hidden: list,
        cache: Cache,
        params: dict,
        lengths: list[int] = None,
    ):
        dflash_update_kv_from_target(self, target_hidden, cache, params, lengths)


    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        """Target lm_head over all block rows, then the selector walk over
        rows 1.. (rows predict their own position; row 0 is the anchor).
        Returns (bsz, block) ids [anchor, path...]; the generator crops the
        anchor. The selector is greedy; sampling remains lossless because the
        target verifier still samples normally and accepts only exact matches."""
        target = self.attached_model()
        dev = self.selector.device
        # The generator stages the block ids in pinned memory: upload without a host sync
        anchor = get_for_device(params, "dflash2_anchor_ids", dev)[:, -1]
        export_conf = params.get("export_draft_conf", False)
        if target.loaded_tp:
            # Tensor-parallel target: each rank takes the selector's top-k over its vocabulary slice of
            # the head and the candidates are merged on the output device, so only k ids and scores per
            # row cross the ranks, never the logits. The drafter stays on one device
            staged = target.tp_producer.send(state[:, 1:].half())
            unary, cands = target.tp_dispatch_lm_head_topk(
                (staged, {}), self.selector.top_k,
                scale = self.config.output_multiplier, softcap = self.config.final_logit_softcapping or 0.0,
            )
            out, confidence = self.selector.walk_candidates(
                to_device(state[:, 1:], dev), to_device(unary, dev), to_device(cands, dev), anchor,
                return_confidence = export_conf,
            )
            if export_conf:
                params["draft_conf"] = confidence
            return out

        lm = target.modules[target.logit_layer_idx]
        sh = lm.sparse_head
        flag = params.get("sparse_head") if sh is not None else None
        if flag is True and sh.ready:
            # Draft-only sparse vocabulary subset: its top-k candidates go through the same selector walk
            unary, cands = sh.topk(
                lm.prepare_for_device(state[:, 1:].half(), params), self.selector.top_k,
                scale = self.config.output_multiplier, softcap = self.config.final_logit_softcapping or 0.0,
            )
            out, confidence = self.selector.walk_candidates(
                to_device(state[:, 1:], dev), to_device(unary, dev), to_device(cands, dev), anchor,
                return_confidence = export_conf,
            )
            if export_conf:
                params["draft_conf"] = confidence
            return out
        logits = lm.prepare_for_device(state.half(), params)
        logits = lm.forward(logits, params)
        if flag == "probe":
            full_ids = torch.argmax(logits[:, 1:, :target.config.vocab_size], dim = -1)
            sparse_ids, _ = sh.argmax(lm.prepare_for_device(state[:, 1:].half(), params))
            sh.record_probe(full_ids, sparse_ids)
        # [anchor, path...] and [0, score...] straight from the selector, in the block layout
        # the generator consumes. The head's padded width, the output multiplier and the
        # softcap (Gemma-class targets) are handled inside the selector's top-k. The state
        # (draft's last block) and the logits (target's head) may sit on other devices than
        # the selector: to_device bounces pairs with a broken peer path through the host
        out, confidence = self.selector.walk_block(
            to_device(state[:, 1:], dev), to_device(logits[:, 1:], dev), anchor,
            return_confidence = export_conf,
            vocab_size = target.config.vocab_size,
            scale = self.config.output_multiplier,
            softcap = self.config.final_logit_softcapping,
        )
        if export_conf:
            params["draft_conf"] = confidence
        return out


    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long


    def default_load_params(self, max_chunk_size):
        return {}


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        assert input_ids.shape[-1] == 1, \
            "DFlash2 expects one verified anchor token per draft block"
        params["dflash2_anchor_ids"] = input_ids
        # Block attention direction per the checkpoint (DFlashConfig.block_window): the kernel
        # flag is only needed when every layer is causal; windowed layers carry their own bounds
        params["causal"] = self.config.is_causal is True
        input_ids = prepare_for_attn(input_ids, params)
        if self.recurrent_state_cls is not None:
            prepare_for_recurrence(input_ids, params, self)
        return input_ids


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError()


    @classmethod
    @override
    def get_additional_compiled_tensors(cls, config: DFlash2Config) -> dict:
        # Encoder norm (stored in DFlashInputLayer under a key that doesn't match the fc module
        # prefix), conv base kernels and selector codebooks: raw tensors outside any Linear
        tensors = dict(config.stc.list_tensors(prefix = cls.key_fc_norm))
        tensors.update(config.stc.list_tensors(prefix = "candidate_selector"))
        for idx in range(config.num_hidden_layers):
            for conv in ("attention_conv", "mlp_conv"):
                tensors.update(config.stc.list_tensors(
                    prefix = f"layers.{idx}.{conv}.base_kernel"))
        return tensors


# DSPINE-PATCH: the DSpine drafter (DFlash backbone with causal block attention + code bridge)
from ..modules import TransformerBlock as _DSpineTransformerBlock
from ..modules.arch_specific.dflash2 import (
    DSpineBridge, dspine_topk_ascending, dspine_refine_table, dspine_greedy_chain)
from ..util.tensor import to2 as _dspine_to2
from .dflash import DFlashModel


class DSpineConfig(DFlashConfig):
    """tencent/Qwen3.8-27B-DSpine-b16, converted by our DSpine preparation script (which declares this arch string and pins
    tap_shift). Refuses every DSpine variant the reference serving path refuses."""

    arch_string = "DSpineDraftModel"

    # Reference taps read the OUTPUT of target layer id (same convention as DFlash2). The converter also writes
    # dflash_config.tap_shift explicitly; sweep {0, 1} on the GPU before any timing (docs/dspine_port_spec.md C.4)
    tap_shift = 0

    def __init__(self, directory: str, model_classes: dict | None = None, **kwargs):
        super().__init__(directory, model_classes or {"text": DSpineModel}, **kwargs)
        bridge = "dflash_config->selected_prefix_code_bridge->"
        self.bridge_code_size = self.read_cfg(int, bridge + "code_size", no_default)
        self.bridge_rank = self.read_cfg(int, bridge + "rank", no_default)
        self.bridge_eps = float(self.read_cfg([float, int], bridge + "eps", no_default))
        self.head_topk = self.read_cfg(int, [
            "code_bridge_second_pass->head_topk", "dflash_config->code_bridge_second_pass->head_topk",
            "dflash_config->selected_prefix_last_write_refine->head_topk"], no_default)
        assert not self.read_cfg(bool, "dflash_config->selected_prefix_terminal", True), \
            "DSpine: terminal-enabled code bridges are not supported"
        assert self.read_cfg(str, "dflash_config->selected_prefix_feature_write_mode", "") == "independent", \
            "DSpine: only independent learned writes are supported"
        assert self.read_cfg(bool, "dflash_config->selected_prefix_feature_writes", False), \
            "DSpine: selected_prefix_feature_writes must be true"
        assert self.read_cfg(bool, "dflash_config->draft_block_causal", False) and self.is_causal is True, \
            "DSpine needs causal block attention (draft_block_causal and is_causal)"
        assert self.read_cfg(str, ["code_bridge_second_pass->mode", "dflash_config->code_bridge_second_pass->mode"], "") \
            == "serial_table", "DSpine: only the serial_table refinement is supported"
        assert self.read_cfg(list, "dflash_config->selected_prefix_feature_layers", []) \
            == list(range(1, self.num_hidden_layers + 1)), "DSpine: a bridge write after every draft layer is required"
        assert self.head_topk & (self.head_topk - 1) == 0 and 2 <= self.head_topk <= 64, \
            "DSpine head_topk must be a power of two in [2, 64]"
        assert self.block_size >= 2, "DSpine block_size must be at least 2"


class DSpineBlock(_DSpineTransformerBlock):
    """A plain DFlash TransformerBlock whose output goes through the bridge write of its layer. DSpineModel re-classes the
    blocks DFlashModel built (no new constructor, so every key, qmap and loader stays exactly the DFlash one)."""

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        x = _DSpineTransformerBlock.forward(self, x, params, out_dtype = torch.float)
        x = self.dspine_bridge.write(self.dspine_layer, x.float(), params)
        return _dspine_to2(x, out_dtype, torch.float)


class DSpineModel(DFlashModel):
    config_class = DSpineConfig

    def __init__(self, config: DSpineConfig, swa_full: bool = False, **kwargs):
        super().__init__(config, swa_full = swa_full, **kwargs)
        self.bridge = DSpineBridge(
            config = config,
            key = "selected_prefix_bridge",
            hidden_size = config.hidden_size,
            vocab_size = config.vocab_size,
            num_layers = config.num_hidden_layers,
            code_size = config.bridge_code_size,
            rank = config.bridge_rank,
            eps = config.bridge_eps,
            norm_eps = config.rms_norm_eps,
        )
        layer = 0
        for m in self.modules:
            if isinstance(m, _DSpineTransformerBlock):
                m.__class__ = DSpineBlock
                m.dspine_bridge = self.bridge
                m.dspine_layer = layer
                layer += 1
        assert layer == config.num_hidden_layers, "DSpine: did not find one block per draft layer"
        # Like DFlash2Selector: identity in the walk, part of the list so load / autosplit / compile see its tensors
        self.modules += [self.bridge]
        self.caps.update({"default_draft_size": config.block_size - 1})

    def attach_to(self, target):
        if target.config.vocab_size != self.config.vocab_size:
            raise ValueError(f"DSpine vocabulary size {self.config.vocab_size} does not match target {target.config.vocab_size}")
        if target.config.hidden_size != self.config.hidden_size:
            raise ValueError(f"DSpine hidden size {self.config.hidden_size} does not match target {target.config.hidden_size}")
        if not 0 <= self.config.mask_token_id < target.config.vocab_size:
            raise ValueError("DSpine mask_token_id is outside the target vocabulary")
        if target.logit_layer_idx is None:
            raise ValueError("DSpine target has no compatible LM head")
        if any(not 0 <= i < target.config.num_hidden_layers for i in self.config.target_layer_ids):
            raise ValueError("DSpine target_layer_ids contains a layer outside the target model")
        if getattr(target, "loaded_tp", False):
            raise NotImplementedError("DSpine does not support tensor-parallel targets yet")
        super().attach_to(target)

    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        """state [bsz, block, H] (draft output after the final norm). Returns ids [bsz, block] = [anchor, path...]; the
        generator crops the anchor. Greedy proposal: the verifier still samples normally and accepts exact matches, so the
        output is lossless at any temperature."""
        target = self.attached_model()
        dev = self.bridge.device
        w = self.bridge.w
        stash = params["dspine_stash"]
        anchors = get_for_device(params, "dspine_anchor_ids", dev).reshape(-1)
        lm = target.modules[target.logit_layer_idx]
        logits = lm.forward(lm.prepare_for_device(state.half(), params), params)
        logits = to_device(logits[:, 1:, :target.config.vocab_size], dev)
        cand = dspine_topk_ascending(logits.float(), self.config.head_topk)                    # [bsz, T-1, K]
        bsz, rows, k = cand.shape
        cols = torch.empty((w.hidden, bsz * rows * k), dtype = torch.half, device = lm.device)
        lm.inner.reconstruct_columns(cand.reshape(-1).to(lm.device), cols)                    # head rows of the candidates
        head_rows = to_device(cols.t().reshape(bsz, rows, k, w.hidden), dev)
        table = dspine_refine_table(stash["raw"], stash["rms"], stash["q"], anchors, cand, head_rows, w, self.bridge.norm_eps)
        path = dspine_greedy_chain(table, cand)
        return torch.cat([anchors.view(bsz, 1).to(path.dtype), path], dim = 1)

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        assert input_ids.shape[-1] == 1, "DSpine expects one verified anchor token per draft block"
        params["dspine_anchor_ids"] = input_ids
        params.pop("dspine_stash", None)
        return super().prepare_inputs(input_ids, params)

    @classmethod
    @override
    def get_additional_compiled_tensors(cls, config: DSpineConfig) -> dict:
        # hidden_norm (base class) and the whole bridge: raw bf16 tensors outside any Linear, copied as they are
        tensors = dict(super().get_additional_compiled_tensors(config))
        tensors.update(config.stc.list_tensors(prefix = "selected_prefix_bridge"))
        return tensors
