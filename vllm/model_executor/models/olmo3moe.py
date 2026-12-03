# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only OLMo 3 MoE / OLMo 3.5 hybrid KDA / attention / latent-MoE model."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import islice
from typing import Any, cast

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.utils import split_tensor_along_last_dim
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    RoutedScaleMode,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.olmo3moe_kda_linear_attn import (
    Olmo3MoeKdaAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.sequence import IntermediateTensors


def _head_sharded_loader(total_heads: int):
    """Load a per-head `[total_heads, ...]` tensor onto this TP rank's heads.

    Replicates heads identically to `QKVParallelLinear` when
    `tp_size > total_heads`.
    """

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        local_heads = param.shape[0]
        if total_heads >= tp_size:
            start = tp_rank * local_heads
        else:
            start = tp_rank // (tp_size // total_heads)
        loaded_weight = loaded_weight.reshape(total_heads, *param.shape[1:])
        default_weight_loader(param, loaded_weight.narrow(0, start, local_heads))

    return loader


def _get_layer_rope_parameters(
    config: PreTrainedConfig,
    layer_type: str,
) -> dict[str, Any]:
    """Resolve RoPE parameters for `layer_type` from flat or per-layer dicts."""
    rope_parameters = getattr(config, "rope_parameters", None)
    layer_types = set(getattr(config, "layer_types", []) or [])
    if (
        isinstance(rope_parameters, dict)
        and rope_parameters
        and layer_types
        and set(rope_parameters).issubset(layer_types)
    ):
        resolved = rope_parameters.get(layer_type)
        if isinstance(resolved, dict):
            return dict(resolved)
    if isinstance(rope_parameters, dict) and rope_parameters:
        params = dict(rope_parameters)
        if "rope_theta" not in params and getattr(config, "rope_theta", None):
            params["rope_theta"] = config.rope_theta
        return params
    rope_theta = getattr(config, "rope_theta", None) or 10000.0
    return {"rope_type": "default", "rope_theta": rope_theta}


class Olmo3MoePerHeadRMSNorm(nn.Module):
    """RMSNorm with independent per-head gains of shape `[local_heads, head_dim]`."""

    def __init__(
        self,
        total_heads: int,
        local_heads: int,
        head_dim: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(local_heads, head_dim))
        set_weight_attrs(
            self.weight,
            {"weight_loader": _head_sharded_loader(total_heads)},
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        x_f32 = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_f32 * self.weight.float()).to(orig_dtype)


class Olmo3MoeAttention(nn.Module):
    """OLMo 3 MoE GQA attention (full or sliding window).

    Supports optional RoPE, full-dim or per-head QK RMSNorm (shared or per-head
    gains), scalable softmax query scaling, and elementwise or headwise sigmoid
    output gating.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        vllm_config: VllmConfig,
        layer_idx: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = (
            config.num_key_value_heads
            if config.num_key_value_heads is not None
            else self.total_num_heads
        )
        if self.total_num_heads % self.tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.total_num_heads}) must be "
                f"divisible by TP size ({self.tp_size})."
            )
        if self.total_num_kv_heads >= self.tp_size:
            if self.total_num_kv_heads % self.tp_size != 0:
                raise ValueError(
                    f"num_key_value_heads ({self.total_num_kv_heads}) must be "
                    f"divisible by TP size ({self.tp_size})."
                )
        elif self.tp_size % self.total_num_kv_heads != 0:
            raise ValueError(
                f"TP size ({self.tp_size}) must be divisible by "
                f"num_key_value_heads ({self.total_num_kv_heads})."
            )

        self.num_heads = self.total_num_heads // self.tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)
        attn_hidden_size = (
            getattr(config, "attention_hidden_size", None) or config.hidden_size
        )
        self.head_dim = (
            config.head_dim
            if getattr(config, "head_dim", None) is not None
            else attn_hidden_size // self.total_num_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.eps = float(config.rms_norm_eps)
        self.scaling = self.head_dim**-0.5
        self.use_head_qk_norm = bool(getattr(config, "use_head_qk_norm", False))
        self.qk_norm_per_head_gains = bool(
            getattr(config, "qk_norm_per_head_gains", False)
        )
        self.scalable_softmax = bool(getattr(config, "scalable_softmax", False))
        self.use_rope = bool(getattr(config, "use_rope", True))
        self.gate_type: str | None = getattr(config, "attention_gate_type", None)
        self.gate_full_precision = bool(
            getattr(config, "attention_gate_full_precision", True)
        )
        attention_bias = bool(getattr(config, "attention_bias", False))
        self.attention_type = config.layer_types[layer_idx]
        self.sliding_window = (
            config.sliding_window
            if self.attention_type == "sliding_attention"
            else None
        )
        quant_config = vllm_config.quant_config

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.g_proj: ColumnParallelLinear | None
        if self.gate_type == "elementwise":
            self.g_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )
        elif self.gate_type == "headwise":
            self.g_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads,
                bias=attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )
        elif self.gate_type is None:
            self.g_proj = None
        else:
            raise ValueError(f"Unsupported attention_gate_type={self.gate_type!r}")

        self.q_norm: nn.Module
        self.k_norm: nn.Module
        if self.use_head_qk_norm:
            if self.qk_norm_per_head_gains:
                self.q_norm = Olmo3MoePerHeadRMSNorm(
                    self.total_num_heads,
                    self.num_heads,
                    self.head_dim,
                    eps=self.eps,
                )
                self.k_norm = Olmo3MoePerHeadRMSNorm(
                    self.total_num_kv_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    eps=self.eps,
                )
            else:
                self.q_norm = RMSNorm(self.head_dim, eps=self.eps)
                self.k_norm = RMSNorm(self.head_dim, eps=self.eps)
        else:
            self.q_norm = RMSNorm(self.total_num_heads * self.head_dim, eps=self.eps)
            self.k_norm = RMSNorm(self.total_num_kv_heads * self.head_dim, eps=self.eps)

        self.ssmax_scale: nn.Parameter | None
        if self.scalable_softmax:
            self.ssmax_scale = nn.Parameter(
                torch.ones(self.num_heads, dtype=torch.float32)
            )
            set_weight_attrs(
                self.ssmax_scale,
                {"weight_loader": _head_sharded_loader(self.total_num_heads)},
            )
        else:
            self.ssmax_scale = None

        self.rotary_emb: nn.Module | None
        if self.use_rope:
            self.rotary_emb = get_rope(
                self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=_get_layer_rope_parameters(config, self.attention_type),
            )
        else:
            self.rotary_emb = None

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=self.sliding_window,
            prefix=f"{prefix}.attn",
        )

    def _apply_full_dim_qk_norm(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tp_size == 1:
            return self.q_norm(q), self.k_norm(k)

        q_full = tensor_model_parallel_all_gather(q.contiguous())
        q_full = self.q_norm(q_full)
        q = split_tensor_along_last_dim(q_full, num_partitions=self.tp_size)[
            self.tp_rank
        ]

        k_gathered = tensor_model_parallel_all_gather(k.contiguous())
        if self.total_num_kv_heads >= self.tp_size:
            k_full = self.k_norm(k_gathered)
            k = split_tensor_along_last_dim(k_full, num_partitions=self.tp_size)[
                self.tp_rank
            ]
        else:
            rep = self.tp_size // self.total_num_kv_heads
            k_parts = split_tensor_along_last_dim(
                k_gathered, num_partitions=self.tp_size
            )
            k_full = torch.cat(k_parts[::rep], dim=-1)
            k_full = self.k_norm(k_full)
            k_norm_parts = split_tensor_along_last_dim(
                k_full, num_partitions=self.total_num_kv_heads
            )
            k = k_norm_parts[self.tp_rank // rep]
        return q, k

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype

        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.use_head_qk_norm:
            q = self.q_norm(
                q.reshape(num_tokens, self.num_heads, self.head_dim)
            ).reshape(num_tokens, self.q_size)
            k = self.k_norm(
                k.reshape(num_tokens, self.num_kv_heads, self.head_dim)
            ).reshape(num_tokens, self.kv_size)
        else:
            q, k = self._apply_full_dim_qk_norm(q, k)

        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)

        # Match HF/core rounding order: QK norm, optional RoPE, then scalable-
        # softmax query scaling (`log(pos + 1) * ssmax_scale[head]`).
        if self.ssmax_scale is not None:
            lengths = positions.clamp(min=0) + 1
            scale = lengths.float().log().to(dtype)[:, None]
            scale = scale * self.ssmax_scale.to(dtype)[None, :]
            q = (
                q.reshape(num_tokens, self.num_heads, self.head_dim)
                * scale.unsqueeze(-1)
            ).reshape(num_tokens, self.q_size)

        attn_output = self.attn(q, k, v.contiguous())

        if self.g_proj is not None:
            gate, _ = self.g_proj(hidden_states)
            if self.gate_full_precision:
                gate = gate.float()
            gate = torch.sigmoid(gate).to(attn_output.dtype)
            if self.gate_type == "headwise":
                attn_output = (
                    attn_output.reshape(num_tokens, self.num_heads, self.head_dim)
                    * gate.unsqueeze(-1)
                ).reshape(num_tokens, self.q_size)
            else:
                attn_output = attn_output * gate

        output, _ = self.o_proj(attn_output)
        return output


class Olmo3MoeMLP(nn.Module):
    """Dense or shared-expert SwiGLU MLP."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(
                f"OLMo 3 MoE supports only 'silu' activation, got {hidden_act!r}."
            )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Olmo3MoeRouter(nn.Module):
    """Router wrapper matching checkpoint key `mlp.router.gate.weight`.

    The gate always stays unquantized: routing is sensitive to logit error and
    the FP32 router logits feed top-k selection directly.
    """

    def __init__(
        self,
        hidden_size: int,
        n_routed_experts: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate = GateLinear(
            hidden_size,
            n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.gate(x)
        return logits


class _NormedLatentUpProj(nn.Module):
    """Apply optional RMSNorm before `latent_up_proj`."""

    reduce_commutative = False

    def __init__(self, norm: RMSNorm, up_proj: ReplicatedLinear) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.up_proj(self.norm(x))
        return out


def _make_custom_router(
    gating_function: str,
    normalize_expert_weights: float | None,
) -> Callable[
    [torch.Tensor, torch.Tensor, int, bool],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Custom routing for sigmoid (+1e-7) or non-L1 norm expert weighting."""

    def _route(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del hidden_states, renormalize
        logits = gating_output.float()
        if gating_function == "softmax":
            scores = torch.softmax(logits, dim=-1)
        elif gating_function == "sigmoid":
            scores = torch.sigmoid(logits) + 1e-7
        else:
            raise ValueError(f"Unsupported gating_function={gating_function!r}")
        topk_weights, topk_ids = torch.topk(scores, topk, dim=-1)
        if normalize_expert_weights is not None:
            topk_weights = topk_weights / torch.norm(
                topk_weights,
                p=normalize_expert_weights,
                dim=-1,
                keepdim=True,
            )
        return topk_weights, topk_ids.to(torch.int32)

    return _route


class Olmo3MoeSparseMLP(nn.Module):
    """OLMo 3 MoE / OLMo 3.5 Latent Mixture-of-Experts block.

    The router scores full-width hidden states (`hidden_size`), the optional
    shared SwiGLU expert runs at full `hidden_size`, and routed experts operate
    inside `latent_moe_dim` (when set) bracketed by `latent_down_proj` and
    `latent_up_proj`.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert parallel_config is not None
        self.tp_size = get_tensor_model_parallel_world_size()
        self.ep_size = get_ep_group().world_size
        self.n_routed_experts: int = config.n_routed_experts
        shared_intermediate = getattr(config, "shared_expert_intermediate_size", None)
        has_shared = shared_intermediate is not None and shared_intermediate > 0
        self.n_shared_experts = 1 if has_shared else 0

        latent_moe_dim = getattr(config, "latent_moe_dim", None)
        self.use_latent_moe = latent_moe_dim is not None and latent_moe_dim > 0
        self.moe_hidden_size: int = (
            int(latent_moe_dim)
            if latent_moe_dim is not None and latent_moe_dim > 0
            else config.hidden_size
        )
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        routed_scaling_factor = 1.0
        if getattr(config, "restore_weight_scale", True):
            routed_scaling_factor *= float(config.num_experts_per_tok)
        orig_k = getattr(config, "original_num_experts_per_tok", None)
        if orig_k is not None and orig_k != config.num_experts_per_tok:
            routed_scaling_factor *= (orig_k / config.num_experts_per_tok) ** 0.5
        self.routed_scaling_factor = routed_scaling_factor

        self.enable_eplb = parallel_config.enable_eplb
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.router = Olmo3MoeRouter(
            config.hidden_size,
            self.n_routed_experts,
            prefix=f"{prefix}.router",
        )

        self.shared_expert: Olmo3MoeMLP | None
        if has_shared:
            assert shared_intermediate is not None
            self.shared_expert = Olmo3MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                is_sequence_parallel=self.is_sequence_parallel,
                prefix=f"{prefix}.shared_expert",
            )
        else:
            self.shared_expert = None

        self.latent_down_proj: ReplicatedLinear | None
        self.latent_up_proj_input_norm: RMSNorm | None
        self.latent_up_proj: ReplicatedLinear | None
        routed_output_transform: nn.Module | None = None
        if self.use_latent_moe:
            latent_bias = bool(getattr(config, "latent_moe_bias", False))
            self.latent_down_proj = ReplicatedLinear(
                input_size=config.hidden_size,
                output_size=self.moe_hidden_size,
                bias=latent_bias,
                quant_config=quant_config,
                disable_tp=self.is_sequence_parallel,
                prefix=f"{prefix}.latent_down_proj",
            )
            if getattr(config, "latent_moe_up_proj_input_norm", False):
                self.latent_up_proj_input_norm = RMSNorm(
                    self.moe_hidden_size, eps=config.rms_norm_eps
                )
            else:
                self.latent_up_proj_input_norm = None
            self.latent_up_proj = ReplicatedLinear(
                input_size=self.moe_hidden_size,
                output_size=config.hidden_size,
                bias=latent_bias,
                quant_config=quant_config,
                disable_tp=self.is_sequence_parallel,
                prefix=f"{prefix}.latent_up_proj",
            )
            if self.latent_up_proj_input_norm is not None:
                routed_output_transform = _NormedLatentUpProj(
                    self.latent_up_proj_input_norm, self.latent_up_proj
                )
            else:
                # Bias-free unquantized linear commutes with the TP sum,
                # allowing MoERunner to fuse routed + shared reduction into one
                # all-reduce.
                self.latent_up_proj.reduce_commutative = not latent_bias and isinstance(
                    self.latent_up_proj.quant_method, UnquantizedLinearMethod
                )
                routed_output_transform = self.latent_up_proj
        else:
            self.latent_down_proj = None
            self.latent_up_proj_input_norm = None
            self.latent_up_proj = None

        gating_function = getattr(config, "gating_function", "softmax")
        normalize_p = getattr(config, "normalize_expert_weights", 1.0)
        use_fused_softmax = gating_function == "softmax" and normalize_p in (None, 1.0)
        custom_routing_fn = (
            None
            if use_fused_softmax
            else _make_custom_router(gating_function, normalize_p)
        )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_expert,
            num_experts=self.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=self.moe_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=normalize_p is not None,
            use_grouped_topk=False,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=custom_routing_fn,
            scoring_func=gating_function,
            activation=config.hidden_act,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            routed_input_transform=self.latent_down_proj,
            routed_output_transform=routed_output_transform,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.OUTPUT,
            router_logits_dtype=self.router.gate.out_dtype,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if self.is_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        router_logits = self.router(hidden_states)
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
        )

        if self.is_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]

        return final_hidden_states.view(num_tokens, hidden_dim)


class Olmo3MoeDecoderLayer(nn.Module):
    """OLMo 3 MoE decoder layer with post-LN or peri-LN (4 sandwich norms)."""

    def __init__(
        self,
        config: PreTrainedConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = extract_layer_index(prefix)
        layer_type = config.layer_types[self.layer_idx]
        self.is_linear_attention = layer_type == "linear_attention"
        if self.is_linear_attention:
            self.self_attn: nn.Module = Olmo3MoeKdaAttention(
                config, vllm_config, prefix=f"{prefix}.self_attn"
            )
        else:
            self.self_attn = Olmo3MoeAttention(
                config,
                vllm_config,
                layer_idx=self.layer_idx,
                prefix=f"{prefix}.self_attn",
            )

        dense_indices = set(getattr(config, "dense_layers_indices", [0]) or [])
        self.is_moe = self.layer_idx not in dense_indices
        if self.is_moe:
            self.mlp: nn.Module = Olmo3MoeSparseMLP(
                config,
                quant_config=vllm_config.quant_config,
                parallel_config=vllm_config.parallel_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = Olmo3MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.dense_mlp_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

        eps = config.rms_norm_eps
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.pre_attention_layernorm: RMSNorm | None
        self.pre_feedforward_layernorm: RMSNorm | None
        if getattr(config, "use_peri_ln", False):
            self.pre_attention_layernorm = RMSNorm(config.hidden_size, eps=eps)
            self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=eps)
        else:
            self.pre_attention_layernorm = None
            self.pre_feedforward_layernorm = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        if self.pre_attention_layernorm is not None:
            hidden_states = self.pre_attention_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        if self.pre_feedforward_layernorm is not None:
            hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return residual + hidden_states


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Olmo3MoeModel(nn.Module):
    # (checkpoint suffix, parameter suffix, shard id). Both KDA and full/sliding
    # attention layers have `.self_attn.{q,k,v}_proj.`, so each entry applies
    # only when the candidate target parameter exists on that layer.
    _STACKED_PARAMS_MAPPING = (
        (".self_attn.q_proj.", ".self_attn.fused_qkvb_proj.", 0),
        (".self_attn.k_proj.", ".self_attn.fused_qkvb_proj.", 1),
        (".self_attn.v_proj.", ".self_attn.fused_qkvb_proj.", 2),
        (".self_attn.beta_proj.", ".self_attn.fused_qkvb_proj.", 3),
        (".self_attn.q_proj.", ".self_attn.fused_qkv_proj.", 0),
        (".self_attn.k_proj.", ".self_attn.fused_qkv_proj.", 1),
        (".self_attn.v_proj.", ".self_attn.fused_qkv_proj.", 2),
        (".self_attn.f_proj_1.", ".self_attn.fused_f1_g1_proj.", 0),
        (".self_attn.g_proj_1.", ".self_attn.fused_f1_g1_proj.", 1),
        (".self_attn.q_conv1d.", ".self_attn.conv1d.", 0),
        (".self_attn.k_conv1d.", ".self_attn.conv1d.", 1),
        (".self_attn.v_conv1d.", ".self_attn.conv1d.", 2),
        (".self_attn.q_proj.", ".self_attn.qkv_proj.", "q"),
        (".self_attn.k_proj.", ".self_attn.qkv_proj.", "k"),
        (".self_attn.v_proj.", ".self_attn.qkv_proj.", "v"),
        (".gate_proj.", ".gate_up_proj.", 0),
        (".up_proj.", ".gate_up_proj.", 1),
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.embed_scale = float(getattr(config, "embed_scale", 1.0))
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )

        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            self.embed_tokens: nn.Module = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.embed_norm: nn.Module | None
        if getattr(config, "embed_norm", False):
            if get_pp_group().is_first_rank:
                self.embed_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            else:
                self.embed_norm = PPMissingLayer()
        else:
            self.embed_norm = None

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Olmo3MoeDecoderLayer(config, vllm_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm: nn.Module = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        if self.embed_scale != 1.0:
            hidden_states = hidden_states * self.embed_scale
        if self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            assert isinstance(hidden_states, torch.Tensor)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(positions, hidden_states)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states})

        return self.norm(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=self.num_redundant_experts,
        )
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            if ".mlp.experts." in name:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    mapped_name = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(mapped_name, self):
                        break
                    param = cast(Any, params_dict[mapped_name])
                    param.weight_loader(
                        param,
                        loaded_weight,
                        mapped_name,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                    )
                    loaded_params.add(mapped_name)
                    break
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue

            for weight_name, param_name, shard_id in self._STACKED_PARAMS_MAPPING:
                if weight_name not in name:
                    continue
                candidate = name.replace(weight_name, param_name)
                if candidate not in params_dict:
                    if is_pp_missing_parameter(candidate, self):
                        break
                    continue
                param = cast(Any, params_dict[candidate])
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(candidate)
                break
            else:
                remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                if remapped_name is None:
                    continue
                name = remapped_name
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        return loaded_params


class Olmo3MoeForCausalLM(
    nn.Module, HasInnerState, IsHybrid, MixtureOfExperts, SupportsPP
):
    """OLMo 3 MoE / OLMo 3.5 hybrid KDA / attention / latent-MoE causal LM."""

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "fused_qkvb_proj": ["q_proj", "k_proj", "v_proj", "beta_proj"],
        "fused_qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "fused_f1_g1_proj": ["f_proj_1", "g_proj_1"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        self.model = Olmo3MoeModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                assert isinstance(self.model.embed_tokens, VocabParallelEmbedding)
                lm_head = lm_head.tie_weights(self.model.embed_tokens)
            self.lm_head: nn.Module = lm_head
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Populate MixtureOfExperts protocol metadata.
        self.num_expert_groups = 1
        self.moe_layers = []
        example_moe: Olmo3MoeSparseMLP | None = None
        for layer in self.model.layers:
            if isinstance(layer, Olmo3MoeDecoderLayer) and layer.is_moe:
                assert isinstance(layer.mlp, Olmo3MoeSparseMLP)
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is not None:
            self.num_logical_experts = example_moe.n_logical_experts
            self.num_physical_experts = example_moe.n_physical_experts
            self.num_local_physical_experts = example_moe.n_local_physical_experts
            self.num_routed_experts = example_moe.n_routed_experts
            self.num_shared_experts = example_moe.n_shared_experts
            self.num_redundant_experts = example_moe.n_redundant_experts
        else:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer, Olmo3MoeDecoderLayer) and layer.is_moe:
                assert isinstance(layer.mlp, Olmo3MoeSparseMLP)
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        hf_config = vllm_config.model_config.hf_text_config
        layer_types = getattr(hf_config, "layer_types", None) or []
        if "linear_attention" not in layer_types:
            return ((0, 0), (0, 0, 0))
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config is not None
            else 0
        )
        num_k_heads = hf_config.linear_num_key_heads
        num_v_heads = (
            hf_config.linear_num_value_heads
            if hf_config.linear_num_value_heads is not None
            else num_k_heads
        )
        return MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            num_v_heads,
            hf_config.linear_value_head_dim,
            num_k_heads=num_k_heads,
            head_k_dim=hf_config.linear_key_head_dim,
            conv_kernel_size=hf_config.linear_conv_kernel_dim,
            num_spec=num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
