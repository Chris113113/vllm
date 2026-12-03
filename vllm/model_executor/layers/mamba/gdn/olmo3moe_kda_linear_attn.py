# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi Delta Attention (KDA) linear-attention layer for OLMo 3 MoE / OLMo 3.5."""

from typing import TYPE_CHECKING

import torch
from einops import rearrange
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import divide
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    _make_fused_conv1d_weight_loader,
    a_log_weight_loader,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FlashKDAPrefillCheckpointExporter,
    TritonKDACheckpointSpec,
    get_triton_kda_checkpoint_buffer,
    kda_prefill_checkpoint_alignment,
    reserve_triton_kda_checkpoint_buffer,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from ...linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from ..mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from ..ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from ..ops.gather_initial_states import gather_initial_states
from ..ops.scatter_states import scatter_states


@PluggableLayer.register("olmo3moe_kda_linear_attention")
class Olmo3MoeKdaAttention(GatedDeltaNetAttention):
    """OLMo 3 MoE / OLMo 3.5 Kimi Delta Attention (KDA) layer.

    Differs from Kimi-Linear / Kimi-K3 KDA in four ways:
    - Rectangular head dimensions (`head_v_dim != head_k_dim`, e.g. 512 vs 256)
      with recurrent state shape `[H_local, head_v_dim, head_k_dim]`.
    - Optional negative Householder eigenvalues via `linear_allow_neg_eigval`
      (`beta = 2.0 * sigmoid(beta_proj(x))` when enabled, else `sigmoid(...)`).
    - Low-rank decay (`f_proj_1 -> f_proj_2`) and biased output gate
      (`g_proj_1 -> g_proj_2` with `bias=True`) using `gate_rank = head_v_dim`.
    - Unbounded softplus decay gate (`lower_bound=None`) and configurable
      `o_norm` epsilon (`linear_norm_eps=1e-5`).
    """

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_v_dim,
            num_k_heads=self.num_heads,
            head_k_dim=self.head_k_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def __init__(
        self,
        config: PreTrainedConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__(config, vllm_config, prefix)

        num_key_heads = config.linear_num_key_heads
        num_val_heads = (
            config.linear_num_value_heads
            if config.linear_num_value_heads is not None
            else num_key_heads
        )
        if num_key_heads is None or num_val_heads is None:
            raise ValueError("KDA layers require linear_num_key_heads")
        if num_val_heads != num_key_heads:
            raise ValueError(
                "OLMo 3 MoE KDA requires linear_num_value_heads == "
                f"linear_num_key_heads, got {num_val_heads} vs {num_key_heads}."
            )
        self.num_heads: int = num_key_heads
        if self.num_heads % self.tp_size != 0:
            raise ValueError(
                f"OLMo 3 MoE KDA linear_num_key_heads ({self.num_heads}) must "
                f"be divisible by tensor parallel size ({self.tp_size})."
            )
        self.local_num_heads = divide(self.num_heads, self.tp_size)

        if config.linear_key_head_dim is None or config.linear_value_head_dim is None:
            raise ValueError(
                "KDA layers require linear_key_head_dim and linear_value_head_dim"
            )
        self.head_k_dim: int = config.linear_key_head_dim
        self.head_v_dim: int = config.linear_value_head_dim
        self.key_size = self.num_heads * self.head_k_dim
        self.value_size = self.num_heads * self.head_v_dim
        self.qkv_size = 2 * self.key_size + self.value_size
        self.local_key_size = self.local_num_heads * self.head_k_dim
        self.local_value_size = self.local_num_heads * self.head_v_dim
        self.local_qkv_size = 2 * self.local_key_size + self.local_value_size

        self.conv_size: int = config.linear_conv_kernel_dim
        self.gate_rank = self.head_v_dim
        self.beta_scale = 2.0 if config.linear_allow_neg_eigval else 1.0
        self.norm_eps = float(config.linear_norm_eps)
        self.gate_lower_bound: float | None = None

        # Unquantized models fold the tiny beta projection into the Q/K/V GEMM
        # (shards: 0=q_proj, 1=k_proj, 2=v_proj, 3=beta_proj). Quantized models
        # keep beta_proj separate and unquantized: a partially quantized merged
        # layer is rejected, and its 1-2 rows per rank break block alignment.
        self.fuse_beta = self.quant_config is None
        self.fused_qkvb_proj: MergedColumnParallelLinear | None = None
        self.fused_qkv_proj: MergedColumnParallelLinear | None = None
        self.beta_proj: ColumnParallelLinear | None = None
        if self.fuse_beta:
            self.fused_qkvb_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.key_size, self.key_size, self.value_size, self.num_heads],
                bias=False,
                prefix=f"{prefix}.fused_qkvb_proj",
            )
        else:
            self.fused_qkv_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.key_size, self.key_size, self.value_size],
                bias=False,
                quant_config=self.quant_config,
                prefix=f"{prefix}.fused_qkv_proj",
            )
            self.beta_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.beta_proj",
            )
        # Replicated low-rank bottlenecks: 0=f_proj_1, 1=g_proj_1.
        self.fused_f1_g1_proj = MergedColumnParallelLinear(
            self.hidden_size,
            [self.gate_rank, self.gate_rank],
            bias=False,
            quant_config=self.quant_config,
            disable_tp=True,
            prefix=f"{prefix}.fused_f1_g1_proj",
        )
        self.f_proj_2 = ColumnParallelLinear(
            self.gate_rank,
            self.key_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_proj_2",
        )
        self.g_proj_2 = ColumnParallelLinear(
            self.gate_rank,
            self.value_size,
            bias=True,
            quant_config=self.quant_config,
            prefix=f"{prefix}.g_proj_2",
        )

        self.dt_bias = nn.Parameter(
            torch.empty(self.local_key_size, dtype=torch.float32)
        )
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        # Packed depthwise conv1d over [q | k | v] channels so decode runs one
        # fused causal_conv1d_update call while prefill splits per stream.
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=self.qkv_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        delattr(self.conv1d.weight, "weight_loader")
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_fused_conv1d_weight_loader(
                    [self.key_size, self.key_size, self.value_size],
                    self.tp_size,
                    self.tp_rank,
                )
            },
        )

        self.A_log = nn.Parameter(
            torch.empty(self.local_num_heads, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": a_log_weight_loader(0)})

        self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
            state_len=self.conv_size - 1
        )
        # The GDN metadata builder precomputes FLA chunk indices on the host
        # (no GPU->CPU sync) only for the Triton prefill backend.
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            _resolve_gdn_prefill_backend,
        )

        self._use_prebuilt_chunk_indices = (
            _resolve_gdn_prefill_backend(vllm_config)[1] == "triton"
        )
        self._triton_checkpoint_spec: TritonKDACheckpointSpec | None = None
        if vllm_config.cache_config.enable_prefix_caching:
            self._triton_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
                vllm_config,
                self.local_num_heads,
                self.head_v_dim,
                self.get_state_dtype()[1],
                head_k_dim=self.head_k_dim,
            )

        self.o_norm = FusedRMSNormGated(
            self.head_v_dim, eps=self.norm_eps, activation="sigmoid"
        )
        self.o_proj = RowParallelLinear(
            self.value_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        _, recurrent_state_shape = self.get_state_shape()
        _, recurrent_state_dtype = self.get_state_dtype()
        scatter_states.register_warmup(
            state_shape=recurrent_state_shape,
            state_dtype=recurrent_state_dtype,
            indices_dtype=torch.int32,
            max_num_tokens=vllm_config.scheduler_config.max_num_seqs,
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment("triton")

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        del positions
        num_tokens = hidden_states.size(0)

        if self.fused_qkvb_proj is not None:
            projected_qkvb, _ = self.fused_qkvb_proj(hidden_states)
            mixed_qkv, beta = projected_qkvb.split(
                [self.local_qkv_size, self.local_num_heads], dim=-1
            )
        else:
            assert self.fused_qkv_proj is not None and self.beta_proj is not None
            mixed_qkv, _ = self.fused_qkv_proj(hidden_states)
            beta, _ = self.beta_proj(hidden_states)
        f1_g1, _ = self.fused_f1_g1_proj(hidden_states)
        f_1, g_1 = f1_g1.split([self.gate_rank, self.gate_rank], dim=-1)

        g1, _ = self.f_proj_2(f_1)
        g_proj_states, _ = self.g_proj_2(g_1)

        beta = beta.unsqueeze(0)
        g1 = rearrange(g1, "n (h d) -> 1 n h d", d=self.head_k_dim)
        g2 = rearrange(g_proj_states, "n (h d) -> 1 n h d", d=self.head_v_dim)

        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        torch.ops.vllm.olmo3moe_kda_attention_core(
            mixed_qkv,
            g1,
            g2,
            beta,
            core_attn_out,
            self.prefix,
        )
        core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
        output, _ = self.o_proj(core_attn_out)
        return output

    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        if attn_metadata_raw is None:
            core_attn_out.zero_()
            return

        if TYPE_CHECKING:
            from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
                chunk_kda_with_fused_gate,
                fused_recurrent_kda,
                fused_recurrent_kda_packed_decode,
            )
        elif current_platform.is_rocm():
            from vllm.models.kimi_k3.amd.ops.third_party.kda import (  # type: ignore[assignment]
                chunk_kda_with_fused_gate,
                fused_recurrent_kda,
                fused_recurrent_kda_packed_decode,
            )
        else:
            from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
                chunk_kda_with_fused_gate,
                fused_recurrent_kda,
                fused_recurrent_kda_packed_decode,
            )

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            # Profile/warmup dummy runs skip mamba-family metadata.
            core_attn_out.zero_()
            return
        assert isinstance(attn_metadata_narrowed, GDNAttentionMetadata)
        m = attn_metadata_narrowed
        has_initial_state = m.has_initial_state
        non_spec_query_start_loc = m.non_spec_query_start_loc
        non_spec_state_indices_tensor = m.non_spec_state_indices_tensor
        spec_sequence_masks = m.spec_sequence_masks
        spec_token_indx = m.spec_token_indx
        non_spec_token_indx = m.non_spec_token_indx
        spec_state_indices_tensor = m.spec_state_indices_tensor
        spec_query_start_loc = m.spec_query_start_loc
        num_accepted_tokens = m.num_accepted_tokens
        num_actual_tokens = m.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]

        conv_state, recurrent_state = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)

        qkv_splits = [self.local_key_size, self.local_key_size, self.local_value_size]
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        # Split tokens into the multi-query spec-decode part and the remaining
        # (prefill / plain decode) part.
        if spec_sequence_masks is not None:
            if m.num_prefills == 0 and m.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                g1_spec, beta_spec = g1, beta
                mixed_qkv_ns = g1_ns = beta_ns = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                mixed_qkv_ns = mixed_qkv.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
        else:
            mixed_qkv_spec = g1_spec = beta_spec = None
            mixed_qkv_ns, g1_ns, beta_ns = mixed_qkv, g1, beta

        # ---------- spec-decode multi-query path ----------
        core_attn_out_spec = None
        if spec_sequence_masks is not None:
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            spec_conv_indices = spec_state_indices_tensor[:, 0][: m.num_spec_decodes]
            spec_max_query_len = spec_state_indices_tensor.size(-1)

            spec_conv_out = torch.empty(
                mixed_qkv_spec.shape,
                dtype=mixed_qkv_spec.dtype,
                device=mixed_qkv_spec.device,
            )
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                activation="silu",
                conv_state_indices=spec_conv_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_max_query_len,
                validate_data=False,
                out=spec_conv_out,
            )
            q_spec, k_spec, v_spec = mixed_qkv_spec.split(qkv_splits, dim=-1)
            q_spec = rearrange(q_spec, "n (h d) -> 1 n h d", d=self.head_k_dim)
            k_spec = rearrange(k_spec, "n (h d) -> 1 n h d", d=self.head_k_dim)
            v_spec = rearrange(v_spec, "n (h d) -> 1 n h d", d=self.head_v_dim)
            spec_cu_seqlens = spec_query_start_loc[: m.num_spec_decodes + 1]
            spec_out = (
                core_attn_out[:, : q_spec.shape[1]]
                if m.num_prefills == 0 and m.num_decodes == 0
                else None
            )
            core_attn_out_spec, _ = fused_recurrent_kda(
                q=q_spec,
                k=k_spec,
                v=v_spec,
                raw_g=g1_spec,
                raw_beta=beta_spec,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.gate_lower_bound,
                initial_state=recurrent_state,
                cu_seqlens=spec_cu_seqlens,
                ssm_state_indices=spec_state_indices_tensor,
                num_accepted_tokens=num_accepted_tokens,
                out=spec_out,
                beta_scale=self.beta_scale,
            )

        # ---------- non-spec path (prefill or plain decode) ----------
        # Without speculative tokens, the non-spec kernels cover every token
        # and write straight into `core_attn_out` instead of a temporary.
        direct_out = (
            core_attn_out[:, :num_actual_tokens]
            if spec_sequence_masks is None
            else None
        )
        core_attn_out_non_spec = None
        if mixed_qkv_ns is not None:
            assert g1_ns is not None and beta_ns is not None
            if m.num_prefills > 0:
                # Q, K and V share one depthwise conv over the packed channels,
                # so a single launch matches three per-stream launches exactly.
                mixed_qkv_conv = causal_conv1d_fn(
                    mixed_qkv_ns.transpose(0, 1),
                    conv_weights,
                    None,
                    activation="silu",
                    conv_states=conv_state,
                    has_initial_state=has_initial_state,
                    cache_indices=non_spec_state_indices_tensor,
                    query_start_loc=non_spec_query_start_loc,
                    metadata=m,
                ).transpose(0, 1)
                q_ns, k_ns, v_ns = mixed_qkv_conv.split(qkv_splits, dim=-1)
                q_ns = rearrange(q_ns, "n (h d) -> 1 n h d", d=self.head_k_dim)
                k_ns = rearrange(k_ns, "n (h d) -> 1 n h d", d=self.head_k_dim)
                v_ns = rearrange(v_ns, "n (h d) -> 1 n h d", d=self.head_v_dim)

                # Host-built chunk indices describe the prefill-only rows; they
                # match `non_spec_query_start_loc` unless plain decodes are
                # mixed into this chunked call.
                use_prebuilt_chunks = self._use_prebuilt_chunk_indices and (
                    spec_sequence_masks is not None or m.num_decodes == 0
                )
                assert non_spec_state_indices_tensor is not None
                assert has_initial_state is not None
                initial_state = gather_initial_states(
                    recurrent_state,
                    non_spec_state_indices_tensor,
                    has_initial_state,
                )
                checkpoint = m.checkpoint
                checkpoint_state, checkpoint_offsets = get_triton_kda_checkpoint_buffer(
                    checkpoint, self._triton_checkpoint_spec, initial_state.shape[0]
                )
                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = chunk_kda_with_fused_gate(
                    q=q_ns,
                    k=k_ns,
                    v=v_ns,
                    raw_g=g1_ns,
                    raw_beta=beta_ns,
                    A_log=self.A_log,
                    g_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=initial_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=non_spec_query_start_loc,
                    chunk_indices=m.chunk_indices if use_prebuilt_chunks else None,
                    chunk_offsets=m.chunk_offsets if use_prebuilt_chunks else None,
                    out=direct_out,
                    checkpoint_state=checkpoint_state,
                    checkpoint_offsets=checkpoint_offsets,
                    beta_scale=self.beta_scale,
                )
                if checkpoint is not None:
                    self._checkpoint_exporter.export(
                        checkpoint,
                        raw_qkv=mixed_qkv_ns,
                        conv_state=conv_state,
                        recurrent_checkpoint=checkpoint_state,
                        recurrent_state=recurrent_state,
                        cu_seqlens=non_spec_query_start_loc,
                    )
                scatter_states(
                    recurrent_state, last_recurrent_state, non_spec_state_indices_tensor
                )
            else:
                # pure-decode non-spec batch
                assert non_spec_state_indices_tensor is not None
                decode_conv_indices = non_spec_state_indices_tensor[
                    : mixed_qkv_ns.size(0)
                ]
                packed_conv_out = torch.empty(
                    mixed_qkv_ns.shape,
                    dtype=mixed_qkv_ns.dtype,
                    device=mixed_qkv_ns.device,
                )
                mixed_qkv_ns = causal_conv1d_update(
                    mixed_qkv_ns,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    activation="silu",
                    conv_state_indices=decode_conv_indices,
                    validate_data=True,
                    out=packed_conv_out,
                )
                # The ROCm packed-decode kernel has no output argument.
                decode_kwargs = (
                    {} if current_platform.is_rocm() else {"out": direct_out}
                )
                core_attn_out_non_spec, _ = fused_recurrent_kda_packed_decode(
                    mixed_qkv=mixed_qkv_ns,
                    raw_g=g1_ns,
                    raw_beta=beta_ns,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    state_indices=decode_conv_indices,
                    beta_scale=self.beta_scale,
                    **decode_kwargs,
                )

        # ---------- merge spec and non-spec outputs ----------
        if core_attn_out_spec is not None and core_attn_out_non_spec is not None:
            merged = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_spec.dtype,
                device=core_attn_out_spec.device,
            )
            merged.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            core_attn_out[0, :num_actual_tokens] = merged[0, :num_actual_tokens]
        elif core_attn_out_non_spec is not None:
            # Skip the copy when the kernel already wrote into `core_attn_out`.
            if core_attn_out_non_spec.data_ptr() != core_attn_out.data_ptr():
                core_attn_out[0, :num_actual_tokens] = core_attn_out_non_spec[
                    0, :num_actual_tokens
                ]
        else:
            assert core_attn_out_spec is not None

        if num_actual_tokens < core_attn_out.shape[1]:
            core_attn_out[:, num_actual_tokens:].zero_()
        core_attn_out.copy_(self.o_norm(core_attn_out, g2))


@eager_break_during_capture
def olmo3moe_kda_attention_core(
    mixed_qkv: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    beta: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    """Run OLMo 3 MoE KDA conv1d, recurrence, and gated RMSNorm into `core_attn_out`."""
    layer = get_forward_context().no_compile_layers[layer_name]
    layer._forward(
        mixed_qkv=mixed_qkv,
        g1=g1,
        g2=g2,
        beta=beta,
        core_attn_out=core_attn_out,
    )


direct_register_custom_op(
    op_name="olmo3moe_kda_attention_core",
    op_func=olmo3moe_kda_attention_core,
    mutates_args=["core_attn_out"],
)
