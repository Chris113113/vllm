# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for Ai2's OLMo 3 MoE / OLMo 3.5 causal language models."""

from typing import Any

from transformers.configuration_utils import PreTrainedConfig

_ALLOWED_LAYER_TYPES = frozenset(
    {"linear_attention", "full_attention", "sliding_attention"}
)


class Olmo3MoeConfig(PreTrainedConfig):
    """Configuration for OLMo 3 MoE / OLMo 3.5 models.

    Supports both full/sliding-window GQA attention (with optional RoPE,
    per-head or full-dim QK RMSNorm, scalable softmax, and elementwise or
    headwise output gating) and Kimi Delta Attention (KDA) linear-attention
    layers, paired with dense SwiGLU and Latent Mixture-of-Experts FFN layers.
    """

    model_type = "olmo3moe"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 50304,
        hidden_size: int = 4096,
        attention_hidden_size: int | None = 4096,
        head_dim: int | None = None,
        dense_mlp_intermediate_size: int = 11008,
        moe_intermediate_size: int = 2048,
        shared_expert_intermediate_size: int | None = 2048,
        n_routed_experts: int = 64,
        num_experts_per_tok: int = 4,
        original_num_experts_per_tok: int | None = None,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = None,
        hidden_act: str = "silu",
        gating_function: str = "softmax",
        normalize_expert_weights: float | None = 1.0,
        restore_weight_scale: bool = True,
        max_position_embeddings: int = 2048,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        pad_token_id: int | None = 1,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = 50279,
        tie_word_embeddings: bool = False,
        rope_theta: float | None = 10000.0,
        rope_parameters: dict[str, Any] | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        rms_norm_eps: float = 1e-5,
        sliding_window: int | None = 4096,
        use_head_qk_norm: bool = False,
        qk_norm_per_head_gains: bool = False,
        scalable_softmax: bool = False,
        use_rope: bool = True,
        attention_gate_type: str | None = None,
        attention_gate_full_precision: bool = True,
        linear_num_key_heads: int | None = None,
        linear_num_value_heads: int | None = None,
        linear_key_head_dim: int | None = None,
        linear_value_head_dim: int | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_allow_neg_eigval: bool = False,
        linear_norm_eps: float = 1e-5,
        latent_moe_dim: int | None = None,
        latent_moe_bias: bool = False,
        latent_moe_up_proj_input_norm: bool = False,
        emo_min_document_expert_pool: int | None = None,
        emo_max_document_expert_pool: int | None = None,
        emo_eval_document_expert_pool: int | None = None,
        emo_eos_token_id: int | None = None,
        global_load_balancing: bool = False,
        moe_use_core_numerics: bool = False,
        layer_types: list[str] | None = None,
        dense_layers_indices: list[int] | None = None,
        dense_layers_use_shared_expert: bool = False,
        embed_scale: float = 1.0,
        embed_norm: bool = False,
        use_peri_ln: bool = False,
        **kwargs: Any,
    ) -> None:
        if "architectures" not in kwargs:
            kwargs["architectures"] = ["Olmo3MoeForCausalLM"]

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.tie_word_embeddings = tie_word_embeddings
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.attention_hidden_size = (
            attention_hidden_size if attention_hidden_size is not None else hidden_size
        )
        self.head_dim = (
            head_dim
            if head_dim is not None
            else self.attention_hidden_size // num_attention_heads
        )

        self.dense_mlp_intermediate_size = dense_mlp_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.original_num_experts_per_tok = original_num_experts_per_tok
        if gating_function not in ("softmax", "sigmoid"):
            raise ValueError(
                "supported gating function: 'softmax' or 'sigmoid', "
                f"got {gating_function!r}"
            )
        self.gating_function = gating_function
        self.normalize_expert_weights = normalize_expert_weights
        self.restore_weight_scale = restore_weight_scale
        self.moe_use_core_numerics = moe_use_core_numerics
        if moe_use_core_numerics and hidden_act != "silu":
            raise ValueError("moe_use_core_numerics requires hidden_act='silu'")

        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = (
            num_key_value_heads
            if num_key_value_heads is not None
            else num_attention_heads
        )
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.use_cache = use_cache

        self.sliding_window = sliding_window
        if layer_types is None:
            self.layer_types = [
                "sliding_attention" if (i + 1) % 2 != 0 else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = list(layer_types)

        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types must have length num_hidden_layers "
                f"({self.num_hidden_layers}), got {len(self.layer_types)}"
            )
        unknown = sorted(set(self.layer_types) - _ALLOWED_LAYER_TYPES)
        if unknown:
            raise ValueError(
                f"Unknown layer_types {unknown}; expected values from "
                f"{sorted(_ALLOWED_LAYER_TYPES)}"
            )

        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.rope_parameters = rope_parameters

        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.rms_norm_eps = rms_norm_eps
        self.use_head_qk_norm = use_head_qk_norm
        if qk_norm_per_head_gains and not use_head_qk_norm:
            raise ValueError("qk_norm_per_head_gains requires use_head_qk_norm")
        self.qk_norm_per_head_gains = qk_norm_per_head_gains
        self.scalable_softmax = scalable_softmax
        if attention_gate_type not in (None, "elementwise", "headwise"):
            raise ValueError(f"Unsupported attention_gate_type={attention_gate_type!r}")
        self.attention_gate_type = attention_gate_type
        self.attention_gate_full_precision = attention_gate_full_precision

        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = (
            linear_num_value_heads
            if linear_num_value_heads is not None
            else linear_num_key_heads
        )
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_allow_neg_eigval = linear_allow_neg_eigval
        self.linear_norm_eps = linear_norm_eps

        if "linear_attention" in self.layer_types:
            if (
                self.linear_num_key_heads is None
                or self.linear_key_head_dim is None
                or self.linear_value_head_dim is None
            ):
                raise ValueError(
                    "KDA linear_attention layers require linear_num_key_heads, "
                    "linear_key_head_dim, and linear_value_head_dim"
                )
            if self.linear_num_value_heads != self.linear_num_key_heads:
                raise ValueError(
                    "OLMo 3 MoE KDA requires linear_num_value_heads == "
                    f"linear_num_key_heads, got {self.linear_num_value_heads} vs "
                    f"{self.linear_num_key_heads}"
                )

        self.latent_moe_dim = latent_moe_dim
        self.latent_moe_bias = latent_moe_bias
        self.latent_moe_up_proj_input_norm = latent_moe_up_proj_input_norm

        self.emo_min_document_expert_pool = emo_min_document_expert_pool
        self.emo_max_document_expert_pool = emo_max_document_expert_pool
        self.emo_eval_document_expert_pool = emo_eval_document_expert_pool
        self.emo_eos_token_id = emo_eos_token_id
        self.global_load_balancing = global_load_balancing

        self.embed_scale = embed_scale
        self.embed_norm = embed_norm
        self.use_peri_ln = use_peri_ln

        self.dense_layers_indices = (
            list(dense_layers_indices) if dense_layers_indices is not None else [0]
        )
        self.dense_layers_use_shared_expert = dense_layers_use_shared_expert


__all__ = ["Olmo3MoeConfig"]
