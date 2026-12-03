# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit, kernel-parity, and end-to-end tests for OLMo 3 MoE / OLMo 3.5."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from vllm.config.compilation import CompilationConfig
from vllm.config.vllm import DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.platforms import current_platform
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.configs.olmo3moe import Olmo3MoeConfig

# ---------------------------------------------------------------------------
# Pure-PyTorch references
# ---------------------------------------------------------------------------


def _ref_kda_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    beta_scale: float = 2.0,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 step-by-step KDA recurrence reference.

    Shapes:
      q, k, raw_g: [T, H, K]
      v: [T, H, V]
      raw_beta: [T, H]
      A_log: [H]
      dt_bias: [H * K] or [H, K]
      state: [H, V, K]
    """
    T, H, K = q.shape
    V = v.shape[-1]
    scale = K**-0.5

    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    g_f = raw_g.float()
    b_f = raw_beta.float()
    a_exp = torch.exp(A_log.float().reshape(H))
    bias_f = dt_bias.float().reshape(H, K)

    state = (
        torch.zeros((H, V, K), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float().clone()
    )
    outs = []
    for t in range(T):
        qt = q_f[t]
        kt = k_f[t]
        vt = v_f[t]
        qt = qt / torch.sqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6)
        kt = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
        qt = qt * scale

        gt = -a_exp[:, None] * F.softplus(g_f[t] + bias_f)
        bt = torch.sigmoid(b_f[t]) * beta_scale

        state = state * torch.exp(gt)[:, None, :]
        pred = torch.einsum("hvk,hk->hv", state, kt)
        delta = (vt - pred) * bt[:, None]
        state = state + delta[:, :, None] * kt[:, None, :]
        ot = torch.einsum("hvk,hk->hv", state, qt)
        outs.append(ot)

    return torch.stack(outs, dim=0), state


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    yf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
    return yf.to(x.dtype)


def _ref_causal_conv1d_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x: [T, C], weight: [C, 1, K] -> [T, C]."""
    _, C = x.shape
    K = weight.shape[-1]
    x_t = x.float().t().unsqueeze(0)  # [1, C, T]
    w = weight.float()  # [C, 1, K]
    y = F.conv1d(F.pad(x_t, (K - 1, 0)), w, groups=C)
    y = F.silu(y).squeeze(0).t()
    return y.to(x.dtype)


def _apply_ref_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX-style rotary embedding on [T, H, D]."""
    D = q.shape[-1]
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, D, 2, device=q.device, dtype=torch.float32) / D)
    )
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[:, None, :]
    sin = emb.sin()[:, None, :]

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : D // 2]
        x2 = x[..., D // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    q_out = (q.float() * cos + _rotate_half(q.float()) * sin).to(q.dtype)
    k_out = (k.float() * cos + _rotate_half(k.float()) * sin).to(k.dtype)
    return q_out, k_out


def _ref_olmo3moe_forward(
    config: Olmo3MoeConfig,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Standalone pure-PyTorch reference matching `modeling_olmo3moe.py`."""
    dtype = weights["model.embed_tokens.weight"].dtype
    device = input_ids.device
    T = input_ids.shape[0]
    positions = torch.arange(T, device=device)

    h = F.embedding(input_ids, weights["model.embed_tokens.weight"])
    h = h * config.embed_scale
    if config.embed_norm:
        h = _rms_norm(h, weights["model.embed_norm.weight"], config.rms_norm_eps)

    dense_indices = set(config.dense_layers_indices)

    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        residual = h
        x = (
            _rms_norm(
                h, weights[f"{p}.pre_attention_layernorm.weight"], config.rms_norm_eps
            )
            if config.use_peri_ln
            else h
        )
        layer_type = config.layer_types[i]
        if layer_type in ("full_attention", "sliding_attention"):
            H = config.num_attention_heads
            KV = config.num_key_value_heads
            D = config.head_dim
            q = F.linear(x, weights[f"{p}.self_attn.q_proj.weight"])
            k = F.linear(x, weights[f"{p}.self_attn.k_proj.weight"])
            v = F.linear(x, weights[f"{p}.self_attn.v_proj.weight"]).view(T, KV, D)

            if not config.use_head_qk_norm:
                q = _rms_norm(
                    q, weights[f"{p}.self_attn.q_norm.weight"], config.rms_norm_eps
                )
                k = _rms_norm(
                    k, weights[f"{p}.self_attn.k_norm.weight"], config.rms_norm_eps
                )
            q = q.view(T, H, D)
            k = k.view(T, KV, D)
            if config.use_head_qk_norm:
                q = _rms_norm(
                    q, weights[f"{p}.self_attn.q_norm.weight"], config.rms_norm_eps
                )
                k = _rms_norm(
                    k, weights[f"{p}.self_attn.k_norm.weight"], config.rms_norm_eps
                )

            if config.use_rope:
                theta = float(config.rope_theta or 10000.0)
                q, k = _apply_ref_rope(q, k, positions, theta)

            if config.scalable_softmax:
                lengths = positions + 1
                scale = lengths.float().log().to(dtype)[:, None]
                scale = scale * weights[f"{p}.self_attn.ssmax_scale"].to(dtype)[None, :]
                q = q * scale.unsqueeze(-1)

            qf = q.float()
            kf = k.float()
            vf = v.float()
            rep = H // KV
            kf_rep = kf.repeat_interleave(rep, dim=1)
            vf_rep = vf.repeat_interleave(rep, dim=1)
            scores = torch.einsum("thd,shd->hts", qf, kf_rep) * (D**-0.5)
            mask = torch.triu(
                torch.ones((T, T), device=device, dtype=torch.bool), diagonal=1
            )
            if layer_type == "sliding_attention" and config.sliding_window is not None:
                sw_mask = torch.tril(
                    torch.ones((T, T), device=device, dtype=torch.bool),
                    diagonal=-config.sliding_window,
                )
                mask = mask | sw_mask
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.einsum("hts,shd->thd", probs, vf_rep).to(dtype)
            attn_out = attn_out.reshape(T, H * D)

            if config.attention_gate_type is not None:
                gate = F.linear(x, weights[f"{p}.self_attn.g_proj.weight"])
                if config.attention_gate_full_precision:
                    gate = gate.float()
                gate = torch.sigmoid(gate).to(dtype)
                if config.attention_gate_type == "headwise":
                    attn_out = (attn_out.view(T, H, D) * gate.unsqueeze(-1)).reshape(
                        T, H * D
                    )
                else:
                    attn_out = attn_out * gate
            mixer_out = F.linear(attn_out, weights[f"{p}.self_attn.o_proj.weight"])
        else:
            assert config.linear_num_key_heads is not None
            assert config.linear_key_head_dim is not None
            assert config.linear_value_head_dim is not None
            H = config.linear_num_key_heads
            K = config.linear_key_head_dim
            V = config.linear_value_head_dim
            q_lin = F.linear(x, weights[f"{p}.self_attn.q_proj.weight"])
            k_lin = F.linear(x, weights[f"{p}.self_attn.k_proj.weight"])
            v_lin = F.linear(x, weights[f"{p}.self_attn.v_proj.weight"])
            q_conv = _ref_causal_conv1d_silu(
                q_lin, weights[f"{p}.self_attn.q_conv1d.weight"]
            ).view(T, H, K)
            k_conv = _ref_causal_conv1d_silu(
                k_lin, weights[f"{p}.self_attn.k_conv1d.weight"]
            ).view(T, H, K)
            v_conv = _ref_causal_conv1d_silu(
                v_lin, weights[f"{p}.self_attn.v_conv1d.weight"]
            ).view(T, H, V)

            raw_beta = F.linear(x, weights[f"{p}.self_attn.beta_proj.weight"])
            f_1 = F.linear(x, weights[f"{p}.self_attn.f_proj_1.weight"])
            raw_g = F.linear(f_1, weights[f"{p}.self_attn.f_proj_2.weight"]).view(
                T, H, K
            )
            g_1 = F.linear(x, weights[f"{p}.self_attn.g_proj_1.weight"])
            g2 = F.linear(
                g_1,
                weights[f"{p}.self_attn.g_proj_2.weight"],
                weights[f"{p}.self_attn.g_proj_2.bias"],
            ).view(T, H, V)

            beta_scale = 2.0 if config.linear_allow_neg_eigval else 1.0
            core_out, _ = _ref_kda_recurrence(
                q_conv,
                k_conv,
                v_conv,
                raw_g,
                raw_beta,
                weights[f"{p}.self_attn.A_log"],
                weights[f"{p}.self_attn.dt_bias"],
                beta_scale=beta_scale,
            )
            normed = (
                core_out
                * torch.rsqrt(
                    core_out.pow(2).mean(dim=-1, keepdim=True) + config.linear_norm_eps
                )
                * weights[f"{p}.self_attn.o_norm.weight"].float()
            )
            gated = (normed * torch.sigmoid(g2.float())).to(dtype).reshape(T, H * V)
            mixer_out = F.linear(gated, weights[f"{p}.self_attn.o_proj.weight"])

        h = residual + _rms_norm(
            mixer_out,
            weights[f"{p}.post_attention_layernorm.weight"],
            config.rms_norm_eps,
        )
        residual = h
        ffn_in = (
            _rms_norm(
                h, weights[f"{p}.pre_feedforward_layernorm.weight"], config.rms_norm_eps
            )
            if config.use_peri_ln
            else h
        )
        if i in dense_indices:
            gate = F.linear(ffn_in, weights[f"{p}.mlp.gate_proj.weight"])
            up = F.linear(ffn_in, weights[f"{p}.mlp.up_proj.weight"])
            ffn_out = F.linear(
                (F.silu(gate.float()) * up.float()).to(dtype),
                weights[f"{p}.mlp.down_proj.weight"],
            )
        else:
            logits = F.linear(
                ffn_in.float(), weights[f"{p}.mlp.router.gate.weight"].float()
            )
            if config.gating_function == "softmax":
                scores = torch.softmax(logits, dim=-1)
            else:
                scores = torch.sigmoid(logits) + 1e-7
            top_w, top_idx = torch.topk(scores, config.num_experts_per_tok, dim=-1)
            if config.normalize_expert_weights is not None:
                top_w = top_w / torch.norm(
                    top_w, p=config.normalize_expert_weights, dim=-1, keepdim=True
                )
            if config.restore_weight_scale:
                top_w = top_w * config.num_experts_per_tok

            if config.latent_moe_dim is not None:
                routed_in = F.linear(
                    ffn_in,
                    weights[f"{p}.mlp.latent_down_proj.weight"],
                    weights.get(f"{p}.mlp.latent_down_proj.bias"),
                )
            else:
                routed_in = ffn_in

            routed_acc = torch.zeros_like(routed_in, dtype=torch.float32)
            for t in range(T):
                for k_i in range(config.num_experts_per_tok):
                    e = int(top_idx[t, k_i].item())
                    eg = F.linear(
                        routed_in[t : t + 1],
                        weights[f"{p}.mlp.experts.{e}.gate_proj.weight"],
                    )
                    eu = F.linear(
                        routed_in[t : t + 1],
                        weights[f"{p}.mlp.experts.{e}.up_proj.weight"],
                    )
                    ed = F.linear(
                        (F.silu(eg.float()) * eu.float()).to(dtype),
                        weights[f"{p}.mlp.experts.{e}.down_proj.weight"],
                    )
                    routed_acc[t] += top_w[t, k_i] * ed[0].float()

            routed_out = routed_acc.to(dtype)
            if config.latent_moe_dim is not None:
                if config.latent_moe_up_proj_input_norm:
                    routed_out = _rms_norm(
                        routed_out,
                        weights[f"{p}.mlp.latent_up_proj_input_norm.weight"],
                        config.rms_norm_eps,
                    )
                routed_out = F.linear(
                    routed_out,
                    weights[f"{p}.mlp.latent_up_proj.weight"],
                    weights.get(f"{p}.mlp.latent_up_proj.bias"),
                )

            if (
                config.shared_expert_intermediate_size is not None
                and config.shared_expert_intermediate_size > 0
            ):
                sg = F.linear(
                    ffn_in, weights[f"{p}.mlp.shared_expert.gate_proj.weight"]
                )
                su = F.linear(ffn_in, weights[f"{p}.mlp.shared_expert.up_proj.weight"])
                shared_out = F.linear(
                    (F.silu(sg.float()) * su.float()).to(dtype),
                    weights[f"{p}.mlp.shared_expert.down_proj.weight"],
                )
                ffn_out = routed_out + shared_out
            else:
                ffn_out = routed_out

        h = residual + _rms_norm(
            ffn_out,
            weights[f"{p}.post_feedforward_layernorm.weight"],
            config.rms_norm_eps,
        )

    h = _rms_norm(h, weights["model.norm.weight"], config.rms_norm_eps)
    lm_head_weight = (
        weights["model.embed_tokens.weight"]
        if config.tie_word_embeddings
        else weights["lm_head.weight"]
    )
    return F.linear(h, lm_head_weight)


def _build_synthetic_olmo3moe_weights(
    config: Olmo3MoeConfig,
    *,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Create deterministic synthetic weights matching real HF checkpoint keys."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(
        *shape: int, scale: float = 0.04, dt: torch.dtype = dtype
    ) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dt)

    def ones(*shape: int, dt: torch.dtype = dtype) -> torch.Tensor:
        return (
            torch.ones(shape, dtype=torch.float32)
            + torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05
        ).to(dt)

    D = config.hidden_size
    weights: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": randn(config.vocab_size, D, scale=0.05),
        "model.norm.weight": ones(D),
    }
    if config.embed_norm:
        weights["model.embed_norm.weight"] = ones(D)
    if not config.tie_word_embeddings:
        weights["lm_head.weight"] = randn(config.vocab_size, D, scale=0.15)

    dense_indices = set(config.dense_layers_indices)

    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.post_attention_layernorm.weight"] = ones(D)
        weights[f"{p}.post_feedforward_layernorm.weight"] = ones(D)
        if config.use_peri_ln:
            weights[f"{p}.pre_attention_layernorm.weight"] = ones(D)
            weights[f"{p}.pre_feedforward_layernorm.weight"] = ones(D)

        if config.layer_types[i] in ("full_attention", "sliding_attention"):
            H = config.num_attention_heads
            KV = config.num_key_value_heads
            HD = config.head_dim
            weights[f"{p}.self_attn.q_proj.weight"] = randn(H * HD, D)
            weights[f"{p}.self_attn.k_proj.weight"] = randn(KV * HD, D)
            weights[f"{p}.self_attn.v_proj.weight"] = randn(KV * HD, D)
            weights[f"{p}.self_attn.o_proj.weight"] = randn(D, H * HD)
            if config.attention_gate_type == "elementwise":
                weights[f"{p}.self_attn.g_proj.weight"] = randn(H * HD, D)
            elif config.attention_gate_type == "headwise":
                weights[f"{p}.self_attn.g_proj.weight"] = randn(H, D)
            if config.use_head_qk_norm:
                if config.qk_norm_per_head_gains:
                    weights[f"{p}.self_attn.q_norm.weight"] = ones(H, HD)
                    weights[f"{p}.self_attn.k_norm.weight"] = ones(KV, HD)
                else:
                    weights[f"{p}.self_attn.q_norm.weight"] = ones(HD)
                    weights[f"{p}.self_attn.k_norm.weight"] = ones(HD)
            else:
                weights[f"{p}.self_attn.q_norm.weight"] = ones(H * HD)
                weights[f"{p}.self_attn.k_norm.weight"] = ones(KV * HD)
            if config.scalable_softmax:
                weights[f"{p}.self_attn.ssmax_scale"] = ones(H, dt=torch.float32)
        else:
            assert config.linear_num_key_heads is not None
            assert config.linear_key_head_dim is not None
            assert config.linear_value_head_dim is not None
            H = config.linear_num_key_heads
            K = config.linear_key_head_dim
            V = config.linear_value_head_dim
            key_dim = H * K
            val_dim = H * V
            conv_k = config.linear_conv_kernel_dim
            weights[f"{p}.self_attn.q_proj.weight"] = randn(key_dim, D)
            weights[f"{p}.self_attn.k_proj.weight"] = randn(key_dim, D)
            weights[f"{p}.self_attn.v_proj.weight"] = randn(val_dim, D)
            weights[f"{p}.self_attn.beta_proj.weight"] = randn(H, D)
            weights[f"{p}.self_attn.f_proj_1.weight"] = randn(V, D)
            weights[f"{p}.self_attn.f_proj_2.weight"] = randn(key_dim, V)
            weights[f"{p}.self_attn.g_proj_1.weight"] = randn(V, D)
            weights[f"{p}.self_attn.g_proj_2.weight"] = randn(val_dim, V)
            weights[f"{p}.self_attn.g_proj_2.bias"] = randn(val_dim, scale=0.1)
            weights[f"{p}.self_attn.q_conv1d.weight"] = randn(
                key_dim, 1, conv_k, scale=0.2, dt=torch.float32
            )
            weights[f"{p}.self_attn.k_conv1d.weight"] = randn(
                key_dim, 1, conv_k, scale=0.2, dt=torch.float32
            )
            weights[f"{p}.self_attn.v_conv1d.weight"] = randn(
                val_dim, 1, conv_k, scale=0.2, dt=torch.float32
            )
            weights[f"{p}.self_attn.A_log"] = (
                torch.randn((H,), generator=gen, dtype=torch.float32) * 0.2 - 1.0
            )
            weights[f"{p}.self_attn.dt_bias"] = (
                torch.randn((key_dim,), generator=gen, dtype=torch.float32) * 0.1 - 1.0
            )
            weights[f"{p}.self_attn.o_norm.weight"] = ones(V)
            weights[f"{p}.self_attn.o_proj.weight"] = randn(D, val_dim)

        if i in dense_indices:
            inter_size = config.dense_mlp_intermediate_size
            weights[f"{p}.mlp.gate_proj.weight"] = randn(inter_size, D)
            weights[f"{p}.mlp.up_proj.weight"] = randn(inter_size, D)
            weights[f"{p}.mlp.down_proj.weight"] = randn(D, inter_size)
        else:
            weights[f"{p}.mlp.router.gate.weight"] = randn(
                config.n_routed_experts, D, scale=0.1
            )
            if (
                config.shared_expert_intermediate_size is not None
                and config.shared_expert_intermediate_size > 0
            ):
                SI = config.shared_expert_intermediate_size
                weights[f"{p}.mlp.shared_expert.gate_proj.weight"] = randn(SI, D)
                weights[f"{p}.mlp.shared_expert.up_proj.weight"] = randn(SI, D)
                weights[f"{p}.mlp.shared_expert.down_proj.weight"] = randn(D, SI)
            routed_h = config.latent_moe_dim if config.latent_moe_dim is not None else D
            if config.latent_moe_dim is not None:
                weights[f"{p}.mlp.latent_down_proj.weight"] = randn(routed_h, D)
                weights[f"{p}.mlp.latent_up_proj.weight"] = randn(D, routed_h)
                if config.latent_moe_bias:
                    weights[f"{p}.mlp.latent_down_proj.bias"] = randn(
                        routed_h, scale=0.05
                    )
                    weights[f"{p}.mlp.latent_up_proj.bias"] = randn(D, scale=0.05)
                if config.latent_moe_up_proj_input_norm:
                    weights[f"{p}.mlp.latent_up_proj_input_norm.weight"] = ones(
                        routed_h
                    )
            MI = config.moe_intermediate_size
            for e in range(config.n_routed_experts):
                weights[f"{p}.mlp.experts.{e}.gate_proj.weight"] = randn(MI, routed_h)
                weights[f"{p}.mlp.experts.{e}.up_proj.weight"] = randn(MI, routed_h)
                weights[f"{p}.mlp.experts.{e}.down_proj.weight"] = randn(routed_h, MI)

    return weights


# ---------------------------------------------------------------------------
# CPU unit tests
# ---------------------------------------------------------------------------


def test_olmo3moe_config_and_registry():
    assert _CONFIG_REGISTRY["olmo3moe"] is Olmo3MoeConfig
    assert "Olmo3MoeForCausalLM" in ModelRegistry.get_supported_archs()
    assert "Olmo3MoeForCausalLM" in DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    assert "vllm::olmo3moe_kda_attention_core" in CompilationConfig._attention_ops

    # Default config matches HF configuration_olmo3moe.py
    default_cfg = Olmo3MoeConfig()
    assert default_cfg.model_type == "olmo3moe"
    assert default_cfg.architectures == ["Olmo3MoeForCausalLM"]
    assert len(default_cfg.layer_types) == 32
    assert default_cfg.layer_types[0] == "sliding_attention"
    assert default_cfg.layer_types[1] == "full_attention"
    assert default_cfg.dense_layers_indices == [0]

    # Real OLMo 3.5 Small 72.6B (h269-joint-c18) config schema
    layer_types = [
        "full_attention" if (i + 1) % 8 == 0 else "linear_attention" for i in range(40)
    ]
    cfg = Olmo3MoeConfig(
        vocab_size=100278,
        hidden_size=1536,
        attention_hidden_size=2048,
        head_dim=256,
        num_hidden_layers=40,
        num_attention_heads=8,
        num_key_value_heads=4,
        sliding_window=4096,
        layer_types=layer_types,
        use_rope=False,
        rope_theta=None,
        rope_parameters=None,
        use_head_qk_norm=True,
        qk_norm_per_head_gains=True,
        scalable_softmax=True,
        attention_gate_type="elementwise",
        attention_gate_full_precision=True,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
        linear_key_head_dim=256,
        linear_value_head_dim=512,
        linear_conv_kernel_dim=4,
        linear_norm_eps=1e-5,
        linear_allow_neg_eigval=True,
        n_routed_experts=256,
        num_experts_per_tok=8,
        latent_moe_dim=768,
        moe_intermediate_size=3072,
        shared_expert_intermediate_size=3072,
        dense_layers_indices=[0],
        dense_layers_use_shared_expert=True,
        dense_mlp_intermediate_size=12288,
        gating_function="softmax",
        normalize_expert_weights=1.0,
        restore_weight_scale=True,
        moe_use_core_numerics=True,
        embed_scale=math.sqrt(1536),
        embed_norm=True,
        use_peri_ln=True,
        rms_norm_eps=1e-6,
        max_position_embeddings=262144,
    )
    assert cfg.head_dim == 256
    assert cfg.layer_types.count("full_attention") == 5
    assert cfg.layer_types.count("linear_attention") == 35
    assert cfg.rope_theta is None
    assert cfg.rope_parameters is None


def test_olmo3moe_config_validation():
    with pytest.raises(ValueError, match="layer_types"):
        Olmo3MoeConfig(num_hidden_layers=4, layer_types=["full_attention"])
    with pytest.raises(ValueError, match="Unknown layer_types"):
        Olmo3MoeConfig(num_hidden_layers=2, layer_types=["linear_attention", "mla"])
    with pytest.raises(ValueError, match="qk_norm_per_head_gains"):
        Olmo3MoeConfig(use_head_qk_norm=False, qk_norm_per_head_gains=True)
    with pytest.raises(ValueError, match="gating function"):
        Olmo3MoeConfig(gating_function="relu")
    with pytest.raises(ValueError, match="attention_gate_type"):
        Olmo3MoeConfig(attention_gate_type="invalid")
    with pytest.raises(ValueError, match="moe_use_core_numerics"):
        Olmo3MoeConfig(moe_use_core_numerics=True, hidden_act="gelu")
    with pytest.raises(ValueError, match="KDA linear_attention"):
        Olmo3MoeConfig(
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        )


def test_kda_state_shape_rectangular_dv_ne_dk():
    # OLMo 3.5 Small: H=8, K=256, V=512, kernel=4 -> conv_dim = 8*512 + 2*8*256 = 8192
    conv_shape, rec_shape = MambaStateShapeCalculator.kda_state_shape(
        tp_world_size=1,
        num_heads=8,
        head_dim=512,
        num_k_heads=8,
        head_k_dim=256,
        conv_kernel_size=4,
    )
    assert conv_shape == (3, 8192) or conv_shape == (8192, 3)
    assert rec_shape == (8, 512, 256)

    conv_tp4, rec_tp4 = MambaStateShapeCalculator.kda_state_shape(
        tp_world_size=4,
        num_heads=8,
        head_dim=512,
        num_k_heads=8,
        head_k_dim=256,
        conv_kernel_size=4,
    )
    assert conv_tp4 == (3, 2048) or conv_tp4 == (2048, 3)
    assert rec_tp4 == (2, 512, 256)

    # Default dtype: conv in model dtype, recurrent state in fp32
    conv_dt, rec_dt = MambaStateDtypeCalculator.kda_state_dtype(
        torch.bfloat16, "auto", "auto"
    )
    assert conv_dt == torch.bfloat16
    assert rec_dt == torch.float32


# ---------------------------------------------------------------------------
# GPU Triton KDA kernel parity tests (d_v=512 != d_k=256, beta_scale=2.0)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("beta_scale", [1.0, 2.0])
def test_kda_triton_prefill_and_decode_parity_rectangular(beta_scale: float):
    if current_platform.is_rocm():
        from vllm.models.kimi_k3.amd.ops.third_party.kda import (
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

    torch.manual_seed(123)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    H, K, V = 4, 256, 512
    T_prefill = 135  # crosses multiple 64-token chunks
    T_decode = 5
    T_total = T_prefill + T_decode

    q = torch.randn((1, T_total, H, K), device=device, dtype=dtype) * 0.5
    k = torch.randn((1, T_total, H, K), device=device, dtype=dtype) * 0.5
    v = torch.randn((1, T_total, H, V), device=device, dtype=dtype) * 0.5
    raw_g = torch.randn((1, T_total, H, K), device=device, dtype=dtype) * 0.5 - 1.0
    raw_beta = torch.randn((1, T_total, H), device=device, dtype=dtype)
    A_log = torch.randn((H,), device=device, dtype=torch.float32) * 0.3 - 1.0
    dt_bias = torch.randn((H * K,), device=device, dtype=torch.float32) * 0.2 - 1.0

    # Exact PyTorch reference across full sequence and at chunk-1 checkpoint (t=64)
    ref_out, ref_final_state = _ref_kda_recurrence(
        q[0],
        k[0],
        v[0],
        raw_g[0],
        raw_beta[0],
        A_log,
        dt_bias,
        beta_scale=beta_scale,
    )
    _, ref_ckpt_state = _ref_kda_recurrence(
        q[0, :64],
        k[0, :64],
        v[0, :64],
        raw_g[0, :64],
        raw_beta[0, :64],
        A_log,
        dt_bias,
        beta_scale=beta_scale,
    )

    # 1. Chunked prefill kernel (including mid-prefill prefix-cache checkpoint)
    init_state = torch.zeros((1, H, V, K), device=device, dtype=torch.float32)
    ckpt_state = torch.zeros((1, H, V, K), device=device, dtype=torch.float32)
    ckpt_offsets = torch.tensor([64], device=device, dtype=torch.int32)
    cu_seqlens = torch.tensor([0, T_prefill], device=device, dtype=torch.int32)
    prefill_out, prefill_state = chunk_kda_with_fused_gate(
        q=q[:, :T_prefill].clone(),
        k=k[:, :T_prefill].clone(),
        v=v[:, :T_prefill].clone(),
        raw_g=raw_g[:, :T_prefill].contiguous(),
        raw_beta=raw_beta[:, :T_prefill].contiguous(),
        A_log=A_log,
        g_bias=dt_bias,
        lower_bound=None,
        initial_state=init_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        checkpoint_state=ckpt_state,
        checkpoint_offsets=ckpt_offsets,
        beta_scale=beta_scale,
    )
    torch.testing.assert_close(
        prefill_out[0].float(), ref_out[:T_prefill], atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(ckpt_state[0], ref_ckpt_state, atol=2e-2, rtol=2e-2)

    # 2. Packed 1-token decode kernel continuing from prefill_state
    cache_state = torch.zeros((2, H, V, K), device=device, dtype=torch.float32)
    cache_state[1].copy_(prefill_state[0])
    state_indices = torch.tensor([1], device=device, dtype=torch.int32)

    decode_outs = []
    for step in range(T_decode):
        t = T_prefill + step
        packed = torch.cat(
            [
                q[0, t].reshape(1, H * K),
                k[0, t].reshape(1, H * K),
                v[0, t].reshape(1, H * V),
            ],
            dim=-1,
        ).contiguous()
        out_t, _ = fused_recurrent_kda_packed_decode(
            mixed_qkv=packed,
            raw_g=raw_g[:, t : t + 1].contiguous(),
            raw_beta=raw_beta[:, t : t + 1].contiguous(),
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=None,
            initial_state=cache_state,
            state_indices=state_indices,
            beta_scale=beta_scale,
        )
        decode_outs.append(out_t[0, 0])

    decode_out = torch.stack(decode_outs, dim=0)
    torch.testing.assert_close(
        decode_out.float(), ref_out[T_prefill:], atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(cache_state[1], ref_final_state, atol=2e-2, rtol=2e-2)

    # 3. Multi-token fused_recurrent_kda (spec-decode path, separate q/k/v strides)
    spec_cache = torch.zeros(
        (2 + T_decode, H, V, K), device=device, dtype=torch.float32
    )
    spec_cache[1].copy_(prefill_state[0])
    spec_cu = torch.tensor([0, T_decode], device=device, dtype=torch.int32)
    spec_idx_multi = torch.arange(
        1, 1 + T_decode, device=device, dtype=torch.int32
    ).unsqueeze(0)
    spec_out, _ = fused_recurrent_kda(
        q=q[:, T_prefill:].contiguous(),
        k=k[:, T_prefill:].contiguous(),
        v=v[:, T_prefill:].contiguous(),
        raw_g=raw_g[:, T_prefill:].contiguous(),
        raw_beta=raw_beta[:, T_prefill:].contiguous(),
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=None,
        initial_state=spec_cache,
        cu_seqlens=spec_cu,
        ssm_state_indices=spec_idx_multi,
        beta_scale=beta_scale,
    )
    torch.testing.assert_close(
        spec_out[0].float(), ref_out[T_prefill:], atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        spec_cache[T_decode], ref_final_state, atol=2e-2, rtol=2e-2
    )


_DEFAULT_PROMPT = [5, 17, 42, 99, 12, 88, 3, 200, 64, 11]


def _run_synthetic_e2e_parity(
    cfg: Olmo3MoeConfig,
    ckpt_dir: Path,
    *,
    enforce_eager: bool,
    enable_prefix_caching: bool,
    prompts: list[list[int]] | None = None,
    quantization: str | None = None,
    max_num_batched_tokens: int | None = None,
) -> None:
    from safetensors.torch import save_file

    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt_dir)

    prompts = prompts if prompts is not None else [_DEFAULT_PROMPT]
    device = torch.device("cuda")

    # Select the first deterministic seed where every greedy rollout step has a
    # wide top-1 vs top-2 logit margin so BF16 fusion rounding cannot flip ties.
    weights: dict[str, torch.Tensor] | None = None
    ref_ids: list[list[int]] = []
    ref_step_logits: list[list[torch.Tensor]] = []
    for seed in range(7, 71):
        cand_weights = _build_synthetic_olmo3moe_weights(
            cfg, dtype=torch.bfloat16, seed=seed
        )
        gpu_weights = {k: v.to(device) for k, v in cand_weights.items()}
        cand_ids: list[list[int]] = []
        cand_logits: list[list[torch.Tensor]] = []
        min_margin = float("inf")
        with torch.no_grad():
            for prompt in prompts:
                ids = list(prompt)
                step_logits: list[torch.Tensor] = []
                for _ in range(4):
                    logits = _ref_olmo3moe_forward(
                        cfg,
                        gpu_weights,
                        torch.tensor(ids, device=device, dtype=torch.long),
                    )
                    next_logits = logits[-1].float()
                    top2 = torch.topk(next_logits, k=2).values
                    min_margin = min(min_margin, float((top2[0] - top2[1]).item()))
                    step_logits.append(next_logits.cpu())
                    ids.append(int(next_logits.argmax().item()))
                cand_ids.append(ids)
                cand_logits.append(step_logits)
        del gpu_weights
        if min_margin >= 0.4:
            weights = cand_weights
            ref_ids = cand_ids
            ref_step_logits = cand_logits
            break
    assert weights is not None, "Failed to find synthetic seed with >= 0.4 logit margin"
    save_file(weights, str(ckpt_dir / "model.safetensors"))
    current_platform.empty_cache()

    llm_kwargs: dict[str, object] = {}
    if quantization is not None:
        llm_kwargs["quantization"] = quantization
    if max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    llm = LLM(
        model=str(ckpt_dir),
        dtype="bfloat16",
        enforce_eager=enforce_eager,
        enable_prefix_caching=enable_prefix_caching,
        skip_tokenizer_init=True,
        max_model_len=256,
        gpu_memory_utilization=0.3,
        **llm_kwargs,
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts],
            SamplingParams(
                temperature=0.0, max_tokens=4, logprobs=10, detokenize=False
            ),
        )
    finally:
        del llm
        cleanup_dist_env_and_memory()

    for prompt, output, ref, ref_logits in zip(
        prompts, outputs, ref_ids, ref_step_logits
    ):
        gen_ids = list(output.outputs[0].token_ids)
        ref_lprobs = F.log_softmax(ref_logits[0], dim=-1)
        ref_top5 = torch.topk(ref_lprobs, k=5).indices.tolist()
        if quantization is not None:
            # Quantized weights perturb logits; check the run is sane and the
            # first token stays within the BF16 reference's top-5.
            assert len(gen_ids) == 4
            assert gen_ids[0] in ref_top5, (
                f"Quantized first token {gen_ids[0]} not in BF16 top-5 {ref_top5}"
            )
            continue

        assert gen_ids == ref[len(prompt) :], (
            f"Greedy rollout mismatch: vLLM={gen_ids}, ref={ref[len(prompt) :]}"
        )
        logprobs = output.outputs[0].logprobs
        assert isinstance(logprobs, list)
        step0_lps = logprobs[0]
        vllm_top_lp = step0_lps[gen_ids[0]].logprob
        ref_top_lp = float(ref_lprobs[gen_ids[0]].item())
        assert abs(vllm_top_lp - ref_top_lp) < 0.05, (
            f"Top-1 logprob mismatch: vLLM={vllm_top_lp}, ref={ref_top_lp}"
        )
        for tok_id in ref_top5:
            assert tok_id in step0_lps, (
                f"Reference top-5 token {tok_id} missing from vLLM"
            )
            delta = abs(step0_lps[tok_id].logprob - float(ref_lprobs[tok_id].item()))
            assert delta < 0.15, (
                f"Top-5 logprob mismatch for token {tok_id}: "
                f"vLLM={step0_lps[tok_id].logprob}, "
                f"ref={float(ref_lprobs[tok_id].item())}"
            )


def _tiny_kda_hybrid_config() -> Olmo3MoeConfig:
    """Tiny OLMo 3.5-shaped config: 3 KDA layers + 1 NoPE GQA layer."""
    return Olmo3MoeConfig(
        vocab_size=256,
        hidden_size=256,
        attention_hidden_size=256,
        head_dim=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4096,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        use_rope=False,
        rope_theta=None,
        rope_parameters=None,
        use_head_qk_norm=True,
        qk_norm_per_head_gains=True,
        scalable_softmax=True,
        attention_gate_type="elementwise",
        attention_gate_full_precision=True,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=128,  # d_v = 2 * d_k
        linear_conv_kernel_dim=4,
        linear_allow_neg_eigval=True,
        linear_norm_eps=1e-5,
        dense_mlp_intermediate_size=512,
        dense_layers_indices=[0],
        dense_layers_use_shared_expert=True,
        shared_expert_intermediate_size=256,
        moe_intermediate_size=256,
        latent_moe_dim=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        gating_function="softmax",
        normalize_expert_weights=1.0,
        restore_weight_scale=True,
        moe_use_core_numerics=True,
        embed_scale=math.sqrt(256),
        embed_norm=True,
        use_peri_ln=True,
        rms_norm_eps=1e-6,
        max_position_embeddings=2048,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("enforce_eager", "enable_prefix_caching", "use_breakable_cg"),
    [
        pytest.param(True, False, None, id="eager"),
        pytest.param(False, False, "1", id="breakable_cg_no_apc"),
        pytest.param(False, True, "1", id="breakable_cg_apc"),
        pytest.param(False, True, "0", id="torch_compile_cg_apc"),
    ],
)
def test_olmo3moe_kda_hybrid_end_to_end_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enforce_eager: bool,
    enable_prefix_caching: bool,
    use_breakable_cg: str | None,
):
    """Verify vLLM matches reference on OLMo 3.5 hybrid KDA + LatentMoE layout."""
    if use_breakable_cg is not None:
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", use_breakable_cg)

    _run_synthetic_e2e_parity(
        _tiny_kda_hybrid_config(),
        tmp_path / "olmo3moe_kda_tiny",
        enforce_eager=enforce_eager,
        enable_prefix_caching=enable_prefix_caching,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_olmo3moe_kda_multi_seq_chunked_prefill_parity(tmp_path: Path):
    """Two prompts under a 32-token budget: varlen multi-sequence prefill
    (host-built chunk indices) and mixed decode + chunked-prefill steps."""
    long_prompt = [(i * 37 + 11) % 251 + 1 for i in range(70)]
    _run_synthetic_e2e_parity(
        _tiny_kda_hybrid_config(),
        tmp_path / "olmo3moe_kda_multi",
        enforce_eager=False,
        enable_prefix_caching=False,
        prompts=[_DEFAULT_PROMPT, long_prompt],
        max_num_batched_tokens=32,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_olmo3moe_online_fp8_smoke(tmp_path: Path):
    """Online FP8 takes the split Q/K/V + unquantized beta_proj KDA path."""
    _run_synthetic_e2e_parity(
        _tiny_kda_hybrid_config(),
        tmp_path / "olmo3moe_kda_fp8",
        enforce_eager=True,
        enable_prefix_caching=False,
        quantization="fp8_per_tensor",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_prefill_conv_matches_per_stream():
    """One causal_conv1d_fn launch over packed rectangular [Q | K | V] channels
    is bit-identical to three per-stream launches, including conv state."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

    torch.manual_seed(0)
    device = torch.device("cuda")
    key, value, width = 128, 256, 4
    splits = [key, key, value]
    dim = sum(splits)
    seqlens = [5, 13, 67]
    num_tokens = sum(seqlens)
    # Row-strided input, like a slice of a merged projection output.
    proj = torch.randn(num_tokens, dim + 8, device=device, dtype=torch.bfloat16)
    x = proj[:, :dim]
    weight = torch.randn(dim, width, device=device, dtype=torch.float32) * 0.3
    query_start_loc = torch.tensor(
        [0, 5, 18, num_tokens], device=device, dtype=torch.int32
    )
    # Cache line 0 is NULL_BLOCK_ID (skipped by the kernel), so use lines >= 1.
    cache_indices = torch.tensor([2, 1, 3], device=device, dtype=torch.int32)
    has_initial_state = torch.tensor([True, False, True], device=device)
    state0 = torch.randn(4, width - 1, dim, device=device, dtype=torch.bfloat16)
    # Kernels take (cache, dim, width - 1) views of the (cache, width - 1, dim)
    # cache layout.
    packed_state = state0.clone()
    split_state = state0.clone()

    packed = causal_conv1d_fn(
        x.transpose(0, 1),
        weight,
        None,
        conv_states=packed_state.transpose(-1, -2),
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation="silu",
    ).transpose(0, 1)

    outs = []
    for x_part, w_part, s_part in zip(
        x.split(splits, dim=-1),
        weight.split(splits, dim=0),
        split_state.transpose(-1, -2).split(splits, dim=-2),
    ):
        outs.append(
            causal_conv1d_fn(
                x_part.transpose(0, 1),
                w_part,
                None,
                conv_states=s_part,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                has_initial_state=has_initial_state,
                activation="silu",
            ).transpose(0, 1)
        )
    assert torch.equal(packed, torch.cat(outs, dim=-1))
    assert torch.equal(packed_state, split_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_olmo3moe_rope_sliding_sigmoid_variant_parity(tmp_path: Path):
    """Verify optional RoPE, sliding window, headwise gate, post-LN, and sigmoid MoE."""
    cfg = Olmo3MoeConfig(
        vocab_size=256,
        hidden_size=256,
        attention_hidden_size=256,
        head_dim=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        use_rope=True,
        rope_theta=10000.0,
        use_head_qk_norm=True,
        qk_norm_per_head_gains=False,
        scalable_softmax=False,
        attention_gate_type="headwise",
        attention_gate_full_precision=True,
        dense_mlp_intermediate_size=512,
        dense_layers_indices=[0],
        shared_expert_intermediate_size=None,
        moe_intermediate_size=256,
        latent_moe_dim=128,
        latent_moe_up_proj_input_norm=True,
        n_routed_experts=8,
        num_experts_per_tok=2,
        gating_function="sigmoid",
        normalize_expert_weights=1.0,
        restore_weight_scale=False,
        embed_scale=1.0,
        embed_norm=False,
        use_peri_ln=False,
        rms_norm_eps=1e-5,
        max_position_embeddings=2048,
    )
    _run_synthetic_e2e_parity(
        cfg,
        tmp_path / "olmo3moe_rope_tiny",
        enforce_eager=True,
        enable_prefix_caching=False,
    )
