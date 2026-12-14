"""C1 temporal RoPE: centered score increment on every legal attention pair."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    apply_rotary_pos_emb,
    repeat_kv,
    rotate_half,
)


@dataclass(frozen=True)
class TemporalMetadata:
    """Current-visible token classes and commit clock for one canvas batch."""

    response_mask: torch.Tensor
    revealed_mask: torch.Tensor
    commit_times: torch.Tensor
    current_step: torch.Tensor
    history_valid_mask: torch.Tensor
    token_ids: torch.Tensor

    @classmethod
    def from_mapping(cls, data: Mapping[str, torch.Tensor]) -> "TemporalMetadata":
        required = {
            "response_mask", "revealed_mask", "commit_times",
            "current_step", "history_valid_mask", "token_ids",
        }
        missing = required.difference(data)
        if missing:
            raise ValueError(f"missing temporal metadata: {sorted(missing)}")
        return cls(**{key: data[key] for key in required})

    def c1_positions(
        self, batch_size: int, sequence_length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact C1 P/H/M/D rotary coordinates, with generated PAD at 0."""
        fields = (self.response_mask, self.revealed_mask, self.commit_times,
                  self.history_valid_mask, self.token_ids)
        if any(tuple(x.shape) != (batch_size, sequence_length) for x in fields):
            raise ValueError("C1 temporal token metadata must have shape [batch, sequence]")
        step = self.current_step.to(device=device, dtype=torch.long).reshape(batch_size, -1)
        if step.shape[1] != 1:
            raise ValueError("current_step must be scalar per batch item")
        response = self.response_mask.to(device=device, dtype=torch.bool)
        revealed = self.revealed_mask.to(device=device, dtype=torch.bool)
        history = self.history_valid_mask.to(device=device, dtype=torch.bool)
        token_ids = self.token_ids.to(device=device, dtype=torch.long)
        commits = self.commit_times.to(device=device, dtype=torch.long)
        is_pad = token_ids.eq(151643)
        is_d = response & revealed & is_pad
        is_h = response & revealed & ~is_pad
        is_m = response & ~revealed
        is_p = ~response
        classes = is_p.to(torch.int8) + is_h.to(torch.int8) + is_m.to(torch.int8) + is_d.to(torch.int8)
        if not torch.all(classes == 1):
            raise ValueError("every C1 token must map to exactly one P/H/M/D class")
        if torch.any((is_d & history) | (is_h & ~history)):
            raise ValueError("PAD/history class disagrees with canonical history_valid_mask")
        if torch.any(commits[is_h] < 0) or torch.any(commits[is_h] > step.expand_as(commits)[is_h]):
            raise ValueError("C1 valid history commit times must be within current clock")
        times = torch.zeros((batch_size, sequence_length), device=device, dtype=torch.long)
        times = torch.where(is_h, commits, times)
        times = torch.where(is_m, step.expand_as(times), times)
        # D and P stay at zero. The original attention mask still excludes physical padding.
        return times, times



class TemporalQwen3Attention(Qwen3Attention):
    """Native spatial attention plus C1's centered temporal score increment."""

    def __init__(self, config, layer_idx: int, rotary_emb: nn.Module):
        super().__init__(config=config, layer_idx=layer_idx)
        # Avoid registering/casting the shared spatial rotary module twice.
        object.__setattr__(self, "_temporal_rotary_emb", rotary_emb)

    @staticmethod
    def _rotate(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return states * cos.unsqueeze(1) + rotate_half(states) * sin.unsqueeze(1)

    def forward(self, *args, temporal_metadata=None, lambda_time: float = 0.0, **kwargs):
        # Preserve the upstream implementation exactly for OFF and teacher.
        if temporal_metadata is None or float(lambda_time) == 0.0:
            return super().forward(*args, **kwargs)
        if self.config._attn_implementation != "eager":
            raise RuntimeError("C1 requires the audited eager attention backend")
        if kwargs.get("past_key_values") is not None:
            raise RuntimeError("C1 temporal cache is unsupported; use full-canvas forwards")

        hidden_states = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        position_embeddings = kwargs["position_embeddings"]
        attention_mask = kwargs.get("attention_mask")
        input_shape = hidden_states.shape[:-1]
        batch_size, sequence_length = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)

        q0 = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k0 = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        values = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        spatial_q, spatial_k = apply_rotary_pos_emb(q0, k0, *position_embeddings)
        repeated_spatial_k = repeat_kv(spatial_k, self.num_key_value_groups)
        repeated_k0 = repeat_kv(k0, self.num_key_value_groups)
        repeated_values = repeat_kv(values, self.num_key_value_groups)
        scores = torch.matmul(spatial_q, repeated_spatial_k.transpose(2, 3)) * self.scaling

        metadata = temporal_metadata if isinstance(temporal_metadata, TemporalMetadata) else TemporalMetadata.from_mapping(temporal_metadata)
        q_time, k_time = metadata.c1_positions(batch_size, sequence_length, hidden_states.device)
        q_cos, q_sin = self._temporal_rotary_emb(hidden_states, q_time)
        k_cos, k_sin = self._temporal_rotary_emb(hidden_states, k_time)
        temporal_q = self._rotate(q0, q_cos, q_sin)
        temporal_k = self._rotate(k0, k_cos, k_sin)
        temporal_score = torch.matmul(
            temporal_q,
            repeat_kv(temporal_k, self.num_key_value_groups).transpose(2, 3),
        ) * self.scaling
        content_score = torch.matmul(q0, repeated_k0.transpose(2, 3)) * self.scaling
        # Center against the same normalized, pre-spatial-RoPE Q/K content.
        # All legal edges receive this increment. Existing spatial masking is
        # applied unchanged below, so illegal/padded edges remain excluded.
        scores = scores + float(lambda_time) * (temporal_score - content_score)

        if attention_mask is not None:
            scores = scores + attention_mask[:, :, :, : repeated_spatial_k.shape[-2]]
        weights = nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(q0.dtype)
        weights = nn.functional.dropout(
            weights,
            p=0.0 if not self.training else self.attention_dropout,
            training=self.training,
        )
        output = torch.matmul(weights, repeated_values).transpose(1, 2).contiguous()
        return self.o_proj(output.reshape(*input_shape, -1)), weights


def install_temporal_rope_c1(model: nn.Module) -> nn.Module:
    """Install C1 in every decoder layer without introducing parameters."""
    backbone = model.model
    replacements = []
    for index, layer in enumerate(backbone.layers):
        original = layer.self_attn
        replacement = TemporalQwen3Attention(backbone.config, index, backbone.rotary_emb)
        replacement.load_state_dict(original.state_dict(), strict=True)
        replacement.to(device=next(original.parameters()).device, dtype=next(original.parameters()).dtype)
        replacement.train(original.training)
        replacements.append((layer, replacement))
    if len(replacements) != backbone.config.num_hidden_layers:
        raise RuntimeError("not every decoder layer received C1 temporal attention")
    for layer, replacement in replacements:
        layer.self_attn = replacement
    return model
