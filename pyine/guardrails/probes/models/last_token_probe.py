"""Last-token probe."""

from __future__ import annotations

import torch

from pyine.guardrails.probes.base import BaseProbe, ProbeConfig  # noqa: TID252 -- avoids circular import via __init__


class LastTokenProbe(BaseProbe):
    """Extracts the hidden state at the last non-padding position and applies a linear head."""

    def __init__(self, config: ProbeConfig) -> None:
        super().__init__(config)
        self.head = torch.nn.Linear(self.hidden_dim, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # find the rightmost non-padding position per sample (padding-side agnostic)
        seq_len = hidden_states.size(1)
        positions = torch.arange(seq_len, device=hidden_states.device)  # (seq_len,)
        valid_mask = attention_mask > 0  # (batch, seq_len)
        masked_positions = positions.unsqueeze(0).expand_as(valid_mask).masked_fill(~valid_mask, -1)
        last_positions, _ = masked_positions.max(dim=1)  # (batch,)
        last_positions = last_positions.clamp(min=0)
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        pooled = hidden_states[batch_idx, last_positions, :]  # (batch, hidden_dim)
        return self.head(pooled)  # (batch, 1)
