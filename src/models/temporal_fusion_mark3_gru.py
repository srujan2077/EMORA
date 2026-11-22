"""GRU read-head variant of ``TemporalFusionMark3`` (Mark 4 ablation arm).

This is the ``gru_2x256_mlp2`` arm: the frozen Mark 3 front-end (projections,
modality gate, fusion projection + norm, position and gap embeddings) is reused
unchanged by subclassing ``TemporalFusionMark3``; only the temporal read head
differs — a 2-layer **unidirectional** GRU, hidden 256, with one 4x per-step
MLP (256 -> 1024 -> 256) per layer, read out at the final valid position.

Per ``docs/mark4/gru_vs_transformer_ablation.md`` this variant lives in its own
module: ``src/models/temporal_fusion_mark3.py`` and the two
``scripts/*mark3_step3*.py`` are **not modified**. The capacity mismatch
(+16.5%) is reported, not controlled; ``params`` is measured as
``sum(p.numel())`` of ``temporal_encoder`` (the read head), exactly as the plan
specifies.

The parameter counts below are *measured* on the instantiated module in this
environment; if they diverge from the plan's table (GRU alone 789,504; one MLP
525,568; GRU + 2 MLPs 1,840,640) the divergence is a doc correction, not a
silent adjustment of the architecture.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.temporal_fusion_mark3 import TemporalFusionMark3


class GRUReadHead(nn.Module):
    """2-layer unidirectional GRU + two 4x per-step MLPs (one per layer)."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru1 = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.mlp1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.gru2 = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, fused: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # fused: [B, T, H]; lengths: [B]. Returns [B, T, H].
        batch_size, sequence_length, _ = fused.shape
        lengths = lengths.to(device=fused.device, dtype=torch.long).clamp(min=1)

        # Pack so padding does not leak into the recurrent state.
        sorted_lengths, sort_idx = torch.sort(lengths, descending=True)
        sorted_fused = fused[sort_idx]
        packed = nn.utils.rnn.pack_padded_sequence(
            sorted_fused, sorted_lengths.cpu(), batch_first=True, enforce_sorted=True
        )

        out1, _ = self.gru1(packed)
        out1, _ = nn.utils.rnn.pad_packed_sequence(
            out1, batch_first=True, total_length=sequence_length
        )
        out1 = out1 + self.mlp1(out1)
        out1 = self.dropout(out1)

        out2, _ = self.gru2(
            nn.utils.rnn.pack_padded_sequence(
                out1, sorted_lengths.cpu(), batch_first=True, enforce_sorted=True
            )
        )
        out2, _ = nn.utils.rnn.pad_packed_sequence(
            out2, batch_first=True, total_length=sequence_length
        )
        out2 = out2 + self.mlp2(out2)
        out2 = self.dropout(out2)

        # Restore original batch order.
        unsort_idx = torch.argsort(sort_idx)
        return out2[unsort_idx]


class TemporalFusionMark3GRU(TemporalFusionMark3):
    """Mark 3 with the transformer read head replaced by the GRU read head."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Replace the transformer temporal encoder with the GRU read head.
        # `dropout` is not stored on the base; the plan fixes 0.15.
        self.temporal_encoder = GRUReadHead(
            hidden_dim=self.hidden_dim,
            dropout=0.15,
        )

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        video: torch.Tensor,
        lengths: torch.Tensor,
        segment_numbers: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Reproduce the frozen front-end verbatim, swapping only the read head.
        if text.ndim != 3 or audio.ndim != 3 or video.ndim != 3:
            raise ValueError("Modality inputs must have shape [B, T, D].")
        if text.shape != audio.shape or text.shape != video.shape:
            raise ValueError("Text, audio, and video shapes must match.")

        batch_size, sequence_length, input_dim = text.shape

        if input_dim != self.text_projection[0].in_features:
            raise ValueError(
                f"Expected input dimension "
                f"{self.text_projection[0].in_features}, got {input_dim}."
            )
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds maximum "
                f"{self.max_sequence_length}."
            )

        lengths = lengths.to(device=text.device, dtype=torch.long)
        if lengths.shape != (batch_size,):
            raise ValueError("lengths must have shape [B].")
        if torch.any(lengths < 1) or torch.any(lengths > sequence_length):
            raise ValueError("Every length must be between 1 and T.")

        positions = torch.arange(sequence_length, device=text.device)
        padding_mask = positions.unsqueeze(0) >= lengths.unsqueeze(1)

        text_features = self.text_projection(text)
        audio_features = self.audio_projection(audio)
        video_features = self.video_projection(video)

        concatenated = torch.cat(
            [text_features, audio_features, video_features], dim=-1
        )
        modality_weights = torch.softmax(
            self.modality_gate(concatenated), dim=-1
        )

        stacked = torch.stack(
            [text_features, audio_features, video_features], dim=2
        )
        gated_features = (stacked * modality_weights.unsqueeze(-1)).sum(dim=2)

        fused_features = self.fusion_projection(concatenated) + gated_features

        position_ids = positions.unsqueeze(0).expand(batch_size, -1)
        position_features = self.position_embedding(position_ids)

        if segment_numbers is None:
            gap_values = torch.zeros(
                batch_size, sequence_length, device=text.device, dtype=text.dtype
            )
        else:
            if segment_numbers.shape != (batch_size, sequence_length):
                raise ValueError("segment_numbers must have shape [B, T].")
            segment_numbers = segment_numbers.to(device=text.device)
            differences = (segment_numbers[:, 1:] - segment_numbers[:, :-1]).to(
                dtype=text.dtype
            )
            gaps = torch.log1p((differences - 1).clamp(min=0))
            gap_values = torch.zeros(
                batch_size, sequence_length, device=text.device, dtype=text.dtype
            )
            if sequence_length > 1:
                gap_values[:, 1:] = gaps
            gap_values = gap_values.masked_fill(padding_mask, 0.0)

        gap_features = self.gap_projection(gap_values.unsqueeze(-1))

        fused_features = self.fusion_norm(
            fused_features + position_features + gap_features
        )

        temporal_features = self.temporal_encoder(fused_features, lengths)

        final_indices = lengths - 1
        batch_indices = torch.arange(batch_size, device=text.device)
        target_features = temporal_features[batch_indices, final_indices]

        logits = self.classifier(target_features)
        return logits, modality_weights
