"""LSTM architectures used for melody generation and harmonization."""

from __future__ import annotations

import torch
from torch import nn


class MelodyLSTM(nn.Module):
    """Two-layer autoregressive language model for soprano tokens."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 256,
        layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocabulary_size)

    def forward(self, tokens: torch.Tensor, state=None):
        embedded = self.dropout(self.embedding(tokens))
        hidden, state = self.lstm(embedded, state)
        return self.output(self.dropout(hidden)), state


class HarmonizationLSTM(nn.Module):
    """Bidirectional soprano encoder with separate SATB output heads."""

    def __init__(
        self,
        vocabulary_size: int,
        pitch_embedding_dim: int = 64,
        position_embedding_dim: int = 16,
        hidden_dim: int = 256,
        layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.pitch_embedding = nn.Embedding(
            vocabulary_size, pitch_embedding_dim, padding_idx=0
        )
        self.position_embedding = nn.Embedding(8, position_embedding_dim)
        self.lstm = nn.LSTM(
            pitch_embedding_dim + position_embedding_dim,
            hidden_dim,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.alto_head = nn.Linear(hidden_dim * 2, vocabulary_size)
        self.tenor_head = nn.Linear(hidden_dim * 2, vocabulary_size)
        self.bass_head = nn.Linear(hidden_dim * 2, vocabulary_size)

    def forward(self, soprano: torch.Tensor, position: torch.Tensor):
        features = torch.cat(
            (self.pitch_embedding(soprano), self.position_embedding(position)), dim=-1
        )
        hidden, _ = self.lstm(self.dropout(features))
        hidden = self.dropout(hidden)
        return (
            self.alto_head(hidden),
            self.tenor_head(hidden),
            self.bass_head(hidden),
        )

