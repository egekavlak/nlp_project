"""Four encoders sharing the same two-head multi-task output.

Every model's forward(ids, lengths) returns
    (spoiler_logit [B], rating_logits [B, 10], attention [B, T] or None)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


class Heads(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.spoiler = nn.Linear(hidden, 1)
        self.rating = nn.Linear(hidden, 10)

    def forward(self, h):
        h = self.shared(h)
        return self.spoiler(h).squeeze(-1), self.rating(h)


class Base(nn.Module):
    def __init__(self, emb_matrix: torch.Tensor, freeze_emb: bool = False):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(emb_matrix.clone(), freeze=freeze_emb, padding_idx=0)
        self.emb_dim = emb_matrix.size(1)
        self.drop = nn.Dropout(0.3)


class MLPModel(Base):
    """Model 1: mean-pooled word vectors -> feed-forward."""

    def __init__(self, emb_matrix, **kw):
        super().__init__(emb_matrix, **kw)
        self.heads = Heads(self.emb_dim)

    def forward(self, ids, lengths):
        mask = ids != 0
        h = masked_mean(self.drop(self.emb(ids)), mask)
        s, r = self.heads(h)
        return s, r, None


class BiLSTMModel(Base):
    """Model 2: BiLSTM, final hidden states of both directions."""

    def __init__(self, emb_matrix, hidden: int = 128, **kw):
        super().__init__(emb_matrix, **kw)
        self.lstm = nn.LSTM(self.emb_dim, hidden, batch_first=True, bidirectional=True)
        self.heads = Heads(2 * hidden)

    def forward(self, ids, lengths):
        x = self.drop(self.emb(ids))
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        s, r = self.heads(self.drop(h))
        return s, r, None


class BiLSTMAttnModel(Base):
    """Model 3: BiLSTM + learned attention pooling over all states."""

    def __init__(self, emb_matrix, hidden: int = 128, **kw):
        super().__init__(emb_matrix, **kw)
        self.lstm = nn.LSTM(self.emb_dim, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(2 * hidden, 128), nn.Tanh(), nn.Linear(128, 1, bias=False))
        self.heads = Heads(2 * hidden)

    def forward(self, ids, lengths):
        mask = ids != 0
        x = self.drop(self.emb(ids))
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        scores = self.attn(out).squeeze(-1).masked_fill(~mask, float("-inf"))
        alpha = F.softmax(scores, dim=-1)  # [B, T]
        h = (alpha.unsqueeze(-1) * out).sum(1)
        s, r = self.heads(self.drop(h))
        return s, r, alpha


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)  # [B, h, T, T]
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(ctx), attn


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        a, attn = self.attn(x, mask)
        x = self.n1(x + self.drop(a))
        x = self.n2(x + self.drop(self.ff(x)))
        return x, attn


class TransformerModel(Base):
    """Model 4: Transformer encoder implemented from scratch."""

    def __init__(self, emb_matrix, d_model: int = 128, n_heads: int = 4, n_layers: int = 2,
                 d_ff: int = 256, max_len: int = 512, dropout: float = 0.1, **kw):
        super().__init__(emb_matrix, **kw)
        self.proj = nn.Linear(self.emb_dim, d_model) if self.emb_dim != d_model else nn.Identity()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.heads = Heads(d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, ids, lengths):
        mask = ids != 0
        x = self.proj(self.emb(ids)) * self.scale + self.pe[: ids.size(1)]
        x = self.drop(x)
        attn = None
        for layer in self.layers:
            x, attn = layer(x, mask)
        h = masked_mean(x, mask)
        s, r = self.heads(self.drop(h))
        # last layer: heads-averaged, how much attention each token receives
        received = attn.mean(1).mean(1) if attn is not None else None  # [B, T]
        return s, r, received


MODELS = {"mlp": MLPModel, "bilstm": BiLSTMModel, "bilstm_attn": BiLSTMAttnModel, "transformer": TransformerModel}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
