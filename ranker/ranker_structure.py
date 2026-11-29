import torch
from torch import nn


class ListwiseRanker(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_heads=4, num_layers=1, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(input_size, hidden_size)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                hidden_size, num_heads, hidden_size * 4, dropout, activation="gelu", batch_first=True
            )
            for _ in range(num_layers)
        )
        self.relevance = nn.Linear(hidden_size, 1)

    def forward(self, features, candidate_mask=None):
        """Score [B, N+1, D] features. True in candidate_mask denotes a real trajectory."""
        x = self.projection(features)
        padding_mask = None
        if candidate_mask is not None:
            context = torch.ones_like(candidate_mask[:, :1])
            padding_mask = ~torch.cat((context, candidate_mask), dim=1)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=padding_mask)
        return self.relevance(x[:, 1:]).squeeze(-1)


class PointwiseRanker(nn.Module):
    def __init__(self, input_size, hidden_size=128, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(input_size, hidden_size)
        self.relevance = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, features, candidate_mask=None):
        x = self.projection(features)
        candidates = x[:, 1:]
        context = x[:, :1].expand_as(candidates)
        return self.relevance(torch.cat((context, candidates), dim=-1)).squeeze(-1)
