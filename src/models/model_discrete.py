import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class DiscreteDiT(nn.Module):
    def __init__(self, vocab_size=33, hidden_size=512, depth=12, num_heads=8, max_len=128, dropout=0.1):
        super().__init__()

        self.token_emb = nn.Embedding(vocab_size, hidden_size)

        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, hidden_size))

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            ) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        self.head.weight.data.zero_()
        self.head.bias.data.zero_()

    def forward(self, x, t, mask=None):
        x = self.token_emb(x)

        seq_len = x.shape[1]
        x = x + self.pos_embed[:, :seq_len, :]

        t_emb = self.time_mlp(t).unsqueeze(1)

        for block in self.blocks:
            x = x + t_emb
            x = block(x, src_key_padding_mask=mask)

        x = self.norm(x)
        logits = self.head(x)
        return logits