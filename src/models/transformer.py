import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        T = x.size(1)
        return x + self.pe[:, :T, :]

def generate_causal_mask(T: int, device):
    mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
    return mask

class BallTransformer(nn.Module):
    def __init__(self, latent_dim, d_model=128, nhead=4, ff=512, num_layers=4):
        super().__init__()
        self.in_proj    = nn.Linear(latent_dim, d_model)
        self.ctx2start  = nn.Linear(latent_dim+2, d_model)
        encoder_layer   = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                     dim_feedforward=ff, batch_first=True)
        self.encoder    = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_enc    = PositionalEncoding(d_model)
        self.head       = nn.Sequential(
            nn.Linear(d_model, ff),
            nn.ReLU(),
            nn.Linear(ff, latent_dim)
        )

    def forward(self, context, traj):
        start_tok = self.ctx2start(context).unsqueeze(1)
        hist = self.in_proj(traj)
        x = torch.cat([start_tok, hist], dim=1)
        x = self.pos_enc(x)

        T = x.size(1)
        causal_mask = generate_causal_mask(T, x.device)
        enc_out = self.encoder(x, mask=causal_mask)
        preds = self.head(enc_out)
        return preds