"""Compact Temporal Fusion Transformer (Lim et al., 2021) in plain PyTorch.

Kept from the paper: variable selection, gated residual networks, static context, LSTM
encoder/decoder, interpretable (shared-value) attention, quantile outputs.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GRN(nn.Module):
    def __init__(self, d_in, d, d_out=None, ctx=0, drop=0.1):
        super().__init__()
        d_out = d_out or d
        self.a, self.b = nn.Linear(d_in, d), nn.Linear(d, 2 * d_out)
        self.c = nn.Linear(ctx, d, bias=False) if ctx else None
        self.skip = nn.Identity() if d_in == d_out else nn.Linear(d_in, d_out)
        self.norm, self.drop = nn.LayerNorm(d_out), nn.Dropout(drop)

    def forward(self, x, ctx=None):
        h = self.a(x)
        if self.c is not None:
            h = h + self.c(ctx)
        return self.norm(self.skip(x) + F.glu(self.drop(self.b(F.elu(h))), -1))


class VariableSelection(nn.Module):
    def __init__(self, n, d, drop):
        super().__init__()
        self.w, self.bias = nn.Parameter(torch.randn(n, d) * 0.1), nn.Parameter(torch.randn(n, d) * 0.1)
        self.score, self.out = GRN(n, d, n, ctx=d, drop=drop), GRN(d, d, drop=drop)

    def forward(self, x, ctx):
        weight = self.score(x, ctx).softmax(-1)
        return self.out(F.elu((weight * x) @ self.w + weight @ self.bias)), weight


class TFT(nn.Module):
    def __init__(self, n_enc, n_dec, n_static, n_out, d=32, heads=4, drop=0.1, n_q=3):
        super().__init__()
        self.cfg = dict(n_enc=n_enc, n_dec=n_dec, n_static=n_static, n_out=n_out, d=d, heads=heads, drop=drop, n_q=n_q)
        self.static = GRN(n_static, d, drop=drop)
        self.enc_vsn, self.dec_vsn = VariableSelection(n_enc, d, drop), VariableSelection(n_dec, d, drop)
        self.h0, self.c0 = nn.Linear(d, d), nn.Linear(d, d)
        self.encoder, self.decoder = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
        self.gate1, self.norm1 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, ctx=d, drop=drop)
        self.heads, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, self.dk), nn.Linear(self.dk, d)
        self.gate2, self.norm2 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.ff = GRN(d, d, drop=drop)
        self.head = nn.Linear(d, n_out * n_q)
        self.n_out, self.n_q = n_out, n_q

    def forward(self, enc, dec, static, explain=False):
        s = self.static(static)
        ctx = s[:, None]
        e, w_enc = self.enc_vsn(enc, ctx)
        f, w_dec = self.dec_vsn(dec, ctx)
        he, state = self.encoder(e, (self.h0(s)[None], self.c0(s)[None]))
        hd, _ = self.decoder(f, state)
        x = self.norm1(torch.cat([e, f], 1) + F.glu(self.gate1(torch.cat([he, hd], 1)), -1))
        x = self.enrich(x, ctx)
        n_dec, B, T = dec.shape[1], *x.shape[:2]
        query = x[:, -n_dec:]
        q = self.q(query).view(B, n_dec, self.heads, self.dk).transpose(1, 2)
        k = self.k(x).view(B, T, self.heads, self.dk).transpose(1, 2)
        v = self.v(x)[:, None].expand(-1, self.heads, -1, -1)
        causal = torch.ones(n_dec, T, dtype=torch.bool).tril(T - n_dec)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=causal).mean(1)
        h = self.ff(self.norm2(query + F.glu(self.gate2(self.o(att)), -1)))
        # Median plus non-negative offsets: quantiles can never cross.
        raw = self.head(h).view(B, n_dec, self.n_out, self.n_q)
        mid = raw[..., 1]
        out = torch.stack([mid - F.softplus(raw[..., 0]), mid, mid + F.softplus(raw[..., 2])], -1)
        return (out, w_enc.mean((0, 1)), w_dec.mean((0, 1))) if explain else out


def pinball(pred, target, quantiles=(0.1, 0.5, 0.9)):
    q = torch.as_tensor(quantiles, dtype=pred.dtype)
    err = target[..., None] - pred
    return torch.maximum(q * err, (q - 1) * err).mean()
