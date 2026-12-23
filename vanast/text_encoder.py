"""umT5-xxl text encoder of Wan2.1.

Adapted from Wan2.1 (https://github.com/Wan-Video/Wan2.1). Copyright 2024-2025 The Alibaba Wan Team Authors. Apache License 2.0.
Changed by the Vanast authors.
"""
import math

import torch
from tokenizers import Tokenizer
from torch import nn

DIM, FFN_DIM, HEADS, LAYERS = 4096, 10240, 64, 24
BUCKETS, MAX_DISTANCE = 32, 128
MAX_TOKENS = 512


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(DIM))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)


class RelativePosition(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(BUCKETS, HEADS)

    def forward(self, length):
        """Attention bias [1, heads, length, length]."""
        positions = torch.arange(length, device=self.embedding.weight.device)
        offset = positions[None] - positions[:, None]
        half, exact = BUCKETS // 2, BUCKETS // 4
        distance = offset.abs()
        far = exact + (torch.log(distance.float() / exact) / math.log(MAX_DISTANCE / exact) * (half - exact)).long()
        bucket = torch.where(distance < exact, distance, far.clamp(max=half - 1)) + (offset > 0) * half
        return self.embedding(bucket).permute(2, 0, 1)[None]


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(DIM, DIM, bias=False)
        self.k = nn.Linear(DIM, DIM, bias=False)
        self.v = nn.Linear(DIM, DIM, bias=False)
        self.o = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x, mask, bias):
        q, k, v = (layer(x).unflatten(2, (HEADS, -1)) for layer in (self.q, self.k, self.v))
        bias = bias.masked_fill(~mask, torch.finfo(x.dtype).min)
        weights = torch.einsum("binc,bjnc->bnij", q, k) + bias
        weights = weights.float().softmax(dim=-1).to(x.dtype)
        return self.o(torch.einsum("bnij,bjnc->binc", weights, v).flatten(2))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(DIM, FFN_DIM, bias=False), GELU())
        self.fc1 = nn.Linear(DIM, FFN_DIM, bias=False)
        self.fc2 = nn.Linear(FFN_DIM, DIM, bias=False)

    def forward(self, x):
        return self.fc2(self.fc1(x) * self.gate(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm()
        self.attn = Attention()
        self.norm2 = RMSNorm()
        self.ffn = FeedForward()
        self.pos_embedding = RelativePosition()

    def forward(self, x, mask):
        x = x + self.attn(self.norm1(x), mask, self.pos_embedding(x.shape[1]))
        return x + self.ffn(self.norm2(x))


class TextEncoder:
    """Keeps the 11 GB of weights on disk and loads one block at a time, so encoding needs under 1 GB of GPU memory."""

    def __init__(self, weights, tokenizer, device, dtype):
        self.weights = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(length=MAX_TOKENS)
        self.device, self.dtype = device, dtype

    def load(self, module, prefix):
        state = {name: self.weights[f"{prefix}.{name}"] for name in module.state_dict()}
        module.load_state_dict(state)

    def __call__(self, prompts):
        """Return one [tokens, 4096] embedding for each prompt."""
        tokens = self.tokenizer.encode_batch(prompts)
        masks = [torch.tensor(t.attention_mask, dtype=torch.bool, device=self.device) for t in tokens]
        embedding = self.weights["token_embedding.weight"]
        hidden = [embedding[t.ids][None].to(self.device, self.dtype) for t in tokens]

        with torch.device(self.device):
            block, norm = Block().to(self.dtype), RMSNorm().to(self.dtype)
        for i in range(LAYERS):
            self.load(block, f"blocks.{i}")
            hidden = [block(x, mask) for x, mask in zip(hidden, masks)]
        self.load(norm, "norm")
        return [norm(x)[0, mask] for x, mask in zip(hidden, masks)]
