"""Vanast transformer: Wan2.1 1.3B with a Dual Module, one context branch for the person and pose and one for the garments.

Adapted from VideoX-Fun (https://github.com/aigc-apps/VideoX-Fun), Wan2.1 (https://github.com/Wan-Video/Wan2.1)
and VACE (https://github.com/ali-vilab/VACE). Copyright Alibaba, Inc. and its affiliates. Apache License 2.0.
Changed by the Vanast authors.
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

DIM, FFN_DIM, HEADS, LAYERS = 1536, 8960, 12, 30
TEXT_DIM, TEXT_LENGTH, TIME_DIM = 4096, 512, 256
LATENT_CHANNELS, CONTEXT_CHANNELS = 16, 96
PATCH = (1, 2, 2)


def timestep_embedding(t):
    half = TIME_DIM // 2
    angles = torch.outer(t.cpu().double(), torch.pow(10000, -torch.arange(half, dtype=torch.float64) / half))
    return torch.cat([angles.cos(), angles.sin()], dim=1).float().to(t.device)


def rotary_embedding(frames, height, width, device):
    """Unit complex numbers [frames * height * width, 1, head_dim / 2] that encode the position of each token."""
    head_dim = DIM // HEADS
    side = 2 * (head_dim // 6)

    def axis(length, dim):
        angles = torch.outer(torch.arange(length), 1 / torch.pow(10000, torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        return torch.polar(torch.ones_like(angles), angles)

    grid = (frames, height, width, -1)
    freqs = torch.cat([
        axis(frames, head_dim - 2 * side)[:, None, None].expand(grid),
        axis(height, side)[None, :, None].expand(grid),
        axis(width, side)[None, None].expand(grid),
    ], dim=-1).reshape(frames * height * width, 1, -1)
    if device.type == "mps":  # no float64 on Apple GPUs
        freqs = freqs.to(torch.complex64)
    return freqs.to(device)


def rotate(x, freqs):
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * freqs).flatten(-2).to(x.dtype)


def attention(q, k, v):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return x * scale.to(x.dtype) * self.weight


class LayerNorm(nn.LayerNorm):
    """Layer normalization in float32, whatever the dtype of the input and weights."""

    def __init__(self, dim, elementwise_affine=False):
        super().__init__(dim, eps=1e-6, elementwise_affine=elementwise_affine)

    def forward(self, x):
        weight, bias = (self.weight.float(), self.bias.float()) if self.elementwise_affine else (None, None)
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(DIM, DIM)
        self.k = nn.Linear(DIM, DIM)
        self.v = nn.Linear(DIM, DIM)
        self.o = nn.Linear(DIM, DIM)
        self.norm_q = RMSNorm(DIM)
        self.norm_k = RMSNorm(DIM)

    def forward(self, x, context=None, freqs=None):
        context = x if context is None else context
        q = self.norm_q(self.q(x)).unflatten(2, (HEADS, -1))
        k = self.norm_k(self.k(context)).unflatten(2, (HEADS, -1))
        v = self.v(context).unflatten(2, (HEADS, -1))
        if freqs is not None:
            q, k = rotate(q, freqs), rotate(k, freqs)
        return self.o(attention(q, k, v).flatten(2))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = LayerNorm(DIM)
        self.self_attn = Attention()
        self.norm3 = LayerNorm(DIM, elementwise_affine=True)
        self.cross_attn = Attention()
        self.norm2 = LayerNorm(DIM)
        self.ffn = nn.Sequential(nn.Linear(DIM, FFN_DIM), nn.GELU(approximate="tanh"), nn.Linear(FFN_DIM, DIM))
        self.modulation = nn.Parameter(torch.zeros(1, 6, DIM))

    def forward(self, x, time, text, freqs):
        shift1, scale1, gate1, shift2, scale2, gate2 = (self.modulation + time).chunk(6, dim=1)
        y = self.norm1(x) * (1 + scale1) + shift1
        x = x + self.self_attn(y.to(x.dtype), freqs=freqs) * gate1
        x = x + self.cross_attn(self.norm3(x).to(x.dtype), context=text)
        y = self.norm2(x) * (1 + scale2) + shift2
        return x + self.ffn(y.to(x.dtype)) * gate2


class ContextBlock(Block):
    """Block of a context branch. It also returns the hint added to the main branch."""

    def __init__(self, first):
        super().__init__()
        if first:
            self.before_proj = nn.Linear(DIM, DIM)
        self.after_proj = nn.Linear(DIM, DIM)

    def forward(self, x, time, text, freqs):
        x = super().forward(x, time, text, freqs)
        return x, self.after_proj(x)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = LayerNorm(DIM)
        self.head = nn.Linear(DIM, LATENT_CHANNELS * PATCH[1] * PATCH[2])
        self.modulation = nn.Parameter(torch.zeros(1, 2, DIM))

    def forward(self, x, time):
        shift, scale = (self.modulation + time[:, None]).chunk(2, dim=1)
        return self.head((self.norm(x) * (1 + scale) + shift).to(x.dtype))


class VanastTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv3d(LATENT_CHANNELS, DIM, PATCH, PATCH)
        self.text_embedding = nn.Sequential(nn.Linear(TEXT_DIM, DIM), nn.GELU(approximate="tanh"), nn.Linear(DIM, DIM))
        self.time_embedding = nn.Sequential(nn.Linear(TIME_DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(DIM, DIM * 6))
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.head = Head()

        # Dual Module: every second block of the main branch gets a hint from both context branches.
        self.vace_patch_embedding_human_pose = nn.Conv3d(CONTEXT_CHANNELS, DIM, PATCH, PATCH)
        self.vace_patch_embedding_garments = nn.Conv3d(CONTEXT_CHANNELS, DIM, PATCH, PATCH)
        self.vace_blocks_human_pose = nn.ModuleList(ContextBlock(first=i == 0) for i in range(LAYERS // 2))
        self.vace_blocks_garments = nn.ModuleList(ContextBlock(first=i == 0) for i in range(LAYERS // 2))

    def forward(self, latents, t, texts, person_context, garment_contexts, alpha=0.0):
        """Predict the flow of one video for each text.

        latents:           [16, F, H, W]
        t:                 timestep in 0..1000
        texts:             list of [L, 4096] text embeddings
        person_context:    [96, F, H, W], the person and the pose video
        garment_contexts:  one [96, F, H, W] with all garments, or two to blend them as (1 - alpha) * first + alpha * second
        """
        batch = len(texts)
        text = self.text_embedding(torch.stack([F.pad(text, (0, 0, 0, TEXT_LENGTH - len(text))) for text in texts]))
        embedding = self.time_embedding(timestep_embedding(t.expand(batch)))
        time = self.time_projection(embedding).unflatten(1, (6, DIM)).to(latents.dtype)

        def embed(layer, video):
            return layer(video[None]).flatten(2).transpose(1, 2).repeat(batch, 1, 1)

        frames, height, width = (size // patch for size, patch in zip(latents.shape[1:], PATCH))
        condition = (time, text, rotary_embedding(frames, height, width, latents.device))
        x = embed(self.patch_embedding, latents)
        person = self.vace_blocks_human_pose[0].before_proj(embed(self.vace_patch_embedding_human_pose, person_context)) + x
        garments = [self.vace_blocks_garments[0].before_proj(embed(self.vace_patch_embedding_garments, context)) + x
                    for context in garment_contexts]

        for i, block in enumerate(self.blocks):
            x = block(x, *condition)
            if i % 2 == 0:
                person, person_hint = self.vace_blocks_human_pose[i // 2](person, *condition)
                garments, hints = zip(*(self.vace_blocks_garments[i // 2](garment, *condition) for garment in garments))
                garment_hint = hints[0] if len(hints) == 1 else hints[0] * (1 - alpha) + hints[1] * alpha
                x = x + (person_hint * 0.5 + garment_hint * 0.5)

        x = self.head(x, embedding.to(latents.dtype))
        return rearrange(x, "b (f h w) (p q c) -> b c f (h p) (w q)", f=frames, h=height, w=width, p=PATCH[1], q=PATCH[2])
