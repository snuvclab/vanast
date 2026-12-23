"""Wan2.1 video VAE: 8x smaller in space and 4x in time, with the first frame on its own.

Adapted from Wan2.1 (https://github.com/Wan-Video/Wan2.1). Copyright 2024-2025 The Alibaba Wan Team Authors. Apache License 2.0.
Changed by the Vanast authors.
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

LATENT_CHANNELS = 16
WIDTHS = (96, 192, 384, 384)
MEAN = (-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921)
STD = (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
       3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160)


class CausalConv3d(nn.Conv3d):
    """Convolution over the current and past frames. `past` holds the last frames of the previous chunk."""

    past = None

    def __init__(self, in_dim, out_dim, kernel_size):
        super().__init__(in_dim, out_dim, kernel_size)
        time, height, width = self.kernel_size
        self.history = time - 1
        self.border = (width // 2, width // 2, height // 2, height // 2)

    def forward(self, x):
        if self.history:
            if self.past is None:
                self.past = torch.zeros_like(x[:, :, :1]).repeat(1, 1, self.history, 1, 1)
            x = torch.cat([self.past, x], dim=2)
            self.past = x[:, :, -self.history:].clone()
        return super().forward(F.pad(x, self.border))


class RMSNorm(nn.Module):
    def __init__(self, dim, spatial_dims):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim, *[1] * spatial_dims))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.residual = nn.Sequential(
            RMSNorm(in_dim, 3), nn.SiLU(), CausalConv3d(in_dim, out_dim, 3),
            RMSNorm(out_dim, 3), nn.SiLU(), nn.Identity(), CausalConv3d(out_dim, out_dim, 3))
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        return self.residual(x) + self.shortcut(x)


class AttentionBlock(nn.Module):
    """Self-attention within each frame."""

    def __init__(self, dim):
        super().__init__()
        self.norm = RMSNorm(dim, 2)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        frames, height = x.shape[2], x.shape[3]
        y = self.to_qkv(self.norm(rearrange(x, "b c t h w -> (b t) c h w")))
        q, k, v = rearrange(y, "n c h w -> n 1 (h w) c").contiguous().chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q, k, v)
        y = self.proj(rearrange(y, "n 1 (h w) c -> n c h w", h=height))
        return x + rearrange(y, "(b t) c h w -> b c t h w", t=frames)


class Downsample(nn.Module):
    past = None

    def __init__(self, dim, temporal):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))
        self.time_conv = nn.Conv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1)) if temporal else None

    def forward(self, x):
        frames = x.shape[2]
        x = self.resample(rearrange(x, "b c t h w -> (b t) c h w"))
        x = rearrange(x, "(b t) c h w -> b c t h w", t=frames)
        if self.time_conv:
            past, self.past = self.past, x[:, :, -1:].clone()
            if past is not None:  # the first frame stays on its own
                x = self.time_conv(torch.cat([past, x], dim=2))
        return x


class Upsample(nn.Module):
    past = None

    def __init__(self, dim, temporal):
        super().__init__()
        self.resample = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest-exact"), nn.Conv2d(dim, dim // 2, 3, padding=1))
        self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1)) if temporal else None

    def forward(self, x):
        if self.time_conv:
            if self.past is None:  # the first frame stays on its own
                self.past = True
            else:
                x = rearrange(self.time_conv(x), "b (n c) t h w -> b c (t n) h w", n=2)
        frames = x.shape[2]
        x = self.resample(rearrange(x, "b c t h w -> (b t) c h w"))
        return rearrange(x, "(b t) c h w -> b c t h w", t=frames)


def middle(dim):
    return nn.Sequential(ResidualBlock(dim, dim), AttentionBlock(dim), ResidualBlock(dim, dim))


def head(dim, out_dim):
    return nn.Sequential(RMSNorm(dim, 3), nn.SiLU(), CausalConv3d(dim, out_dim, 3))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = CausalConv3d(3, WIDTHS[0], 3)
        layers, in_dim = [], WIDTHS[0]
        for i, dim in enumerate(WIDTHS):
            layers += [ResidualBlock(in_dim, dim), ResidualBlock(dim, dim)]
            if i < 3:
                layers.append(Downsample(dim, temporal=i > 0))
            in_dim = dim
        self.downsamples = nn.Sequential(*layers)
        self.middle = middle(dim)
        self.head = head(dim, LATENT_CHANNELS * 2)

    def forward(self, x):
        return self.head(self.middle(self.downsamples(self.conv1(x))))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = WIDTHS[-1]
        self.conv1 = CausalConv3d(LATENT_CHANNELS, in_dim, 3)
        self.middle = middle(in_dim)
        layers = []
        for i, dim in enumerate(reversed(WIDTHS)):
            layers += [ResidualBlock(in_dim, dim), ResidualBlock(dim, dim), ResidualBlock(dim, dim)]
            if i < 3:
                layers.append(Upsample(dim, temporal=i < 2))
                in_dim = dim // 2
        self.upsamples = nn.Sequential(*layers)
        self.head = head(dim, 3)

    def forward(self, x):
        return self.head(self.upsamples(self.middle(self.conv1(x))))


class VideoVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.conv1 = CausalConv3d(LATENT_CHANNELS * 2, LATENT_CHANNELS * 2, 1)
        self.conv2 = CausalConv3d(LATENT_CHANNELS, LATENT_CHANNELS, 1)
        self.decoder = Decoder()

    def statistics(self, like):
        shape = (1, LATENT_CHANNELS, 1, 1, 1)
        mean, std = torch.tensor(MEAN).view(shape), torch.tensor(STD).view(shape)
        return mean.to(like), (1 / std).to(like)

    def run(self, network, chunks):
        """Run the network on consecutive chunks of a video. The causal layers remember the frames in between."""
        for module in network.modules():
            if hasattr(module, "past"):
                module.past = None
        return torch.cat([network(chunk) for chunk in chunks], dim=2)

    def encode(self, video):
        """[3, 4n + 1, H, W] in -1..1 to [16, n + 1, H / 8, W / 8]."""
        chunks = [1] + [4] * (video.shape[1] // 4)
        latents = self.run(self.encoder, video[None].split(chunks, dim=2))
        latents = self.conv1(latents).chunk(2, dim=1)[0]
        mean, inverse_std = self.statistics(latents)
        return ((latents - mean) * inverse_std)[0]

    def decode(self, latents):
        """[16, n + 1, H / 8, W / 8] to [3, 4n + 1, H, W] in -1..1."""
        mean, inverse_std = self.statistics(latents)
        latents = self.conv2(latents[None] / inverse_std + mean)
        return self.run(self.decoder, latents.split(1, dim=2)).clamp(-1, 1)[0]
