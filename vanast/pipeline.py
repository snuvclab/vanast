"""Generate a video of a person who wears the given garments and follows a pose video.

Adapted from VideoX-Fun (https://github.com/aigc-apps/VideoX-Fun). Copyright Alibaba, Inc. and its affiliates. Apache License 2.0.
Changed by the Vanast authors.
"""
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tqdm import tqdm

from .dwpose import DWPose
from .text_encoder import TextEncoder
from .transformer import VanastTransformer
from .vae import VideoVAE
from .video import read_image, read_pose_video

NEGATIVE_PROMPT = "Twisted body, limb deformities, text captions, comic, static, ugly, error, messy code."
DTYPE = torch.bfloat16

VANAST = ("HyunsooCha/Vanast", "ca8ab59d16cae9d672f5601bccde770679d80153")
WAN = ("Wan-AI/Wan2.1-VACE-1.3B", "574e6a744642ce3bee319afc31496b88bde8aac4")
DWPOSE = ("yzd-v/DWPose", "1a7144101628d69ee7a3768d1ee3a094070dc388")


def download(source, filename):
    repository, revision = source
    return hf_hub_download(repository, filename, revision=revision)


def load_dwpose():
    return DWPose(download(DWPOSE, "yolox_l.onnx"), download(DWPOSE, "dw-ll_ucoco_384.onnx"))


def flow_sigmas(steps, shift=5.0):
    """Noise levels from 1 to 0. As in the paper's experiments, the shift also applies to the last level before 0."""
    def warp(sigma):
        return shift * sigma / (1 + (shift - 1) * sigma)

    last = float(warp(np.float32(0.001)))
    return torch.tensor(np.append(warp(np.linspace(1, last, steps)), 0), dtype=torch.float32)


class Vanast:
    def __init__(self, transformer=None, device=None):
        """transformer: local file with the Vanast weights. By default they come from the Hugging Face Hub."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.text_encoder = TextEncoder(download(WAN, "models_t5_umt5-xxl-enc-bf16.pth"),
                                        download(WAN, "google/umt5-xxl/tokenizer.json"), self.device, DTYPE)
        vae_weights = torch.load(download(WAN, "Wan2.1_VAE.pth"), map_location="cpu", weights_only=True)
        self.vae = self.load(VideoVAE, vae_weights).to(self.device)
        self.transformer = self.load(VanastTransformer,
                                     load_file(transformer or download(VANAST, "diffusion_pytorch_model.safetensors")))
        self.transformer.time_embedding.float()  # the time embedding runs in float32
        self.transformer.time_projection.float()

    def load(self, model_class, weights):
        with torch.device("meta"):
            model = model_class()
        model.load_state_dict(weights, assign=True)
        return model.to(DTYPE).eval()

    def context(self, references, video, empty_video):
        """Context of one branch [96, F, H, W]: latents of the part to keep, latents to follow, and a mask of the video frames."""
        references = torch.cat(references, dim=1)
        latents = torch.cat([
            torch.cat([references, empty_video], dim=1),
            torch.cat([torch.zeros_like(references), video], dim=1),
        ])
        mask = torch.ones_like(latents[:1]).repeat(64, 1, 1, 1)
        mask[:, :references.shape[1]] = 0
        return torch.cat([latents, mask])

    @torch.no_grad()
    def __call__(self, person, garments, pose_video, prompt, negative_prompt=NEGATIVE_PROMPT,
                 steps=50, guidance=5.0, seed=42, blend=None):
        """Return the frames [T, H, W, 3] as uint8.

        person, garments:  image files
        pose_video:        video made by `write_pose_video`
        blend:             with two garments, wear a mix of them: 0 is the first, 1 is the second
        """
        def encode(video):
            return self.vae.encode(video.to(self.device, DTYPE))

        pose = read_pose_video(pose_video)
        texts = self.text_encoder([negative_prompt, prompt])
        person, *garments = (encode(read_image(path)) for path in [person, *garments])
        empty = encode(torch.zeros_like(pose[:, :1]))
        empty_video = encode(torch.zeros_like(pose))

        outfits = [garments] if blend is None else [[garment] for garment in garments]
        references = 1 + len(outfits[0])
        person_context = self.context([person] + [empty] * len(outfits[0]), encode(pose), empty_video)
        garment_contexts = [self.context([empty, *outfit], empty_video, empty_video) for outfit in outfits]

        generator = torch.Generator(self.device).manual_seed(seed)
        latents = torch.randn((16, *person_context.shape[1:]), generator=generator, device=self.device, dtype=DTYPE)
        sigmas = flow_sigmas(steps).to(self.device)
        self.transformer.to(self.device)  # it leaves the GPU again before decoding, which also needs much memory
        for i in tqdm(range(steps), desc="Video"):
            negative, positive = self.transformer(latents, sigmas[i] * 1000, texts, person_context, garment_contexts, blend)
            flow = negative + guidance * (positive - negative)
            latents = (latents.float() + (sigmas[i + 1] - sigmas[i]) * flow).to(DTYPE)
        self.transformer.to("cpu")

        video = self.vae.decode(latents[:, references:])
        video = (video / 2 + 0.5).clamp(0, 1).float() * 255
        return video.permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)
