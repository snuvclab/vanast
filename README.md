<div align="center">

# Vanast: Virtual Try-On with Human Image Animation via Synthetic Triplet Supervision

<a href="https://arxiv.org/abs/2604.04934"><img src='https://img.shields.io/badge/arXiv-2604.04934-b31b1b.svg?style=for-the-badge' alt='arXiv'></a>
<a href="https://arxiv.org/pdf/2604.04934.pdf"><img src='https://img.shields.io/badge/Paper-PDF-green?style=for-the-badge' alt='Paper PDF'></a>
<a href="https://hyunsoocha.github.io/vanast/"><img src='https://img.shields.io/badge/Project-Page-blue?style=for-the-badge' alt='Project Page'></a>
<a href="https://huggingface.co/HyunsooCha/Vanast"><img src='https://img.shields.io/badge/Hugging%20Face-Model-yellow?style=for-the-badge' alt='Model'></a>
<a href="https://huggingface.co/spaces/HyunsooCha/Vanast"><img src='https://img.shields.io/badge/Hugging%20Face-Demo-yellow?style=for-the-badge' alt='Demo'></a>

### CVPR 2026 Highlight

[Hyunsoo Cha](https://hyunsoocha.github.io/) &nbsp;&nbsp; [Wonjung Woo](https://wonjungwoo.github.io/) &nbsp;&nbsp; [Byungjun Kim](https://bjkim95.github.io/) &nbsp;&nbsp; [Hanbyul Joo](https://jhugestar.github.io/)

Seoul National University

<br>

[https://hyunsoocha.github.io/vanast/static/images/teaser/teaser.m4v](https://github.com/user-attachments/assets/7a8954cf-dc4d-45f4-afdc-3bdf2e1996de)

</div>

---

Vanast takes a photo of a person, photos of garments and a video with a motion.
It generates a video of that person wearing the garments and following the motion.
It is released for academic, non-commercial use only ([license](#license)).

## News

- **[2026.12]** The inference code, the [weights](https://huggingface.co/HyunsooCha/Vanast) and a [demo](https://huggingface.co/spaces/HyunsooCha/Vanast) are released.
- **[2026.04]** Paper accepted to **CVPR 2026** as a **Highlight**!
- **[2026.04]** [arXiv preprint](https://arxiv.org/abs/2604.04934) and [project page](https://hyunsoocha.github.io/vanast/) are released.

## Install

You need an NVIDIA GPU with 16 GB of memory and driver 570 or newer, on Linux or Windows, and 30 GB of free disk space.
The installer brings its own Python and PyTorch. It needs no conda, CUDA toolkit or administrator rights, and writes only to this folder and the download cache.

```bash
git clone https://github.com/snuvclab/vanast.git
cd vanast
./install.sh
```

On Windows, run `powershell -ExecutionPolicy Bypass -File install.ps1` instead of `./install.sh`, and use `.venv\Scripts\python` in the commands below.
The installer is tested on Windows, the generation only on Linux. Windows 11 with Smart App Control turned on blocks PyTorch (`WinError 4551`), so Vanast does not run there.

The first run downloads the model files from the Hugging Face Hub.

## Run

```bash
.venv/bin/python inference.py \
    --person examples/woman/person.jpg \
    --garment examples/woman/garment-1.jpg examples/woman/garment-2.jpg \
    --motion examples/woman/motion.mp4 \
    --prompt "$(cat examples/woman/prompt.txt)" \
    --output outputs/result.mp4
```

The people, garments and motions in `examples/` are AI-generated, with [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) and [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B).

| Input | Notes |
|---|---|
| `--person` | Photo of the person with a visible face |
| `--garment` | One photo for each garment, up to 6 |
| `--motion` | Video of one person. It is cropped to 9:16 around the center, and the first 81 frames are used. |
| `--prompt` | Description of the person, the garments and the background |

The result has 432x768 pixels and 16 frames per second.
The skeletons drawn from the motion video are saved next to it as `result-pose.mp4`. Use them again with `--pose` instead of `--motion`.
All options: `.venv/bin/python inference.py --help`.

**Garment interpolation.** With two garments, `--blend 0.5` generates a garment halfway between them. `0` is the first garment and `1` is the second.

**Web demo.** `.venv/bin/python app.py` opens the same model in the browser.

## Reproducibility

The defaults are the settings of our experiments: 432x768, up to 81 frames, 16 fps, 50 steps, guidance scale 5.0.
On the same GPU and with the same attention implementation, this code gives the same video as our research code, pixel for pixel.
The same seed gives a different video on another GPU model.
A video of 65 frames takes about 3 minutes on an RTX PRO 6000.

## Code

| File | Contents |
|---|---|
| `vanast/pipeline.py` | From the input files to the video frames |
| `vanast/transformer.py` | Video transformer with the Dual Module |
| `vanast/text_encoder.py`, `vanast/vae.py` | umT5 text encoder and video VAE of Wan2.1 |
| `vanast/dwpose.py` | Whole-body pose estimation and skeleton drawing |
| `vanast/video.py` | Image and video files |

## TODO

- [x] Release project page
- [x] Release arXiv paper
- [x] Release inference code
- [x] Release pretrained weights
- [x] Release Gradio demo

## Abstract

We present **Vanast**, a unified framework that generates garment-transferred human animation videos directly from a single human image, garment images, and a pose guidance video. Conventional two-stage pipelines treat image-based virtual try-on and pose-driven animation as separate processes, which often results in identity drift, garment distortion, and front-back inconsistency. Our model addresses these issues by performing the entire process in a single unified step to achieve coherent synthesis. To enable this setting, we construct large-scale triplet supervision. Our data generation pipeline includes generating identity-preserving human images in alternative outfits that differ from garment catalog images, capturing full upper and lower garment triplets to overcome the single-garment-posed video pair limitation, and assembling diverse in-the-wild triplets without requiring garment catalog images. We further introduce a **Dual Module** architecture for video diffusion transformers to stabilize training, preserve pretrained generative quality, and improve garment accuracy, pose adherence, and identity preservation while supporting zero-shot garment interpolation. Together, these contributions allow Vanast to produce high-fidelity, identity-consistent animation across a wide range of garment types.

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{cha2026vanast,
  title     = {Vanast: Virtual Try-On with Human Image Animation via Synthetic Triplet Supervision},
  author    = {Cha, Hyunsoo and Woo, Wonjung and Kim, Byungjun and Joo, Hanbyul},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Acknowledgements

This work was conducted at [SNU VCLab](https://jhugestar.github.io/).
The code builds on [Wan2.1](https://github.com/Wan-Video/Wan2.1), [VACE](https://github.com/ali-vilab/VACE), [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) and [DWPose](https://github.com/IDEA-Research/DWPose).

## License

Vanast is for academic, non-commercial use only, under the [Academic Research License 1.0](LICENSE).

- Commercial use is not allowed. This includes products, services, paid work and internal use by a company.
- Do not alter or animate an image of a real person without the consent of that person.
- State that a result is generated by AI when you share it.

Some files are adapted from projects under the [Apache License 2.0](LICENSE-APACHE). [NOTICE](NOTICE) lists them.
