"""Gradio demo of Vanast, for a local GPU or a Hugging Face Space."""
import tempfile
from pathlib import Path

import spaces  # before torch, so that a Space can manage its GPU
import gradio as gr
import imageio

from vanast.pipeline import Vanast, load_dwpose
from vanast.video import FPS, read_pose_video, write_pose_video

vanast = Vanast()
dwpose = load_dwpose()


def gpu_seconds(person, garments, pose_video, prompt, seed, steps):
    """Time to reserve on a Space with half an RTX PRO 6000, fitted to runs with 65 and 81 frames."""
    latent_frames = (read_pose_video(pose_video).shape[1] - 1) // 4 + 2 + len(garments)
    return int(60 + 0.0825 * latent_frames ** 1.43 * steps)


@spaces.GPU(duration=gpu_seconds)
def generate(person, garments, pose_video, prompt, seed, steps):
    return vanast(person, garments, pose_video, prompt, seed=seed, steps=steps)


def run(person, garments, motion, prompt, seed, steps, consent):
    if not (person and garments and motion and prompt):
        raise gr.Error("Add a person, at least one garment, a motion video and a prompt.")
    if not consent:
        raise gr.Error("Confirm that you may use the photo and the video.")
    with tempfile.TemporaryDirectory() as folder:
        pose_video = Path(folder, "pose.mp4")
        write_pose_video(motion, pose_video, dwpose)
        frames = generate(person, [path for path, _ in garments], pose_video, prompt, int(seed), int(steps))
        result = Path(folder, "result.mp4")
        imageio.mimsave(result, frames, fps=FPS)
        yield result  # Gradio copies the file, then the folder is deleted


with gr.Blocks(title="Vanast", delete_cache=(600, 600)) as demo:  # delete uploads and results after 10 minutes
    gr.Markdown("# Vanast: Virtual Try-On with Human Image Animation\n"
                "[Paper](https://arxiv.org/abs/2604.04934) · [Project page](https://hyunsoocha.github.io/vanast/) · "
                "[Code](https://github.com/snuvclab/vanast)\n\n"
                "The result follows the first 81 frames of the motion video, at 432x768 and 16 fps.\n\n"
                "On Hugging Face, log in first. One video can use most of the 5 minutes of GPU time that a free account has each day.\n\n"
                "For academic, non-commercial use only. Use only images of people who agreed, and say that the result is AI-generated.")
    with gr.Row():
        person = gr.Image(label="Person", type="filepath")
        garments = gr.Gallery(label="Garments", type="filepath", file_types=["image"], interactive=True)
        motion = gr.Video(label="Motion", sources=["upload"])
        result = gr.Video(label="Result (AI-generated)")
    prompt = gr.Textbox(label="Prompt", lines=3, placeholder="A woman stands against a plain white background. She has long, "
                        "wavy blonde hair and wears a black sweatshirt ...")
    with gr.Row():
        seed = gr.Number(label="Seed", value=42, precision=0)
        steps = gr.Slider(label="Steps", minimum=10, maximum=50, value=30, step=1)
    consent = gr.Checkbox(label="The person in the photo and the video is me, or agreed to this use.")
    gr.Button("Generate", variant="primary").click(run, [person, garments, motion, prompt, seed, steps, consent], result)

if __name__ == "__main__":
    demo.launch()
