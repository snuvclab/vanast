"""Dress a person in the given garments and animate them with the motion of a video.

    python inference.py --person person.jpg --garment shirt.jpg --motion dance.mp4 --prompt "A woman in a black shirt ..."
"""
import argparse
from pathlib import Path

import imageio

from vanast.pipeline import NEGATIVE_PROMPT, Vanast, load_dwpose
from vanast.video import FPS, write_pose_video


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--person", required=True, help="image of the person")
    parser.add_argument("--garment", required=True, nargs="+", help="one image for each garment")
    motion = parser.add_mutually_exclusive_group(required=True)
    motion.add_argument("--motion", help="video with the motion; its skeletons are saved as <output>-pose.mp4")
    motion.add_argument("--pose", help="skeleton video from an earlier run")
    parser.add_argument("--prompt", required=True, help="description of the person, the garments and the scene")
    parser.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
    parser.add_argument("--output", type=Path, default=Path("outputs/result.mp4"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--blend", type=float, help="mix two garments: 0 is the first, 1 is the second")
    parser.add_argument("--transformer", help="local file with the Vanast weights, instead of the download")
    args = parser.parse_args()
    if args.blend is not None and len(args.garment) != 2:
        parser.error("--blend needs two garments")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.motion:
        args.pose = args.output.with_name(f"{args.output.stem}-pose.mp4")
        write_pose_video(args.motion, args.pose, load_dwpose())

    frames = Vanast(args.transformer)(args.person, args.garment, args.pose, args.prompt, args.negative_prompt,
                                      steps=args.steps, guidance=args.guidance, seed=args.seed, blend=args.blend)
    imageio.mimsave(args.output, frames, fps=FPS)
    print(args.output)


if __name__ == "__main__":
    main()
