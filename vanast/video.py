"""Images and videos in the sizes Vanast was trained with."""
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm import tqdm

WIDTH, HEIGHT = 432, 768
FPS, MAX_FRAMES = 16, 81
POSE_WIDTH, POSE_HEIGHT = 1080, 1920


def open_video(path):
    """Return the video, its frame rate, and the step that keeps at least 16 frames per second."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"Cannot read the video {path}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    return video, fps, max(1, int(fps // FPS))


def center_crop(frame):
    """Cut the frame to 9:16 and resize it for the pose detector."""
    height, width = frame.shape[:2]
    aspect = POSE_WIDTH / POSE_HEIGHT
    if width / height > aspect:
        crop_width, crop_height = int(height * aspect), height
    else:
        crop_width, crop_height = width, int(width / aspect)
    x, y = (width - crop_width) // 2, (height - crop_height) // 2
    return cv2.resize(frame[y:y + crop_height, x:x + crop_width], (POSE_WIDTH, POSE_HEIGHT))


def write_pose_video(source, output, dwpose):
    """Draw the skeletons of the source video, up to the frame that Vanast reads last."""
    video, fps, step = open_video(source)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (POSE_WIDTH, POSE_HEIGHT))
    for _ in tqdm(range(MAX_FRAMES * step), desc="Pose"):
        found, frame = video.read()
        if not found:
            break
        writer.write(cv2.cvtColor(dwpose(center_crop(frame)), cv2.COLOR_RGB2BGR))
    writer.release()


def to_tensor(images):
    """Images [T, H, W, 3] in 0..255 to [3, T, H, W] in -1..1."""
    return torch.from_numpy(np.stack(images)).permute(3, 0, 1, 2) / 255 * 2 - 1


def read_pose_video(path):
    """Read 4n + 1 frames, the lengths the VAE can encode."""
    video, _, step = open_video(path)
    frames = []
    while len(frames) < MAX_FRAMES:
        found, frame = video.read()
        if not found:
            break
        frames.append(cv2.cvtColor(cv2.resize(frame, (WIDTH, HEIGHT)), cv2.COLOR_BGR2RGB))
        for _ in range(step - 1):
            video.grab()
    if not frames:
        raise ValueError(f"No frames in the video {path}")
    return to_tensor(frames[:(len(frames) - 1) // 4 * 4 + 1])


def read_image(path):
    """Fit the image into the frame and pad it with white."""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if image.width / image.height > WIDTH / HEIGHT:
        size = WIDTH, int(WIDTH / (image.width / image.height))
    else:
        size = int(HEIGHT * (image.width / image.height)), HEIGHT
    frame = Image.new("RGB", (WIDTH, HEIGHT), "white")
    frame.paste(image.resize(size), ((WIDTH - size[0]) // 2, (HEIGHT - size[1]) // 2))
    return to_tensor([frame])
