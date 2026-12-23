"""DWPose: whole-body keypoints of every person, drawn as the skeleton video that Vanast follows.

Adapted from DWPose (https://github.com/IDEA-Research/DWPose). Copyright 2023 IDEA. Apache License 2.0.
Changed by the Vanast authors.
"""
import colorsys
import math
import os

import cv2
import numpy as np
import onnxruntime

LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
FINGERS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
           (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
FINGER_COLORS = [[255 * c for c in colorsys.hsv_to_rgb(i / len(FINGERS), 1, 1)] for i in range(len(FINGERS))]

# Keypoint indices, with the neck inserted at 17: body in OpenPose order, then face and hands.
OPENPOSE_FROM_COCO = [0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
FACE, LEFT_HAND, RIGHT_HAND = slice(24, 92), slice(92, 113), slice(113, 134)

MIN_SCORE = 0.3


def non_maximum_suppression(boxes, scores, max_overlap=0.45):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        width = np.maximum(0, np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]) + 1)
        height = np.maximum(0, np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]) + 1)
        overlap = width * height
        order = rest[overlap / (areas[best] + areas[rest] - overlap) <= max_overlap]
    return boxes[keep]


class DWPose:
    def __init__(self, detector, estimator):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(8, os.cpu_count())  # by default it counts all cores of a shared server, which is slow
        self.detector = onnxruntime.InferenceSession(detector, options, providers=["CPUExecutionProvider"])
        self.estimator = onnxruntime.InferenceSession(estimator, options, providers=["CPUExecutionProvider"])

    def detect_people(self, image, size=640):
        """Boxes [N, 4] as x1, y1, x2, y2 from YOLOX."""
        height, width = image.shape[:2]
        ratio = min(size / height, size / width)
        height, width = int(height * ratio), int(width * ratio)
        padded = np.full((size, size, 3), 114, np.uint8)
        padded[:height, :width] = cv2.resize(image, (width, height))
        output = self.detector.run(None, {"images": padded.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]

        cells = [np.stack(np.meshgrid(np.arange(size // s), np.arange(size // s)), axis=2).reshape(-1, 2) for s in (8, 16, 32)]
        strides = np.concatenate([np.full((len(cell), 1), s) for cell, s in zip(cells, (8, 16, 32))])
        center = ((output[:, :2] + np.concatenate(cells)) * strides).astype(np.float32)
        extent = (np.exp(output[:, 2:4]) * strides).astype(np.float32)
        boxes = np.concatenate([center - extent / 2, center + extent / 2], axis=1) / np.float32(ratio)

        scores = output[:, 4] * output[:, 5]  # objectness times the person class
        confident = scores > MIN_SCORE
        return non_maximum_suppression(boxes[confident], scores[confident]).astype(np.float64)

    def estimate_pose(self, image, box, size=(288, 384)):
        """Keypoints [133, 2] in pixels and scores [133] of the person in the box, from RTMPose."""
        size = np.array(size)
        center = (box[:2] + box[2:]) * 0.5
        width, height = (box[2:] - box[:2]) * 1.25
        aspect = size[0] / size[1]
        extent = np.array([width, width / aspect] if width > height * aspect else [height * aspect, height])

        def corners(center, width):
            """The center, the point half a width above it, and the point half a width to the left of that one."""
            center, top = np.array([center, center - [0, width / 2]], np.float32)
            return np.array([center, top, top - [center[1] - top[1], 0]], np.float32)

        warp = cv2.getAffineTransform(corners(center, extent[0]), corners(size * 0.5, size[0]))
        crop = cv2.warpAffine(image, warp, size.tolist())
        crop = (crop - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        x, y = self.estimator.run(None, {"input": crop.transpose(2, 0, 1)[None].astype(np.float32)})

        points = np.stack([x[0].argmax(axis=1), y[0].argmax(axis=1)], axis=1) / 2  # two bins per pixel
        return points / size * extent + center - extent / 2, np.minimum(x[0].max(axis=1), y[0].max(axis=1))

    def __call__(self, image):
        """Draw the skeletons of a BGR frame on a black RGB canvas."""
        height, width = image.shape[:2]
        boxes = self.detect_people(image)
        if len(boxes) == 0:
            boxes = np.array([[0, 0, width, height]], np.float64)

        bodies, people = [], []
        for box in boxes:
            points, scores = self.estimate_pose(image, box)
            visible = scores > MIN_SCORE
            points = np.insert(points, 17, points[[5, 6]].mean(axis=0), axis=0)  # the neck, between the shoulders
            visible = np.insert(visible, 17, visible[5] and visible[6])
            points = points / (width, height) * (width, height)  # DWPose does this too, and the rounding turns some limbs
            bodies.append((points[OPENPOSE_FROM_COCO], visible[OPENPOSE_FROM_COCO]))
            people.append(np.where(visible[:, None], points, -1).astype(int))

        canvas = draw_bodies(np.zeros_like(image), bodies)
        for hand in (LEFT_HAND, RIGHT_HAND):
            for points in people:
                draw_hand(canvas, points[hand])
        for points in people:
            for point in points[FACE]:
                draw_point(canvas, point, 3, (255, 255, 255))
        return canvas


def draw_bodies(canvas, bodies):
    for (a, b), color in zip(LIMBS, COLORS):
        for points, visible in bodies:
            if visible[a] and visible[b]:
                (x1, y1), (x2, y2) = points[a], points[b]
                length = ((y1 - y2) ** 2 + (x1 - x2) ** 2) ** 0.5
                angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
                middle = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                cv2.fillConvexPoly(canvas, cv2.ellipse2Poly(middle, (int(length / 2), 4), int(angle), 0, 360, 1), color)
    canvas = (canvas * 0.6).astype(np.uint8)
    for i, color in enumerate(COLORS):
        for points, visible in bodies:
            if visible[i]:
                cv2.circle(canvas, points[i].astype(int).tolist(), 4, color, thickness=-1)
    return canvas


def draw_hand(canvas, points):
    for (a, b), color in zip(FINGERS, FINGER_COLORS):
        if (points[[a, b]] > 0).all():
            cv2.line(canvas, points[a].tolist(), points[b].tolist(), color, thickness=2)
    for point in points:
        draw_point(canvas, point, 4, (0, 0, 255))


def draw_point(canvas, point, radius, color):
    if (point > 0).all():
        cv2.circle(canvas, point.tolist(), radius, color, thickness=-1)
