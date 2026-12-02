"""TikTok-style hand tracking visual effects using MediaPipe Tasks + OpenCV.

Run:
    python main.py
    python main.py --orientation landscape

Keyboard:
    0 = automatic gesture mode
    1 = rain / blue energy
    2 = floating hearts
    3 = cyberpunk lasers
    4 = sparkles
    5 = clean camera (landmarks only)
    M = mirror camera
    O = toggle portrait / landscape
    F = fullscreen
    Q / ESC = quit
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import random
import sys
import threading
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# MediaPipe's 21-point hand topology.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

GESTURE_TO_EFFECT = {
    "THUMBS UP": "sparkles",
    "THUMBS DOWN": "rain",
    "HEART": "love",
    "ROCK": "cyber",
    "POINTING": "sparkles",
}
EFFECT_NAMES = {
    "idle": "CAMERA / HAND TRACKING",
    "rain": "EXTREME THUNDERSTORM",
    "love": "FLYING LOVE STREAM",
    "cyber": "CYBERPUNK LASER CLUB",
    "sparkles": "GOLDEN SPARKLES",
}


def ensure_model() -> None:
    """Download the official MediaPipe Hand Landmarker model if needed."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return
    print("[INFO] Mengunduh model Hand Landmarker (sekitar 8 MB)...")
    temp_path = MODEL_PATH.with_suffix(".download")
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "Mozilla/5.0 hand-tracking-demo"},
        )
        with urllib.request.urlopen(request, timeout=60) as response, open(temp_path, "wb") as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
        if temp_path.stat().st_size < 1_000_000:
            raise RuntimeError("File model yang terunduh terlalu kecil.")
        temp_path.replace(MODEL_PATH)
        print("[INFO] Model berhasil disimpan:", MODEL_PATH.name)
    except Exception as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            "Gagal mengunduh model MediaPipe. Periksa koneksi internet, lalu jalankan lagi."
        ) from exc


def build_landmarker(model_path: Path, confidence: float):
    base = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence,
        min_tracking_confidence=0.55,
    )
    return vision.HandLandmarker.create_from_options(options)


def prepare_frame(frame: np.ndarray, orientation: str) -> np.ndarray:
    """Crop to a TikTok portrait canvas or resize to a landscape canvas."""
    h, w = frame.shape[:2]
    if orientation == "portrait":
        target_ratio = 9.0 / 16.0
        current_ratio = w / h
        if current_ratio > target_ratio:
            crop_w = int(h * target_ratio)
            x1 = max(0, (w - crop_w) // 2)
            frame = frame[:, x1:x1 + crop_w]
        elif current_ratio < target_ratio:
            crop_h = int(w / target_ratio)
            y1 = max(0, (h - crop_h) // 2)
            frame = frame[y1:y1 + crop_h, :]
        return cv2.resize(frame, (540, 960), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)


def lm_to_pixels(hand_landmarks, width: int, height: int) -> list[tuple[int, int]]:
    return [
        (int(max(0, min(1, lm.x)) * width), int(max(0, min(1, lm.y)) * height))
        for lm in hand_landmarks
    ]


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_points01(hand_landmarks) -> list[tuple[float, float]]:
    return [(float(lm.x), float(lm.y)) for lm in hand_landmarks]


def finger_extended(p: list[tuple[float, float]], tip: int, pip: int) -> bool:
    # For the upright, palm-facing camera poses used in the reference clips.
    return p[tip][1] < p[pip][1] - 0.018


def classify_one_hand(p: list[tuple[float, float]]) -> str:
    index = finger_extended(p, 8, 6)
    middle = finger_extended(p, 12, 10)
    ring = finger_extended(p, 16, 14)
    pinky = finger_extended(p, 20, 18)
    thumb_up = p[4][1] < p[3][1] - 0.025 and p[4][1] < p[2][1]
    thumb_down = (
        p[4][1] > p[3][1] + 0.025
        and p[4][1] > p[2][1] + 0.015
        and p[4][1] > max(p[8][1], p[12][1], p[16][1], p[20][1]) - 0.01
    )

    if thumb_up and not any((index, middle, ring, pinky)):
        return "THUMBS UP"
    if thumb_down and not any((index, middle, ring, pinky)):
        return "THUMBS DOWN"
    if index and pinky and not middle and not ring:
        return "ROCK"
    if index and not middle and not ring and not pinky:
        return "POINTING"
    if index and middle and ring and pinky:
        return "OPEN PALM"
    return "UNKNOWN"


def detect_gesture(landmark_sets: list[list[tuple[float, float]]]) -> Optional[str]:
    if not landmark_sets:
        return None

    # A two-hand heart is detected by the two index tips and two thumb tips
    # approaching one another, with the index tips above the thumb tips.
    if len(landmark_sets) >= 2:
        a, b = landmark_sets[0], landmark_sets[1]
        index_gap = distance(a[8], b[8])
        thumb_gap = distance(a[4], b[4])
        index_mid_y = (a[8][1] + b[8][1]) / 2
        thumb_mid_y = (a[4][1] + b[4][1]) / 2
        if index_gap < 0.19 and thumb_gap < 0.22 and index_mid_y < thumb_mid_y + 0.06:
            return "HEART"

    labels = [classify_one_hand(p) for p in landmark_sets]
    if labels.count("THUMBS UP") >= 1:
        return "THUMBS UP"
    if labels.count("THUMBS DOWN") >= 1:
        return "THUMBS DOWN"
    if labels.count("ROCK") >= 1:
        return "ROCK"
    if labels.count("OPEN PALM") >= 1:
        return "OPEN PALM"
    if labels.count("POINTING") >= 1:
        return "POINTING"
    return None


def generate_lightning(
    x1: float, y1: float, x2: float, y2: float, displace: float = 42.0
) -> list[tuple[int, int]]:
    """Recursively generate jagged fractal points for a lightning bolt."""
    if displace < 4.0:
        return [(int(x2), int(y2))]
    mid_x = (x1 + x2) * 0.5 + random.uniform(-displace, displace)
    mid_y = (y1 + y2) * 0.5 + random.uniform(-displace * 0.5, displace * 0.5)
    return (
        generate_lightning(x1, y1, mid_x, mid_y, displace * 0.55)
        + generate_lightning(mid_x, mid_y, x2, y2, displace * 0.55)
    )


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    kind: str
    phase: float = 0.0
    color: tuple[int, int, int] = (255, 255, 255)


@dataclass
class Ring:
    x: float
    y: float
    radius: float
    max_radius: float
    life: float
    max_life: float
    color: tuple[int, int, int]


DISCO_COLORS = [
    (255, 60, 220),   # neon magenta
    (255, 220, 40),   # cyan
    (80, 255, 160),   # neon green
    (60, 180, 255),   # orange-gold
    (180, 70, 255),   # hot pink
    (255, 120, 60),   # electric blue
]


def smooth_neon_color(phase: float) -> tuple[int, int, int]:
    """Smooth continuous neon BGR gradient without discrete color jumps."""
    b = int(145 + 110 * math.sin(phase))
    g = int(125 + 115 * math.sin(phase + 2.094))
    r = int(145 + 110 * math.sin(phase + 4.188))
    return (max(20, min(255, b)), max(20, min(255, g)), max(20, min(255, r)))


def scale_color(col: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    f = max(0.0, min(1.0, factor))
    return (int(col[0] * f), int(col[1] * f), int(col[2] * f))


def apply_bloom(frame: np.ndarray, glow: np.ndarray, weight: float = 0.6, scale: float = 0.25, ksize: int = 15) -> None:
    """Fast downsampled Gaussian bloom blended additively onto frame."""
    h, w = frame.shape[:2]
    sw = max(16, int(w * scale))
    sh = max(16, int(h * scale))
    small = cv2.resize(glow, (sw, sh), interpolation=cv2.INTER_LINEAR)
    blurred = cv2.GaussianBlur(small, (ksize, ksize), 0)
    up = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(up, weight, frame, 1.0, 0, dst=frame)


class VisualEffects:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.particles: list[Particle] = []
        self.rings: list[Ring] = []
        self.last_spawn = 0.0
        self.next_lightning = time.monotonic() + random.uniform(1.8, 4.0)
        self.lightning_flash = 0.0
        self.lightning_pts: list[tuple[int, int]] = []
        self.lightning_branches: list[list[tuple[int, int]]] = []
        self.finger_trails: dict[int, deque[tuple[int, int]]] = {}
        self.eq_levels = [random.uniform(0.2, 0.9) for _ in range(28)]
        self.mode_weights: dict[str, float] = {m: 0.0 for m in ("rain", "love", "cyber", "sparkles")}
        self._glow = np.zeros((height, width, 3), dtype=np.uint8)
        self._core = np.zeros((height, width, 3), dtype=np.uint8)
        self._arc_pts: list[tuple[int, int]] = []
        self._arc_next = 0.0
        self.rain = [
            [random.uniform(0, width), random.uniform(0, height), random.uniform(18, 46), random.uniform(620, 1180)]
            for _ in range(max(140, width * height // 4500))
        ]
        # Precompute neon pink vignette border for love mode.
        border = np.zeros((height, width, 3), dtype=np.uint8)
        thickness = max(24, min(width, height) // 16)
        cv2.rectangle(border, (0, 0), (width - 1, height - 1), (185, 65, 255), thickness)
        small_b = cv2.resize(border, (max(32, width // 4), max(32, height // 4)), interpolation=cv2.INTER_LINEAR)
        small_b = cv2.GaussianBlur(small_b, (21, 21), 0)
        self._love_border = cv2.resize(small_b, (width, height), interpolation=cv2.INTER_LINEAR)

    def reset_size(self, width: int, height: int) -> None:
        self.__init__(width, height)

    def spawn(self, mode: str, anchors: list[tuple[int, int]], dt: float) -> None:
        now = time.monotonic()
        if not anchors:
            return
        if mode == "love" and now - self.last_spawn > 0.028:
            cx = sum(p[0] for p in anchors) / len(anchors)
            cy = sum(p[1] for p in anchors) / len(anchors)
            for _ in range(4):
                self.particles.append(Particle(
                    x=cx + random.uniform(-110, 110),
                    y=cy + random.uniform(-45, 55),
                    vx=random.uniform(-65, 65),
                    vy=random.uniform(-240, -90),
                    life=random.uniform(1.3, 2.3),
                    max_life=2.3,
                    size=random.uniform(11, 26),
                    kind="heart",
                    phase=random.random() * math.tau,
                    color=random.choice([(170, 65, 255), (120, 40, 255), (210, 120, 255)]),
                ))
            for _ in range(3):
                self.particles.append(Particle(
                    x=cx + random.uniform(-90, 90),
                    y=cy + random.uniform(-45, 45),
                    vx=random.uniform(-90, 90),
                    vy=random.uniform(-160, -30),
                    life=random.uniform(0.45, 0.95),
                    max_life=0.95,
                    size=random.uniform(3, 7),
                    kind="star",
                    phase=random.random() * math.tau,
                    color=(245, 195, 255),
                ))
            if random.random() < 0.35:
                self.rings.append(Ring(
                    x=cx, y=cy, radius=18.0, max_radius=130.0,
                    life=0.55, max_life=0.55, color=(200, 110, 255),
                ))
            self.last_spawn = now
        elif mode == "sparkles" and now - self.last_spawn > 0.025:
            for ax, ay in anchors:
                for _ in range(10):
                    angle = random.uniform(-math.pi * 1.15, math.pi * 0.15)
                    speed = random.uniform(90, 420)
                    col = random.choice([
                        (255, 255, 255),
                        (180, 245, 255),
                        (120, 220, 255),
                        (255, 240, 180),
                    ])
                    self.particles.append(Particle(
                        x=ax + random.uniform(-35, 35),
                        y=ay + random.uniform(-35, 35),
                        vx=math.cos(angle) * speed,
                        vy=math.sin(angle) * speed - random.uniform(30, 110),
                        life=random.uniform(0.55, 1.35),
                        max_life=1.35,
                        size=random.uniform(3, 9),
                        kind="star" if random.random() < 0.35 else "spark",
                        phase=random.random() * math.tau,
                        color=col,
                    ))
            self.last_spawn = now
        elif mode == "cyber" and now - self.last_spawn > 0.045:
            for ax, ay in anchors:
                for _ in range(3):
                    self.particles.append(Particle(
                        x=ax + random.uniform(-22, 22),
                        y=ay + random.uniform(-22, 22),
                        vx=random.uniform(-160, 160),
                        vy=random.uniform(-160, 160),
                        life=random.uniform(0.3, 0.65),
                        max_life=0.65,
                        size=random.uniform(2, 6),
                        kind="spark",
                        color=random.choice(DISCO_COLORS),
                    ))
            self.last_spawn = now

    @staticmethod
    def heart_polygon(cx: int, cy: int, size: float) -> np.ndarray:
        points = []
        for i in range(40):
            t = math.tau * i / 40
            x = 16 * math.sin(t) ** 3
            y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
            points.append([int(cx + x * size / 18), int(cy - y * size / 18)])
        return np.asarray(points, dtype=np.int32)

    @staticmethod
    def star_polygon(cx: int, cy: int, radius: float, rotation: float) -> np.ndarray:
        points = []
        for i in range(10):
            angle = rotation + i * math.pi / 5 - math.pi / 2
            r = radius if i % 2 == 0 else radius * 0.34
            points.append([int(cx + math.cos(angle) * r), int(cy + math.sin(angle) * r)])
        return np.asarray(points, dtype=np.int32)

    def update_particles(self, frame: np.ndarray, dt: float) -> None:
        glow = self._glow
        glow.fill(0)
        alive: list[Particle] = []
        now = time.monotonic()
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            if p.kind == "heart":
                p.vx += math.sin(now * 4.5 + p.phase) * 35 * dt
            elif p.kind == "spark":
                p.vy += 120 * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.985
            p.vy *= 0.992
            life_ratio = max(0.0, min(1.0, p.life / max(0.001, p.max_life)))
            # Smooth fade-in and fade-out envelope so particles never pop in/out.
            fade = min(1.0, life_ratio * 3.0) * min(1.0, (1.0 - life_ratio) * 6.0 + 0.25)
            x, y = int(p.x), int(p.y)
            if not (0 <= x < self.width and 0 <= y < self.height):
                continue
            if p.kind == "heart":
                scale = p.size * (0.72 + 0.28 * fade)
                poly = self.heart_polygon(x, y, scale)
                cv2.fillPoly(glow, [poly], scale_color(p.color, fade), lineType=cv2.LINE_AA)
                cv2.fillPoly(frame, [poly], scale_color((195, 110, 255), 0.35 + 0.65 * fade), lineType=cv2.LINE_AA)
                cv2.polylines(frame, [poly], True, scale_color((255, 225, 255), fade), 2, cv2.LINE_AA)
                spec_r = max(2, int(scale * 0.16))
                cv2.circle(frame, (x - int(scale * 0.24), y - int(scale * 0.22)), spec_r, scale_color((255, 250, 255), fade), -1, cv2.LINE_AA)
            elif p.kind == "star":
                poly = self.star_polygon(x, y, p.size * (0.55 + 0.45 * fade), p.phase + now * 2.6)
                cv2.fillPoly(glow, [poly], scale_color(p.color, fade), lineType=cv2.LINE_AA)
                cv2.fillPoly(frame, [poly], scale_color((255, 255, 255), fade), lineType=cv2.LINE_AA)
            else:
                r_glow = max(3, int(p.size * (1.2 + fade)))
                r_core = max(1, int(p.size * 0.55))
                cv2.circle(glow, (x, y), r_glow, scale_color(p.color, fade), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), r_core, scale_color((255, 255, 255), fade), -1, cv2.LINE_AA)
            alive.append(p)
        self.particles = alive[-850:]

        alive_rings: list[Ring] = []
        for r in self.rings:
            r.life -= dt
            if r.life <= 0:
                continue
            prog = 1.0 - r.life / max(0.001, r.max_life)
            fade = max(0.0, 1.0 - prog)
            rad = int(r.radius + (r.max_radius - r.radius) * prog)
            cv2.circle(glow, (int(r.x), int(r.y)), rad, scale_color(r.color, fade), 3, cv2.LINE_AA)
            cv2.circle(frame, (int(r.x), int(r.y)), rad, scale_color((255, 225, 255), fade), 1, cv2.LINE_AA)
            alive_rings.append(r)
        self.rings = alive_rings[-40:]

        if alive or alive_rings:
            apply_bloom(frame, glow, weight=0.60, scale=0.25, ksize=13)

    def draw_love_vignette(self, frame: np.ndarray, now: float) -> None:
        pulse = 0.75 + 0.25 * math.sin(now * 4.0)
        cv2.addWeighted(self._love_border, 0.58 * pulse, frame, 1.0, 0, dst=frame)

    def draw_rain(self, frame: np.ndarray, dt: float, now: float, intensity: float = 1.0) -> None:
        layer = self._glow
        layer.fill(0)
        for drop in self.rain:
            x, y, length, speed = drop
            cv2.line(layer, (int(x), int(y)), (int(x - 9), int(y + length)), (255, 210, 140), 2, cv2.LINE_AA)
            y += speed * dt
            x -= speed * dt * 0.14
            if y > self.height - random.uniform(10, 50) and random.random() < 0.08:
                self.rings.append(Ring(
                    x=x, y=self.height - random.uniform(12, 40),
                    radius=3.0, max_radius=22.0, life=0.25, max_life=0.25,
                    color=(255, 210, 130),
                ))
            if y > self.height + 40 or x < -20:
                x = random.uniform(0, self.width + 60)
                y = random.uniform(-self.height * 0.3, -20)
            drop[0], drop[1] = x, y

        if now >= self.next_lightning and intensity > 0.5:
            self.lightning_flash = 0.55
            self.next_lightning = now + random.uniform(1.8, 4.2)
            lx1 = random.randint(int(self.width * 0.15), int(self.width * 0.85))
            lx2 = lx1 + random.randint(-90, 90)
            ly2 = int(self.height * random.uniform(0.45, 0.72))
            self.lightning_pts = [(lx1, 0)] + generate_lightning(lx1, 0, lx2, ly2, displace=48.0)
            self.lightning_branches = []
            for _ in range(2):
                if len(self.lightning_pts) > 4:
                    bx1, by1 = random.choice(self.lightning_pts[1:-1])
                    bx2 = bx1 + random.randint(-110, 110)
                    by2 = by1 + random.randint(60, 160)
                    self.lightning_branches.append([(bx1, by1)] + generate_lightning(bx1, by1, bx2, by2, displace=24.0))

        if self.lightning_flash > 0:
            self.lightning_flash = max(0.0, self.lightning_flash - dt * 2.5)
            if len(self.lightning_pts) >= 2:
                arr = np.asarray(self.lightning_pts, dtype=np.int32)
                cv2.polylines(layer, [arr], False, (255, 220, 140), 7, cv2.LINE_AA)
                cv2.polylines(frame, [arr], False, scale_color((255, 255, 255), intensity), 2, cv2.LINE_AA)
            for branch in self.lightning_branches:
                if len(branch) >= 2:
                    barr = np.asarray(branch, dtype=np.int32)
                    cv2.polylines(layer, [barr], False, (255, 200, 120), 4, cv2.LINE_AA)
                    cv2.polylines(frame, [barr], False, scale_color((255, 250, 240), intensity), 1, cv2.LINE_AA)
            cv2.convertScaleAbs(frame, alpha=1.0, beta=int(self.lightning_flash * 75 * intensity), dst=frame)

        apply_bloom(frame, layer, weight=0.55 * intensity, scale=0.35, ksize=9)
        cv2.addWeighted(layer, 0.50 * intensity, frame, 1, 0, dst=frame)

    def draw_cyber(self, frame: np.ndarray, anchors: list[tuple[int, int]], now: float, intensity: float = 1.0) -> None:
        glow = self._glow
        core = self._core
        glow.fill(0)
        core.fill(0)
        pulse = 0.5 + 0.5 * math.sin(now * 6.0)

        # Disco ball at top-center
        ball_x, ball_y = self.width // 2, max(54, int(self.height * 0.11))
        ball_r = max(24, min(self.width, self.height) // 20)
        cv2.circle(glow, (ball_x, ball_y), ball_r + 12, (255, 160, 230), -1, cv2.LINE_AA)

        # Laser beams from disco ball with smooth continuous neon gradient
        for j in range(14):
            angle = now * 0.55 + j * math.tau / 14
            length = max(self.width, self.height) * 1.1
            ex = int(ball_x + math.cos(angle) * length)
            ey = int(ball_y + math.sin(angle) * length)
            col = smooth_neon_color(now * 2.2 + j * 0.65)
            cv2.line(glow, (ball_x, ball_y), (ex, ey), col, 8, cv2.LINE_AA)
            cv2.line(core, (ball_x, ball_y), (ex, ey), (255, 245, 255), 2, cv2.LINE_AA)

        # Laser beams & neon orbs from hands
        for idx, (cx, cy) in enumerate(anchors):
            for j in range(8):
                angle = -now * (0.45 + idx * 0.08) + j * math.tau / 8
                length = max(self.width, self.height) * 0.9
                ex = int(cx + math.cos(angle) * length)
                ey = int(cy + math.sin(angle) * length)
                col = smooth_neon_color(now * 2.8 + j * 0.8 + idx * 1.7)
                cv2.line(glow, (cx, cy), (ex, ey), col, 7, cv2.LINE_AA)
                cv2.line(core, (cx, cy), (ex, ey), (255, 255, 230), 2, cv2.LINE_AA)
            radius = int(26 + pulse * 14)
            orb_col = smooth_neon_color(now * 2.0 + idx * 2.1)
            cv2.circle(glow, (cx, cy), radius, orb_col, 10, cv2.LINE_AA)
            cv2.circle(core, (cx, cy), radius, (255, 255, 255), 2, cv2.LINE_AA)

        # Fractal plasma arc between two hands (updated smoothly at ~15 Hz)
        if len(anchors) >= 2:
            x1, y1 = anchors[0]
            x2, y2 = anchors[1]
            if now >= self._arc_next or len(self._arc_pts) < 2:
                self._arc_pts = [(x1, y1)] + generate_lightning(x1, y1, x2, y2, displace=24.0)
                self._arc_next = now + 0.065
            else:
                self._arc_pts[0] = (x1, y1)
                self._arc_pts[-1] = (x2, y2)
            arc_arr = np.asarray(self._arc_pts, dtype=np.int32)
            cv2.polylines(glow, [arc_arr], False, (255, 80, 230), 7, cv2.LINE_AA)
            cv2.polylines(core, [arc_arr], False, (255, 255, 255), 2, cv2.LINE_AA)

        # Perspective neon floor grid at the bottom
        horizon_y = int(self.height * 0.78)
        cv2.line(glow, (0, horizon_y), (self.width, horizon_y), (255, 230, 70), 4, cv2.LINE_AA)
        cv2.line(core, (0, horizon_y), (self.width, horizon_y), (220, 255, 255), 2, cv2.LINE_AA)
        for row in range(1, 6):
            t = (row / 5.0) ** 1.7
            gy = int(horizon_y + (self.height - horizon_y) * t)
            cv2.line(core, (0, gy), (self.width, gy), (220, 200, 60), 1, cv2.LINE_AA)
        for col_i in range(-6, 7):
            bx = int(self.width * 0.5 + col_i * self.width * 0.14)
            tx = int(self.width * 0.5 + col_i * self.width * 0.03)
            cv2.line(core, (tx, horizon_y), (bx, self.height), (220, 200, 60), 1, cv2.LINE_AA)

        # Corner neon rings
        ring_r = max(18, min(self.width, self.height) // 28)
        for rx in (ring_r + 22, self.width - ring_r - 22):
            ry = ring_r + 74
            cv2.circle(glow, (rx, ry), ring_r, (255, 210, 60), 5, cv2.LINE_AA)
            cv2.circle(core, (rx, ry), ring_r, (255, 255, 255), 2, cv2.LINE_AA)

        apply_bloom(frame, glow, weight=0.75 * intensity, scale=0.25, ksize=17)
        cv2.addWeighted(core, 0.80 * intensity, frame, 1, 0, dst=frame)

        # Draw disco ball facets on top with smooth gradient shimmer
        cv2.circle(frame, (ball_x, ball_y), ball_r, (40, 40, 60), -1, cv2.LINE_AA)
        step = max(6, ball_r // 4)
        phase = now * 3.5
        for dy in range(-ball_r + 2, ball_r - 2, step):
            for dx in range(-ball_r + 2, ball_r - 2, step):
                if dx * dx + dy * dy <= (ball_r - 2) ** 2:
                    tile_col = scale_color(smooth_neon_color(phase + (dx + dy) * 0.12), intensity)
                    cv2.rectangle(frame, (ball_x + dx, ball_y + dy),
                                  (ball_x + dx + step - 2, ball_y + dy + step - 2), tile_col, -1)
        cv2.circle(frame, (ball_x, ball_y), ball_r, (255, 255, 255), 2, cv2.LINE_AA)

        # Rainbow equalizer bars along the bottom (above footer)
        num_bars = len(self.eq_levels)
        bar_w = max(8, (self.width - 40) // num_bars)
        base_y = self.height - 42
        for i in range(num_bars):
            target = 0.25 + 0.75 * abs(math.sin(now * 6.5 + i * 0.55))
            self.eq_levels[i] = self.eq_levels[i] * 0.65 + target * 0.35
            bh = int(self.eq_levels[i] * max(26, self.height // 14) * intensity)
            bx1 = 20 + i * bar_w
            bx2 = bx1 + max(4, bar_w - 4)
            bcol = smooth_neon_color(now * 1.8 + i * 0.32)
            cv2.rectangle(frame, (bx1, base_y - bh), (bx2, base_y), bcol, -1)

    def draw_trails_and_bokeh(
        self, frame: np.ndarray, mode: str, trail_points: list[tuple[int, int]]
    ) -> None:
        if mode == "idle" or not trail_points:
            self.finger_trails.clear()
            return
        color_map = {
            "love": (210, 110, 255),
            "sparkles": (160, 240, 255),
            "cyber": (255, 220, 70),
            "rain": (255, 200, 110),
        }
        col = color_map.get(mode, (255, 255, 255))
        glow = self._glow
        glow.fill(0)
        active_ids = set()
        for idx, pt in enumerate(trail_points):
            active_ids.add(idx)
            buf = self.finger_trails.setdefault(idx, deque(maxlen=14))
            buf.append(pt)
            pts = list(buf)
            n_pts = max(1, len(pts) - 1)
            for i in range(1, len(pts)):
                ratio = i / n_pts
                thick = max(1, int(math.sqrt(i) * 2.2))
                cv2.line(glow, pts[i - 1], pts[i], scale_color(col, ratio), thick + 3, cv2.LINE_AA)
                cv2.line(frame, pts[i - 1], pts[i], scale_color((255, 255, 255), ratio), max(1, thick // 2), cv2.LINE_AA)
            cv2.circle(glow, pt, 16, col, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
        for stale in [k for k in self.finger_trails if k not in active_ids]:
            del self.finger_trails[stale]
        apply_bloom(frame, glow, weight=0.45, scale=0.25, ksize=11)

    def apply(
        self,
        frame: np.ndarray,
        mode: str,
        anchors: list[tuple[int, int]],
        dt: float,
        trail_points: Optional[list[tuple[int, int]]] = None,
    ) -> None:
        now = time.monotonic()
        fade_speed = 3.2 * dt
        for m in self.mode_weights:
            target = 1.0 if m == mode else 0.0
            if self.mode_weights[m] < target:
                self.mode_weights[m] = min(1.0, self.mode_weights[m] + fade_speed)
            elif self.mode_weights[m] > target:
                self.mode_weights[m] = max(0.0, self.mode_weights[m] - fade_speed)

        w_rain = self.mode_weights["rain"]
        if w_rain > 0.01:
            blue = self._core
            blue[:] = (110, 48, 12)
            cv2.addWeighted(blue, 0.22 * w_rain, frame, 1.0 - 0.22 * w_rain, 0, dst=frame)
            self.draw_rain(frame, dt, now, intensity=w_rain)

        w_love = self.mode_weights["love"]
        if w_love > 0.01:
            pulse = (0.75 + 0.25 * math.sin(now * 4.0)) * w_love
            cv2.addWeighted(self._love_border, 0.58 * pulse, frame, 1.0, 0, dst=frame)

        w_spark = self.mode_weights["sparkles"]
        if w_spark > 0.01:
            cv2.convertScaleAbs(frame, alpha=1.0 - 0.24 * w_spark, dst=frame)

        w_cyber = self.mode_weights["cyber"]
        if w_cyber > 0.01:
            tint = self._core
            tint[:] = (65, 14, 58)
            cv2.addWeighted(tint, 0.24 * w_cyber, frame, 1.0 - 0.24 * w_cyber, 0, dst=frame)
            self.draw_cyber(frame, anchors, now, intensity=w_cyber)

        if mode in ("love", "sparkles", "cyber"):
            self.spawn(mode, anchors, dt)
        if trail_points is not None:
            self.draw_trails_and_bokeh(frame, mode, trail_points)
        self.update_particles(frame, dt)


def draw_hand_skeleton(frame: np.ndarray, pixel_hands: list[list[tuple[int, int]]], mode: str) -> None:
    if mode == "cyber":
        accent, joint = (255, 85, 240), (245, 245, 255)
    elif mode == "love":
        accent, joint = (210, 80, 255), (255, 210, 245)
    elif mode == "rain":
        accent, joint = (255, 220, 100), (235, 250, 255)
    elif mode == "sparkles":
        accent, joint = (100, 220, 255), (255, 255, 225)
    else:
        accent, joint = (40, 230, 255), (245, 250, 255)

    if pixel_hands:
        glow = np.zeros_like(frame)
        for points in pixel_hands:
            for a, b in HAND_CONNECTIONS:
                cv2.line(glow, points[a], points[b], accent, 8, cv2.LINE_AA)
            for p in points:
                cv2.circle(glow, p, 6, accent, -1, cv2.LINE_AA)
        apply_bloom(frame, glow, weight=0.45, scale=0.25, ksize=11)

    for points in pixel_hands:
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], accent, 2, cv2.LINE_AA)
        for i, p in enumerate(points):
            radius = 4 if i in (4, 8, 12, 16, 20) else 2
            cv2.circle(frame, p, radius, joint, -1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, gesture: Optional[str], mode: str, auto_mode: bool, fps: float) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    box_h = 82 if h > w else 68
    cv2.rectangle(overlay, (0, 0), (w, box_h), (8, 8, 18), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)
    title = EFFECT_NAMES.get(mode, mode.upper())
    status = f"AUTO  |  {gesture or 'NO GESTURE'}" if auto_mode else f"MANUAL  |  {gesture or 'TRACKING'}"
    title_scale = 0.68 if w < 700 else (0.78 if h > w else 0.66)
    cv2.putText(frame, title, (18, 34 if h > w else 29), cv2.FONT_HERSHEY_SIMPLEX,
                title_scale, (235, 245, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, status, (18, 62 if h > w else 54), cv2.FONT_HERSHEY_SIMPLEX,
                0.45 if w < 700 else 0.48, (185, 220, 255), 1, cv2.LINE_AA)
    fps_text = f"{fps:.0f} FPS"
    text_size = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    cv2.putText(frame, fps_text, (w - text_size[0] - 18, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (180, 240, 210), 1, cv2.LINE_AA)

    footer_h = 38
    footer = frame.copy()
    cv2.rectangle(footer, (0, h - footer_h), (w, h), (5, 5, 14), -1)
    cv2.addWeighted(footer, 0.58, frame, 0.42, 0, dst=frame)
    hint = "0 AUTO  1 RAIN  2 LOVE  3 LASER  4 SPARK  5 OFF  O VIEW  Q QUIT"
    scale = 0.44 if w >= 1000 else 0.34
    while scale > 0.22 and cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > w - 24:
        scale -= 0.02
    cv2.putText(frame, hint, (12, h - 13), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (225, 225, 235), 1, cv2.LINE_AA)


def parse_args():
    parser = argparse.ArgumentParser(description="TikTok-style hand tracking effects")
    parser.add_argument("--camera", type=int, default=0, help="Nomor kamera, default 0")
    parser.add_argument("--orientation", choices=["portrait", "landscape"], default="portrait")
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--no-mirror", action="store_true", help="Jangan mirror kamera")
    return parser.parse_args()


class AsyncCamera:
    """Continuously reads frames on a background thread so rendering never stalls."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame: Optional[np.ndarray] = None
        self.ok = True
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stopped:
            ok, raw = self.cap.read()
            if not ok:
                with self.lock:
                    self.ok = False
                break
            with self.lock:
                self.frame = raw
                self.ok = True

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        with self.lock:
            if self.frame is None:
                return self.ok, None
            return self.ok, self.frame.copy()

    def stop(self) -> None:
        self.stopped = True
        self.thread.join(timeout=1.0)


class AsyncHandTracker:
    """Runs MediaPipe HandLandmarker on a background thread using downscaled RGB frames."""

    def __init__(self, landmarker):
        self.landmarker = landmarker
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.pending_rgb: Optional[np.ndarray] = None
        self.landmark_sets: list[list[tuple[float, float]]] = []
        self.stopped = False
        self.last_timestamp_ms = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 480.0 / max(w, h))
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        with self.lock:
            self.pending_rgb = rgb
        self.event.set()

    def _run(self) -> None:
        while not self.stopped:
            if not self.event.wait(timeout=0.05):
                continue
            self.event.clear()
            with self.lock:
                rgb = self.pending_rgb
                self.pending_rgb = None
            if rgb is None:
                continue
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(time.monotonic() * 1000)
            if ts <= self.last_timestamp_ms:
                ts = self.last_timestamp_ms + 1
            self.last_timestamp_ms = ts
            result = self.landmarker.detect_for_video(mp_image, ts)
            sets = [get_points01(hand) for hand in result.hand_landmarks]
            with self.lock:
                self.landmark_sets = sets

    def get_landmarks(self) -> list[list[tuple[float, float]]]:
        with self.lock:
            return [list(hand) for hand in self.landmark_sets]

    def stop(self) -> None:
        self.stopped = True
        self.event.set()
        self.thread.join(timeout=1.0)


def smooth_landmarks(
    prev: list[list[tuple[float, float]]],
    curr: list[list[tuple[float, float]]],
) -> list[list[tuple[float, float]]]:
    """Velocity-adaptive EMA smoothing: steady when still, responsive when moving."""
    if not curr or len(prev) != len(curr):
        return curr
    smoothed: list[list[tuple[float, float]]] = []
    for p_hand, c_hand in zip(prev, curr):
        hand_out: list[tuple[float, float]] = []
        for (px, py), (cx, cy) in zip(p_hand, c_hand):
            speed = math.hypot(cx - px, cy - py)
            alpha = min(0.65, max(0.24, speed * 12.0))
            hand_out.append((px * (1.0 - alpha) + cx * alpha, py * (1.0 - alpha) + cy * alpha))
        smoothed.append(hand_out)
    return smoothed


def compute_window_size(orientation: str) -> tuple[int, int]:
    """Compute a window size that preserves 9:16 or 16:9 and fits the laptop screen."""
    screen_w, screen_h = 1280, 720
    if platform.system() == "Windows":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            screen_w = max(640, int(user32.GetSystemMetrics(0)))
            screen_h = max(480, int(user32.GetSystemMetrics(1)))
        except Exception:
            pass
    max_w = max(360, screen_w - 80)
    max_h = max(400, screen_h - 110)
    if orientation == "portrait":
        win_h = min(820, max_h)
        win_w = int(win_h * 9 / 16)
        if win_w > max_w:
            win_w = max_w
            win_h = int(win_w * 16 / 9)
        return win_w, win_h
    win_w = min(1080, max_w)
    win_h = int(win_w * 9 / 16)
    if win_h > max_h:
        win_h = max_h
        win_w = int(win_h * 16 / 9)
    return win_w, win_h


def main() -> int:
    args = parse_args()
    ensure_model()

    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        # Try OpenCV's default backend as a fallback.
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak dapat dibuka. Coba --camera 1 atau periksa izin kamera.")
        return 1

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        landmarker = build_landmarker(MODEL_PATH, args.confidence)
    except Exception:
        cap.release()
        raise

    cam = AsyncCamera(cap)
    tracker = AsyncHandTracker(landmarker)

    orientation = args.orientation
    mirror = not args.no_mirror
    auto_mode = True
    manual_effect = "idle"
    fullscreen = False
    history = deque(maxlen=7)
    current_gesture: Optional[str] = None
    last_gesture_time = 0.0
    effects: Optional[VisualEffects] = None
    previous_time = time.perf_counter()
    fps_smooth = 60.0
    smoothed_sets: list[list[tuple[float, float]]] = []
    target_frame_time = 1.0 / 60.0

    window_name = "TikTok Hand Tracking Effects | 60 FPS Async"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    win_w, win_h = compute_window_size(orientation)
    cv2.resizeWindow(window_name, win_w, win_h)

    print("\n[READY] Kamera aktif (60 FPS Async). Letakkan tangan di depan kamera.")
    print("Gesture: THUMBS UP = sparkles | THUMBS DOWN = rain | HEART = flying love | ROCK = laser")
    print("Keyboard: 0 auto | 1 rain | 2 hearts | 3 laser | 4 sparkles | 5 off | O format | M mirror | F fullscreen | Q quit\n")

    try:
        while True:
            frame_start = time.perf_counter()
            ok, raw = cam.read()
            if not ok:
                print("[WARN] Frame kamera tidak terbaca.")
                break
            if raw is None:
                time.sleep(0.004)
                continue
            if mirror:
                raw = cv2.flip(raw, 1)
            frame = prepare_frame(raw, orientation)
            h, w = frame.shape[:2]

            if effects is None or effects.width != w or effects.height != h:
                effects = VisualEffects(w, h)

            tracker.submit(frame)
            raw_sets = tracker.get_landmarks()
            smoothed_sets = smooth_landmarks(smoothed_sets, raw_sets)

            now_perf = time.perf_counter()
            dt = max(0.001, min(0.05, now_perf - previous_time))
            previous_time = now_perf
            inst_fps = 1.0 / dt
            fps_smooth = fps_smooth * 0.90 + inst_fps * 0.10

            pixel_hands = [
                [(int(max(0, min(1, x)) * w), int(max(0, min(1, y)) * h)) for (x, y) in hand]
                for hand in smoothed_sets
            ]
            detected = detect_gesture(smoothed_sets)
            history.append(detected or "NONE")
            counts = Counter(history)
            most_common, count = counts.most_common(1)[0]
            stable_gesture = most_common if most_common != "NONE" and count >= 4 else None
            now_mono = time.monotonic()
            if stable_gesture:
                current_gesture = stable_gesture
                last_gesture_time = now_mono
            elif now_mono - last_gesture_time > 0.48:
                current_gesture = None

            if auto_mode:
                mode = GESTURE_TO_EFFECT.get(current_gesture, "idle")
            else:
                mode = manual_effect

            anchors = []
            for hand in pixel_hands:
                # Landmark 9 is the center of the palm and makes a stable effect anchor.
                anchors.append(hand[9])
            if mode == "love" and len(pixel_hands) >= 2:
                anchors = [(
                    (pixel_hands[0][8][0] + pixel_hands[1][8][0] + pixel_hands[0][4][0] + pixel_hands[1][4][0]) // 4,
                    (pixel_hands[0][8][1] + pixel_hands[1][8][1] + pixel_hands[0][4][1] + pixel_hands[1][4][1]) // 4,
                )]

            trail_points = []
            for hand in pixel_hands:
                trail_points.extend([hand[4], hand[8]])
            effects.apply(frame, mode, anchors, dt, trail_points=trail_points)
            draw_hand_skeleton(frame, pixel_hands, mode)
            draw_hud(frame, current_gesture, mode, auto_mode, fps_smooth)
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("0"):
                auto_mode = True
            elif key == ord("1"):
                auto_mode, manual_effect = False, "rain"
            elif key == ord("2"):
                auto_mode, manual_effect = False, "love"
            elif key == ord("3"):
                auto_mode, manual_effect = False, "cyber"
            elif key == ord("4"):
                auto_mode, manual_effect = False, "sparkles"
            elif key == ord("5"):
                auto_mode, manual_effect = False, "idle"
            elif key in (ord("m"), ord("M")):
                mirror = not mirror
            elif key in (ord("o"), ord("O")):
                orientation = "landscape" if orientation == "portrait" else "portrait"
                win_w, win_h = compute_window_size(orientation)
                cv2.resizeWindow(window_name, win_w, win_h)
                effects = None
            elif key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )

            elapsed = time.perf_counter() - frame_start
            if elapsed < target_frame_time:
                time.sleep(target_frame_time - elapsed)
    finally:
        cam.stop()
        tracker.stop()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[INFO] Program dihentikan.")
    except Exception as error:
        print(f"\n[ERROR] {error}")
        print("Pastikan dependensi terpasang dan model dapat diunduh.")
        raise
