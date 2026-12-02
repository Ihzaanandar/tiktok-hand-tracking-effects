<div align="center">

# ✨ TikTok Hand Tracking Visual Effects (MediaPipe + OpenCV)

**Real-time 60 FPS AI hand gesture recognition & AR webcam filter engine in Python — featuring Flying Hearts, Cyberpunk Disco Lasers, Golden Sparkles, and Thunderstorm Rain.**

[![Python](https://img.shields.io/badge/Python-3.9%20--%203.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20FX-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![FPS](https://img.shields.io/badge/Render-60%20FPS%20Async-FF2E93?style=for-the-badge)](#performance--architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

[Features](#-features) •
[Gesture Filters](#-gesture-triggered-effects) •
[Quick Start](#-quick-start) •
[Controls & CLI](#-keyboard-controls) •
[Architecture](#-performance--architecture)

</div>

---

## 🎯 Overview

**TikTok Hand Tracking Visual Effects** is a lightweight, high-FPS computer vision project built with **Python**, **MediaPipe Tasks**, and **OpenCV** (`cv2`). It tracks up to two hands (21 landmarks per hand) from your webcam and triggers interactive, neon-bloom AR filters inspired by viral TikTok hand-gesture videos.

Unlike basic synchronous OpenCV scripts that stutter at 15–20 FPS, this project separates camera capture, MediaPipe AI inference, and particle rendering into an **asynchronous 60 FPS pipeline** with adaptive landmark smoothing and downsampled Gaussian bloom.

---

## 🚀 Features

- **⚡ Decoupled 60 FPS Async Pipeline**: `AsyncCamera` and `AsyncHandTracker` run on dedicated background threads so visual effects and particle physics render smoothly without waiting on webcam I/O or AI inference.
- **🪄 Silky-Smooth Transitions & Adaptive Smoothing**:
  - Velocity-adaptive EMA landmark smoothing (`smooth_landmarks`) keeps skeletons rock-steady when still and responsive during fast motion.
  - Smooth `fade-in / fade-out` envelopes for modes, particles, expanding rings, and tapered fingertip comet trails.
- **🎨 4 Signature TikTok-Style AR Filters**:
  - **Flying Love Stream** — 3D-highlighted glowing neon hearts, expanding energy rings, fingertip bokeh, and pulsing magenta vignette.
  - **Cyberpunk Laser Club** — Spinning colorful disco ball, continuous-gradient neon laser beams, 2-hand fractal plasma arc, perspective neon floor grid, and animated rainbow equalizer bars.
  - **Extreme Thunderstorm** — High-density diagonal blue rain, ground splash ripples, and recursive fractal branching lightning bolts with screen flash.
  - **Golden Sparkles** — Dramatic contrast backdrop with starburst explosions, gold/cyan particle fountains, and glowing finger trails.
- **📱 Native 9:16 Portrait & 16:9 Landscape Modes**: Auto-fits the OpenCV window to your laptop/monitor resolution while locking the exact aspect ratio (`WINDOW_KEEPRATIO`).
- **📦 Zero-Config Model Setup**: Automatically downloads the official MediaPipe `hand_landmarker.task` model (~8 MB) on first launch.

---

## 🤟 Gesture-Triggered Effects

| Hand Gesture | How to Perform | Active Effect | Preview Highlights |
| :--- | :--- | :--- | :--- |
| **👍 Thumbs Up / ☝️ Pointing** | Thumb up (or index finger up) with other fingers curled | **Golden Sparkles** | Radial starbursts, gold/white/cyan particle burst, tapered comet trails |
| **👎 Thumbs Down** | Point your thumb downward with other fingers curled | **Extreme Thunderstorm** | Diagonal blue rain, splash ripples, recursive fractal lightning + flash |
| **🫶 Two-Hand Heart** | Bring both index tips together at the top & both thumbs at the bottom | **Flying Love Stream** | Floating neon hearts with specular highlights, love rings, pink border glow |
| **🤘 Rock Sign** | Raise index & pinky fingers, fold middle & ring fingers | **Cyberpunk Laser Club** | Disco ball, smooth gradient lasers, 2-hand electric arc, neon grid & EQ bars |

> **Tip:** Prefer manual switching? Press keys `1`–`5` anytime to lock any filter without holding a hand gesture, or press `0` to return to automatic gesture detection.

---

## ⚡ Quick Start

### Prerequisites

- **Python 3.9 – 3.14** (64-bit)
- **Webcam** (built-in laptop camera or external USB webcam)
- **Internet connection** on first run (to install packages and download `hand_landmarker.task`)

### Option 1: One-Click Windows Setup

1. Clone this repository:
   ```powershell
   git clone https://github.com/Ihzaanandar/tiktok-hand-tracking-effects.git
   cd tiktok-hand-tracking-effects
   ```
2. Double-click **`setup.bat`** to create `.venv` and install dependencies.
3. Double-click **`run.bat`** to launch in TikTok 9:16 portrait mode.

### Option 2: Terminal / PowerShell (Manual)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --orientation portrait
```

Run in **16:9 Landscape** mode:

```powershell
.\.venv\Scripts\python.exe main.py --orientation landscape
```

Using a secondary/external webcam (`--camera 1`):

```powershell
.\.venv\Scripts\python.exe main.py --camera 1 --orientation portrait
```

---

## ⌨️ Keyboard Controls

| Key | Action |
| :---: | :--- |
| `0` | **Auto Mode** — follow hand gestures automatically |
| `1` | **Extreme Thunderstorm** — rain & fractal lightning |
| `2` | **Flying Love Stream** — floating glowing hearts |
| `3` | **Cyberpunk Laser Club** — disco ball, lasers & equalizer |
| `4` | **Golden Sparkles** — particles & comet trails |
| `5` | **Clean Tracking** — camera feed + hand skeleton only |
| `M` | Toggle camera mirror (selfie view) |
| `O` | Switch **Portrait (9:16)** / **Landscape (16:9)** |
| `F` | Toggle fullscreen |
| `Q` / `Esc` / `X` | Quit application |

### CLI Arguments

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--camera` | `0` | Camera device index (`0`, `1`, ...) |
| `--orientation` | `portrait` | Canvas format: `portrait` (`540x960`) or `landscape` (`1280x720`) |
| `--confidence` | `0.55` | Minimum MediaPipe hand detection & presence confidence |
| `--no-mirror` | `False` | Disable horizontal selfie mirroring |

---

## 🧠 Performance & Architecture

```mermaid
flowchart LR
    A["AsyncCamera Thread (MJPG / 60 FPS)"] -->|Latest Raw Frame| B["Main Render Loop (60 FPS Paced)"]
    B -->|Downscaled RGB <=480px| C["AsyncHandTracker Thread (MediaPipe)"]
    C -->|21 Landmarks x2| D["Velocity-Adaptive EMA Smoothing"]
    D --> B
    B --> E["VisualEffects + 0.25x Fast Bloom"]
    E --> F["cv2.imshow Window (Auto-Fit & Aspect Locked)"]
```

- **Zero-Blocking Capture**: `AsyncCamera` configures `CAP_PROP_FOURCC=MJPG`, `CAP_PROP_FPS=60`, and `CAP_PROP_BUFFERSIZE=1` so stale frames never queue up.
- **Fast Downsampled Bloom (`apply_bloom`)**: Glow layers are downscaled to `0.25x`, blurred with `cv2.GaussianBlur`, and blended additively using pre-allocated buffers (`_glow`, `_core`) to avoid per-frame memory allocation spikes.

---

## 📁 Project Structure

```text
hand_tracking_tiktok/
├── main.py             # Core engine: async capture, MediaPipe tracking, gesture classifier, & VFX
├── requirements.txt    # mediapipe, opencv-contrib-python, numpy
├── setup.bat           # Windows virtual environment installer
├── run.bat             # Windows quick launcher (portrait mode)
├── .gitignore          # Excludes .venv, __pycache__, and auto-downloaded model weights
└── LICENSE             # MIT License
```

---

## 🛠️ Tech Stack

- **[MediaPipe Tasks (`HandLandmarker`)](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)** — 21-point 3D hand landmark detection
- **[OpenCV (`opencv-contrib-python`)](https://opencv.org/)** — webcam capture, geometry rendering, Gaussian bloom, & window management
- **[NumPy](https://numpy.org/)** — vectorized image compositing & particle polygon math

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for full details.

---

<div align="center">
  <sub>Keywords: python hand tracking, mediapipe hand gestures, opencv ar filters, tiktok effects python, real-time particle effects, computer vision webcam filter</sub>
</div>
