#!/usr/bin/env python3
"""Astral Age Sprint — 60-second vertical pilot generator.

Original 80s New Age space magic fantasy, generated end to end:
procedural nebula skies, starfields, chrome geometry, glowing sigils and a
hooded traveller silhouette, plus a fully synthesized synth-pad soundtrack.
No network fetches, no borrowed assets, no real people.

Renders 720 frames at 540x960 @ 12 fps, encodes to 1080x1920 @ 24 fps
(ffmpeg duplicates frames) with H.264 + AAC, well under 100 MiB.
Fixed seed 42: two runs produce the same video (verified 2026-12-07).
"""

import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SEED = 42
W, H = 540, 960
FPS_RENDER = 12
SECONDS = 60
N_FRAMES = FPS_RENDER * SECONDS          # 720
SHOT_LEN = FPS_RENDER * 10               # 120 frames per shot, 6 shots
SR = 44100

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(HERE, "frames")
VIDEO_OUT = os.path.join(HERE, "video.mp4")
AUDIO_OUT = os.path.join(HERE, "audio.wav")

rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# Precomputed layers (built once, animated by translating / cross-fading)
# ---------------------------------------------------------------------------

def _blurred_blobs(n_blobs, lo, hi, scale=8):
    """Low-res random blobs, upscaled and blurred into a soft nebula layer."""
    small = rng.random((H // scale, W // scale)).astype(np.float32)
    img = Image.fromarray((small * 255).astype(np.uint8)).resize(
        (W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(28))
    a = np.asarray(img, dtype=np.float32) / 255.0
    return lo + (hi - lo) * a


def build_nebula():
    """Three colour layers: deep violet sky, teal wash, magenta glow."""
    base = np.zeros((H, W, 3), dtype=np.float32)
    # Vertical gradient: near-black violet at top, deeper at bottom.
    grad = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    base += np.array([10.0, 6.0, 26.0]) * (1.0 - grad * 0.45)
    violet = _blurred_blobs(1, 0.0, 1.0)
    teal = _blurred_blobs(1, 0.0, 1.0)
    magenta = _blurred_blobs(1, 0.0, 1.0)
    base += violet[:, :, None] * np.array([58.0, 26.0, 96.0])
    base += teal[:, :, None] * np.array([10.0, 74.0, 82.0])
    base += magenta[:, :, None] * np.array([72.0, 22.0, 66.0])
    return np.clip(base, 0, 255).astype(np.uint8)


NEBULA = build_nebula()

# Starfield: positions, sizes, base brightness, twinkle phase/speed.
N_STARS = 700
STAR_X = rng.integers(0, W, N_STARS)
STAR_Y = rng.integers(0, H, N_STARS)
STAR_R = rng.choice([1, 1, 1, 2, 2, 3], N_STARS)
STAR_B = rng.uniform(90.0, 255.0, N_STARS)
STAR_PH = rng.uniform(0.0, 2 * math.pi, N_STARS)
STAR_SP = rng.uniform(0.4, 1.6, N_STARS)


def star_layer(t):
    """Additive star layer for time t (seconds), returned as float RGB."""
    img = np.zeros((H, W, 3), dtype=np.float32)
    tw = 0.65 + 0.35 * np.sin(STAR_PH + t * STAR_SP * 2 * math.pi)
    bright = STAR_B * tw
    xs, ys = STAR_X, STAR_Y
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    xs, ys, bright = xs[valid], ys[valid], bright[valid]
    np.add.at(img, (ys, xs), bright[:, None] * np.array([1.0, 0.95, 0.9]))
    # A few bright stars get a 1px halo.
    big = STAR_R >= 3
    if big.any():
        bx, by = STAR_X[big], STAR_Y[big]
        bb = bright[big] * 0.45
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            xx, yy = np.clip(bx + dx, 0, W - 1), np.clip(by + dy, 0, H - 1)
            np.add.at(img, (yy, xx), bb[:, None])
    return img


def sky_frame(t, drift_x=0.0, drift_y=0.0, brightness=1.0):
    """Nebula + stars, slowly drifting."""
    dx = int(drift_x * t) % W
    dy = int(drift_y * t) % H
    neb = np.roll(np.roll(NEBULA, dy, axis=0), dx, axis=1).astype(np.float32)
    frame = neb + star_layer(t)
    return np.clip(frame * brightness, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Vector drawing helpers (Pillow)
# ---------------------------------------------------------------------------

def draw_traveller(draw, cx, base_y, s, rim=(190, 220, 255), glow=0.0):
    """Hooded traveller seen from behind: cloak, hood, faint rim light."""
    if glow > 0:
        r = int(110 * s * (0.6 + glow))
        draw.ellipse([cx - r, base_y - int(330 * s) - r // 2,
                      cx + r, base_y - int(330 * s) + r // 2],
                     outline=(140, 180, 255, int(60 * glow)), width=2)
    # Cloak: long tapering silhouette.
    cloak = [(cx - 52 * s, base_y),
             (cx - 30 * s, base_y - 210 * s),
             (cx - 16 * s, base_y - 260 * s),
             (cx + 16 * s, base_y - 260 * s),
             (cx + 30 * s, base_y - 210 * s),
             (cx + 52 * s, base_y)]
    draw.polygon(cloak, fill=(8, 8, 20, 255))
    # Hood: rounded cap above the shoulders.
    draw.ellipse([cx - 26 * s, base_y - 318 * s, cx + 26 * s, base_y - 258 * s],
                 fill=(8, 8, 20, 255))
    draw.polygon([(cx - 26 * s, base_y - 285 * s), (cx, base_y - 338 * s),
                  (cx + 26 * s, base_y - 285 * s)], fill=(8, 8, 20, 255))
    # Rim light along the cloak edge facing the light.
    draw.line([(cx + 30 * s, base_y - 210 * s), (cx + 52 * s, base_y)],
              fill=rim + (255,), width=max(2, int(3 * s)))
    draw.arc([cx - 26 * s, base_y - 318 * s, cx + 26 * s, base_y - 258 * s],
             start=300, end=60, fill=rim + (255,), width=max(2, int(3 * s)))
    # Staff with a small glowing orb.
    draw.line([(cx + 58 * s, base_y), (cx + 58 * s, base_y - 300 * s)],
              fill=(30, 30, 52, 255), width=max(2, int(4 * s)))
    draw.ellipse([cx + 58 * s - 9 * s, base_y - 312 * s,
                  cx + 58 * s + 9 * s, base_y - 294 * s],
                 fill=(170, 220, 255, 255))


def draw_sigil(draw, cx, cy, r, t, alpha=255, rune_count=12):
    """Glowing circular sigil: concentric rings, rune ticks, inner star."""
    for k, (rr, wd) in enumerate(((r, 5), (r * 0.72, 3), (r * 0.38, 3))):
        a = int(alpha * (0.55 + 0.45 * math.sin(t * 1.2 + k)))
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                     outline=(150, 220, 255, max(20, a)), width=wd)
    for i in range(rune_count):
        ang = 2 * math.pi * i / rune_count + t * 0.25
        x0 = cx + math.cos(ang) * r * 0.78
        y0 = cy + math.sin(ang) * r * 0.78
        x1 = cx + math.cos(ang) * r * 0.98
        y1 = cy + math.sin(ang) * r * 0.98
        draw.line([(x0, y0), (x1, y1)], fill=(180, 230, 255, int(alpha * 0.9)),
                  width=3)
        # Small rune mark: a short cross tick at the ring.
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        draw.line([(mx - 5, my + 5), (mx + 5, my - 5)],
                  fill=(180, 230, 255, int(alpha * 0.7)), width=2)
    # Inner six-point star.
    pts = []
    for i in range(12):
        rr = r * 0.34 if i % 2 == 0 else r * 0.16
        ang = math.pi * i / 6 + t * 0.15
        pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
    draw.polygon(pts, outline=(200, 240, 255, int(alpha * 0.95)), width=3)
    draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7],
                 fill=(220, 245, 255, int(alpha)))


def draw_torus(draw, cx, cy, rx, ry, rot, t):
    """Chrome torus: tilted ellipse ring with a bright travelling highlight."""
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                 outline=(200, 210, 230, 255), width=10)
    draw.ellipse([cx - rx + 6, cy - ry + 6, cx + rx - 6, cy + ry - 6],
                 outline=(90, 100, 130, 255), width=4)
    a0 = (t * 60 + rot) % 360
    draw.arc([cx - rx, cy - ry, cx + rx, cy + ry], start=a0, end=a0 + 70,
             fill=(235, 250, 255, 255), width=10)


def draw_prism(draw, cx, cy, s, t):
    """Floating chrome prism (triangle) with a teal facet highlight."""
    a = t * 0.35
    pts = []
    for k in range(3):
        ang = a + 2 * math.pi * k / 3 - math.pi / 2
        pts.append((cx + math.cos(ang) * s, cy + math.sin(ang) * s))
    draw.polygon(pts, fill=(150, 165, 190, 255),
                 outline=(220, 235, 250, 255))
    draw.polygon([pts[0], pts[1], (cx, cy)], fill=(60, 200, 210, 255))
    draw.line([pts[0], pts[2]], fill=(240, 250, 255, 255), width=3)


def draw_chrome_sun(draw, cx, cy, r, t):
    """Rising chrome sun: banded disc with glow rings."""
    for k in range(3, 0, -1):
        rr = r + k * 14
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                     outline=(150, 200, 255, 60), width=3)
    for i in range(7):
        y0 = cy - r + i * (2 * r / 7)
        w = math.sqrt(max(0.0, r * r - (y0 - cy) ** 2))
        col = (235, 240, 255, 255) if i % 2 == 0 else (120, 190, 220, 255)
        draw.line([(cx - w, y0), (cx + w, y0)], fill=col, width=max(2, int(2 * r / 7) - 3))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                 outline=(240, 248, 255, 255), width=4)


def ridge(draw, y_base, amp, phase, col=(16, 14, 34, 255)):
    """Jagged chrome ridge silhouette across the lower frame."""
    pts = [(0, H)]
    for x in range(0, W + 1, 18):
        y = y_base + amp * math.sin(x * 0.012 + phase) * math.sin(x * 0.031 + phase * 2)
        pts.append((x, y))
    pts.append((W, H))
    draw.polygon(pts, fill=col)


# ---------------------------------------------------------------------------
# Sound: synthesized synth-pad soundtrack (numpy -> 44.1 kHz stereo WAV)
# ---------------------------------------------------------------------------

NOTE_FREQ = {
    "C3": 130.81, "D3": 146.83, "E3": 164.81, "F3": 174.61, "G3": 196.00,
    "A3": 220.00, "B3": 246.94, "C4": 261.63, "D4": 293.66, "E4": 329.63,
    "F4": 349.23, "G4": 392.00, "A4": 440.00, "B4": 493.88, "C5": 523.25,
    "D5": 587.33, "E5": 659.25, "G5": 783.99, "A5": 880.00, "B5": 987.77,
    "C6": 1046.50, "E6": 1318.51, "G6": 1567.98,
}

# One chord per shot: Cmaj9, Am9, Fmaj7, G, Cmaj9, Fmaj7.
CHORDS = [
    ["C3", "G3", "B3", "D4", "E4"],
    ["A3", "E4", "G4", "B4", "C5"],
    ["F3", "C4", "E4", "A4", "G4"],
    ["G3", "D4", "F4", "B4", "A4"],
    ["C3", "G3", "B3", "D4", "E4"],
    ["F3", "C4", "E4", "A4", "G4"],
]
# Soft high shimmer arpeggio notes (one per bar, cycling).
SHIMMER = ["E5", "G5", "A5", "B5", "C6", "E6", "G6", "B5"]


def synth_audio():
    n = SR * SECONDS
    t = np.arange(n, dtype=np.float32) / SR
    mix = np.zeros(n, dtype=np.float32)

    for shot, chord in enumerate(CHORDS):
        start = int(shot * 10 * SR)
        end = int((shot + 1) * 10 * SR)
        seg = np.arange(end - start, dtype=np.float32) / SR
        # Slow attack (2 s) and release (2 s) pad envelope.
        env = np.minimum(1.0, seg / 2.0) * np.minimum(1.0, (10.0 - seg) / 2.0)
        env = np.clip(env, 0.0, 1.0)
        for note in chord:
            f = NOTE_FREQ[note]
            # Warm pad: fundamental + soft 2nd/3rd harmonics, slow beating.
            voice = (np.sin(2 * np.pi * f * seg)
                     + 0.35 * np.sin(2 * np.pi * f * 2 * seg + 0.4)
                     + 0.15 * np.sin(2 * np.pi * f * 3 * seg))
            voice *= 1.0 + 0.12 * np.sin(2 * np.pi * 0.11 * seg + f)
            mix[start:end] += 0.055 * voice * env
        # Gentle low pulse: 55 Hz sine swelling twice per shot.
        pulse = np.sin(2 * np.pi * 55.0 * seg) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.2 * seg))
        mix[start:end] += 0.05 * pulse * env

    # Soft high shimmer arpeggio: one plucked sine every 1.25 s.
    for i, note in enumerate(SHIMMER * 6):
        start = int(i * 1.25 * SR)
        if start >= n:
            break
        length = int(1.1 * SR)
        end = min(n, start + length)
        seg = np.arange(end - start, dtype=np.float32) / SR
        env = np.exp(-seg * 3.0)
        f = NOTE_FREQ[note]
        mix[start:end] += 0.05 * np.sin(2 * np.pi * f * seg) * env

    # Gentle master fade in/out and soft-clip to avoid harsh peaks.
    fade = np.minimum(1.0, t / 1.5) * np.minimum(1.0, (SECONDS - t) / 2.0)
    mix = np.tanh(mix * 1.4) * 0.8 * fade
    stereo = np.stack([mix, mix * 0.97], axis=1)
    pcm = np.clip(stereo * 32767, -32768, 32767).astype(np.int16)
    with wave.open(AUDIO_OUT, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print("audio written:", AUDIO_OUT, os.path.getsize(AUDIO_OUT), "bytes")


if __name__ == "__main__" and "--audio-only" in sys.argv:
    synth_audio()


# ---------------------------------------------------------------------------
# The six shots (~10 s each)
# ---------------------------------------------------------------------------

def shot_frame(shot, u, t):
    """Render one frame. shot 0..5, u = progress within the shot (0..1),
    t = absolute time in seconds."""
    # Cross-fade between shots over the first 0.6 s of each shot.
    if shot == 0:
        arr = sky_frame(t, drift_x=1.2, drift_y=0.4)
        img = Image.fromarray(arr, "RGB").convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        ridge(d, 780, 26, 1.0)
        ridge(d, 840, 18, 2.6, col=(10, 10, 26, 255))
        draw_traveller(d, 270, 800, 1.05)
        draw_sigil(d, 430, 300, 46, t, alpha=110)
    elif shot == 1:
        # Slow drift through the starfield toward a glowing sigil ring.
        zoom = 1.0 + u * 0.25
        arr = sky_frame(t, drift_x=2.5, drift_y=1.0, brightness=1.0 + u * 0.15)
        img = Image.fromarray(arr, "RGB").convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        cx, cy = 270, 470
        r = 60 + u * 150
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.ellipse([cx - r - 30, cy - r - 30, cx + r + 30, cy + r + 30],
                   outline=(120, 190, 255, int(40 + 60 * u)), width=14)
        img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(12)))
        d = ImageDraw.Draw(img, "RGBA")
        draw_sigil(d, cx, cy, r, t, alpha=int(140 + 115 * u))
        # Streaking stars rushing past the camera.
        for i in range(26):
            x = (STAR_X[i * 7 % N_STARS] + t * 60) % W
            y = STAR_Y[i * 7 % N_STARS]
            d.line([(x, y), (x - 26 - u * 40, y)], fill=(200, 225, 255, 160),
                   width=2)
    elif shot == 2:
        # Chrome geometry turning above a reflective plain.
        arr = sky_frame(t, drift_x=0.8, drift_y=0.2)
        img = Image.fromarray(arr, "RGB").convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        # Reflective plain: dark mirror band with a horizon glow.
        d.rectangle([0, 640, W, H], fill=(12, 10, 30, 255))
        d.line([(0, 640), (W, 640)], fill=(120, 200, 255, 140), width=3)
        for k in range(4):
            yy = 700 + k * 60
            d.line([(0, yy), (W, yy)], fill=(70, 120, 180, 50), width=2)
        draw_torus(d, 270, 420, 190, 62, rot=0, t=t)
        draw_prism(d, 150, 520, 62, t)
        draw_prism(d, 400, 500, 44, t + 2.0)
        # Reflections of the shapes on the plain.
        d.ellipse([140, 700, 400, 730], outline=(150, 200, 240, 90), width=4)
        draw_sigil(d, 270, 180, 34, t, alpha=120)
    elif shot == 3:
        # The traveller reaches toward a floating sigil as light blooms.
        bloom = u * u
        arr = sky_frame(t, drift_x=0.6, drift_y=0.3,
                        brightness=1.0 + bloom * 0.5)
        img = Image.fromarray(arr, "RGB").convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        ridge(d, 800, 22, 0.4)
        sig_cx, sig_cy = 330, 380
        r = 70 + bloom * 40
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gr = int(r + 90 * bloom + 40)
        gd.ellipse([sig_cx - gr, sig_cy - gr, sig_cx + gr, sig_cy + gr],
                   fill=(110, 170, 255, int(26 + 70 * bloom)))
        img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(30)))
        d = ImageDraw.Draw(img, "RGBA")
        draw_sigil(d, sig_cx, sig_cy, r, t, alpha=int(150 + 105 * bloom))
        # Reaching arm: a slim raised line from the traveller toward the sigil.
        draw_traveller(d, 210, 820, 1.0, glow=bloom)
        d.line([(238, 820 - 250), (300, 820 - 330)],
               fill=(190, 220, 255, 255), width=5)
        # Light beam from hand to sigil, growing with the bloom.
        if bloom > 0.05:
            d.line([(300, 490), (sig_cx - 20, sig_cy + 20)],
                   fill=(190, 230, 255, int(200 * bloom)), width=4)
    elif shot == 4:
        # Wide nebula vista with a rising chrome sun.
        rise = u
        arr = sky_frame(t, drift_x=0.5, drift_y=-0.6, brightness=1.0 + rise * 0.2)
        img = Image.fromarray(arr, "RGB").convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        sun_y = 700 - rise * 320
        draw_chrome_sun(d, 270, sun_y, 120, t)
        ridge(d, 830, 30, 3.1)
        ridge(d, 880, 20, 1.7, col=(10, 10, 26, 255))
        draw_torus(d, 120, 250, 90, 30, rot=40, t=t)
        draw_prism(d, 430, 300, 40, t + 1.0)
        draw_sigil(d, 430, 620, 30, t, alpha=100)
    else:
        # The traveller again, lit by the sigil light; title fades in.
        arr = sky_frame(t, drift_x=1.0, drift_y=0.3)
        img = Image.fromarray(arr, "RGB").convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        ridge(d, 780, 26, 1.0)
        ridge(d, 840, 18, 2.6, col=(10, 10, 26, 255))
        draw_sigil(d, 270, 300, 90, t, alpha=200)
        draw_traveller(d, 270, 800, 1.05, glow=0.9)
        # Title "ASTRAL AGE" fades in during the last half of the shot.
        title_a = int(255 * max(0.0, (u - 0.45) / 0.55))
        if title_a > 0:
            # Simple wide-spaced caps drawn as rectangles + text via default font.
            from PIL import ImageFont
            try:
                font = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 54)
                small = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
            except OSError:
                font = ImageFont.load_default()
                small = font
            tw = d.textlength("ASTRAL AGE", font=font)
            d.text(((W - tw) / 2, 848), "ASTRAL AGE", font=font,
                   fill=(235, 245, 255, title_a))
            sub = "A  N E W  A G E  S P A C E  F A N T A S Y"
            sw = d.textlength(sub, font=small)
            d.text(((W - sw) / 2, 912), sub, font=small,
                   fill=(170, 200, 240, int(title_a * 0.85)))
    return img.convert("RGB")


# ---------------------------------------------------------------------------
# Render + encode
# ---------------------------------------------------------------------------

def render_frames():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    for i in range(N_FRAMES):
        shot = min(5, i // SHOT_LEN)
        u = (i % SHOT_LEN) / SHOT_LEN
        t = i / FPS_RENDER
        img = shot_frame(shot, u, t)
        # 0.6 s cross-fade at shot starts (except the first shot).
        if shot > 0 and i % SHOT_LEN < 7:
            prev = shot_frame(shot - 1, 1.0 - (7 - i % SHOT_LEN) / 120.0,
                              t - 0.01)
            a = (i % SHOT_LEN) / 7.0
            img = Image.blend(prev, img, a)
        img.save(os.path.join(FRAMES_DIR, "f%04d.png" % i))
        if i % 120 == 0:
            print("frame %d/%d" % (i, N_FRAMES), flush=True)
    print("frames done:", N_FRAMES)


def encode():
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-framerate", str(FPS_RENDER),
        "-i", os.path.join(FRAMES_DIR, "f%04d.png"),
        "-i", AUDIO_OUT,
        "-vf", "scale=1080:1920",
        "-r", "24",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        "-shortest",
        VIDEO_OUT,
    ]
    subprocess.run(cmd, check=True)
    print("video written:", VIDEO_OUT, os.path.getsize(VIDEO_OUT), "bytes")


def main():
    synth_audio()
    render_frames()
    encode()
    # Clean up the frame-sequence scratch folder.
    import shutil as _sh
    _sh.rmtree(FRAMES_DIR, ignore_errors=True)
    print("done.")


if __name__ == "__main__":
    main()
