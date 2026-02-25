"""
Oscilloscope Audio Visualizer
==============================
John Wick-style oscilloscope video with CRT glow + fisheye lens distortion.

Requirements:
    pip install librosa numpy opencv-python scipy tqdm

Usage:
    # Quick 10s preview:
    python oscilloscope_visualizer.py --input track.wav --output preview.mp4 --preview

    # Full render (recommended for "You Really Think Things Change?"):
    python oscilloscope_visualizer.py \\
        --input track.wav --output visualizer.mp4 \\
        --fps 60 --window_ms 45 --amplitude 0.9 --line_color 200 200 255

    # Smooth out temporal jumpiness (lower alpha = more smoothing):
    python oscilloscope_visualizer.py \\
        --input track.wav --output visualizer.mp4 \\
        --fps 60 --window_ms 45 --amplitude 0.5 --line_color 255 255 255 \\
        --fisheye_strength 0.7 --temporal_smooth 0.3

    # No-mid mode — drums + extreme highs only, mids scooped out:
    python oscilloscope_visualizer.py \\
        --input track.wav --output visualizer.mp4 \\
        --no_mid \\
        --mid_low_hz 250 --mid_high_hz 6000 \\
        --fps 60 --window_ms 45 --amplitude 0.9
"""

import argparse
import numpy as np
import cv2
import librosa
import subprocess
import os
import tempfile
from scipy.signal import butter, filtfilt
from tqdm import tqdm


# ── Glow ───────────────────────────────────────────────────────────────────────

def draw_glow_line(canvas, pts, color, thickness=2):
    """
    Multi-layer CRT phosphor glow:
      Layer 1 — wide soft outer halo
      Layer 2 — medium bloom
      Layer 3 — crisp bright core
    """
    halo = np.zeros((canvas.shape[0], canvas.shape[1], 3), dtype=np.uint8)
    cv2.polylines(halo, [pts], isClosed=False, color=color,
                  thickness=thickness + 10, lineType=cv2.LINE_AA)
    halo = cv2.GaussianBlur(halo, (0, 0), sigmaX=18, sigmaY=18)
    halo = cv2.GaussianBlur(halo, (0, 0), sigmaX=12, sigmaY=12)

    bloom = np.zeros_like(halo)
    cv2.polylines(bloom, [pts], isClosed=False, color=color,
                  thickness=thickness + 4, lineType=cv2.LINE_AA)
    bloom = cv2.GaussianBlur(bloom, (0, 0), sigmaX=6, sigmaY=6)
    bloom = cv2.GaussianBlur(bloom, (0, 0), sigmaX=4, sigmaY=4)

    canvas = cv2.add(canvas, (halo  * 0.35).clip(0, 255).astype(np.uint8))
    canvas = cv2.add(canvas, (bloom * 0.55).clip(0, 255).astype(np.uint8))

    cv2.polylines(canvas, [pts], isClosed=False,
                  color=color, thickness=thickness, lineType=cv2.LINE_AA)
    return canvas


# ── Fisheye ────────────────────────────────────────────────────────────────────

def build_fisheye_maps(width, height, strength=0.5):
    """Pre-compute barrel distortion remap tables (call once, reuse every frame)."""
    cx, cy = width / 2.0, height / 2.0
    xs = (np.arange(width)  - cx) / cx
    ys = (np.arange(height) - cy) / cy
    xv, yv = np.meshgrid(xs, ys)
    r = np.sqrt(xv**2 + yv**2)
    r_src = r * (1.0 + strength * r**2)
    scale = np.where(r > 1e-8, r_src / (r + 1e-8), 1.0)
    map_x = (xv * scale * cx + cx).astype(np.float32)
    map_y = (yv * scale * cy + cy).astype(np.float32)
    return map_x, map_y


# ── No-mid filter ──────────────────────────────────────────────────────────────

def build_no_mid_filters(sr, low_cutoff_hz=250, high_cutoff_hz=6000, order=4):
    """
    Build coefficients for a "no-mid" (band-reject / drum+air) filter pair.

    The signal is split into two bands and re-summed:
      • LOW  band  : 0 Hz  → low_cutoff_hz   (kick, sub-bass, floor toms)
      • HIGH band  : high_cutoff_hz → Nyquist  (cymbals, hi-hats, transient air)

    Typical starting points:
      low_cutoff_hz  = 250   (everything below feels like the kick drum body)
      high_cutoff_hz = 6000  (above 6 kHz is shimmer / attack transients)

    Returns (b_low, a_low, b_high, a_high).
    """
    nyq = 0.5 * sr

    lo = min(low_cutoff_hz / nyq, 0.99)
    b_low,  a_low  = butter(order, lo, btype="low",  analog=False)

    hi = min(high_cutoff_hz / nyq, 0.99)
    b_high, a_high = butter(order, hi, btype="high", analog=False)

    return b_low, a_low, b_high, a_high


def apply_no_mid(chunk, b_low, a_low, b_high, a_high,
                 low_gain=1.0, high_gain=1.0):
    """
    Apply the no-mid filter to a chunk of audio samples.

    low_gain / high_gain let you emphasise drums vs. air independently.
    Both default to 1.0 for a flat, uncoloured sum.

    Returns a new array: low_band * low_gain + high_band * high_gain,
    re-normalised so the peak never exceeds ±1.
    """
    try:
        low_band  = filtfilt(b_low,  a_low,  chunk) * low_gain
        high_band = filtfilt(b_high, a_high, chunk) * high_gain
    except Exception:
        return chunk   # graceful fallback if chunk is too short to filter

    combined = low_band + high_band

    # Re-normalise the window so amplitude_scale stays meaningful.
    peak = np.max(np.abs(combined))
    if peak > 1e-6:
        combined /= peak

    return combined


# ── Core renderer ──────────────────────────────────────────────────────────────

def render_visualizer(
    audio_path: str,
    output_path: str,
    width: int = 1920,
    height: int = 1080,
    fps: int = 60,
    window_ms: float = 50.0,
    line_color: tuple = (220, 220, 220),
    line_thickness: int = 2,
    glow: bool = True,
    amplitude_scale: float = 0.85,
    smoothing: bool = True,
    fisheye: bool = True,
    fisheye_strength: float = 0.45,
    preview_seconds: float = None,
    downsample_pts: int = 1200,
    temporal_smooth: float = 1.0,
    # ── No-mid options ──────────────────────────────────────────
    no_mid: bool = False,
    mid_low_hz: float = 250.0,
    mid_high_hz: float = 6000.0,
    no_mid_low_gain: float = 1.0,
    no_mid_high_gain: float = 1.0,
):
    """
    temporal_smooth — exponential moving average alpha between frames.
        1.0 = no inter-frame smoothing (original behavior)
        0.3 = heavy smoothing, waveform moves like liquid

    no_mid — when True, the waveform is built from only the sub-bass/kick
        (below mid_low_hz) and the extreme highs (above mid_high_hz).
        Mids are completely scooped out, so the line only reacts to
        drum hits and cymbal/transient shimmer.
    """
    print(f"[1/4] Loading audio: {audio_path}")
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    duration = len(y) / sr
    print(f"      Duration: {duration:.2f}s  |  SR: {sr} Hz")

    peak = np.max(np.abs(y))
    if peak > 1e-6:
        y = y / peak
        print(f"      Peak-normalized (original peak: {peak:.4f})")

    # ── Pre-build no-mid filter coefficients once ──────────────────────────────
    if no_mid:
        print(f"      No-mid mode ON  "
              f"(low ≤ {mid_low_hz:.0f} Hz, high ≥ {mid_high_hz:.0f} Hz)")
        b_low, a_low, b_high, a_high = build_no_mid_filters(
            sr,
            low_cutoff_hz=mid_low_hz,
            high_cutoff_hz=mid_high_hz,
        )
    else:
        b_low = a_low = b_high = a_high = None

    samples_per_frame = int(sr / fps)
    window_samples    = int(sr * window_ms / 1000.0)
    half_window       = window_samples // 2
    total_frames      = int(duration * fps)

    if preview_seconds is not None:
        total_frames = min(total_frames, int(preview_seconds * fps))
        print(f"      [PREVIEW] First {preview_seconds}s -> {total_frames} frames")

    if temporal_smooth < 1.0:
        print(f"      Temporal smoothing ON  (alpha={temporal_smooth:.2f})")
    else:
        print(f"      Temporal smoothing OFF")

    # ── Pre-compute static per-render data ────────────────────────────────────
    margin_x   = int(width * 0.04)
    usable_w   = width - 2 * margin_x
    mid_y      = height // 2
    amp_pixels = int((height // 2) * amplitude_scale)

    x_full = np.linspace(margin_x, margin_x + usable_w, window_samples, dtype=np.float32)
    if downsample_pts and downsample_pts < window_samples:
        ds_idx   = np.round(np.linspace(0, window_samples - 1, downsample_pts)).astype(int)
        x_coords = x_full[ds_idx].astype(np.int32)
    else:
        ds_idx   = None
        x_coords = x_full.astype(np.int32)

    # Standard low-pass smoothing filter (applied before no-mid, if both are on)
    if smoothing:
        nyq = 0.5 * sr
        norm_cut = min((min(sr // 4, 12000)) / nyq, 0.99)
        b_filt, a_filt = butter(4, norm_cut, btype='low', analog=False)
    else:
        b_filt = a_filt = None

    if fisheye:
        print(f"      Building fisheye maps (strength={fisheye_strength}) ...")
        map_x, map_y = build_fisheye_maps(width, height, strength=fisheye_strength)

    # ── Video writer ──────────────────────────────────────────────────────────
    tmp_video = tempfile.mktemp(suffix="_noaudio.mp4")
    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    writer    = cv2.VideoWriter(tmp_video, fourcc, fps, (width, height))

    print(f"[2/4] Rendering {total_frames} frames @ {fps}fps "
          f"({'PREVIEW' if preview_seconds else 'FULL'}) ...")

    smoothed_chunk = None
    alpha = float(temporal_smooth)

    for frame_idx in tqdm(range(total_frames)):
        center_sample = frame_idx * samples_per_frame
        start = center_sample - half_window
        end   = center_sample + half_window

        chunk = np.zeros(window_samples, dtype=np.float32)
        a_s = max(0, start);  a_e = min(len(y), end)
        c_s = a_s - start;    c_e = c_s + (a_e - a_s)
        chunk[c_s:c_e] = y[a_s:a_e]

        # Standard high-frequency anti-jitter smoothing (runs before no-mid)
        if smoothing and b_filt is not None and not no_mid:
            # Skip the broad low-pass when no_mid is active — it would destroy
            # the high band we're trying to keep.
            try:
                chunk = filtfilt(b_filt, a_filt, chunk)
            except Exception:
                pass

        # ── No-mid processing ─────────────────────────────────────────────────
        # Replace the chunk with the sum of the low-drum band and the high-air
        # band, completely discarding everything in between.
        if no_mid:
            chunk = apply_no_mid(
                chunk, b_low, a_low, b_high, a_high,
                low_gain=no_mid_low_gain,
                high_gain=no_mid_high_gain,
            )

        chunk_ds = chunk[ds_idx] if ds_idx is not None else chunk

        # ── Temporal EMA blend ────────────────────────────────────────────────
        if alpha < 1.0:
            if smoothed_chunk is None:
                smoothed_chunk = chunk_ds.copy()
            else:
                smoothed_chunk = alpha * chunk_ds + (1.0 - alpha) * smoothed_chunk
            display_chunk = smoothed_chunk
        else:
            display_chunk = chunk_ds

        y_coords = (mid_y - display_chunk * amp_pixels).astype(np.int32)
        np.clip(y_coords, 0, height - 1, out=y_coords)
        pts = np.stack([x_coords, y_coords], axis=1).reshape((-1, 1, 2))

        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        if glow:
            canvas = draw_glow_line(canvas, pts, line_color, line_thickness)
        else:
            cv2.polylines(canvas, [pts], isClosed=False,
                          color=line_color, thickness=line_thickness,
                          lineType=cv2.LINE_AA)

        if fisheye:
            canvas = cv2.remap(canvas, map_x, map_y,
                               interpolation=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        writer.write(canvas)

    writer.release()

    # ── Mux audio ─────────────────────────────────────────────────────────────
    print(f"[3/4] Muxing audio ...")

    output_duration_args = []
    if preview_seconds is not None:
        output_duration_args = ["-t", str(preview_seconds)]

    cmd = [
        "ffmpeg", "-y",
        "-i", tmp_video,
        "-i", audio_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        *output_duration_args,
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    os.remove(tmp_video)

    if result.returncode != 0:
        print("[!] ffmpeg error:")
        print(result.stderr)
        raise RuntimeError("ffmpeg mux failed.")

    print(f"[4/4] Done -> {output_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Oscilloscope audio visualizer")
    parser.add_argument("--input",  "-i", required=True)
    parser.add_argument("--output", "-o", default="visualizer.mp4")
    parser.add_argument("--width",  type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps",    type=int, default=60)
    parser.add_argument("--window_ms",       type=float, default=50.0,
                        help="Audio window in ms per frame (default 50)")
    parser.add_argument("--line_color",      type=int, nargs=3, default=[220, 220, 220],
                        metavar=("B","G","R"))
    parser.add_argument("--line_thickness",  type=int, default=2)
    parser.add_argument("--glow",     action="store_true",  default=True)
    parser.add_argument("--no_glow",  dest="glow", action="store_false")
    parser.add_argument("--no_smooth",dest="smoothing", action="store_false", default=True)
    parser.add_argument("--amplitude",       type=float, default=0.85,
                        help="Wave height as fraction of screen (0.0–1.0).")
    parser.add_argument("--fisheye",         action="store_true",  default=True)
    parser.add_argument("--no_fisheye",      dest="fisheye", action="store_false")
    parser.add_argument("--fisheye_strength",type=float, default=0.45,
                        help="Fisheye intensity 0.0–1.0 (default 0.45)")
    parser.add_argument("--preview",         action="store_true",
                        help="Render first N seconds only")
    parser.add_argument("--preview_seconds", type=float, default=10.0,
                        help="Seconds to render in preview mode (default 10)")
    parser.add_argument("--downsample_pts",  type=int, default=1200,
                        help="Max polyline points per frame (default 1200)")
    parser.add_argument("--temporal_smooth", type=float, default=1.0,
                        help=(
                            "Inter-frame EMA alpha (default 1.0 = off). "
                            "Lower = smoother/more liquid motion. "
                            "0.3 is a good starting point for heavy techno."
                        ))

    # ── No-mid mode ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--no_mid", action="store_true", default=False,
        help=(
            "Scoop the mids: keep only the low-drum band and the extreme high "
            "band. The waveform reacts to kick/bass and cymbals/transients only. "
            "Use --mid_low_hz and --mid_high_hz to tune the crossover points."
        ),
    )
    parser.add_argument(
        "--mid_low_hz", type=float, default=250.0,
        help=(
            "Upper edge of the low (drum) band in Hz (default 250). "
            "Everything below this is kept; raise it to include more bass body."
        ),
    )
    parser.add_argument(
        "--mid_high_hz", type=float, default=6000.0,
        help=(
            "Lower edge of the high (air/cymbal) band in Hz (default 6000). "
            "Everything above this is kept; lower it to include more presence."
        ),
    )
    parser.add_argument(
        "--no_mid_low_gain", type=float, default=1.0,
        help="Gain applied to the drum/low band in no-mid mode (default 1.0).",
    )
    parser.add_argument(
        "--no_mid_high_gain", type=float, default=1.0,
        help="Gain applied to the high/air band in no-mid mode (default 1.0).",
    )

    args = parser.parse_args()

    render_visualizer(
        audio_path=args.input,
        output_path=args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        window_ms=args.window_ms,
        line_color=tuple(args.line_color),
        line_thickness=args.line_thickness,
        glow=args.glow,
        amplitude_scale=args.amplitude,
        smoothing=args.smoothing,
        fisheye=args.fisheye,
        fisheye_strength=args.fisheye_strength,
        preview_seconds=args.preview_seconds if args.preview else None,
        downsample_pts=args.downsample_pts,
        temporal_smooth=args.temporal_smooth,
        no_mid=args.no_mid,
        mid_low_hz=args.mid_low_hz,
        mid_high_hz=args.mid_high_hz,
        no_mid_low_gain=args.no_mid_low_gain,
        no_mid_high_gain=args.no_mid_high_gain,
    )


if __name__ == "__main__":
    main()