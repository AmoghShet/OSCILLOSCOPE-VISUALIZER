# Oscilloscope Audio Visualizer

A waveform oscilloscope renderer with a CRT phosphor glow, fisheye barrel distortion, inter-frame temporal smoothing, and an optional no-mid filter mode that strips the waveform down to drums and transient air only.

Built as a sister project to [`PARTICLE-VISUALIZER`]([https://github.com/](https://github.com/AmoghShet/PARTICLE-VISUALIZER.git)) & [`STRING-VISUALIZER`](https://github.com/AmoghShet/STRING-VISUALIZER.git), sharing the same rendering pipeline and visual aesthetic; was used to create the music visualizer for [`Mo - You Really Think Things Change? [Official Visualizer]`](https://www.youtube.com/watch?v=wkN10XcN6KA)

---

## How It Works

### Waveform Rendering

Each video frame corresponds to a rolling window of audio samples centred on that frame's timestamp. The window width is controlled by `--window_ms` — wider windows show more of the waveform at once (zoomed out), narrower windows are more immediate and reactive. Samples are mapped directly to vertical pixel positions, forming a polyline drawn across the full horizontal width of the frame.

### Temporal Smoothing

By default the waveform snaps directly to the current audio window every frame — which can look jittery on dense or heavily compressed material. The `--temporal_smooth` parameter applies an **exponential moving average** between frames:

```
display = alpha * current_frame + (1 - alpha) * previous_display
```

At `alpha=1.0` (default) there is no blending and behaviour is unchanged. At `alpha=0.3` the waveform moves like liquid, decaying toward the new position over several frames rather than snapping instantly.

### No-Mid Mode

`--no_mid` replaces the waveform with a band-split version of the audio. The signal is filtered into two bands and re-summed:

- **Low band** (below `--mid_low_hz`, default 250 Hz): kick drum body, sub-bass, floor toms
- **High band** (above `--mid_high_hz`, default 6000 Hz): cymbal shimmer, hi-hat attack, transient air

Everything between those two cutoffs — guitars, vocals, snare body, keys — is completely removed. The waveform becomes a skeleton that only reacts to drum hits and extreme transients. Independent gain controls (`--no_mid_low_gain`, `--no_mid_high_gain`) let you balance how much of each band contributes.

The combined signal is re-normalised per frame so `--amplitude` stays meaningful.

### CRT Glow

The waveform line is composited from three additive layers:

- **Wide soft outer halo** — polyline drawn `+10px` thick, then double-Gaussian blurred (σ=18, σ=12), blended at 35% opacity
- **Medium bloom** — polyline drawn `+4px` thick, double-Gaussian blurred (σ=6, σ=4), blended at 55% opacity
- **Crisp bright core** — the raw polyline at full brightness

The result reads as a glowing phosphor trace, as if drawn on a physical CRT screen.

### Fisheye

A barrel distortion remap is pre-computed once at render start and applied to each output frame. The pre-computation avoids rebuilding the meshgrid at every frame, which would be prohibitively expensive at 60fps.

---

## Requirements

```bash
pip install librosa numpy opencv-python scipy tqdm
```

FFmpeg must be installed and available on your `PATH`:

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

---

## Usage

### Quick preview (first 10 seconds)

```bash
python oscilloscope_visualizer.py --input track.wav --output preview.mp4 --preview
```

### Full render

```bash
python oscilloscope_visualizer.py \
  --input track.wav --output visualizer.mp4 \
  --fps 60 --window_ms 45 --amplitude 0.9 \
  --line_color 200 200 255
```

### With temporal smoothing (reduces frame-to-frame jitter)

```bash
python oscilloscope_visualizer.py \
  --input track.wav --output visualizer.mp4 \
  --fps 60 --window_ms 45 --amplitude 0.5 \
  --line_color 255 255 255 \
  --fisheye_strength 0.7 --temporal_smooth 0.3
```

### No-mid mode (drums + extreme highs only, mids scooped)

```bash
python oscilloscope_visualizer.py \
  --input track.wav --output visualizer.mp4 \
  --no_mid \
  --mid_low_hz 250 --mid_high_hz 6000 \
  --fps 60 --window_ms 45 --amplitude 0.9
```

### Recommended settings for dense techno / EDM

```bash
python oscilloscope_visualizer.py \
  --input track.wav --output visualizer.mp4 \
  --fps 60 --window_ms 45 --amplitude 0.5 \
  --line_color 200 200 255 \
  --fisheye_strength 0.7 \
  --temporal_smooth 0.3
```

### Recommended settings for sparse / acoustic material

```bash
python oscilloscope_visualizer.py \
  --input track.wav --output visualizer.mp4 \
  --fps 60 --window_ms 60 --amplitude 0.7 \
  --line_color 220 220 220 \
  --fisheye_strength 0.4 \
  --temporal_smooth 0.6
```

---

## All Parameters

### Input / Output

| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | *(required)* | Path to input audio file (WAV recommended) |
| `--output` / `-o` | `visualizer.mp4` | Output video path |
| `--width` | `1920` | Output width in pixels |
| `--height` | `1080` | Output height in pixels |
| `--fps` | `60` | Output frame rate |
| `--preview` | off | Render only the first N seconds |
| `--preview_seconds` | `10.0` | Duration of preview in seconds |

### Waveform

| Flag | Default | Description |
|------|---------|-------------|
| `--window_ms` | `50.0` | Width of the audio window shown per frame in milliseconds. Lower = more zoomed-in and reactive. Higher = more of the waveform visible, slower-moving |
| `--amplitude` | `0.85` | Wave height as a fraction of the screen height (0.0–1.0). Audio is peak-normalised before this is applied, so the value is consistent across sources |
| `--line_color B G R` | `220 220 220` | Waveform color in BGR order. Default is near-white |
| `--line_thickness` | `2` | Core line thickness in pixels |
| `--downsample_pts` | `1200` | Maximum polyline vertices per frame. Lower = faster render, slightly less detail. 1200 is the sweet spot for 1920px wide output |

### Smoothing

| Flag | Default | Description |
|------|---------|-------------|
| `--no_smooth` | off | Disable the built-in per-frame low-pass filter (anti-aliasing on the downsampled polyline) |
| `--temporal_smooth` | `1.0` | Inter-frame EMA alpha. `1.0` = off. Lower = waveform moves more sluggishly between frames. `0.3` is a good starting point for busy material |

### Appearance

| Flag | Default | Description |
|------|---------|-------------|
| `--glow` / `--no_glow` | on | Enable or disable CRT phosphor glow |
| `--fisheye` / `--no_fisheye` | on | Enable or disable barrel lens distortion |
| `--fisheye_strength` | `0.45` | Fisheye intensity (0–1). `0` = flat. `0.7+` = strong warp |

### No-Mid Mode

| Flag | Default | Description |
|------|---------|-------------|
| `--no_mid` | off | Enable no-mid (band-reject) mode. The waveform is built from only the low-drum and high-air bands; everything between them is discarded |
| `--mid_low_hz` | `250.0` | Upper edge of the low (drum) band in Hz. Everything below this is kept |
| `--mid_high_hz` | `6000.0` | Lower edge of the high (air/cymbal) band in Hz. Everything above this is kept |
| `--no_mid_low_gain` | `1.0` | Gain multiplier for the drum/low band in no-mid mode |
| `--no_mid_high_gain` | `1.0` | Gain multiplier for the high/air band in no-mid mode |

---

## Parameter Reference: What Changes What

### The waveform moves too fast / looks jittery
Add `--temporal_smooth 0.3`. Lower the value further (toward `0.1`) for more liquid, sluggish motion. This is especially useful for brickwall-limited EDM and techno where nearly every sample is near ±1.

### The waveform barely moves / looks flat
Audio is peak-normalised at load time, so amplitude should always reach the full range. If it still looks flat, increase `--amplitude` toward `1.0`, or decrease `--window_ms` to show a smaller slice (which makes individual peaks larger relative to the frame).

### I only want to see the drums and transients
Use `--no_mid`. Tune `--mid_low_hz` upward (e.g. `400`) to capture more of the snare body in the low band, or lower `--mid_high_hz` (e.g. `4000`) to include more presence-range attack in the high band.

### Emphasise drums over cymbal shimmer in no-mid mode
Set `--no_mid_low_gain 1.5 --no_mid_high_gain 0.6`. Both bands are re-normalised after mixing so clipping is not a concern — the gains affect the relative balance only.

### Stronger fisheye warp
Set `--fisheye_strength 0.7`. Above `0.8` the warp becomes very aggressive and corners may go fully black — use with care.

### Wider, slower-moving waveform
Increase `--window_ms` to `80`–`120`. This shows a longer slice of audio per frame so the shape changes more gradually. Pairs well with higher `--temporal_smooth` values.

---

## Output Pipeline

1. **Audio loading** — `librosa` loads the file and peak-normalises it so `--amplitude` behaves consistently regardless of source loudness.
2. **No-mid filter build** — if `--no_mid` is set, Butterworth coefficients for the low and high bands are computed once from the sample rate and stored for reuse.
3. **Frame rendering** — for each frame, a window of samples is sliced, optionally low-pass filtered, optionally no-mid filtered, then mapped to pixel coordinates and drawn as a polyline. OpenCV writes frames to a temporary silent `.mp4` via the `mp4v` codec.
4. **Audio mux** — FFmpeg re-encodes to H.264 (`libx264`, CRF 18) and muxes in the original audio as AAC 192k. The temporary silent file is deleted.

---

## Notes

- Input audio is **peak-normalized globally** (not per-frame), so the waveform does not "breathe" during quiet sections — it simply draws a flat line near zero.
- The fisheye remap is computed **once per render**, not per-frame, which keeps it fast at 60fps.
- When `--no_mid` and `--no_smooth` are used together, the broad low-pass is skipped automatically to avoid destroying the high frequency band that no-mid is trying to preserve.
- In preview mode, the output duration is enforced with an explicit `-t` flag on the FFmpeg output rather than `-shortest`, which avoids a known bug where OpenCV's `mp4v` muxer doesn't write a clean duration header.
