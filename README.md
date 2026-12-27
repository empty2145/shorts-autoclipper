# shorts-autoclipper

A lightweight, standalone Python CLI utility that turns long-form videos (local files or YouTube URLs) into ready-to-post vertical **9:16 (1080x1920)** highlight clips with **2–3 word animated captions** and **-14 LUFS** normalized audio.

## Features

- **Flexible Ingest (`ingest.py`)**: Accepts a local video path or a YouTube URL (downloaded via `yt-dlp` into `.cache/`), and extracts a cached 16 kHz mono `.wav` for fast transcription and audio-energy analysis.
- **Cached Word-Level Transcription (`transcribe.py`)**: Runs `faster-whisper` (`compute_type="auto"`, automatic CUDA/CPU detection, `word_timestamps=True`) and caches the raw JSON transcript in `.cache/` so re-renders with different layouts or clip counts skip transcription.
- **Deterministic Highlight Scorer (`scorer.py`)**: Slices the transcript strictly on sentence/pause boundaries (never mid-word) and scores candidates using:
  - Audio RMS energy & spike detection (`numpy`)
  - Speech pace / word density
  - Hook & reaction keyword bonuses (questions, exclamations, high-contrast words, opening hooks)
- **2–3 Word Animated ASS Captions (`captions.py`)**: Groups words into natural 2–3 word phrases (never single-word flashes), positioned in the lower-third safe zone above Shorts/Reels/TikTok UI overlays, with bold sans-serif text, crisp black outline + subtle drop shadow, and bright yellow (`&H0000FFFF&`) active-word highlighting with a `100% -> 108% -> 100%` scale pop.
- **Vertical 9:16 Rendering (`renderer.py`)**:
  - `--layout crop`: Clean center 9:16 crop scaled to `1080x1920`.
  - `--layout blur`: Original landscape frame centered over a blurred, dimmed 9:16 background.
  - Cross-platform Windows & Linux FFmpeg `ass=` filter path escaping and two-pass `-14 LUFS` loudness normalization.

## Requirements

- **Python 3.10+**
- **FFmpeg & FFprobe** available on `PATH`
  - **Windows**: `winget install Gyan.FFmpeg`
  - **macOS**: `brew install ffmpeg`
  - **Linux (Debian/Ubuntu)**: `sudo apt update && sudo apt install ffmpeg`

## Installation

```bash
git clone https://github.com/empty2145/shorts-autoclipper.git
cd shorts-autoclipper

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
python cli.py <input_video_or_url> --clips 3 --min-sec 20 --max-sec 45 --layout crop --model base --out ./output
```

### Examples

**Local video with center crop:**
```bash
python cli.py ./podcast.mp4 --clips 3 --min-sec 20 --max-sec 45 --layout crop --model base --out ./output
```

**YouTube URL with blurred 9:16 background:**
```bash
python cli.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --clips 3 --min-sec 20 --max-sec 45 --layout blur --model small --out ./output_blur
```

### CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input` | *(required)* | Local video file path or YouTube URL |
| `--clips` | `3` | Number of top non-overlapping highlight clips to export |
| `--min-sec` | `20` | Minimum clip duration in seconds |
| `--max-sec` | `45` | Maximum clip duration in seconds |
| `--layout` | `crop` | Vertical layout mode: `crop` or `blur` |
| `--model` | `base` | `faster-whisper` model size or path (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `--out` | `./output` | Output directory for exported MP4s, `.ass` files, and `clips_summary.json` |
| `--cache-dir` | `./.cache` | Cache directory for downloads, 16 kHz `.wav`, and raw JSON transcripts |
| `--language` | *(auto)* | Optional ISO language code for Whisper (e.g. `en`) |
| `--force-transcribe` | `false` | Ignore cached transcript JSON and re-run transcription |
| `--transcript` | *(none)* | Optional pre-generated word-timestamp JSON file (skips `faster-whisper`) |

## Example Output Structure

```text
output/
├── clip_01.mp4
├── clip_02.mp4
├── clip_03.mp4
├── clips_summary.json
└── captions/
    ├── clip_01.ass
    ├── clip_02.ass
    └── clip_03.ass
```

Example `clips_summary.json`:

```json
{
  "source": "./podcast.mp4",
  "layout": "crop",
  "model": "base",
  "clip_count": 3,
  "clips": [
    {
      "rank": 1,
      "clip_id": "clip_01",
      "start": 142.1,
      "end": 173.45,
      "duration": 31.35,
      "score": 0.8924,
      "score_breakdown": {
        "energy": 0.9412,
        "pace": 0.865,
        "hook": 0.8375,
        "words_per_sec": 3.28
      },
      "text": "Why does almost everyone get this wrong? ...",
      "ass_path": "/abs/path/to/output/captions/clip_01.ass",
      "output_path": "/abs/path/to/output/clip_01.mp4"
    }
  ]
}
```

## Verification Self-Test

Run the included end-to-end verification script (generates a 25-second 1280x720 synthetic test video, validates `faster-whisper`, runs both `crop` and `blur` pipelines, and verifies `1080x1920` video+audio streams with `ffprobe`):

```bash
python tests/verify_clipper.py
```

## Project Layout

```text
shorts-autoclipper/
├── cli.py              # CLI argument parser & end-to-end orchestrator
├── ingest.py           # Local/URL ingest (yt-dlp), ffprobe, 16 kHz WAV extraction
├── transcribe.py       # faster-whisper word-level transcription + JSON cache
├── scorer.py           # Deterministic RMS + pace + hook highlight scorer
├── captions.py         # 2-3 word natural phrase grouping & ASS subtitle generator
├── renderer.py         # 9:16 crop/blur FFmpeg renderer, Windows ASS escaping, -14 LUFS
├── requirements.txt    # Python dependencies
├── README.md
└── tests/
    └── verify_clipper.py
```
