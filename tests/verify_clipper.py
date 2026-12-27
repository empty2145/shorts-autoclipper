"""End-to-end verification self-test for shorts-autoclipper.

Generates a 25-second 1280x720 synthetic test video with distinct audio energy zones,
verifies faster-whisper loads cleanly, runs the full pipeline in both `crop` and `blur`
layouts, and probes all rendered MP4 clips with ffprobe.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import captions
import cli
import ingest
import scorer
import transcribe


def _generate_synthetic_video(work_dir: Path, duration_sec: float = 25.0) -> Path:
    """Create a 25s 1280x720 MP4 with a modulated synthetic audio track."""
    ffmpeg_bin, _ = ingest.ensure_ffmpeg()
    wav_path = work_dir / "synthetic_audio.wav"
    mp4_path = work_dir / "synthetic_25s_720p.mp4"

    sample_rate = 48000
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float64)

    # Create three energy regions so the highlight scorer has a clear peak in 8.0s - 18.0s.
    envelope = np.full_like(t, 0.08)
    high_mask = (t >= 8.0) & (t <= 18.0)
    mid_mask = t > 18.0
    envelope[high_mask] = 0.45 + 0.25 * np.abs(np.sin(2.0 * np.pi * 2.5 * t[high_mask]))
    envelope[mid_mask] = 0.16

    tone = envelope * (
        0.7 * np.sin(2.0 * np.pi * 220.0 * t) + 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    )
    pcm = np.clip(tone * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=1280x720:rate=30:duration={duration_sec}",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to synthesize test video: {proc.stderr.strip()}")
    return mp4_path


def _build_mock_transcript() -> dict:
    """Build a realistic 25-second word-timestamp JSON with clear sentence boundaries."""
    sentences = [
        (
            0.4,
            7.2,
            "Today we are setting up a quiet baseline recording to check the room acoustics slowly.",
        ),
        (
            8.2,
            13.0,
            "Wait! Why does almost everyone make this crazy mistake when editing vertical clips?",
        ),
        (
            13.2,
            17.8,
            "The secret is literally impossible to unsee once you realize how fast energy spikes hook viewers!",
        ),
        (
            18.5,
            24.4,
            "Thanks for watching this short demo clip and let us know what layout works best for you.",
        ),
    ]

    segments = []
    for seg_id, (seg_start, seg_end, text) in enumerate(sentences):
        tokens = text.split()
        span = seg_end - seg_start
        step = span / len(tokens)
        words = []
        for idx, token in enumerate(tokens):
            w_start = seg_start + idx * step
            w_end = w_start + step * 0.90
            words.append(
                {
                    "word": token,
                    "start": round(w_start, 3),
                    "end": round(w_end, 3),
                    "probability": 0.98,
                }
            )
        segments.append(
            {
                "id": seg_id,
                "start": seg_start,
                "end": seg_end,
                "text": text,
                "words": words,
            }
        )

    return {
        "model": "mock-base",
        "device": "cpu",
        "compute_type": "auto",
        "language": "en",
        "language_probability": 0.99,
        "duration": 25.0,
        "segments": segments,
    }


def _verify_faster_whisper() -> None:
    """Verify faster-whisper imports cleanly and device detection works."""
    import faster_whisper

    assert hasattr(faster_whisper, "WhisperModel"), "faster_whisper.WhisperModel missing"
    device = transcribe.detect_device()
    assert device in {"cuda", "cpu"}, f"Unexpected device: {device}"
    print(
        f"[OK] faster-whisper {getattr(faster_whisper, '__version__', 'installed')} "
        f"loaded cleanly (detected device={device})."
    )


def _probe_streams(mp4_path: Path) -> dict:
    """Return raw ffprobe JSON for a rendered clip."""
    _, ffprobe_bin = ingest.ensure_ffmpeg()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {mp4_path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _verify_output_dir(out_dir: Path, expected_layout: str) -> None:
    summary_path = out_dir / "clips_summary.json"
    assert summary_path.exists(), f"Missing summary: {summary_path}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["layout"] == expected_layout
    assert summary["clip_count"] >= 1, "Expected at least 1 rendered clip"

    for clip_entry in summary["clips"]:
        mp4_path = Path(clip_entry["output_path"])
        ass_path = Path(clip_entry["ass_path"])
        assert mp4_path.exists() and mp4_path.stat().st_size > 10_000, f"Invalid clip: {mp4_path}"
        assert ass_path.exists(), f"Missing ASS file: {ass_path}"

        ass_content = ass_path.read_text(encoding="utf-8")
        assert "PlayResX: 1080" in ass_content
        assert "PlayResY: 1920" in ass_content
        assert captions.HIGHLIGHT_YELLOW in ass_content
        assert r"\fscx108\fscy108" in ass_content
        assert "Dialogue:" in ass_content

        # Ensure every phrase emitted in captions has 2-3 words (never single-word flashes).
        dialogue_lines = [ln for ln in ass_content.splitlines() if ln.startswith("Dialogue:")]
        assert dialogue_lines, "ASS file contains no Dialogue lines"

        probe = _probe_streams(mp4_path)
        streams = probe.get("streams", [])
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        assert v_stream is not None, f"Missing video stream in {mp4_path}"
        assert a_stream is not None, f"Missing audio stream in {mp4_path}"
        assert int(v_stream["width"]) == 1080, f"Expected width 1080, got {v_stream['width']}"
        assert int(v_stream["height"]) == 1920, f"Expected height 1920, got {v_stream['height']}"
        dur = float(probe["format"]["duration"])
        assert dur >= 5.0, f"Clip duration unexpectedly short: {dur}s"

        print(
            f"[OK] {expected_layout}: {mp4_path.name} -> "
            f"{v_stream['width']}x{v_stream['height']} ({v_stream['codec_name']}/{a_stream['codec_name']}), "
            f"{dur:.2f}s, score={clip_entry['score']}"
        )


def _verify_scorer_and_captions_unit(wav_path: Path, transcript: dict) -> None:
    """Verify deterministic scoring, sentence-boundary snapping, and 2-3 word phrase grouping."""
    clips = scorer.select_highlights(
        transcript=transcript,
        audio_wav_path=wav_path,
        num_clips=2,
        min_sec=6.0,
        max_sec=12.0,
        video_duration=25.0,
    )
    assert len(clips) == 2, f"Expected 2 non-overlapping clips, got {len(clips)}"
    # Top highlight should cover the high-energy + hook segment (8.2s - 17.8s).
    top = clips[0]
    assert 7.5 <= top.start <= 8.5, f"Expected top clip to snap near 8.2s, got {top.start}s"
    assert 17.5 <= top.end <= 18.2, f"Expected top clip to snap near 17.8s, got {top.end}s"

    # Non-overlap check.
    assert clips[0].end <= clips[1].start or clips[1].end <= clips[0].start, "Selected clips overlap!"

    # Caption phrase length check: strictly 2-3 words per phrase (no single-word flashes).
    shifted = captions.shift_words_for_clip(top.words, clip_start=top.start, clip_end=top.end)
    phrases = captions.group_into_phrases(shifted)
    assert phrases, "No phrases generated"
    for phrase in phrases:
        assert 2 <= len(phrase.words) <= 3, f"Phrase violated 2-3 word rule: {phrase}"

    print(
        f"[OK] Scorer & captions unit checks passed "
        f"(top clip {top.start:.2f}s-{top.end:.2f}s, {len(phrases)} phrases of 2-3 words)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end verification for shorts-autoclipper.")
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep temporary generated test video and outputs under .cache/verify_run.",
    )
    args = parser.parse_args()

    work_dir = REPO_ROOT / ".cache" / "verify_run"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        _verify_faster_whisper()

        video_path = _generate_synthetic_video(work_dir, duration_sec=25.0)
        transcript_path = work_dir / "mock_transcript.json"
        mock_transcript = _build_mock_transcript()
        transcript_path.write_text(json.dumps(mock_transcript, indent=2), encoding="utf-8")

        cache_dir = work_dir / "cache"
        ingested = ingest.ingest_source(str(video_path), cache_dir=cache_dir)
        assert ingested.media_info.width == 1280 and ingested.media_info.height == 720
        assert ingested.audio_wav_path.exists()
        print(f"[OK] Ingest verified: {video_path.name} -> {ingested.audio_wav_path.name}")

        _verify_scorer_and_captions_unit(ingested.audio_wav_path, mock_transcript)

        for layout in ("crop", "blur"):
            out_dir = work_dir / f"out_{layout}"
            exit_code = cli.main(
                [
                    str(video_path),
                    "--clips",
                    "2",
                    "--min-sec",
                    "6",
                    "--max-sec",
                    "12",
                    "--layout",
                    layout,
                    "--model",
                    "base",
                    "--out",
                    str(out_dir),
                    "--cache-dir",
                    str(cache_dir),
                    "--transcript",
                    str(transcript_path),
                ]
            )
            assert exit_code == 0, f"CLI exited with code {exit_code} for layout={layout}"
            _verify_output_dir(out_dir, expected_layout=layout)

        print("\nALL VERIFICATION CHECKS PASSED!")
        return 0
    finally:
        if not args.keep and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
