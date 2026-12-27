"""CLI entry point for shorts-autoclipper."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from captions import generate_clip_captions
from ingest import ingest_source
from renderer import LayoutMode, RenderedClip, render_clip, write_clips_summary
from scorer import select_highlights
from transcribe import load_transcript_file, transcribe_audio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shorts-autoclipper",
        description=(
            "Automatically extract high-energy vertical 9:16 (1080x1920) highlight clips "
            "with 2-3 word animated captions from a local video or YouTube URL."
        ),
    )
    parser.add_argument(
        "input",
        help="Path to a local video file or a YouTube URL.",
    )
    parser.add_argument(
        "--clips",
        type=int,
        default=3,
        help="Number of top non-overlapping highlight clips to export (default: 3).",
    )
    parser.add_argument(
        "--min-sec",
        type=float,
        default=20.0,
        help="Minimum clip duration in seconds (default: 20).",
    )
    parser.add_argument(
        "--max-sec",
        type=float,
        default=45.0,
        help="Maximum clip duration in seconds (default: 45).",
    )
    parser.add_argument(
        "--layout",
        choices=("crop", "blur"),
        default="crop",
        help="Vertical 9:16 layout: 'crop' (center crop) or 'blur' (blurred fill) (default: crop).",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="faster-whisper model name or local path (default: base).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./output"),
        help="Output directory for exported MP4 clips and clips_summary.json (default: ./output).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("./.cache"),
        help="Directory for cached downloads, 16 kHz WAV audio, and transcripts (default: ./.cache).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional ISO language code for Whisper (auto-detects when omitted).",
    )
    parser.add_argument(
        "--force-transcribe",
        action="store_true",
        help="Ignore cached transcript JSON and re-run faster-whisper.",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=None,
        help="Optional pre-generated word-timestamp JSON file (skips faster-whisper).",
    )
    return parser


def run_pipeline(args: argparse.Namespace) -> Path:
    """Execute the full ingest -> transcribe -> score -> caption -> render pipeline."""
    if args.clips < 1:
        raise ValueError("--clips must be at least 1.")
    if args.min_sec <= 0 or args.max_sec <= 0 or args.min_sec > args.max_sec:
        raise ValueError("--min-sec and --max-sec must be positive with --min-sec <= --max-sec.")

    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    captions_dir = out_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Ingesting source: {args.input}")
    ingested = ingest_source(args.input, cache_dir=args.cache_dir)
    print(
        f"      Video: {ingested.video_path} "
        f"({ingested.media_info.width}x{ingested.media_info.height}, {ingested.media_info.duration:.1f}s)"
    )

    if args.transcript is not None:
        print(f"[2/5] Loading provided transcript: {args.transcript}")
        transcript = load_transcript_file(args.transcript.expanduser().resolve())
    else:
        print(f"[2/5] Transcribing audio with faster-whisper (model={args.model})...")
        transcript = transcribe_audio(
            audio_wav_path=ingested.audio_wav_path,
            cache_dir=args.cache_dir,
            source_key=ingested.source_key,
            model_size=args.model,
            language=args.language,
            force=args.force_transcribe,
        )
    print(f"      Segments: {len(transcript.get('segments', []))}")

    print(
        f"[3/5] Scoring highlights (clips={args.clips}, window={args.min_sec:.0f}-{args.max_sec:.0f}s)..."
    )
    highlights = select_highlights(
        transcript=transcript,
        audio_wav_path=ingested.audio_wav_path,
        num_clips=args.clips,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        video_duration=ingested.media_info.duration,
    )
    print(f"      Selected {len(highlights)} non-overlapping highlight clip(s).")

    layout: LayoutMode = args.layout
    rendered_clips: list[RenderedClip] = []
    for clip in highlights:
        clip_name = f"clip_{clip.rank:02d}"
        ass_path = captions_dir / f"{clip_name}.ass"
        mp4_path = out_dir / f"{clip_name}.mp4"

        print(
            f"[4/5] Generating captions for {clip_name} "
            f"({clip.start:.2f}s -> {clip.end:.2f}s, score={clip.score:.3f})..."
        )
        generate_clip_captions(
            words=clip.words,
            clip_start=clip.start,
            clip_end=clip.end,
            output_ass_path=ass_path,
        )

        print(f"[5/5] Rendering {mp4_path.name} (layout={layout}, 1080x1920, -14 LUFS)...")
        rendered = render_clip(
            video_path=ingested.video_path,
            clip=clip,
            ass_path=ass_path,
            output_path=mp4_path,
            layout=layout,
        )
        rendered_clips.append(rendered)

    summary_path = write_clips_summary(
        summary_path=out_dir / "clips_summary.json",
        source=args.input,
        layout=layout,
        model_size=args.model,
        rendered_clips=rendered_clips,
    )
    print(f"Done! Exported {len(rendered_clips)} clip(s) and summary -> {summary_path}")
    return summary_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_pipeline(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
