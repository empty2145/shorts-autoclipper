"""Render 9:16 (1080x1920) highlight clips with burned ASS captions and -14 LUFS audio."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Literal

from ingest import ensure_ffmpeg
from scorer import HighlightClip

LayoutMode = Literal["crop", "blur"]

LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


@dataclass(frozen=True)
class RenderedClip:
    """Metadata for a single rendered output clip."""

    rank: int
    clip_id: str
    start: float
    end: float
    duration: float
    score: float
    energy_score: float
    pace_score: float
    hook_score: float
    words_per_sec: float
    text: str
    ass_path: Path
    output_path: Path


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's `ass=filename='...'` filter on Windows and Linux.

    FFmpeg parses filter arguments in two passes (filtergraph + option parser). Converting
    backslashes to forward slashes and escaping drive-letter colons (`C\\:/...`), quotes,
    and filter delimiters prevents Windows path failures even when paths contain spaces.
    """
    posix = path.expanduser().resolve().as_posix()
    escaped = posix.replace("\\", "\\\\")
    escaped = escaped.replace(":", r"\:")
    escaped = escaped.replace("'", r"\'")
    escaped = escaped.replace("[", r"\[")
    escaped = escaped.replace("]", r"\]")
    return escaped


def build_video_filtergraph(layout: LayoutMode, ass_path: Path | None) -> str:
    """Build the FFmpeg filter_complex graph for `crop` or `blur` 1080x1920 rendering."""
    ass_suffix = ""
    if ass_path is not None:
        escaped = escape_ffmpeg_filter_path(ass_path)
        ass_suffix = f",ass=filename='{escaped}'"

    if layout == "crop":
        return (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,setsar=1{ass_suffix}[vout]"
        )

    if layout == "blur":
        return (
            "[0:v]split=2[bg][fg];"
            "[bg]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,"
            "boxblur=luma_radius=30:luma_power=2:chroma_radius=15:chroma_power=2,"
            "eq=brightness=-0.18:saturation=0.85[bg_blur];"
            "[fg]scale=1080:1920:force_original_aspect_ratio=decrease[fg_scaled];"
            f"[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2,setsar=1{ass_suffix}[vout]"
        )

    raise ValueError(f"Unsupported layout: {layout!r}. Expected 'crop' or 'blur'.")


def _measure_loudnorm(
    ffmpeg_bin: str,
    video_path: Path,
    start: float,
    duration: float,
    target_i: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> dict[str, str] | None:
    """Run loudnorm pass 1 on the clip segment to measure loudness stats."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    matches = LOUDNORM_JSON_RE.findall(proc.stderr)
    if not matches:
        return None
    try:
        stats = json.loads(matches[-1])
    except json.JSONDecodeError:
        return None

    # Guard against -inf measurements (e.g. completely silent clips).
    required = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    for key in required:
        val = str(stats.get(key, ""))
        if not val or "inf" in val.lower() or "nan" in val.lower():
            return None
    return {key: str(stats[key]) for key in required}


def build_audio_filter(
    ffmpeg_bin: str,
    video_path: Path,
    start: float,
    duration: float,
    target_i: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> str:
    """Return a two-pass linear loudnorm filter targeting -14 LUFS (with single-pass fallback)."""
    stats = _measure_loudnorm(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        start=start,
        duration=duration,
        target_i=target_i,
        target_tp=target_tp,
        target_lra=target_lra,
    )
    if stats is None:
        return f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"

    return (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={stats['input_i']}:"
        f"measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:"
        f"measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:"
        "linear=true:print_format=summary"
    )


def render_clip(
    video_path: Path,
    clip: HighlightClip,
    ass_path: Path,
    output_path: Path,
    layout: LayoutMode = "crop",
) -> RenderedClip:
    """Render a single 1080x1920 highlight clip with burned ASS captions and -14 LUFS audio."""
    ffmpeg_bin, _ = ensure_ffmpeg()
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    duration = max(0.2, clip.end - clip.start)
    vfilter = build_video_filtergraph(layout=layout, ass_path=ass_path)
    afilter = build_audio_filter(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        start=clip.start,
        duration=duration,
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{clip.start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(video_path),
        "-filter_complex",
        vfilter,
        "-map",
        "[vout]",
        "-map",
        "0:a:0",
        "-af",
        afilter,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg render failed for {output_path.name} (layout={layout}):\n{proc.stderr.strip()}"
        )

    return RenderedClip(
        rank=clip.rank,
        clip_id=output_path.stem,
        start=clip.start,
        end=clip.end,
        duration=round(duration, 3),
        score=clip.score,
        energy_score=clip.energy_score,
        pace_score=clip.pace_score,
        hook_score=clip.hook_score,
        words_per_sec=clip.words_per_sec,
        text=clip.text,
        ass_path=ass_path.expanduser().resolve(),
        output_path=output_path,
    )


def write_clips_summary(
    summary_path: Path,
    source: str,
    layout: LayoutMode,
    model_size: str,
    rendered_clips: list[RenderedClip],
) -> Path:
    """Write clips_summary.json describing all exported clips."""
    summary_path = summary_path.expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": source,
        "layout": layout,
        "model": model_size,
        "clip_count": len(rendered_clips),
        "clips": [
            {
                "rank": item.rank,
                "clip_id": item.clip_id,
                "start": item.start,
                "end": item.end,
                "duration": item.duration,
                "score": item.score,
                "score_breakdown": {
                    "energy": item.energy_score,
                    "pace": item.pace_score,
                    "hook": item.hook_score,
                    "words_per_sec": item.words_per_sec,
                },
                "text": item.text,
                "ass_path": str(item.ass_path),
                "output_path": str(item.output_path),
            }
            for item in rendered_clips
        ],
    }
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_path
