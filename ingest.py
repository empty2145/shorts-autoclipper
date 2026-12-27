"""Ingest local video files or remote URLs and extract 16 kHz mono WAV audio."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlparse


@dataclass(frozen=True)
class MediaInfo:
    """Basic media metadata returned by ffprobe."""

    duration: float
    width: int
    height: int
    has_audio: bool


@dataclass(frozen=True)
class IngestResult:
    """Outputs produced by ingesting a local video or URL."""

    source: str
    source_key: str
    video_path: Path
    audio_wav_path: Path
    media_info: MediaInfo
    is_url: bool


def ensure_ffmpeg() -> tuple[str, str]:
    """Verify ffmpeg and ffprobe are available on PATH and return their paths."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    missing = [name for name, path in (("ffmpeg", ffmpeg_bin), ("ffprobe", ffprobe_bin)) if not path]
    if missing:
        raise RuntimeError(
            f"Required system binaries not found on PATH: {', '.join(missing)}. "
            "Install FFmpeg (e.g. `winget install Gyan.FFmpeg` on Windows or `apt install ffmpeg` on Linux) "
            "and ensure both `ffmpeg` and `ffprobe` are on PATH."
        )
    assert ffmpeg_bin is not None and ffprobe_bin is not None
    return ffmpeg_bin, ffprobe_bin


def is_url(value: str) -> bool:
    """Return True if the input looks like an HTTP(S) or YouTube URL."""
    stripped = value.strip()
    parsed = urlparse(stripped)
    if parsed.scheme in {"http", "https"} and bool(parsed.netloc):
        return True
    lowered = stripped.lower()
    return lowered.startswith(("youtube.com/", "www.youtube.com/", "youtu.be/"))


def normalize_url(value: str) -> str:
    """Ensure scheme-less YouTube URLs have an https:// prefix."""
    stripped = value.strip()
    parsed = urlparse(stripped)
    if not parsed.scheme:
        return f"https://{stripped}"
    return stripped


def compute_source_key(source: str, is_remote: bool) -> str:
    """Compute a deterministic cache key for either a URL or a local file."""
    hasher = hashlib.sha256()
    if is_remote:
        hasher.update(normalize_url(source).encode("utf-8"))
    else:
        path = Path(source).expanduser().resolve()
        stat = path.stat()
        payload = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
        hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()[:16]


def probe_media(media_path: Path) -> MediaInfo:
    """Inspect a media file with ffprobe and return duration, dimensions, and audio presence."""
    _, ffprobe_bin = ensure_ffmpeg()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {media_path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if video_stream is None:
        raise RuntimeError(f"No video stream found in {media_path}")

    duration_raw = data.get("format", {}).get("duration") or video_stream.get("duration") or "0"
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError):
        duration = 0.0

    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    return MediaInfo(
        duration=duration,
        width=width,
        height=height,
        has_audio=audio_stream is not None,
    )


def download_video(url: str, cache_dir: Path, source_key: str) -> Path:
    """Download the best MP4 video+audio stream for a URL into cache_dir using yt-dlp."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_mp4 = cache_dir / f"{source_key}.mp4"
    if cached_mp4.exists() and cached_mp4.stat().st_size > 0:
        return cached_mp4

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required to download remote URLs. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    normalized = normalize_url(url)
    outtmpl = str(cache_dir / f"{source_key}.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(normalized, download=True)
        if cached_mp4.exists() and cached_mp4.stat().st_size > 0:
            return cached_mp4
        prepared = Path(ydl.prepare_filename(info))
        if prepared.with_suffix(".mp4").exists():
            return prepared.with_suffix(".mp4")
        if prepared.exists():
            return prepared

    matches = sorted(cache_dir.glob(f"{source_key}.*"))
    video_matches = [p for p in matches if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
    if video_matches:
        return video_matches[0]
    raise RuntimeError(f"yt-dlp completed but no downloaded video was found in {cache_dir}")


def extract_audio_wav(video_path: Path, cache_dir: Path, source_key: str) -> Path:
    """Extract a 16 kHz mono 16-bit PCM WAV file into cache_dir for transcription and RMS analysis."""
    ffmpeg_bin, _ = ensure_ffmpeg()
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cache_dir / f"{source_key}_16k.wav"
    if wav_path.exists() and wav_path.stat().st_size > 44:
        return wav_path

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed for {video_path}: {proc.stderr.strip()}")
    if not wav_path.exists() or wav_path.stat().st_size <= 44:
        raise RuntimeError(f"Extracted WAV audio is empty: {wav_path}")
    return wav_path


def ingest_source(source: str, cache_dir: Path) -> IngestResult:
    """Resolve a local path or download a remote URL, probe it, and extract 16 kHz mono WAV."""
    ensure_ffmpeg()
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    remote = is_url(source)
    if remote:
        source_key = compute_source_key(source, is_remote=True)
        video_path = download_video(source, cache_dir, source_key)
    else:
        video_path = Path(source).expanduser().resolve()
        if not video_path.exists() or not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
        source_key = compute_source_key(str(video_path), is_remote=False)

    media_info = probe_media(video_path)
    if not media_info.has_audio:
        raise RuntimeError(f"Input video has no audio stream: {video_path}")

    audio_wav_path = extract_audio_wav(video_path, cache_dir, source_key)
    return IngestResult(
        source=source,
        source_key=source_key,
        video_path=video_path,
        audio_wav_path=audio_wav_path,
        media_info=media_info,
        is_url=remote,
    )
