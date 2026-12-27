"""Word-level speech transcription using faster-whisper with local JSON caching."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any


def detect_device() -> str:
    """Auto-detect CUDA availability via ctranslate2, falling back cleanly to CPU."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _sanitize_model_name(model_size: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_size).strip("_") or "model"


def transcript_cache_path(cache_dir: Path, source_key: str, model_size: str) -> Path:
    """Return the deterministic cache file path for a source + model transcript."""
    safe_model = _sanitize_model_name(model_size)
    return cache_dir / f"{source_key}_transcript_{safe_model}.json"


def _run_whisper(
    model: Any,
    audio_wav_path: Path,
    language: str | None,
    vad_filter: bool,
) -> tuple[list[dict[str, Any]], Any]:
    segments_iter, info = model.transcribe(
        str(audio_wav_path),
        word_timestamps=True,
        vad_filter=vad_filter,
        language=language,
    )
    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments_iter):
        words_out: list[dict[str, Any]] = []
        raw_words = getattr(seg, "words", None) or []
        for w in raw_words:
            token = (getattr(w, "word", "") or "").strip()
            if not token:
                continue
            w_start = float(getattr(w, "start", seg.start))
            w_end = max(w_start, float(getattr(w, "end", w_start)))
            prob = float(getattr(w, "probability", 1.0))
            words_out.append(
                {
                    "word": token,
                    "start": round(w_start, 3),
                    "end": round(w_end, 3),
                    "probability": round(prob, 4),
                }
            )

        seg_text = (seg.text or "").strip()
        if not words_out and seg_text:
            # Fallback if a segment somehow lacks per-word timestamps.
            tokens = seg_text.split()
            span = max(0.05, float(seg.end) - float(seg.start))
            step = span / max(1, len(tokens))
            for t_idx, token in enumerate(tokens):
                t_start = float(seg.start) + t_idx * step
                t_end = t_start + step
                words_out.append(
                    {
                        "word": token,
                        "start": round(t_start, 3),
                        "end": round(t_end, 3),
                        "probability": 1.0,
                    }
                )

        if words_out:
            segments.append(
                {
                    "id": idx,
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": seg_text or " ".join(w["word"] for w in words_out),
                    "words": words_out,
                }
            )
    return segments, info


def load_transcript_file(path: Path) -> dict[str, Any]:
    """Load and lightly validate a cached or pre-supplied word-timestamp JSON transcript."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "segments" not in data:
        raise ValueError(f"Invalid transcript JSON (missing 'segments'): {path}")
    return data


def transcribe_audio(
    audio_wav_path: Path,
    cache_dir: Path,
    source_key: str,
    model_size: str = "base",
    language: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Transcribe a 16 kHz WAV with faster-whisper and cache the raw JSON in cache_dir."""
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = transcript_cache_path(cache_dir, source_key, model_size)

    if not force and cache_file.exists() and cache_file.stat().st_size > 2:
        return load_transcript_file(cache_file)

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required for transcription. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    device = detect_device()
    compute_type = "auto"

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        segments, info = _run_whisper(model, audio_wav_path, language=language, vad_filter=True)
    except Exception as exc:
        if device == "cuda":
            print(
                f"[transcribe] CUDA initialization/run failed ({exc}); falling back to CPU.",
                file=sys.stderr,
            )
            device = "cpu"
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            segments, info = _run_whisper(model, audio_wav_path, language=language, vad_filter=True)
        else:
            raise

    if not segments:
        # Retry once without VAD in case speech is faint or synthetic.
        segments, info = _run_whisper(model, audio_wav_path, language=language, vad_filter=False)

    transcript: dict[str, Any] = {
        "model": model_size,
        "device": device,
        "compute_type": compute_type,
        "language": getattr(info, "language", language or "unknown"),
        "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
        "duration": round(float(getattr(info, "duration", 0.0)), 3),
        "segments": segments,
    }

    cache_file.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
    return transcript
