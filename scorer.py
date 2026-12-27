"""Deterministic highlight scoring combining audio RMS spikes, speech pace, and hook keywords."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any
import wave

import numpy as np

SENTENCE_END_RE = re.compile(r"""[.!?…]["')\]»”’]*$""")
CLAUSE_END_RE = re.compile(r"""[,;:—–-]["')\]»”’]*$""")
WORD_CLEAN_RE = re.compile(r"[^a-z0-9']+")

HOOK_KEYWORDS: frozenset[str] = frozenset(
    {
        "actually",
        "always",
        "amazing",
        "avoid",
        "because",
        "best",
        "biggest",
        "billion",
        "break",
        "broken",
        "but",
        "changed",
        "crazy",
        "dangerous",
        "different",
        "discover",
        "dont",
        "everyone",
        "exactly",
        "exposed",
        "finally",
        "first",
        "free",
        "hack",
        "hidden",
        "how",
        "however",
        "huge",
        "imagine",
        "impossible",
        "insane",
        "instead",
        "killed",
        "lesson",
        "literally",
        "massive",
        "million",
        "mistake",
        "most",
        "never",
        "nobody",
        "nothing",
        "only",
        "problem",
        "realize",
        "reason",
        "rule",
        "secret",
        "shocking",
        "simple",
        "solution",
        "stop",
        "surprising",
        "terrible",
        "thousand",
        "trick",
        "truth",
        "unbelievable",
        "wait",
        "warning",
        "watch",
        "weird",
        "what",
        "why",
        "wild",
        "win",
        "worst",
        "wrong",
    }
)

OPENING_HOOK_STARTERS: tuple[str, ...] = (
    "why ",
    "how ",
    "what ",
    "wait",
    "stop",
    "never ",
    "here is ",
    "here's ",
    "the secret",
    "the truth",
    "nobody ",
    "everyone ",
    "imagine ",
    "did you ",
    "have you ",
    "don't ",
    "do not ",
    "this is why",
    "the biggest",
)


@dataclass(frozen=True)
class WordToken:
    """Single word with absolute start/end timestamps in seconds."""

    word: str
    start: float
    end: float
    segment_id: int = 0


@dataclass(frozen=True)
class Utterance:
    """Atomic sentence or pause-bounded group of words."""

    start: float
    end: float
    words: tuple[WordToken, ...]
    text: str


@dataclass(frozen=True)
class HighlightClip:
    """Scored highlight segment ready for captioning and rendering."""

    rank: int
    start: float
    end: float
    duration: float
    score: float
    energy_score: float
    pace_score: float
    hook_score: float
    words_per_sec: float
    text: str
    words: tuple[WordToken, ...]


def extract_words(transcript: dict[str, Any]) -> list[WordToken]:
    """Flatten transcript segments into a monotonically ordered list of WordTokens."""
    words: list[WordToken] = []
    for seg_idx, seg in enumerate(transcript.get("segments", [])):
        seg_id = int(seg.get("id", seg_idx))
        for raw in seg.get("words", []):
            text = str(raw.get("word", "")).strip()
            if not text:
                continue
            start = max(0.0, float(raw.get("start", seg.get("start", 0.0))))
            end = max(start, float(raw.get("end", start)))
            words.append(WordToken(word=text, start=start, end=end, segment_id=seg_id))
    words.sort(key=lambda w: (w.start, w.end))
    return words


def _split_long_utterance(words: list[WordToken], max_sec: float) -> list[list[WordToken]]:
    """Split an unusually long unbroken utterance on its strongest internal pauses or clauses."""
    if not words:
        return []
    if (words[-1].end - words[0].start) <= max_sec or len(words) <= 2:
        return [words]

    # Pick the best internal split point near the middle, preferring pauses and clause punctuation.
    mid_time = 0.5 * (words[0].start + words[-1].end)
    total_span = max(0.001, words[-1].end - words[0].start)

    best_idx = len(words) // 2
    best_weight = -1.0
    for idx in range(1, len(words)):
        gap = max(0.0, words[idx].start - words[idx - 1].end)
        punct_bonus = 0.35 if CLAUSE_END_RE.search(words[idx - 1].word) else 0.0
        centrality = 1.0 - abs(words[idx].start - mid_time) / total_span
        weight = gap * 2.0 + punct_bonus + 0.25 * centrality
        if weight > best_weight:
            best_weight = weight
            best_idx = idx

    left = words[:best_idx]
    right = words[best_idx:]
    return _split_long_utterance(left, max_sec) + _split_long_utterance(right, max_sec)


def build_utterances(
    words: list[WordToken],
    max_sec: float,
    pause_threshold: float = 0.45,
) -> list[Utterance]:
    """Group words into sentence/pause-bounded utterances so clips never cut mid-word."""
    if not words:
        return []

    raw_groups: list[list[WordToken]] = []
    current: list[WordToken] = []

    for idx, token in enumerate(words):
        current.append(token)
        is_last = idx == len(words) - 1
        if is_last:
            raw_groups.append(current)
            current = []
            continue

        nxt = words[idx + 1]
        gap = max(0.0, nxt.start - token.end)
        ends_sentence = bool(SENTENCE_END_RE.search(token.word))
        segment_break = (nxt.segment_id != token.segment_id) and (gap >= 0.25)

        if ends_sentence or gap >= pause_threshold or segment_break:
            raw_groups.append(current)
            current = []

    utterances: list[Utterance] = []
    # Split any single utterance that exceeds max_sec so it can still fit a valid window.
    split_limit = max(3.0, max_sec * 0.85)
    for group in raw_groups:
        for chunk in _split_long_utterance(group, split_limit):
            if not chunk:
                continue
            utterances.append(
                Utterance(
                    start=chunk[0].start,
                    end=chunk[-1].end,
                    words=tuple(chunk),
                    text=" ".join(w.word for w in chunk),
                )
            )
    return utterances


def compute_audio_rms_envelope(
    audio_wav_path: Path,
    frame_sec: float = 0.10,
) -> tuple[np.ndarray, float]:
    """Read a 16 kHz mono WAV file and compute per-frame RMS energy values using numpy."""
    with wave.open(str(audio_wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw_bytes = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}")

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    if samples.size == 0:
        return np.zeros(1, dtype=np.float32), frame_sec

    frame_len = max(1, int(round(sample_rate * frame_sec)))
    n_frames = int(np.ceil(samples.size / frame_len))
    pad = n_frames * frame_len - samples.size
    if pad > 0:
        samples = np.pad(samples, (0, pad), mode="constant")

    frames = samples.reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)).astype(np.float32)
    actual_frame_sec = frame_len / float(sample_rate)
    return rms, actual_frame_sec


def _score_audio_energy(
    rms: np.ndarray,
    frame_sec: float,
    global_mean: float,
    global_std: float,
    start: float,
    end: float,
) -> float:
    """Return raw audio energy + spike score for [start, end]."""
    start_idx = max(0, int(start / frame_sec))
    end_idx = min(len(rms), max(start_idx + 1, int(np.ceil(end / frame_sec))))
    window = rms[start_idx:end_idx]
    if window.size == 0:
        return 0.0

    mean_rms = float(np.mean(window))
    p90_rms = float(np.percentile(window, 90))
    spike_threshold = global_mean + 0.75 * global_std
    spike_ratio = float(np.mean(window > spike_threshold)) if global_std > 1e-6 else 0.0
    peak_lift = max(0.0, p90_rms - global_mean) / max(global_std, 1e-4)

    # Combine sustained loudness, 90th-percentile peak lift, and fraction of spike frames.
    return (0.40 * mean_rms) + (0.35 * min(peak_lift, 4.0) / 4.0) + (0.25 * spike_ratio)


def _score_speech_pace(word_count: int, duration: float) -> tuple[float, float]:
    """Return (raw_pace_score, words_per_sec) favoring brisk, engaging delivery."""
    wps = word_count / max(duration, 0.1)
    # Engaging short-form speech peaks around ~2.6–4.2 words/sec; penalize dead air (<1.0 wps).
    if wps <= 0.0:
        return 0.0, 0.0
    if wps <= 3.8:
        pace_score = wps / 3.8
    else:
        # Gently taper extreme speed so garbled hallucinations don't dominate.
        pace_score = max(0.5, 1.0 - 0.12 * (wps - 3.8))
    return float(pace_score), float(wps)


def _score_hooks(words: tuple[WordToken, ...], start: float, duration: float) -> float:
    """Compute a deterministic hook & reaction keyword score."""
    if not words:
        return 0.0

    full_text = " ".join(w.word for w in words)
    lower_text = full_text.lower()

    question_count = full_text.count("?")
    exclam_count = full_text.count("!")

    cleaned_tokens = [WORD_CLEAN_RE.sub("", w.word.lower()) for w in words]
    keyword_hits = sum(1 for tok in cleaned_tokens if tok in HOOK_KEYWORDS)
    keyword_density = keyword_hits / max(len(words), 1)

    # Opening hook bonus in the first 4 seconds of the clip.
    opening_words = [w for w in words if (w.start - start) <= 4.0]
    opening_text = " ".join(w.word for w in opening_words).lower()
    opening_bonus = 0.0
    if any(opening_text.startswith(prefix) for prefix in OPENING_HOOK_STARTERS):
        opening_bonus += 0.35
    if "?" in opening_text or "!" in opening_text:
        opening_bonus += 0.25
    opening_kw = sum(
        1 for w in opening_words if WORD_CLEAN_RE.sub("", w.word.lower()) in HOOK_KEYWORDS
    )
    opening_bonus += min(0.25, opening_kw * 0.10)

    # Numbers/statistics often signal concrete hooks ("3 mistakes", "10 million").
    number_hits = sum(1 for w in words if any(ch.isdigit() for ch in w.word))
    number_bonus = min(0.15, number_hits * 0.05)

    punct_score = min(0.45, (question_count * 0.18) + (exclam_count * 0.15))
    density_score = min(0.50, keyword_density * 3.0)
    duration_factor = 1.0 if duration >= 10.0 else 0.85

    return float((punct_score + density_score + opening_bonus + number_bonus) * duration_factor)


def _normalize_values(values: list[float]) -> list[float]:
    """Min-max normalize a list of scores to [0.0, 1.0] deterministically."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-9:
        return [1.0 if hi > 0.0 else 0.0 for _ in values]
    return [(v - lo) / span for v in values]


def _generate_candidate_windows(
    utterances: list[Utterance],
    min_sec: float,
    max_sec: float,
) -> list[tuple[float, float, tuple[WordToken, ...], str]]:
    """Build all sentence/pause-snapped candidate windows in [min_sec, max_sec]."""
    candidates: list[tuple[float, float, tuple[WordToken, ...], str]] = []
    n = len(utterances)
    for i in range(n):
        start = utterances[i].start
        acc_words: list[WordToken] = []
        acc_texts: list[str] = []
        for j in range(i, n):
            acc_words.extend(utterances[j].words)
            acc_texts.append(utterances[j].text)
            end = utterances[j].end
            dur = end - start
            if dur > max_sec:
                break
            if dur >= min_sec:
                candidates.append((start, end, tuple(acc_words), " ".join(acc_texts)))

    if candidates:
        return candidates

    # Fallback when total transcript is shorter than min_sec or utterance jumps across [min_sec, max_sec].
    all_words = tuple(w for u in utterances for w in u.words)
    if not all_words:
        return []
    total_span = all_words[-1].end - all_words[0].start
    if total_span <= max_sec:
        return [(all_words[0].start, all_words[-1].end, all_words, " ".join(w.word for w in all_words))]

    # Word-boundary fallback keeping duration <= max_sec (never mid-word).
    fallback: list[tuple[float, float, tuple[WordToken, ...], str]] = []
    for i in range(len(all_words)):
        start = all_words[i].start
        best_j = i
        for j in range(i, len(all_words)):
            dur = all_words[j].end - start
            if dur > max_sec:
                break
            best_j = j
        end = all_words[best_j].end
        if (end - start) >= min(min_sec, total_span * 0.5):
            chunk = all_words[i : best_j + 1]
            fallback.append((start, end, chunk, " ".join(w.word for w in chunk)))
    return fallback


def select_highlights(
    transcript: dict[str, Any],
    audio_wav_path: Path,
    num_clips: int = 3,
    min_sec: float = 20.0,
    max_sec: float = 45.0,
    video_duration: float | None = None,
) -> list[HighlightClip]:
    """Score sentence-snapped candidate windows and pick top non-overlapping clips."""
    if num_clips < 1:
        raise ValueError("num_clips must be >= 1")
    if min_sec <= 0 or max_sec <= 0 or min_sec > max_sec:
        raise ValueError(f"Invalid duration bounds: min_sec={min_sec}, max_sec={max_sec}")

    words = extract_words(transcript)
    if not words:
        raise RuntimeError("Transcript contains no word timestamps to score.")

    utterances = build_utterances(words, max_sec=max_sec)
    candidates = _generate_candidate_windows(utterances, min_sec=min_sec, max_sec=max_sec)
    if not candidates:
        raise RuntimeError(
            f"Could not construct any candidate highlight windows within [{min_sec}s, {max_sec}s]."
        )

    rms, frame_sec = compute_audio_rms_envelope(audio_wav_path)
    global_mean = float(np.mean(rms))
    global_std = float(np.std(rms))

    raw_energy: list[float] = []
    raw_pace: list[float] = []
    raw_hook: list[float] = []
    wps_list: list[float] = []

    for start, end, cand_words, _ in candidates:
        duration = max(0.1, end - start)
        raw_energy.append(_score_audio_energy(rms, frame_sec, global_mean, global_std, start, end))
        pace_val, wps = _score_speech_pace(len(cand_words), duration)
        raw_pace.append(pace_val)
        wps_list.append(wps)
        raw_hook.append(_score_hooks(cand_words, start, duration))

    norm_energy = _normalize_values(raw_energy)
    norm_pace = _normalize_values(raw_pace)
    norm_hook = _normalize_values(raw_hook)

    scored_rows: list[dict[str, Any]] = []
    for idx, (start, end, cand_words, text) in enumerate(candidates):
        e_score = norm_energy[idx]
        p_score = norm_pace[idx]
        h_score = norm_hook[idx]
        combined = (0.45 * e_score) + (0.30 * p_score) + (0.25 * h_score)

        # Slightly pad boundaries within available silence (up to 0.15s) without crossing adjacent words.
        clip_start = max(0.0, start - 0.10)
        clip_end = end + 0.15
        if video_duration is not None and video_duration > 0:
            clip_end = min(video_duration, clip_end)
        if clip_end - clip_start > max_sec:
            clip_start = start
            clip_end = min(end, start + max_sec)

        scored_rows.append(
            {
                "start": round(clip_start, 3),
                "end": round(clip_end, 3),
                "duration": round(clip_end - clip_start, 3),
                "score": round(combined, 4),
                "energy_score": round(e_score, 4),
                "pace_score": round(p_score, 4),
                "hook_score": round(h_score, 4),
                "words_per_sec": round(wps_list[idx], 2),
                "text": text,
                "words": cand_words,
                "raw_start": start,
                "raw_end": end,
            }
        )

    # Deterministic ranking: highest score first, then earliest start, then closest to mid duration.
    target_mid = 0.5 * (min_sec + max_sec)
    scored_rows.sort(
        key=lambda r: (
            -r["score"],
            r["raw_start"],
            abs((r["raw_end"] - r["raw_start"]) - target_mid),
        )
    )

    selected: list[HighlightClip] = []
    for row in scored_rows:
        overlaps = any(
            not (row["end"] <= picked.start or row["start"] >= picked.end) for picked in selected
        )
        if overlaps:
            continue
        selected.append(
            HighlightClip(
                rank=len(selected) + 1,
                start=row["start"],
                end=row["end"],
                duration=row["duration"],
                score=row["score"],
                energy_score=row["energy_score"],
                pace_score=row["pace_score"],
                hook_score=row["hook_score"],
                words_per_sec=row["words_per_sec"],
                text=row["text"],
                words=row["words"],
            )
        )
        if len(selected) >= num_clips:
            break

    return selected
