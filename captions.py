"""Generate 2-3 word animated ASS captions styled for 1080x1920 vertical video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

from scorer import WordToken

BREAK_PUNCT_RE = re.compile(r"""[.!?,;:…]["')\]»”’]*$""")

# Bright yellow in ASS BGR hex format (&H00BBGGRR& -> R=FF, G=FF, B=00).
HIGHLIGHT_YELLOW = "&H0000FFFF&"


@dataclass(frozen=True)
class CaptionWord:
    """Word timestamp shifted relative to clip start (0.0s)."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class CaptionPhrase:
    """Natural 2-3 word caption phrase."""

    words: tuple[CaptionWord, ...]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end


def _escape_ass_text(text: str) -> str:
    """Escape characters that carry special meaning in ASS override tags."""
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", " ")
        .strip()
    )


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds as H:MM:SS.cs (centiseconds) required by ASS Dialogue lines."""
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def shift_words_for_clip(
    words: Iterable[WordToken],
    clip_start: float,
    clip_end: float,
) -> list[CaptionWord]:
    """Convert absolute WordTokens into clip-relative CaptionWords."""
    clip_duration = max(0.05, clip_end - clip_start)
    shifted: list[CaptionWord] = []
    for token in words:
        if token.end <= clip_start or token.start >= clip_end:
            continue
        text = token.word.strip()
        if not text:
            continue
        rel_start = max(0.0, token.start - clip_start)
        rel_end = min(clip_duration, max(rel_start + 0.06, token.end - clip_start))
        shifted.append(CaptionWord(text=text, start=rel_start, end=rel_end))

    # Enforce monotonic non-overlapping boundaries across words.
    for idx in range(len(shifted) - 1):
        cur = shifted[idx]
        nxt = shifted[idx + 1]
        if cur.end > nxt.start:
            mid = max(cur.start + 0.04, nxt.start)
            shifted[idx] = CaptionWord(text=cur.text, start=cur.start, end=mid)
    return shifted


def group_into_phrases(
    words: list[CaptionWord],
    max_words: int = 3,
    max_chars: int = 24,
    pause_break_sec: float = 0.40,
) -> list[CaptionPhrase]:
    """Group words into natural 2-3 word phrases, avoiding single-word flashes."""
    if not words:
        return []
    if len(words) == 1:
        return [CaptionPhrase(words=(words[0],))]

    groups: list[list[CaptionWord]] = []
    current: list[CaptionWord] = []

    for idx, word in enumerate(words):
        candidate_len = sum(len(w.text) for w in current) + len(current) + len(word.text)
        if current and (len(current) >= max_words or (len(current) >= 2 and candidate_len > max_chars)):
            groups.append(current)
            current = []

        current.append(word)
        is_last = idx == len(words) - 1
        if is_last:
            groups.append(current)
            current = []
            continue

        gap = words[idx + 1].start - word.end
        has_punct = bool(BREAK_PUNCT_RE.search(word.text))

        # Break on punctuation or natural pauses; the rebalance pass below folds any
        # 1-word orphan into an adjacent phrase so phrases respect sentence breaks
        # without ever flashing a single word.
        if has_punct or gap >= pause_break_sec:
            groups.append(current)
            current = []

    # Eliminate any orphan 1-word phrase by merging or rebalancing (3, 1) -> (2, 2).
    rebalanced: list[list[CaptionWord]] = []
    for grp in groups:
        if len(grp) == 1 and rebalanced:
            prev = rebalanced[-1]
            if len(prev) == 2:
                prev.extend(grp)
            elif len(prev) >= 3:
                moved = prev.pop()
                rebalanced.append([moved, grp[0]])
            else:
                prev.extend(grp)
        else:
            rebalanced.append(grp)

    # Edge case: if the very first group somehow has length 1 and a next group exists.
    if len(rebalanced) >= 2 and len(rebalanced[0]) == 1:
        nxt = rebalanced[1]
        if len(nxt) <= 2:
            rebalanced[1] = rebalanced[0] + nxt
            rebalanced.pop(0)
        else:
            rebalanced[0].append(nxt.pop(0))

    return [CaptionPhrase(words=tuple(grp)) for grp in rebalanced if grp]


def _render_active_phrase_line(phrase: CaptionPhrase, active_idx: int, duration_ms: int) -> str:
    """Render ASS dialogue text with only word `active_idx` highlighted yellow + scale pop."""
    # Scale pop: 100% -> 108% -> 100% smoothly within the spoken word's duration.
    pop_up_ms = max(35, min(85, duration_ms // 3))
    pop_down_ms = max(pop_up_ms + 45, min(210, duration_ms))

    parts: list[str] = []
    for idx, word in enumerate(phrase.words):
        escaped = _escape_ass_text(word.text)
        if idx == active_idx:
            tag = (
                f"{{\\c{HIGHLIGHT_YELLOW}"
                f"\\fscx100\\fscy100"
                f"\\t(0,{pop_up_ms},\\fscx108\\fscy108)"
                f"\\t({pop_up_ms},{pop_down_ms},\\fscx100\\fscy100)}}"
            )
            parts.append(f"{tag}{escaped}{{\\r}}")
        else:
            parts.append(escaped)
    return " ".join(parts)


def build_ass_content(
    phrases: list[CaptionPhrase],
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    font_name: str = "Arial",
    font_size: int = 80,
    margin_v: int = 440,
) -> str:
    """Build a complete ASS subtitle document styled for 1080x1920 Shorts/Reels/TikTok."""
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "YCbCr Matrix: TV.709",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            # Lower-third safe zone (Alignment=2 bottom-center, MarginV=440 above UI chrome).
            # White primary text, crisp black outline (6px), subtle dark drop shadow (3px).
            (
                f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H0000FFFF,"
                f"&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,2,100,100,{margin_v},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []
    for p_idx, phrase in enumerate(phrases):
        next_phrase_start = phrases[p_idx + 1].start if p_idx + 1 < len(phrases) else None
        for w_idx, word in enumerate(phrase.words):
            ev_start = word.start
            if w_idx + 1 < len(phrase.words):
                # Keep the phrase continuously visible across small intra-phrase gaps.
                ev_end = max(word.end, phrase.words[w_idx + 1].start)
            else:
                ev_end = word.end
                if next_phrase_start is not None:
                    ev_end = min(ev_end, next_phrase_start)

            if ev_end <= ev_start:
                ev_end = ev_start + 0.08

            dur_ms = max(80, int(round((ev_end - ev_start) * 1000)))
            styled_text = _render_active_phrase_line(phrase, active_idx=w_idx, duration_ms=dur_ms)
            line = (
                f"Dialogue: 0,{format_ass_timestamp(ev_start)},{format_ass_timestamp(ev_end)},"
                f"Default,,0,0,0,,{styled_text}"
            )
            events.append(line)

    return header + "\n" + "\n".join(events) + "\n"


def generate_clip_captions(
    words: Iterable[WordToken],
    clip_start: float,
    clip_end: float,
    output_ass_path: Path,
) -> tuple[Path, list[CaptionPhrase]]:
    """Generate and write the animated .ass caption file for a single clip."""
    output_ass_path = output_ass_path.expanduser().resolve()
    output_ass_path.parent.mkdir(parents=True, exist_ok=True)

    shifted = shift_words_for_clip(words, clip_start=clip_start, clip_end=clip_end)
    phrases = group_into_phrases(shifted)
    ass_text = build_ass_content(phrases)
    output_ass_path.write_text(ass_text, encoding="utf-8")
    return output_ass_path, phrases
