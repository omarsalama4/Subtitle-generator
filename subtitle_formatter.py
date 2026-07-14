from __future__ import annotations

from pathlib import Path
import re
import textwrap

from config import Settings
from models import SubtitleCue, seconds_to_srt_time, srt_time_to_seconds


SRT_BLOCK_RE = re.compile(
    r"(?P<index>\d+)\s+"
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})(?:[^\n]*)\n"
    r"(?P<text>.*?)(?=\n{2,}\d+\s+\d{2}:|\Z)",
    re.DOTALL,
)


def parse_srt(content: str) -> list[SubtitleCue]:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    cues: list[SubtitleCue] = []
    for match in SRT_BLOCK_RE.finditer(normalized + "\n"):
        text = "\n".join(line.strip() for line in match.group("text").strip().splitlines())
        cues.append(
            SubtitleCue(
                index=int(match.group("index")),
                start=srt_time_to_seconds(match.group("start")),
                end=srt_time_to_seconds(match.group("end")),
                text=text,
            )
        )
    return cues


def read_srt(path: Path) -> list[SubtitleCue]:
    return parse_srt(path.read_text(encoding="utf-8-sig"))


def write_srt(cues: list[SubtitleCue], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_srt(cues), encoding="utf-8")


def format_srt(cues: list[SubtitleCue]) -> str:
    blocks = []
    for number, cue in enumerate(cues, start=1):
        blocks.append(
            "\n".join(
                [
                    str(number),
                    f"{seconds_to_srt_time(cue.start)} --> {seconds_to_srt_time(cue.end)}",
                    cue.text.strip(),
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


def normalize_subtitle_text(text: str, settings: Settings) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return ""

    max_total = settings.max_line_chars * settings.max_lines
    if len(cleaned) > max_total:
        cleaned = cleaned[: max_total - 1].rstrip(" ,.;:") + "..."

    lines = textwrap.wrap(
        cleaned,
        width=settings.max_line_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if len(lines) <= settings.max_lines:
        return "\n".join(lines)

    midpoint = len(cleaned) // 2
    split_at = cleaned.rfind(" ", 0, midpoint)
    if split_at == -1:
        split_at = cleaned.find(" ", midpoint)
    if split_at == -1:
        return cleaned
    return f"{cleaned[:split_at].strip()}\n{cleaned[split_at:].strip()}"


def apply_professional_formatting(cues: list[SubtitleCue], settings: Settings) -> list[SubtitleCue]:
    formatted: list[SubtitleCue] = []
    for idx, cue in enumerate(cues, start=1):
        formatted.append(
            SubtitleCue(
                index=idx,
                start=cue.start,
                end=cue.end,
                text=normalize_subtitle_text(cue.text, settings),
                speaker=cue.speaker,
                confidence=cue.confidence,
            )
        )
    return formatted
