from __future__ import annotations

from dataclasses import dataclass, replace
import re


SRT_TIME_RE = re.compile(
    r"(?P<hours>\d{2}):(?P<minutes>\d{2}):(?P<seconds>\d{2}),(?P<millis>\d{3})"
)


@dataclass(frozen=True)
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    confidence: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def with_text(self, text: str) -> "SubtitleCue":
        return replace(self, text=text)


def srt_time_to_seconds(value: str) -> float:
    match = SRT_TIME_RE.fullmatch(value.strip())
    if not match:
        raise ValueError(f"Invalid SRT timestamp: {value!r}")
    parts = {key: int(val) for key, val in match.groupdict().items()}
    return (
        parts["hours"] * 3600
        + parts["minutes"] * 60
        + parts["seconds"]
        + parts["millis"] / 1000
    )


def seconds_to_srt_time(seconds: float) -> str:
    millis_total = max(0, round(seconds * 1000))
    hours, rem = divmod(millis_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"
