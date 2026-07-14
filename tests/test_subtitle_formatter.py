from config import Settings
from subtitle_formatter import apply_professional_formatting, format_srt, parse_srt
from models import SubtitleCue, seconds_to_srt_time, srt_time_to_seconds


def test_timestamp_roundtrip():
    assert srt_time_to_seconds("01:02:03,456") == 3723.456
    assert seconds_to_srt_time(3723.456) == "01:02:03,456"


def test_parse_and_format_srt():
    content = """1
00:00:01,000 --> 00:00:02,500
ازيك؟

2
00:00:03,000 --> 00:00:05,000
عامل ايه؟
"""
    cues = parse_srt(content)
    assert len(cues) == 2
    assert cues[0].text == "ازيك؟"
    assert "00:00:03,000 --> 00:00:05,000" in format_srt(cues)


def test_professional_formatting_wraps_lines():
    settings = Settings(max_line_chars=20, max_lines=2)
    cues = [SubtitleCue(1, 0, 2, "You're absolutely driving me insane right now and I need a minute.")]
    formatted = apply_professional_formatting(cues, settings)
    assert len(formatted[0].text.splitlines()) <= 2
    assert max(len(line) for line in formatted[0].text.splitlines()) <= 40
