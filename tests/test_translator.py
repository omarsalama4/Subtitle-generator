from translator import TranslationReport


def test_translation_report_markdown():
    report = TranslationReport(
        backend="openai",
        model="gpt-4.1",
        average_confidence=0.91,
        low_confidence_indices=[4, 9],
        notes=["Cue 9 may contain overlapping dialogue."],
    )
    text = report.to_markdown()
    assert "Average confidence: 0.91" in text
    assert "4, 9" in text
