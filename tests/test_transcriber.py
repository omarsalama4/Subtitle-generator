from pathlib import Path

from config import Settings
from models import SubtitleCue
from transcriber import Transcriber


def test_transcribe_movie_uses_movie_path_directly(tmp_path):
    movie_path = tmp_path / "movie.mp4"
    movie_path.write_bytes(b"fake movie data")

    settings = Settings(cache_dir=tmp_path / "cache")
    transcriber = Transcriber(settings)

    seen_paths = []

    def fake_transcribe(input_path: Path):
        seen_paths.append(input_path)
        return [SubtitleCue(index=1, start=0.0, end=1.0, text="مرحبا")]

    transcriber._transcribe_audio = fake_transcribe  # type: ignore[method-assign]

    output_srt = tmp_path / "movie_ar.srt"
    cues = transcriber.transcribe_movie(movie_path, output_srt)

    assert seen_paths == [movie_path]
    assert output_srt.exists()
    assert cues[0].text == "مرحبا"