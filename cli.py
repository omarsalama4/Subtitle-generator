from __future__ import annotations

from pathlib import Path
import argparse
import logging

from config import BackendName, load_settings
from ffmpeg_utils import burn_subtitles
from subtitle_formatter import apply_professional_formatting, read_srt, write_srt
from transcriber import Transcriber
from translator import SubtitleTranslator, validate_backend_credentials


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate high-quality English subtitles for Egyptian Arabic movies.")
    parser.add_argument("movie", type=Path, help="Movie file (.mp4, .mkv, .avi, etc.)")
    parser.add_argument("-o", "--output", type=Path, help="Output English SRT path")
    parser.add_argument("--arabic-srt", type=Path, help="Existing Arabic SRT to translate")
    parser.add_argument("--skip-transcription", action="store_true", help="Require --arabic-srt and skip Whisper")
    parser.add_argument("--backend", choices=["openai", "gemini", "ollama", "local", "deepl", "nllb"], help="Translation backend")
    parser.add_argument("--burn", action="store_true", help="Create a subtitled movie with soft subtitles")
    parser.add_argument("--hard-burn", action="store_true", help="Hard-burn subtitles into the video")
    parser.add_argument("--audio-track", type=int, help="Zero-based audio track index for FFmpeg")
    parser.add_argument("--no-polish", action="store_true", help="Disable final subtitle polish pass")
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    return parser


def run(args: argparse.Namespace) -> Path:
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s: %(message)s")
    settings = load_settings()
    settings.output_dir.mkdir(parents=True, exist_ok=True)

    movie_path: Path = args.movie
    if not movie_path.exists():
        raise FileNotFoundError(movie_path)

    output_srt = args.output or settings.output_dir / f"{movie_path.stem}_en.srt"
    arabic_srt = args.arabic_srt or settings.output_dir / f"{movie_path.stem}_ar.srt"
    backend = args.backend or settings.backend

    validate_backend_credentials(backend)  # type: ignore[arg-type]

    if args.arabic_srt:
        arabic_cues = read_srt(args.arabic_srt)
    elif args.skip_transcription:
        raise ValueError("--skip-transcription requires --arabic-srt")
    else:
        arabic_cues = Transcriber(settings).transcribe_movie(movie_path, arabic_srt, audio_track=args.audio_track)

    translator = SubtitleTranslator(settings, backend_name=backend)  # type: ignore[arg-type]
    english_cues, report = translator.translate(arabic_cues, polish=not args.no_polish)
    english_cues = apply_professional_formatting(english_cues, settings)
    write_srt(english_cues, output_srt)

    report_path = output_srt.with_suffix(".report.md")
    report_path.write_text(report.to_markdown(), encoding="utf-8")
    logging.info("Wrote English subtitles: %s", output_srt)
    logging.info("Wrote confidence report: %s", report_path)

    if args.burn or args.hard_burn:
        movie_output = output_srt.with_suffix(".subtitled.mp4")
        burn_subtitles(movie_path, output_srt, movie_output, hard=args.hard_burn)
        logging.info("Wrote subtitled movie: %s", movie_output)

    return output_srt


def main() -> None:
    parser = build_parser()
    run(parser.parse_args())


if __name__ == "__main__":
    main()
