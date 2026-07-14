from __future__ import annotations

from pathlib import Path
import logging
import os
import shutil
import subprocess


LOGGER = logging.getLogger(__name__)


class FFmpegUnavailable(RuntimeError):
    pass


def get_ffmpeg_binary() -> str:
    configured = os.getenv("FFMPEG_PATH", "ffmpeg").strip().strip('"')
    if configured and configured.lower() != "ffmpeg":
        path = Path(configured)
        if path.exists():
            return str(path)
        raise FFmpegUnavailable(f"FFmpeg was not found at FFMPEG_PATH={configured!r}.")

    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FFmpegUnavailable(
        "FFmpeg is required for embedding/burning subtitles but was not found. "
        "Install FFmpeg or set FFMPEG_PATH in .env to the full path of ffmpeg.exe."
    )


def ensure_ffmpeg() -> None:
    get_ffmpeg_binary()


def run_ffmpeg(args: list[str]) -> None:
    ffmpeg = get_ffmpeg_binary()
    LOGGER.debug("Running ffmpeg: %s", " ".join(args))
    process = subprocess.run([ffmpeg, "-hide_banner", "-y", *args], text=True, capture_output=True)
    if process.returncode != 0:
        raise RuntimeError(process.stderr.strip() or "FFmpeg failed.")


def extract_audio(movie_path: Path, output_path: Path, audio_track: int | None = None) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = ["-i", str(movie_path)]
    if audio_track is not None:
        args += ["-map", f"0:a:{audio_track}"]
    args += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output_path)]
    run_ffmpeg(args)
    return output_path


def burn_subtitles(movie_path: Path, srt_path: Path, output_path: Path, hard: bool = False) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if hard:
        escaped = str(srt_path).replace("\\", "\\\\").replace(":", "\\:")
        args = ["-i", str(movie_path), "-vf", f"subtitles='{escaped}'", "-c:a", "copy", str(output_path)]
    else:
        args = [
            "-i",
            str(movie_path),
            "-i",
            str(srt_path),
            "-c",
            "copy",
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            str(output_path),
        ]
    run_ffmpeg(args)
    return output_path
