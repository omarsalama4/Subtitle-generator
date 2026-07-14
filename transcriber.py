from __future__ import annotations

from pathlib import Path
import hashlib
import json
import logging
import os
import platform
from typing import Any

from config import Settings
from models import SubtitleCue
from subtitle_formatter import write_srt


LOGGER = logging.getLogger(__name__)


def _cache_key(path: Path, settings: Settings) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{settings.whisper_model}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


class Transcriber:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)

    def transcribe_movie(self, movie_path: Path, output_srt: Path, audio_track: int | None = None) -> list[SubtitleCue]:
        key = _cache_key(movie_path, self.settings)
        cached_json = self.settings.cache_dir / f"{key}.transcription.json"
        cached_srt = self.settings.cache_dir / f"{key}.ar.srt"
        if cached_json.exists() and cached_srt.exists():
            LOGGER.info("Using cached Arabic transcription: %s", cached_srt)
            cues = [SubtitleCue(**item) for item in json.loads(cached_json.read_text(encoding="utf-8"))]
            write_srt(cues, output_srt)
            return cues

        if audio_track is not None:
            LOGGER.info("audio_track is ignored when transcribing directly from the movie file")

        cues = self._transcribe_audio(movie_path)
        write_srt(cues, output_srt)
        write_srt(cues, cached_srt)
        cached_json.write_text(json.dumps([cue.__dict__ for cue in cues], ensure_ascii=False, indent=2), encoding="utf-8")
        return cues

    def _transcribe_audio(self, input_path: Path) -> list[SubtitleCue]:
        self._add_windows_cuda_dll_paths()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Install faster-whisper to transcribe audio, or pass --arabic-srt to skip transcription."
            ) from exc

        requested_device = self.settings.device.lower()
        if requested_device == "auto":
            requested_device = "cuda" if self._cuda_looks_available() else "cpu"

        try:
            return self._run_whisper(input_path, WhisperModel, requested_device)
        except Exception as exc:
            if requested_device == "cpu":
                raise
            LOGGER.warning(
                "CUDA transcription failed (%s). Falling back to CPU. "
                "Set DEVICE=cpu in .env to avoid trying CUDA.",
                exc,
                exc_info=True,
            )
            return self._run_whisper(input_path, WhisperModel, "cpu")

    def _run_whisper(self, input_path: Path, whisper_model_class: Any, device: str) -> list[SubtitleCue]:
        compute_type = self._compute_type_for(device)
        LOGGER.info("Loading Whisper model %s on %s with compute_type=%s", self.settings.whisper_model, device, compute_type)
        model = whisper_model_class(self.settings.whisper_model, device=device, compute_type=compute_type)
        segments, _info = model.transcribe(
            str(input_path),
            language="ar",
            vad_filter=True,
            beam_size=5,
            word_timestamps=False,
        )
        cues: list[SubtitleCue] = []
        for i, seg in enumerate(segments, start=1):
            text = seg.text.strip()
            if text:
                cues.append(SubtitleCue(index=i, start=float(seg.start), end=float(seg.end), text=text))
        return cues

    def _cuda_looks_available(self) -> bool:
        self._add_windows_cuda_dll_paths()
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _compute_type_for(self, device: str) -> str:
        configured = self.settings.whisper_compute_type.lower()
        if configured != "auto":
            return configured
        return "int8_float16" if device == "cuda" else "int8"

    def _add_windows_cuda_dll_paths(self) -> None:
        if platform.system() != "Windows" or not hasattr(os, "add_dll_directory"):
            return
        try:
            import torch
        except Exception:
            return

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            os.add_dll_directory(str(torch_lib))
