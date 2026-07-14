from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
import os


BackendName = Literal["openai", "gemini", "ollama", "local", "deepl", "nllb"]


@dataclass(frozen=True)
class Settings:
    output_dir: Path = Path("outputs")
    cache_dir: Path = Path(".cache/subtitle-generator")
    backend: BackendName = "ollama"
    openai_model: str = "gpt-4.1"
    gemini_model: str = "gemini-2.5-pro"
    ollama_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    local_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    ffmpeg_path: str = "ffmpeg"
    whisper_model: str = "large-v3"
    device: str = "auto"
    whisper_compute_type: str = "auto"
    translation_chunk_size: int = 18
    context_window: int = 4
    max_line_chars: int = 42
    max_lines: int = 2
    target_cps: float = 17.0


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        output_dir=Path(os.getenv("OUTPUT_DIR", "outputs")),
        cache_dir=Path(os.getenv("CACHE_DIR", ".cache/subtitle-generator")),
        backend=os.getenv("BACKEND", "ollama"),  # type: ignore[arg-type]
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-pro"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        local_model=os.getenv("LOCAL_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct"),
        ffmpeg_path=os.getenv("FFMPEG_PATH", "ffmpeg"),
        whisper_model=os.getenv("WHISPER_MODEL", "large-v3"),
        device=os.getenv("DEVICE", "auto"),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "auto"),
        translation_chunk_size=int(os.getenv("TRANSLATION_CHUNK_SIZE", "18")),
        context_window=int(os.getenv("CONTEXT_WINDOW", "4")),
        max_line_chars=int(os.getenv("MAX_LINE_CHARS", "42")),
        max_lines=int(os.getenv("MAX_LINES", "2")),
        target_cps=float(os.getenv("TARGET_CPS", "17.0")),
    )
