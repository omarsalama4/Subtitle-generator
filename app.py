from __future__ import annotations

from pathlib import Path
import os
import tempfile

import streamlit as st

from config import load_settings
from ffmpeg_utils import FFmpegUnavailable, burn_subtitles, ensure_ffmpeg
from subtitle_formatter import apply_professional_formatting, read_srt, write_srt
from transcriber import Transcriber
from translator import CredentialError, SubtitleTranslator, validate_backend_credentials


st.set_page_config(page_title="Egyptian Movie Subtitle Generator", layout="wide")
st.title("Egyptian Movie to English Subtitles")

settings = load_settings()
settings.output_dir.mkdir(parents=True, exist_ok=True)

movie_path_text = st.text_input("Movie file path on this computer", help="Best for large movies. Example: D:\\Movies\\film.mkv")
arabic_srt_path_text = st.text_input("Optional Arabic SRT path on this computer")
st.caption("For very large files, use local paths instead of browser uploads.")
movie_file = st.file_uploader("Or upload movie file", type=["mp4", "mkv", "avi", "mov"])
arabic_srt_file = st.file_uploader("Or upload optional Arabic SRT", type=["srt"])
backend_options = ["ollama", "local", "openai", "gemini", "deepl", "nllb"]
backend = st.selectbox(
    "Translation backend",
    backend_options,
    index=backend_options.index(settings.backend) if settings.backend in backend_options else 0,
)
if backend == "ollama":
    st.caption(f"Using local Ollama model `{settings.ollama_model}` at `{settings.ollama_url}`. No API key needed.")
if backend == "local":
    st.caption(f"Using local Hugging Face model `{settings.local_model}`. No API key needed, but the model must be installed or cached.")
polish = st.checkbox("Run polishing pass", value=True)
burn = st.checkbox("Create subtitled movie", value=False)
hard_burn = st.checkbox("Hard-burn subtitles", value=False, disabled=not burn)
if burn:
    try:
        ensure_ffmpeg()
    except FFmpegUnavailable as exc:
        st.warning(str(exc))

has_movie = bool(movie_path_text.strip()) or movie_file is not None
if backend == "openai" and not os.getenv("OPENAI_API_KEY"):
    st.warning("OPENAI_API_KEY is empty in .env. Translation will fail until you add it or choose another backend.")
if backend == "gemini" and not os.getenv("GEMINI_API_KEY"):
    st.warning("GEMINI_API_KEY is empty in .env. Translation will fail until you add it or choose another backend.")

if st.button("Generate subtitles", type="primary", disabled=not has_movie):
    try:
        validate_backend_credentials(backend)  # type: ignore[arg-type]
    except CredentialError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Translation backend preflight failed: {exc}")
        st.stop()

    progress = st.progress(0, text="Preparing files...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if movie_path_text.strip():
            movie_path = Path(movie_path_text.strip().strip('"')).expanduser()
            if not movie_path.exists():
                st.error(f"Movie path does not exist: {movie_path}")
                st.stop()
        else:
            movie_path = tmp_path / movie_file.name
            movie_path.write_bytes(movie_file.getbuffer())
        output_srt = settings.output_dir / f"{movie_path.stem}_en.srt"

        if arabic_srt_path_text.strip():
            ar_path = Path(arabic_srt_path_text.strip().strip('"')).expanduser()
            if not ar_path.exists():
                st.error(f"Arabic SRT path does not exist: {ar_path}")
                st.stop()
            arabic_cues = read_srt(ar_path)
        elif arabic_srt_file is not None:
            ar_path = tmp_path / arabic_srt_file.name
            ar_path.write_bytes(arabic_srt_file.getbuffer())
            arabic_cues = read_srt(ar_path)
        else:
            progress.progress(15, text="Transcribing Egyptian Arabic audio...")
            arabic_cues = Transcriber(settings).transcribe_movie(movie_path, settings.output_dir / f"{movie_path.stem}_ar.srt")

        progress.progress(45, text="Translating with context...")
        translator = SubtitleTranslator(settings, backend_name=backend)  # type: ignore[arg-type]
        try:
            english_cues, report = translator.translate(arabic_cues, polish=polish)
        except CredentialError as exc:
            st.error(str(exc))
            st.stop()

        progress.progress(75, text="Formatting subtitles...")
        english_cues = apply_professional_formatting(english_cues, settings)
        write_srt(english_cues, output_srt)
        report_path = output_srt.with_suffix(".report.md")
        report_path.write_text(report.to_markdown(), encoding="utf-8")

        subtitled_movie = None
        if burn:
            progress.progress(88, text="Embedding subtitles...")
            subtitled_movie = output_srt.with_suffix(".subtitled.mp4")
            try:
                burn_subtitles(movie_path, output_srt, subtitled_movie, hard=hard_burn)
            except FFmpegUnavailable as exc:
                st.error(str(exc))
                st.info(f"The English SRT was still created here: {output_srt.resolve()}")
                st.stop()

        progress.progress(100, text="Done")

    st.success("Subtitles generated.")
    st.download_button("Download English SRT", output_srt.read_bytes(), file_name=output_srt.name)
    st.download_button("Download confidence report", report_path.read_bytes(), file_name=report_path.name)
    if subtitled_movie and subtitled_movie.exists():
        st.info(f"Subtitled movie written to: {subtitled_movie.resolve()}")
        if subtitled_movie.stat().st_size <= 500 * 1024 * 1024:
            st.download_button("Download subtitled movie", subtitled_movie.read_bytes(), file_name=subtitled_movie.name)
        else:
            st.caption("The subtitled movie is larger than 500 MB, so it is not loaded into the browser download widget.")

    st.subheader("Preview")
    st.text(output_srt.read_text(encoding="utf-8")[:5000])
