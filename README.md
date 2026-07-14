# Egyptian Movie to High-Quality English Subtitle Generator

Production-oriented Python app for generating natural English subtitles for Egyptian Arabic movies. The goal is subtitle adaptation, not literal translation: preserve humor, sarcasm, emotion, insults, idioms, religious expressions, and scene context.

## Features

- Extracts movie audio with FFmpeg.
- Transcribes Egyptian Arabic with `faster-whisper` large-v3 when Arabic SRT is unavailable.
- Translates with rolling context windows.
- Supports local Ollama, local Hugging Face, OpenAI, and Gemini translation backends.
- Keeps timestamps and emits valid English SRT.
- Applies professional line wrapping: 42 characters per line, two lines max.
- Writes a confidence report.
- Optional Streamlit web interface.
- Optional soft subtitle embedding or hard burning through FFmpeg.
- Caches transcription and translation work for resume-friendly reruns.

## Legal Use

Use this only with media you own or are authorized to process. This project does not download media, bypass DRM, or redistribute copyrighted material.

## Requirements

- Python 3.11+
- FFmpeg on `PATH`, or set `FFMPEG_PATH` in `.env`
- An API key for your selected translation backend, unless using a local model
- GPU recommended for Whisper and local LLMs; CPU fallback is supported but slower
- On Windows with CUDA-enabled PyTorch, set `DEVICE=cuda`. The app adds PyTorch's CUDA DLL folder automatically for `faster-whisper`.
- For 8 GB GPUs, `WHISPER_COMPUTE_TYPE=int8_float16` is recommended.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

By default, `.env.example` uses the local `ollama` backend, which does not need an API key:

```env
BACKEND=ollama
OLLAMA_MODEL=llama3.1:8b
OLLAMA_URL=http://localhost:11434
```

Install Ollama, pull the model you want, then start the app:

```bash
ollama pull llama3.1:8b
streamlit run app.py
```

If you use OpenAI or Gemini instead, fill in `.env` with the provider key you need.

If OpenAI returns `401 invalid_api_key`, the key in `.env` is wrong, revoked, expired, or copied with extra characters. Create a fresh key from the OpenAI dashboard, replace `OPENAI_API_KEY`, save `.env`, and restart Streamlit.

For subtitle embedding or hard-burning, FFmpeg must be installed. If it is not on PATH, set the full executable path:

```env
FFMPEG_PATH=C:\ffmpeg\bin\ffmpeg.exe
```

## CLI Usage

Generate English subtitles from a movie:

```bash
python subtitle_generator.py movie.mp4 --backend openai
```

Translate an existing Arabic SRT:

```bash
python subtitle_generator.py movie.mp4 --arabic-srt movie_ar.srt --skip-transcription --backend openai
```

Create a subtitled movie:

```bash
python subtitle_generator.py movie.mp4 --arabic-srt movie_ar.srt --burn
```

Hard-burn subtitles:

```bash
python subtitle_generator.py movie.mp4 --arabic-srt movie_ar.srt --hard-burn
```

## Web App

```bash
streamlit run app.py
```

Upload a movie, optionally upload Arabic subtitles, select a backend, then download the English SRT and confidence report.

The web app is configured in `.streamlit/config.toml` with a 20 GB upload limit for full movie files. Change `server.maxUploadSize` there if you need a different limit.

For full-length movies, prefer the local path fields instead of browser upload. This avoids copying multi-GB files through Streamlit and is much more reliable.

## Backends

`ollama` uses a local Ollama model and needs no API key. `local` uses Hugging Face `transformers` text generation and also needs no provider API key, but the model must be installed or cached locally. `openai` and `gemini` are cloud API backends. `deepl` and `nllb` are included as explicit extension placeholders because they are useful fallback directions, but they need project-specific provider code before use.

## Output Files

For `movie.mp4`, default outputs are:

- `outputs/movie_ar.srt` if transcription runs
- `outputs/movie_en.srt`
- `outputs/movie_en.report.md`
- `outputs/movie_en.subtitled.mp4` when embedding is enabled

For large subtitled movie outputs, the Streamlit app shows the output path instead of loading the whole video into the browser download widget.

## Project Structure

```text
subtitle-generator/
├── app.py
├── cli.py
├── transcriber.py
├── translator.py
├── subtitle_formatter.py
├── ffmpeg_utils.py
├── config.py
├── prompts.py
├── models/
├── outputs/
├── tests/
├── requirements.txt
├── README.md
└── LICENSE
```

## Testing

```bash
pytest
```

The included tests cover SRT parsing, timestamp formatting, subtitle wrapping, and translation report formatting. Integration tests require FFmpeg and provider credentials.
