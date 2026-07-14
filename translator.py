from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import logging
import os
import urllib.error
import urllib.request
from typing import Protocol

from config import BackendName, Settings
from models import SubtitleCue
from prompts import POLISH_PROMPT, SYSTEM_PROMPT, TRANSLATION_JSON_INSTRUCTIONS


LOGGER = logging.getLogger(__name__)


class CredentialError(RuntimeError):
    pass


@dataclass(frozen=True)
class TranslationReport:
    backend: str
    model: str
    average_confidence: float
    low_confidence_indices: list[int]
    notes: list[str]

    def to_markdown(self) -> str:
        lines = [
            "# Translation Confidence Report",
            "",
            f"- Backend: {self.backend}",
            f"- Model: {self.model}",
            f"- Average confidence: {self.average_confidence:.2f}",
            f"- Low-confidence cues: {', '.join(map(str, self.low_confidence_indices)) or 'None'}",
        ]
        if self.notes:
            lines += ["", "## Notes", *[f"- {note}" for note in self.notes]]
        return "\n".join(lines) + "\n"


class TranslationBackend(Protocol):
    name: str
    model: str

    def translate_batch(self, cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        ...

    def polish_batch(self, cues: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        ...


def _json_payload(cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> str:
    payload = {
        "previous_context": [{"index": c.index, "text": c.text} for c in previous],
        "dialogue_to_translate": [{"index": c.index, "text": c.text} for c in cues],
        "next_context": [{"index": c.index, "text": c.text} for c in next_],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _parse_translation_response(raw: str, source: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.removeprefix("json").strip()
    if not raw.startswith("{"):
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            raw = raw[start : end + 1]
    data = json.loads(raw)
    by_index = {int(item["index"]): item for item in data.get("translations", [])}
    translated: list[SubtitleCue] = []
    for cue in source:
        item = by_index.get(cue.index, {})
        translated.append(
            SubtitleCue(
                index=cue.index,
                start=cue.start,
                end=cue.end,
                text=str(item.get("text", cue.text)).strip(),
                confidence=float(item.get("confidence", 0.5)),
            )
        )
    return translated, [str(note) for note in data.get("notes", [])]


class OpenAIBackend:
    name = "openai"

    def __init__(self, settings: Settings):
        self.model = settings.openai_model

    def translate_batch(self, cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{TRANSLATION_JSON_INSTRUCTIONS}\n\nTranslate this batch:\n{_json_payload(cues, previous, next_)}"
        return _parse_translation_response(self._complete(prompt), cues)

    def polish_batch(self, cues: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{TRANSLATION_JSON_INSTRUCTIONS}\n\n{POLISH_PROMPT}\n\nPolish this batch:\n{_json_payload(cues, [], [])}"
        return _parse_translation_response(self._complete(prompt), cues)

    def _complete(self, prompt: str) -> str:
        from openai import AuthenticationError, OpenAI, OpenAIError

        client = OpenAI()
        try:
            response = client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.35,
            )
        except AuthenticationError as exc:
            raise CredentialError(
                "OpenAI rejected the API key. Create a new key at https://platform.openai.com/api-keys, "
                "put it in .env as OPENAI_API_KEY, then restart Streamlit."
            ) from exc
        except OpenAIError as exc:
            raise RuntimeError(f"OpenAI translation request failed: {exc}") from exc
        return response.output_text


class GeminiBackend:
    name = "gemini"

    def __init__(self, settings: Settings):
        self.model = settings.gemini_model

    def translate_batch(self, cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{TRANSLATION_JSON_INSTRUCTIONS}\n\nTranslate this batch:\n{_json_payload(cues, previous, next_)}"
        return _parse_translation_response(self._complete(prompt), cues)

    def polish_batch(self, cues: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{TRANSLATION_JSON_INSTRUCTIONS}\n\n{POLISH_PROMPT}\n\nPolish this batch:\n{_json_payload(cues, [], [])}"
        return _parse_translation_response(self._complete(prompt), cues)

    def _complete(self, prompt: str) -> str:
        import google.generativeai as genai

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
        model = genai.GenerativeModel(self.model, system_instruction=SYSTEM_PROMPT)
        response = model.generate_content(prompt)
        return response.text


class OllamaBackend:
    name = "ollama"

    def __init__(self, settings: Settings):
        self.model = settings.ollama_model
        self.url = settings.ollama_url.rstrip("/")

    def translate_batch(self, cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{SYSTEM_PROMPT}\n\n{TRANSLATION_JSON_INSTRUCTIONS}\n\nTranslate this batch:\n{_json_payload(cues, previous, next_)}"
        return _parse_translation_response(self._complete(prompt), cues)

    def polish_batch(self, cues: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{SYSTEM_PROMPT}\n\n{TRANSLATION_JSON_INSTRUCTIONS}\n\n{POLISH_PROMPT}\n\nPolish this batch:\n{_json_payload(cues, [], [])}"
        return _parse_translation_response(self._complete(prompt), cues)

    def _complete(self, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Could not reach Ollama. Start Ollama, pull a model, and set OLLAMA_MODEL in .env. "
                "Example: ollama pull llama3.1:8b"
            ) from exc
        return str(data.get("response", "")).strip()


class LocalBackend:
    name = "local"

    def __init__(self, settings: Settings):
        self.model = settings.local_model
        self._generator = None

    def translate_batch(self, cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{SYSTEM_PROMPT}\n\n{TRANSLATION_JSON_INSTRUCTIONS}\n\nTranslate this batch:\n{_json_payload(cues, previous, next_)}"
        return _parse_translation_response(self._complete(prompt), cues)

    def polish_batch(self, cues: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        prompt = f"{SYSTEM_PROMPT}\n\n{TRANSLATION_JSON_INSTRUCTIONS}\n\n{POLISH_PROMPT}\n\nPolish this batch:\n{_json_payload(cues, [], [])}"
        return _parse_translation_response(self._complete(prompt), cues)

    def _complete(self, prompt: str) -> str:
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Install transformers and torch to use the local backend.") from exc

        if self._generator is None:
            self._generator = pipeline("text-generation", model=self.model, device_map="auto")
        output = self._generator(prompt, max_new_tokens=1200, do_sample=False)[0]["generated_text"]
        return output[len(prompt) :].strip()


class PlaceholderFallbackBackend:
    def __init__(self, name: BackendName, model: str):
        self.name = name
        self.model = model

    def translate_batch(self, cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        raise RuntimeError(
            f"The {self.name} backend is configured as a placeholder. Use openai, gemini, or local, "
            "or extend translator.py with your API credentials and provider call."
        )

    def polish_batch(self, cues: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        return cues, []


def make_backend(name: BackendName, settings: Settings) -> TranslationBackend:
    if name == "openai":
        return OpenAIBackend(settings)
    if name == "gemini":
        return GeminiBackend(settings)
    if name == "ollama":
        return OllamaBackend(settings)
    if name == "local":
        return LocalBackend(settings)
    if name == "deepl":
        return PlaceholderFallbackBackend("deepl", "deepl-api")
    if name == "nllb":
        return PlaceholderFallbackBackend("nllb", "facebook/nllb-200-distilled-600M")
    raise ValueError(f"Unsupported backend: {name}")


def validate_backend_credentials(name: BackendName) -> None:
    if name == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise CredentialError("OPENAI_API_KEY is missing from .env.")
        try:
            from openai import AuthenticationError, OpenAI, OpenAIError

            OpenAI(timeout=15).models.list()
        except AuthenticationError as exc:
            raise CredentialError(
                "OpenAI rejected the API key. Create a new key at https://platform.openai.com/api-keys, "
                "put it in .env as OPENAI_API_KEY, then restart Streamlit."
            ) from exc
        except OpenAIError as exc:
            raise RuntimeError(f"OpenAI credential preflight failed: {exc}") from exc
    elif name == "gemini":
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise CredentialError("GEMINI_API_KEY or GOOGLE_API_KEY is missing from .env.")
    elif name == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        try:
            with urllib.request.urlopen(f"{url}/api/tags", timeout=5) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Ollama is not reachable. Install/start Ollama, then run `ollama pull "
                f"{model}` or set OLLAMA_MODEL to a model you already have."
            ) from exc

        installed = {item.get("name") for item in data.get("models", [])}
        if model not in installed:
            raise RuntimeError(
                f"Ollama is running, but model `{model}` is not installed. Run `ollama pull {model}` "
                "or change OLLAMA_MODEL in .env."
            )


class SubtitleTranslator:
    def __init__(self, settings: Settings, backend_name: BackendName | None = None):
        self.settings = settings
        self.backend = make_backend(backend_name or settings.backend, settings)
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)

    def translate(self, cues: list[SubtitleCue], polish: bool = True) -> tuple[list[SubtitleCue], TranslationReport]:
        translated: list[SubtitleCue] = []
        notes: list[str] = []
        chunk_size = self.settings.translation_chunk_size
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None

        chunk_starts = range(0, len(cues), chunk_size)
        iterator = tqdm(chunk_starts, desc="Translating subtitle chunks") if tqdm else chunk_starts
        for start in iterator:
            chunk = cues[start : start + chunk_size]
            previous = cues[max(0, start - self.settings.context_window) : start]
            next_ = cues[start + chunk_size : start + chunk_size + self.settings.context_window]
            batch, batch_notes = self._cached_translate(chunk, previous, next_)
            translated.extend(batch)
            notes.extend(batch_notes)

        if polish:
            translated, polish_notes = self._polish(translated)
            notes.extend(polish_notes)

        confidences = [cue.confidence or 0.5 for cue in translated]
        report = TranslationReport(
            backend=self.backend.name,
            model=self.backend.model,
            average_confidence=sum(confidences) / len(confidences) if confidences else 0.0,
            low_confidence_indices=[cue.index for cue in translated if (cue.confidence or 0.0) < 0.7],
            notes=notes,
        )
        return translated, report

    def _cached_translate(self, cues: list[SubtitleCue], previous: list[SubtitleCue], next_: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        key = hashlib.sha256(
            (self.backend.name + self.backend.model + _json_payload(cues, previous, next_)).encode()
        ).hexdigest()[:24]
        path = self.settings.cache_dir / f"{key}.translation.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return [SubtitleCue(**item) for item in data["cues"]], data.get("notes", [])

        translated, notes = self.backend.translate_batch(cues, previous, next_)
        path.write_text(
            json.dumps({"cues": [cue.__dict__ for cue in translated], "notes": notes}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return translated, notes

    def _polish(self, cues: list[SubtitleCue]) -> tuple[list[SubtitleCue], list[str]]:
        if self.backend.name not in {"openai", "gemini", "local"}:
            return cues, []
        try:
            polished, notes = self.backend.polish_batch(cues)
        except Exception:
            LOGGER.warning("Polish pass failed; keeping first translation.", exc_info=True)
            return cues, []
        if len(polished) != len(cues):
            return cues, notes
        return [
            SubtitleCue(c.index, c.start, c.end, p.text, confidence=max(c.confidence or 0.5, p.confidence or 0.5))
            for c, p in zip(cues, polished)
        ], notes
