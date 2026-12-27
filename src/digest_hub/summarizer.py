"""Optional LLM note refinement via lightweight httpx REST calls."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

from digest_hub.config import Config, resolve_prompt_template

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

MAP_SYSTEM_PROMPT = (
    "You are extracting structured notes from one sequential section of a longer document "
    "or transcript. Preserve concrete facts, concepts, equations (in LaTeX), and timestamps "
    "(if present). Be concise but do not drop important technical details. Keep the same "
    "language as the source."
)


class SummarizerError(RuntimeError):
    """Raised when an active LLM provider request fails."""


def split_into_chunks(text: str, max_chars: int) -> list[str]:
    """Split text into chunks of at most max_chars along paragraph/line boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = cleaned.split("\n\n")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            flush()
            # Split oversized paragraph by lines, then hard slices if needed
            lines = para.splitlines()
            buf: list[str] = []
            buf_len = 0
            for line in lines:
                if len(line) > max_chars:
                    if buf:
                        chunks.append("\n".join(buf))
                        buf = []
                        buf_len = 0
                    for start in range(0, len(line), max_chars):
                        chunks.append(line[start : start + max_chars])
                    continue
                added = len(line) + (1 if buf else 0)
                if buf_len + added > max_chars:
                    chunks.append("\n".join(buf))
                    buf = [line]
                    buf_len = len(line)
                else:
                    buf.append(line)
                    buf_len += added
            if buf:
                chunks.append("\n".join(buf))
            continue

        added = len(para) + (2 if current else 0)
        if current and current_len + added > max_chars:
            flush()
        current.append(para)
        current_len += len(para) + (2 if len(current) > 1 else 0)

    flush()
    return chunks


class Summarizer:
    """Optional Gemini / OpenAI-compatible REST summarizer with map-reduce chunking."""

    def __init__(
        self,
        config: Config,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._client = client

    def resolve_provider(self) -> tuple[str, str, str] | None:
        """Return (provider, api_key, model) or None when LLM is disabled or unconfigured."""
        llm = self.config.llm
        if not llm.enabled:
            logger.info("LLM refinement disabled; skipping note.md generation.")
            return None

        provider = (llm.provider or "auto").strip().lower()
        if provider == "auto":
            if llm.gemini_api_key:
                provider = "gemini"
            elif llm.openai_api_key:
                provider = "openai"
            else:
                logger.info(
                    "No LLM API key configured; skipping note.md (raw.md saved cleanly)."
                )
                return None

        if provider == "gemini":
            if not llm.gemini_api_key:
                logger.info("GEMINI_API_KEY not set; skipping note.md.")
                return None
            return ("gemini", llm.gemini_api_key, llm.model or DEFAULT_GEMINI_MODEL)

        if provider == "openai":
            if not llm.openai_api_key:
                logger.info("OPENAI_API_KEY not set; skipping note.md.")
                return None
            return ("openai", llm.openai_api_key, llm.model or DEFAULT_OPENAI_MODEL)

        logger.warning("Unknown LLM provider '%s'; skipping note.md.", provider)
        return None

    def _call_gemini(
        self,
        http_client: httpx.Client,
        api_key: str,
        model: str,
        system_prompt: str,
        user_content: str,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generationConfig": {"temperature": self.config.llm.temperature},
        }
        try:
            response = http_client.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise SummarizerError(f"Gemini API request failed: {exc}") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise SummarizerError(f"Gemini API returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise SummarizerError("Gemini API returned empty text.")
        return text

    def _call_openai(
        self,
        http_client: httpx.Client,
        api_key: str,
        model: str,
        system_prompt: str,
        user_content: str,
    ) -> str:
        base_url = self.config.llm.openai_base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "temperature": self.config.llm.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        try:
            response = http_client.post(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise SummarizerError(f"OpenAI-compatible API request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise SummarizerError(f"OpenAI-compatible API returned no choices: {data}")
        content = choices[0].get("message", {}).get("content", "")
        text = str(content).strip()
        if not text:
            raise SummarizerError("OpenAI-compatible API returned empty content.")
        return text

    def _invoke(
        self,
        http_client: httpx.Client,
        provider: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_content: str,
    ) -> str:
        if provider == "gemini":
            return self._call_gemini(http_client, api_key, model, system_prompt, user_content)
        return self._call_openai(http_client, api_key, model, system_prompt, user_content)

    def summarize(
        self,
        raw_markdown: str,
        prompt_kind: str = "default",
        title: str | None = None,
    ) -> str | None:
        """Produce structured note.md content, or return None when LLM is disabled/unconfigured."""
        resolved = self.resolve_provider()
        if resolved is None:
            return None

        provider, api_key, model = resolved
        system_prompt = resolve_prompt_template(prompt_kind, self.config.drive_root)
        max_chars = max(500, self.config.llm.max_chars_per_call)

        close_client = self._client is None
        http_client = self._client or httpx.Client(timeout=self.config.llm.timeout_seconds)
        try:
            chunks = split_into_chunks(raw_markdown, max_chars)
            if not chunks:
                return None

            if len(chunks) == 1:
                result = self._invoke(
                    http_client, provider, api_key, model, system_prompt, chunks[0]
                )
                return result.rstrip() + "\n"

            logger.info(
                "Input length (%d chars) exceeds %d; running map-reduce over %d chunks.",
                len(raw_markdown),
                max_chars,
                len(chunks),
            )
            partial_notes: list[str] = []
            total = len(chunks)
            for idx, chunk in enumerate(chunks, start=1):
                header = f"Document title: {title}\n" if title else ""
                chunk_prompt = f"{header}Section {idx} of {total}:\n\n{chunk}"
                partial = self._invoke(
                    http_client, provider, api_key, model, MAP_SYSTEM_PROMPT, chunk_prompt
                )
                partial_notes.append(f"## Part {idx}/{total}\n\n{partial}")

            combined = "\n\n".join(partial_notes)
            # Recursive reduction if the concatenated partials still exceed max_chars
            depth = 0
            while len(combined) > max_chars and depth < 3:
                depth += 1
                sub_chunks = split_into_chunks(combined, max_chars)
                if len(sub_chunks) <= 1:
                    break
                reduced: list[str] = []
                for idx, sub in enumerate(sub_chunks, start=1):
                    part = self._invoke(
                        http_client,
                        provider,
                        api_key,
                        model,
                        MAP_SYSTEM_PROMPT,
                        f"Condensed group {idx}/{len(sub_chunks)}:\n\n{sub}",
                    )
                    reduced.append(part)
                combined = "\n\n".join(reduced)

            final_input = (
                "Below are sequential section notes extracted from the full source. "
                "Synthesize them into one cohesive, well-structured final Markdown note "
                "following the system instructions.\n\n"
                f"{combined}"
            )
            result = self._invoke(
                http_client, provider, api_key, model, system_prompt, final_input
            )
            return result.rstrip() + "\n"
        finally:
            if close_client:
                http_client.close()
