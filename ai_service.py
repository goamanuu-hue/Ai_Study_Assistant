"""Centralized Groq chat-completion service with model validation and safe errors."""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)


load_dotenv(Path(__file__).parent / ".env")


class AIServiceError(RuntimeError):
    """Friendly, user-displayable AI provider error."""


@dataclass(frozen=True)
class AIResponse:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class GroqAIService:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 30,
        max_retries: int = 2,
        client: Any = None,
    ):
        if not api_key.strip():
            raise AIServiceError(
                "Groq API key is missing. Add GROQ_API_KEY to the project .env file."
            )
        if not model.strip() or model.strip() == "your_supported_groq_model":
            raise AIServiceError(
                "Set GROQ_MODEL in .env to an active text-generation model from "
                "https://console.groq.com/docs/models."
            )
        self.model = model.strip()
        self.client = client or Groq(
            api_key=api_key.strip(),
            timeout=timeout,
            max_retries=0,
        )
        self.max_retries = max_retries
        self._model_validated = False

    def _validate_model(self) -> None:
        if self._model_validated:
            return
        for attempt in range(self.max_retries + 1):
            try:
                available_models = {
                    model.id for model in self.client.models.list().data
                }
                break
            except Exception as exc:
                retry_delay = self._retry_delay(exc, attempt)
                if retry_delay is None:
                    raise self._friendly_error(exc) from exc
                time.sleep(retry_delay)
        else:
            raise AIServiceError(
                "Could not verify the Groq model. Please check your connection and try again."
            )
        if self.model not in available_models:
            raise AIServiceError(
                f"The configured Groq model '{self.model}' is not currently available "
                "for this API key. Choose an active text-generation model from "
                "https://console.groq.com/docs/models and update GROQ_MODEL in .env."
            )
        self._model_validated = True

    def generate(self, prompt: str, max_output_tokens: int | None = None) -> AIResponse:
        if not prompt.strip():
            raise AIServiceError("The AI request was empty. Please try again.")
        self._validate_model()

        request_options = {}
        if max_output_tokens is not None:
            request_options["max_completion_tokens"] = max_output_tokens

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    **request_options,
                )
                text = response.choices[0].message.content
                if not isinstance(text, str) or not text.strip():
                    raise AIServiceError("Groq returned an empty response. Please try again.")
                usage = getattr(response, "usage", None)
                return AIResponse(
                    text=text.strip(),
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                    total_tokens=getattr(usage, "total_tokens", None),
                )
            except AIServiceError:
                raise
            except Exception as exc:
                retry_delay = self._retry_delay(exc, attempt)
                if retry_delay is None:
                    raise self._friendly_error(exc) from exc
                time.sleep(retry_delay)

        raise AIServiceError(
            "Groq is temporarily unavailable. Please wait a moment and try again."
        )

    def _retry_delay(self, error: Exception, attempt: int) -> float | None:
        if attempt >= self.max_retries:
            return None
        if isinstance(error, (APIConnectionError, APITimeoutError)):
            return min(0.5 * (2**attempt), 2)
        if isinstance(error, APIStatusError) and error.status_code >= 500:
            return min(0.5 * (2**attempt), 2)
        if isinstance(error, RateLimitError):
            retry_after = getattr(error, "response", None)
            headers = getattr(retry_after, "headers", {}) if retry_after else {}
            try:
                delay = float(headers.get("retry-after", 0.5 * (2**attempt)))
            except (TypeError, ValueError):
                delay = 0.5 * (2**attempt)
            return min(max(delay, 0), 2)
        return None

    @staticmethod
    def _friendly_error(error: Exception) -> AIServiceError:
        if isinstance(error, AuthenticationError):
            message = "Groq rejected the API key. Check GROQ_API_KEY in your .env file."
        elif isinstance(error, RateLimitError):
            message = "Groq rate limit reached. Wait briefly or check your Groq plan limits."
        elif isinstance(error, NotFoundError):
            message = (
                "The configured Groq model is unavailable. Select an active model and "
                "update GROQ_MODEL in .env."
            )
        elif isinstance(error, BadRequestError):
            message = (
                "Groq could not process this request. Check the configured model and "
                "try a shorter prompt."
            )
        elif isinstance(error, APITimeoutError):
            message = "The Groq request timed out. Check your connection and try again."
        elif isinstance(error, APIConnectionError):
            message = "Could not connect to Groq. Check your internet connection and try again."
        elif isinstance(error, APIStatusError) and error.status_code >= 500:
            message = "Groq is temporarily unavailable. Please try again shortly."
        elif isinstance(error, APIStatusError):
            message = "Groq could not complete the request. Check your model and API settings."
        else:
            message = "The AI service encountered an unexpected error. Please try again."
        return AIServiceError(message)


def create_ai_service() -> GroqAIService | None:
    """Create the configured service; return None when no key has been provided."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("GROQ_MODEL", "").strip()
    return GroqAIService(api_key=api_key, model=model)
