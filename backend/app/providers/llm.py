"""LLM access (Groq). Two calls are needed:

- `complete_json`: small, fast model, strict JSON schema output (query understanding)
- `stream`: answer model, tokens streamed as they are generated
"""

import json
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from groq import APIConnectionError, APIStatusError, APITimeoutError, AsyncGroq, RateLimitError

from app.core.errors import AppError

if TYPE_CHECKING:
    from groq.types.chat import ChatCompletionMessageParam

logger = logging.getLogger(__name__)

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str


@dataclass(slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, prompt: int | None, completion: int | None) -> None:
        self.prompt_tokens += prompt or 0
        self.completion_tokens += completion or 0


@dataclass(slots=True)
class StreamResult:
    """Filled in while the stream runs; read after it ends."""

    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class LLMRateLimitedError(LLMError):
    status_code = 429
    code = "llm_rate_limited"


class LLM(Protocol):
    async def complete_json(
        self, messages: Sequence[Message], schema: dict[str, Any], schema_name: str
    ) -> tuple[dict[str, Any], Usage]: ...

    def stream(self, messages: Sequence[Message], result: StreamResult) -> AsyncIterator[str]: ...


def _to_groq(messages: Sequence[Message]) -> "list[ChatCompletionMessageParam]":
    return [
        cast("ChatCompletionMessageParam", {"role": m.role, "content": m.content}) for m in messages
    ]


def _translate(exc: Exception) -> LLMError:
    if isinstance(exc, RateLimitError):
        return LLMRateLimitedError("The AI service is busy. Please try again in a moment.")
    if isinstance(exc, APITimeoutError):
        return LLMError("The AI service took too long to answer.")
    if isinstance(exc, APIConnectionError):
        return LLMError("Could not reach the AI service.")
    if isinstance(exc, APIStatusError):
        return LLMError(f"The AI service returned an error ({exc.status_code}).")
    return LLMError("The AI service failed.")


class GroqLLM:
    def __init__(
        self,
        api_key: str,
        *,
        parser_model: str,
        answer_model: str,
        timeout_s: float,
        max_answer_tokens: int,
        max_retries: int = 2,
    ) -> None:
        # The SDK retries connection errors, 429 and 5xx with backoff.
        self._client = AsyncGroq(api_key=api_key, timeout=timeout_s, max_retries=max_retries)
        self.parser_model = parser_model
        self.answer_model = answer_model
        self.max_answer_tokens = max_answer_tokens

    async def close(self) -> None:
        await self._client.close()

    async def complete_json(
        self, messages: Sequence[Message], schema: dict[str, Any], schema_name: str
    ) -> tuple[dict[str, Any], Usage]:
        try:
            response = await self._client.chat.completions.create(
                model=self.parser_model,
                messages=_to_groq(messages),
                response_format=cast(
                    Any,
                    {
                        "type": "json_schema",
                        "json_schema": {"name": schema_name, "schema": schema, "strict": True},
                    },
                ),
                reasoning_effort="low",
                temperature=0,
                max_completion_tokens=1024,
            )
        except Exception as exc:
            logger.warning("llm json call failed", extra={"error": type(exc).__name__})
            raise _translate(exc) from exc
        usage = Usage()
        if response.usage:
            usage.add(response.usage.prompt_tokens, response.usage.completion_tokens)
        content = response.choices[0].message.content or ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMError("The AI service returned malformed output.") from exc
        if not isinstance(data, dict):
            raise LLMError("The AI service returned malformed output.")
        return data, usage

    async def stream(self, messages: Sequence[Message], result: StreamResult) -> AsyncIterator[str]:
        try:
            stream = await self._client.chat.completions.create(
                model=self.answer_model,
                messages=_to_groq(messages),
                stream=True,
                reasoning_effort="low",
                include_reasoning=False,
                temperature=0.2,
                max_completion_tokens=self.max_answer_tokens,
            )
            async for chunk in stream:
                x_groq = getattr(chunk, "x_groq", None)
                if x_groq is not None and getattr(x_groq, "usage", None) is not None:
                    result.usage.add(x_groq.usage.prompt_tokens, x_groq.usage.completion_tokens)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    result.finish_reason = choice.finish_reason
                if choice.delta.content:
                    yield choice.delta.content
        except LLMError:
            raise
        except Exception as exc:
            logger.warning("llm stream failed", extra={"error": type(exc).__name__})
            raise _translate(exc) from exc
