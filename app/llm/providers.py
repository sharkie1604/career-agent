"""HTTPX + Tenacity BYOK adapters for OpenAI-compatible, Gemini, and Anthropic APIs."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from pydantic import BaseModel
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from app.llm.base import (
    LLMAuthError,
    LLMInvalidRequestError,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
)

OPENAI_COMPATIBLE_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"

_DEFAULT_TIMEOUT = httpx.Timeout(timeout=60.0, connect=5.0)


def _is_retryable_exc(exc: BaseException) -> bool:
    """Retry only transient network/transport errors, 429 rate limits, and 5xx failures."""
    if isinstance(exc, httpx.TransportError | httpx.TimeoutException | LLMRateLimitError):
        return True
    if isinstance(exc, LLMProviderError):
        return exc.status_code is None or exc.status_code >= 500
    return False


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:300] or f"HTTP {response.status_code}"

    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if data.get("message"):
            return str(data["message"])
    return response.text[:300] or f"HTTP {response.status_code}"


def _map_http_error(provider: str, response: httpx.Response, api_key: str) -> Exception:
    detail = _extract_error_message(response)
    code = response.status_code
    secrets = (api_key,) if api_key else ()
    if code in {401, 403}:
        return LLMAuthError(
            f"{provider} authentication failed ({code}): {detail}",
            provider=provider,
            status_code=code,
            extra_secrets=secrets,
        )
    if code == 429:
        return LLMRateLimitError(
            f"{provider} rate limit exceeded (429): {detail}",
            provider=provider,
            status_code=code,
            extra_secrets=secrets,
        )
    if 400 <= code < 500:
        return LLMInvalidRequestError(
            f"{provider} rejected request ({code}): {detail}",
            provider=provider,
            status_code=code,
            extra_secrets=secrets,
        )
    return LLMProviderError(
        f"{provider} upstream error ({code}): {detail}",
        provider=provider,
        status_code=code,
        extra_secrets=secrets,
    )


def _safe_parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except ValueError:
            return {"raw": raw}
    return {}


class _BaseHTTPClient:
    """Shared async HTTP + selective retry scaffolding for BYOK LLM providers."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str,
        model: str,
        base_url: str,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        retry_wait_initial: float = 0.5,
    ) -> None:
        self.provider = provider
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._max_attempts = max(1, max_attempts)
        self._retry_wait_initial = max(0.0, retry_wait_initial)

    async def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        async def _attempt() -> dict[str, Any]:
            async with httpx.AsyncClient(
                timeout=_DEFAULT_TIMEOUT,
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
            if response.status_code >= 400:
                raise _map_http_error(self.provider, response, self._api_key)
            try:
                data = response.json()
            except ValueError as exc:
                raise LLMProviderError(
                    f"{self.provider} returned invalid JSON",
                    provider=self.provider,
                    status_code=response.status_code,
                    extra_secrets=(self._api_key,),
                ) from exc
            if not isinstance(data, dict):
                raise LLMProviderError(
                    f"{self.provider} returned unexpected payload type",
                    provider=self.provider,
                    status_code=response.status_code,
                    extra_secrets=(self._api_key,),
                )
            return data

        return await self._with_retry(_attempt)

    async def _with_retry(self, fn: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(_is_retryable_exc),
                stop=stop_after_attempt(self._max_attempts),
                wait=wait_exponential_jitter(
                    multiplier=self._retry_wait_initial,
                    max=max(self._retry_wait_initial, 6.0),
                ),
                reraise=True,
            ):
                with attempt:
                    return await fn()
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise LLMProviderError(
                f"{self.provider} network error: {type(exc).__name__}",
                provider=self.provider,
                extra_secrets=(self._api_key,),
            ) from exc
        raise AssertionError("Unreachable retry loop exit")


class OpenAICompatibleClient(_BaseHTTPClient):
    """Adapter for OpenAI, Groq, OpenRouter, and Ollama chat-completions APIs."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str,
        model: str,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        retry_wait_initial: float = 0.5,
    ) -> None:
        resolved_base = base_url or OPENAI_COMPATIBLE_BASE_URLS.get(
            provider,
            OPENAI_COMPATIBLE_BASE_URLS["openai"],
        )
        super().__init__(
            provider=provider,
            api_key=api_key,
            model=model,
            base_url=resolved_base,
            transport=transport,
            max_attempts=max_attempts,
            retry_wait_initial=retry_wait_initial,
        )

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        formatted_msgs: list[dict[str, Any]] = []
        for msg in messages:
            item: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id is not None:
                item["tool_call_id"] = msg.tool_call_id
            if msg.name is not None:
                item["name"] = msg.name
            formatted_msgs.append(item)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted_msgs,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "schema": response_schema.model_json_schema(),
                    "strict": True,
                },
            }
        for opt_key in ("temperature", "max_tokens", "top_p"):
            if opt_key in opts and opts[opt_key] is not None:
                payload[opt_key] = opts[opt_key]

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        data = await self._post_json(
            f"{self.base_url}/chat/completions",
            headers=headers,
            payload=payload,
        )

        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError(
                f"{self.provider} returned empty choices",
                provider=self.provider,
                extra_secrets=(self._api_key,),
            )

        choice = choices[0]
        raw_msg = choice.get("message") or {}
        tool_calls: list[LLMToolCall] = []
        for raw_tc in raw_msg.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            tool_calls.append(
                LLMToolCall(
                    id=str(raw_tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=_safe_parse_json_dict(fn.get("arguments")),
                )
            )

        raw_usage = data.get("usage") or {}
        in_tok = int(raw_usage.get("prompt_tokens") or 0)
        out_tok = int(raw_usage.get("completion_tokens") or 0)
        tot_tok = int(raw_usage.get("total_tokens") or (in_tok + out_tok))

        return LLMResponse(
            content=raw_msg.get("content"),
            tool_calls=tool_calls,
            model=str(data.get("model") or self.model),
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
            ),
            finish_reason=choice.get("finish_reason"),
        )


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip JSON Schema keywords (`$defs`, `additionalProperties`) unsupported by Gemini."""
    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in {"$schema", "$defs", "additionalProperties", "title"}:
            continue
        if isinstance(v, dict):
            cleaned[k] = _sanitize_gemini_schema(v)
        elif isinstance(v, list):
            cleaned[k] = [
                _sanitize_gemini_schema(item) if isinstance(item, dict) else item
                for item in v
            ]
        else:
            cleaned[k] = v
    return cleaned


class GeminiClient(_BaseHTTPClient):
    """Native Google Gemini REST adapter (`models/{model}:generateContent`)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        retry_wait_initial: float = 0.5,
    ) -> None:
        super().__init__(
            provider="gemini",
            api_key=api_key,
            model=model,
            base_url=base_url or DEFAULT_GEMINI_BASE_URL,
            transport=transport,
            max_attempts=max_attempts,
            retry_wait_initial=retry_wait_initial,
        )

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue

            if msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content or ""}]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif msg.role == "tool":
                resp_obj = _safe_parse_json_dict(msg.content) if msg.content else {}
                if not resp_obj and msg.content is not None:
                    resp_obj = {"output": msg.content}
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.name or msg.tool_call_id or "tool",
                                    "response": resp_obj,
                                }
                            }
                        ],
                    }
                )

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": _sanitize_gemini_schema(t.parameters),
                        }
                        for t in tools
                    ]
                }
            ]

        gen_cfg: dict[str, Any] = {}
        if "temperature" in opts and opts["temperature"] is not None:
            gen_cfg["temperature"] = opts["temperature"]
        if "max_tokens" in opts and opts["max_tokens"] is not None:
            gen_cfg["maxOutputTokens"] = opts["max_tokens"]
        if response_schema is not None:
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseSchema"] = _sanitize_gemini_schema(
                response_schema.model_json_schema()
            )
        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        data = await self._post_json(url, headers=headers, payload=payload)

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError(
                "gemini returned empty candidates",
                provider="gemini",
                extra_secrets=(self._api_key,),
            )

        cand = candidates[0]
        parts_out = (cand.get("content") or {}).get("parts") or []
        text_chunks: list[str] = []
        tool_calls: list[LLMToolCall] = []

        for idx, part in enumerate(parts_out):
            if "text" in part and part["text"] is not None:
                text_chunks.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"] or {}
                tool_calls.append(
                    LLMToolCall(
                        id=str(fc.get("id") or f"gemini_call_{idx}"),
                        name=str(fc.get("name") or ""),
                        arguments=_safe_parse_json_dict(fc.get("args")),
                    )
                )

        usage_meta = data.get("usageMetadata") or {}
        in_tok = int(usage_meta.get("promptTokenCount") or 0)
        out_tok = int(usage_meta.get("candidatesTokenCount") or 0)
        tot_tok = int(usage_meta.get("totalTokenCount") or (in_tok + out_tok))

        return LLMResponse(
            content="\n".join(text_chunks) if text_chunks else None,
            tool_calls=tool_calls,
            model=self.model,
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
            ),
            finish_reason=cand.get("finishReason"),
        )


class AnthropicClient(_BaseHTTPClient):
    """Adapter for Anthropic Messages API (`/v1/messages`)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        retry_wait_initial: float = 0.5,
    ) -> None:
        super().__init__(
            provider="anthropic",
            api_key=api_key,
            model=model,
            base_url=base_url or DEFAULT_ANTHROPIC_BASE_URL,
            transport=transport,
            max_attempts=max_attempts,
            retry_wait_initial=retry_wait_initial,
        )

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue

            if msg.role == "user":
                converted.append({"role": "user", "content": msg.content or ""})
            elif msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                converted.append(
                    {"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]}
                )
            elif msg.role == "tool":
                tool_result_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "",
                    "content": msg.content or "",
                }
                if (
                    converted
                    and converted[-1]["role"] == "user"
                    and isinstance(converted[-1]["content"], list)
                ):
                    converted[-1]["content"].append(tool_result_block)
                else:
                    converted.append({"role": "user", "content": [tool_result_block]})

        if response_schema is not None:
            schema_json = json.dumps(response_schema.model_json_schema())
            system_parts.append(
                f"Respond strictly with valid JSON matching this schema: {schema_json}"
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(opts.get("max_tokens") or 1024),
            "messages": converted,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]
        if "temperature" in opts and opts["temperature"] is not None:
            payload["temperature"] = opts["temperature"]

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        data = await self._post_json(
            f"{self.base_url}/messages",
            headers=headers,
            payload=payload,
        )

        text_chunks: list[str] = []
        tool_calls: list[LLMToolCall] = []
        for block in data.get("content") or []:
            b_type = block.get("type")
            if b_type == "text" and block.get("text") is not None:
                text_chunks.append(str(block["text"]))
            elif b_type == "tool_use":
                tool_calls.append(
                    LLMToolCall(
                        id=str(block.get("id") or ""),
                        name=str(block.get("name") or ""),
                        arguments=_safe_parse_json_dict(block.get("input")),
                    )
                )

        raw_usage = data.get("usage") or {}
        in_tok = int(raw_usage.get("input_tokens") or 0)
        out_tok = int(raw_usage.get("output_tokens") or 0)

        return LLMResponse(
            content="\n".join(text_chunks) if text_chunks else None,
            tool_calls=tool_calls,
            model=str(data.get("model") or self.model),
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
            finish_reason=data.get("stop_reason"),
        )
