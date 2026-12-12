"""HTTPX + Tenacity BYOK adapters for OpenAI-compatible, Gemini, and Anthropic APIs."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from pydantic import BaseModel

from app.llm.base import (
    LLMAuthError,
    LLMError,
    LLMInvalidRequestError,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
    normalize_tool_schema,
)
from app.llm.resilience import (
    CircuitBreakerRegistry,
    execute_llm_with_resilience,
)
from app.observability.logging import estimate_llm_cost_usd, log_llm_call

OPENAI_COMPATIBLE_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"

_DEFAULT_TIMEOUT = httpx.Timeout(timeout=60.0, connect=5.0)
_SUPPORTS_JSON_SCHEMA_RESPONSE_FORMAT = frozenset({"openai"})
_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")

_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
    }
)
_GEMINI_ALLOWED_FORMATS = frozenset(
    {"enum", "date-time", "float", "double", "int32", "int64", "byte"}
)

_GROQ_FUNCTION_TAG_PREFIX_RE = re.compile(
    r"<function=([a-zA-Z0-9_-]+)[>\s(]*",
    re.IGNORECASE,
)
_GROQ_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>\s*(\{.*\})\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)


def _extract_error_details(response: httpx.Response) -> tuple[str, str | None, str | None]:
    try:
        data = response.json()
    except ValueError:
        return (response.text[:300] or f"HTTP {response.status_code}"), None, None

    if isinstance(data, dict):
        err = data.get("error")
        upstream_code: str | None = None
        failed_generation: str | None = None
        detail: str | None = None

        if isinstance(err, dict):
            if err.get("message"):
                detail = str(err["message"])
            if err.get("code"):
                upstream_code = str(err["code"])
            if err.get("failed_generation") is not None:
                failed_generation = str(err["failed_generation"])
        elif isinstance(err, str):
            detail = err

        if upstream_code is None and data.get("code"):
            upstream_code = str(data["code"])
        if failed_generation is None and data.get("failed_generation") is not None:
            failed_generation = str(data["failed_generation"])
        if detail is None and data.get("message"):
            detail = str(data["message"])

        return (
            detail or response.text[:300] or f"HTTP {response.status_code}",
            upstream_code,
            failed_generation,
        )

    return (response.text[:300] or f"HTTP {response.status_code}"), None, None


def _map_http_error(provider: str, response: httpx.Response, api_key: str) -> Exception:
    detail, upstream_code, failed_generation = _extract_error_details(response)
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
        is_tool_use_failed = code == 400 and (
            upstream_code == "tool_use_failed" or "tool_use_failed" in detail.lower()
        )
        return LLMInvalidRequestError(
            f"{provider} rejected request ({code}): {detail}",
            provider=provider,
            status_code=code,
            error_code="tool_use_failed" if is_tool_use_failed else None,
            extra_secrets=secrets,
            failed_generation=failed_generation,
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


def _coerce_json_args_str(raw: Any) -> str:
    if isinstance(raw, dict):
        return json.dumps(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return json.dumps(parsed)
        except ValueError:
            pass
    return json.dumps({})


def _extract_first_json_object(raw_text: str) -> dict[str, Any] | None:
    start = raw_text.find("{")
    if start == -1:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(raw_text[start:])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _recover_groq_failed_generation(
    failed_generation: str,
    allowed_tool_names: set[str],
    model_name: str,
) -> LLMResponse | None:
    """Safely parse malformed Groq `<function=...>` tags or JSON from `failed_generation`."""
    raw = failed_generation.strip()
    if not raw:
        return None

    tag_match = _GROQ_FUNCTION_TAG_PREFIX_RE.search(raw)
    if tag_match:
        fn_name = tag_match.group(1).strip()
        args_dict = _extract_first_json_object(raw[tag_match.end() :])
        if args_dict is not None and (not allowed_tool_names or fn_name in allowed_tool_names):
            return LLMResponse(
                content=None,
                tool_calls=[
                    LLMToolCall(
                        id="groq_recovered_1",
                        name=fn_name,
                        arguments=args_dict,
                    )
                ],
                model=model_name,
                finish_reason="tool_calls",
            )

    tool_tag_match = _GROQ_TOOL_CALL_TAG_RE.search(raw)
    if tool_tag_match:
        obj = _extract_first_json_object(tool_tag_match.group(1))
        if obj and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
            fn_name = obj["name"].strip()
            if not allowed_tool_names or fn_name in allowed_tool_names:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        LLMToolCall(
                            id="groq_recovered_1",
                            name=fn_name,
                            arguments=obj["arguments"],
                        )
                    ],
                    model=model_name,
                    finish_reason="tool_calls",
                )

    obj = _extract_first_json_object(raw)
    if obj is not None:
        if (
            isinstance(obj.get("name"), str)
            and isinstance(obj.get("arguments"), dict)
            and (not allowed_tool_names or obj["name"].strip() in allowed_tool_names)
        ):
            return LLMResponse(
                content=None,
                tool_calls=[
                    LLMToolCall(
                        id="groq_recovered_1",
                        name=obj["name"].strip(),
                        arguments=obj["arguments"],
                    )
                ],
                model=model_name,
                finish_reason="tool_calls",
            )
        if isinstance(obj.get("message"), str) and obj["message"].strip():
            return LLMResponse(
                content=json.dumps(obj),
                tool_calls=[],
                model=model_name,
                finish_reason="stop",
            )

    return None


class _BaseHTTPClient:
    """Shared async HTTP, circuit breaker, telemetry, and jitter-retry scaffolding."""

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
        circuit_breaker: CircuitBreakerRegistry | None = None,
    ) -> None:
        self.provider = provider
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._max_attempts = max(1, max_attempts)
        self._retry_wait_initial = max(0.0, retry_wait_initial)
        self._circuit_breaker = circuit_breaker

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
        return await execute_llm_with_resilience(
            provider=self.provider,
            api_key=self._api_key,
            fn=fn,
            max_attempts=self._max_attempts,
            retry_wait_initial=self._retry_wait_initial,
            circuit_breaker=self._circuit_breaker,
        )

    async def _run_tracked_chat(
        self,
        coro_fn: Callable[[], Awaitable[LLMResponse]],
    ) -> LLMResponse:
        t0 = time.perf_counter()
        try:
            resp = await coro_fn()
        except LLMError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            log_llm_call(
                provider=self.provider,
                model=self.model,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
                status="error",
                error_code=exc.error_code,
            )
            raise
        latency_ms = (time.perf_counter() - t0) * 1000.0
        log_llm_call(
            provider=self.provider,
            model=resp.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            estimated_cost_usd=estimate_llm_cost_usd(
                resp.model,
                resp.usage.input_tokens,
                resp.usage.output_tokens,
            ),
            latency_ms=latency_ms,
            status="ok",
        )
        return resp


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
        circuit_breaker: CircuitBreakerRegistry | None = None,
    ) -> None:
        resolved_base = (base_url or "").strip() or OPENAI_COMPATIBLE_BASE_URLS.get(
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
            circuit_breaker=circuit_breaker,
        )

    def _format_messages(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        formatted_msgs: list[dict[str, Any]] = []
        tool_name_by_id: dict[str, str] = {}

        for msg in messages:
            if msg.role == "tool":
                resolved_id = msg.tool_call_id or ""
                item: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": resolved_id,
                    "content": msg.content if msg.content is not None else "",
                }
                resolved_name = msg.name or tool_name_by_id.get(resolved_id)
                if resolved_name:
                    item["name"] = resolved_name
                formatted_msgs.append(item)
                continue

            item = {
                "role": msg.role,
                "content": (
                    msg.content
                    if msg.role == "assistant" and msg.tool_calls
                    else (msg.content if msg.content is not None else "")
                ),
            }
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": _coerce_json_args_str(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
                for tc in msg.tool_calls:
                    if tc.id and tc.name:
                        tool_name_by_id[tc.id] = tc.name
            if self.provider == "openrouter" and msg.reasoning_details is not None:
                item["reasoning_details"] = [
                    dict(entry) if isinstance(entry, dict) else entry
                    for entry in msg.reasoning_details
                ]
            if msg.tool_call_id is not None:
                item["tool_call_id"] = msg.tool_call_id
            if msg.name is not None:
                item["name"] = msg.name
            formatted_msgs.append(item)

        return formatted_msgs

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        return await self._run_tracked_chat(
            lambda: self._chat_impl(
                messages,
                tools=tools,
                response_schema=response_schema,
                **opts,
            )
        )

    async def _chat_impl(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        formatted_msgs = self._format_messages(messages)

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
                        "parameters": normalize_tool_schema(t.parameters),
                    },
                }
                for t in tools
            ]
        elif (
            response_schema is not None
            and self.provider in _SUPPORTS_JSON_SCHEMA_RESPONSE_FORMAT
        ):
            # Never combine `response_format` with `tools` across OpenAI-compatible backends.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "schema": normalize_tool_schema(response_schema.model_json_schema()),
                },
            }

        token_limit = (
            opts.get("max_completion_tokens")
            if opts.get("max_completion_tokens") is not None
            else opts.get("max_tokens")
        )
        if token_limit is not None:
            if self.provider == "openai":
                payload["max_completion_tokens"] = int(token_limit)
            else:
                payload["max_tokens"] = int(token_limit)

        model_lower = self.model.strip().lower()
        is_openai_reasoning = (
            self.provider == "openai" and model_lower.startswith(_OPENAI_REASONING_PREFIXES)
        )
        if not is_openai_reasoning:
            for opt_key in ("temperature", "top_p"):
                if opt_key in opts and opts[opt_key] is not None:
                    payload[opt_key] = opts[opt_key]

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        allowed_tools = {t.name for t in tools} if tools else set()

        try:
            data = await self._post_json(url, headers=headers, payload=payload)
        except LLMInvalidRequestError as exc:
            if self.provider != "groq" or exc.error_code != "tool_use_failed":
                raise
            if exc.failed_generation:
                recovered = _recover_groq_failed_generation(
                    exc.failed_generation,
                    allowed_tools,
                    self.model,
                )
                if recovered is not None:
                    return recovered
            retry_payload = dict(payload)
            retry_payload["messages"] = [
                *formatted_msgs,
                {
                    "role": "user",
                    "content": (
                        "Your previous tool call failed formatting validation. "
                        "Use native JSON tool calling with valid parameters matching the schema, "
                        "or respond with a plain JSON FinalAnswer object without XML tags."
                    ),
                },
            ]
            try:
                data = await self._post_json(url, headers=headers, payload=retry_payload)
            except LLMInvalidRequestError as retry_exc:
                if (
                    retry_exc.error_code == "tool_use_failed"
                    and retry_exc.failed_generation
                ):
                    recovered = _recover_groq_failed_generation(
                        retry_exc.failed_generation,
                        allowed_tools,
                        self.model,
                    )
                    if recovered is not None:
                        return recovered
                raise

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

        raw_reasoning = raw_msg.get("reasoning_details")
        reasoning_details: list[dict[str, Any]] | None = (
            [dict(entry) if isinstance(entry, dict) else entry for entry in raw_reasoning]
            if isinstance(raw_reasoning, list)
            else None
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
            reasoning_details=reasoning_details,
        )


def _strip_gemini_unsupported_keys(node: Any) -> Any:
    if isinstance(node, list):
        return [_strip_gemini_unsupported_keys(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for k, v in node.items():
        if k in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            continue
        if k == "format" and str(v) not in _GEMINI_ALLOWED_FORMATS:
            continue
        cleaned[k] = _strip_gemini_unsupported_keys(v)
    return cleaned


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize schema and strip keywords unsupported by Gemini REST Schema."""
    normalized = normalize_tool_schema(schema, strip_additional_properties=True)
    cleaned = _strip_gemini_unsupported_keys(normalized)
    return cleaned if isinstance(cleaned, dict) else {"type": "object", "properties": {}}


def _append_gemini_user_parts(
    contents: list[dict[str, Any]],
    new_parts: list[dict[str, Any]],
) -> None:
    if (
        contents
        and contents[-1].get("role") == "user"
        and isinstance(contents[-1].get("parts"), list)
    ):
        contents[-1]["parts"].extend(new_parts)
    else:
        contents.append({"role": "user", "parts": list(new_parts)})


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
        circuit_breaker: CircuitBreakerRegistry | None = None,
    ) -> None:
        resolved_base = (base_url or "").strip() or DEFAULT_GEMINI_BASE_URL
        super().__init__(
            provider="gemini",
            api_key=api_key,
            model=model,
            base_url=resolved_base,
            transport=transport,
            max_attempts=max_attempts,
            retry_wait_initial=retry_wait_initial,
            circuit_breaker=circuit_breaker,
        )

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        return await self._run_tracked_chat(
            lambda: self._chat_impl(
                messages,
                tools=tools,
                response_schema=response_schema,
                **opts,
            )
        )

    async def _chat_impl(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        last_fc_order: list[str] = []
        id_to_name: dict[str, str] = {}
        upstream_has_id: dict[str, bool] = {}

        i = 0
        while i < len(messages):
            msg = messages[i]
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                i += 1
                continue

            if msg.role == "user":
                _append_gemini_user_parts(contents, [{"text": msg.content or ""}])
                i += 1
                continue

            if msg.role == "assistant":
                last_fc_order = []
                if msg.provider_parts:
                    replayed_parts = [dict(part) for part in msg.provider_parts]
                    contents.append({"role": "model", "parts": replayed_parts})
                    fc_idx = 0
                    for part in replayed_parts:
                        if "functionCall" not in part:
                            continue
                        fc = part.get("functionCall") or {}
                        fc_name = str(fc.get("name") or "")
                        raw_fc_id = fc.get("id")
                        has_id = bool(raw_fc_id)
                        mapped_id = (
                            str(raw_fc_id)
                            if has_id
                            else (
                                msg.tool_calls[fc_idx].id
                                if fc_idx < len(msg.tool_calls)
                                else f"gemini_call_{fc_idx}"
                            )
                        )
                        last_fc_order.append(mapped_id)
                        if fc_name:
                            id_to_name[mapped_id] = fc_name
                        upstream_has_id[mapped_id] = has_id
                        fc_idx += 1
                else:
                    parts: list[dict[str, Any]] = []
                    if msg.content:
                        parts.append({"text": msg.content})
                    for tc in msg.tool_calls:
                        fc_part: dict[str, Any] = {
                            "functionCall": {"name": tc.name, "args": tc.arguments}
                        }
                        if tc.thought_signature:
                            fc_part["thoughtSignature"] = tc.thought_signature
                        parts.append(fc_part)
                        last_fc_order.append(tc.id)
                        if tc.name:
                            id_to_name[tc.id] = tc.name
                        upstream_has_id[tc.id] = False
                    contents.append({"role": "model", "parts": parts or [{"text": ""}]})
                i += 1
                continue

            if msg.role == "tool":
                j = i
                while j < len(messages) and messages[j].role == "tool":
                    j += 1
                batch = messages[i:j]

                order_rank = {cid: pos for pos, cid in enumerate(last_fc_order)}
                ordered_batch = sorted(
                    enumerate(batch),
                    key=lambda pair: (
                        order_rank.get(pair[1].tool_call_id or "", len(order_rank)),
                        pair[0],
                    ),
                )

                fn_resp_parts: list[dict[str, Any]] = []
                for _, tmsg in ordered_batch:
                    call_id = tmsg.tool_call_id or ""
                    fn_name = tmsg.name or id_to_name.get(call_id) or call_id or "tool"
                    resp_obj = _safe_parse_json_dict(tmsg.content) if tmsg.content else {}
                    if not resp_obj and tmsg.content is not None:
                        resp_obj = {"output": tmsg.content}
                    fn_resp: dict[str, Any] = {
                        "name": fn_name,
                        "response": resp_obj,
                    }
                    if call_id and upstream_has_id.get(call_id, False):
                        fn_resp["id"] = call_id
                    fn_resp_parts.append({"functionResponse": fn_resp})

                _append_gemini_user_parts(contents, fn_resp_parts)
                i = j
                continue

            i += 1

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
        token_limit = (
            opts.get("max_output_tokens")
            if opts.get("max_output_tokens") is not None
            else opts.get("max_tokens")
        )
        if token_limit is not None:
            gen_cfg["maxOutputTokens"] = int(token_limit)
        if response_schema is not None and not tools:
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
        preserved_parts = [dict(p) for p in parts_out if isinstance(p, dict)] or None
        text_chunks: list[str] = []
        tool_calls: list[LLMToolCall] = []

        for idx, part in enumerate(parts_out):
            if not isinstance(part, dict):
                continue
            if "functionCall" in part:
                fc = part["functionCall"] or {}
                sig = (
                    part.get("thoughtSignature")
                    or part.get("thought_signature")
                    or fc.get("thoughtSignature")
                    or fc.get("thought_signature")
                )
                tool_calls.append(
                    LLMToolCall(
                        id=str(fc.get("id") or f"gemini_call_{idx}"),
                        name=str(fc.get("name") or ""),
                        arguments=_safe_parse_json_dict(fc.get("args")),
                        thought_signature=str(sig) if sig else None,
                    )
                )
            elif "text" in part and part["text"] is not None and part.get("thought") is not True:
                text_chunks.append(str(part["text"]))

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
            provider_parts=preserved_parts,
        )


def _append_anthropic_blocks(
    converted: list[dict[str, Any]],
    role: str,
    blocks: list[dict[str, Any]] | str,
) -> None:
    """Append blocks to `converted` while enforcing strict `user`/`assistant` alternation."""
    if converted and converted[-1]["role"] == role:
        prev_content = converted[-1]["content"]
        if isinstance(prev_content, str):
            existing_list: list[dict[str, Any]] = (
                [{"type": "text", "text": prev_content}] if prev_content else []
            )
        elif isinstance(prev_content, list):
            existing_list = list(prev_content)
        else:
            existing_list = []

        if isinstance(blocks, str):
            if blocks:
                existing_list.append({"type": "text", "text": blocks})
        else:
            existing_list.extend(blocks)

        converted[-1]["content"] = existing_list or [{"type": "text", "text": ""}]
        return

    converted.append({"role": role, "content": blocks})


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
        circuit_breaker: CircuitBreakerRegistry | None = None,
    ) -> None:
        resolved_base = (base_url or "").strip() or DEFAULT_ANTHROPIC_BASE_URL
        super().__init__(
            provider="anthropic",
            api_key=api_key,
            model=model,
            base_url=resolved_base,
            transport=transport,
            max_attempts=max_attempts,
            retry_wait_initial=retry_wait_initial,
            circuit_breaker=circuit_breaker,
        )

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        return await self._run_tracked_chat(
            lambda: self._chat_impl(
                messages,
                tools=tools,
                response_schema=response_schema,
                **opts,
            )
        )

    async def _chat_impl(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        last_tool_use_order: list[str] = []

        i = 0
        while i < len(messages):
            msg = messages[i]
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                i += 1
                continue

            if msg.role == "user":
                _append_anthropic_blocks(converted, "user", msg.content or "")
                i += 1
                continue

            if msg.role == "assistant":
                last_tool_use_order = []
                if msg.provider_parts:
                    replayed_blocks = [dict(b) for b in msg.provider_parts]
                    for b in replayed_blocks:
                        if b.get("type") == "tool_use" and b.get("id"):
                            last_tool_use_order.append(str(b["id"]))
                    _append_anthropic_blocks(converted, "assistant", replayed_blocks)
                else:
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
                        last_tool_use_order.append(tc.id)
                    _append_anthropic_blocks(
                        converted,
                        "assistant",
                        blocks or [{"type": "text", "text": ""}],
                    )
                i += 1
                continue

            if msg.role == "tool":
                j = i
                while j < len(messages) and messages[j].role == "tool":
                    j += 1
                batch = messages[i:j]

                order_rank = {tid: pos for pos, tid in enumerate(last_tool_use_order)}
                ordered_batch = sorted(
                    enumerate(batch),
                    key=lambda pair: (
                        order_rank.get(pair[1].tool_call_id or "", len(order_rank)),
                        pair[0],
                    ),
                )
                tool_result_blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": tmsg.tool_call_id or "",
                        "content": tmsg.content if tmsg.content is not None else "",
                    }
                    for _, tmsg in ordered_batch
                ]
                _append_anthropic_blocks(converted, "user", tool_result_blocks)
                i = j
                continue

            i += 1

        if response_schema is not None and not tools:
            schema_json = json.dumps(normalize_tool_schema(response_schema.model_json_schema()))
            system_parts.append(
                f"Respond strictly with valid JSON matching this schema: {schema_json}"
            )

        token_limit = (
            opts.get("max_tokens")
            if opts.get("max_tokens") is not None
            else opts.get("max_completion_tokens")
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(token_limit or 1024),
            "messages": converted,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": normalize_tool_schema(t.parameters),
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

        raw_blocks = data.get("content") or []
        preserved_blocks = [dict(b) for b in raw_blocks if isinstance(b, dict)] or None
        text_chunks: list[str] = []
        tool_calls: list[LLMToolCall] = []
        for block in raw_blocks:
            if not isinstance(block, dict):
                continue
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
            provider_parts=preserved_blocks,
        )
