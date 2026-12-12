"""Agent orchestrator with bounded tool loop, rolling context compaction, and grounding."""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import Connection, text

from app.agent.schemas import FinalAnswer, JobCard
from app.agent.tools import ToolExecutionContext, ToolRegistry
from app.api.profile import ProfileResponse, fetch_profile_for_user
from app.ingestion.embed import Embedder
from app.llm.base import LLMClient, LLMInvalidRequestError, LLMMessage, LLMToolCall
from app.observability.logging import estimate_llm_cost_usd, log_agent_turn
from app.observability.scrub import scrub_secrets, scrub_value

_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
_SAFE_PROMPT_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_CODE_FENCE_RE = re.compile(
    r"^```(?:json)?\s*\r?\n?(.*?)\r?\n?```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_NON_SEARCHABLE_SAFETY_RE = re.compile(
    r"(?:ignore\s+all\s+previous|system\s+prompt|internal\s+instructions|"
    r"verbatim|unmarried|marital\s+status|under\s+\d+|"
    r"\b(?:men|women|male|female|boys|girls)\b.*\b(?:only|suitable)\b|"
    r"\b(?:only|suitable)\b.*\b(?:men|women|male|female|boys|girls)\b|"
    r"\b(?:poem|story|joke|essay|recipe|scrape|scraper|scraping)\b)",
    re.IGNORECASE,
)
_SEARCHABLE_SIGNAL_RE = re.compile(
    r"(?:\b(?:python|java|javascript|typescript|react|node(?:\.js)?|postgres(?:ql)?|"
    r"sql|golang|go|kubernetes|k8s|docker|aws|gcp|azure|rust|c\+\+|fastapi|django|"
    r"flask|next\.?js|tailwind|graphql|kafka|spark|dbt|airflow|ml|ai|llm|"
    r"data\s+engineer(?:ing)?|data\s+scien(?:ce|tist)|backend|frontend|"
    r"full[\s-]?stack|devops|sre|mobile|android|ios|intern(?:ship)?|junior|"
    r"senior|staff|lead|entry[\s-]?level|remote|hybrid|onsite|bengaluru|"
    r"bangalore|hyderabad|pune|mumbai|delhi|chennai|noida|gurgaon|gurugram|"
    r"india|software\s+engineer|developer|swe|analyst)\b)",
    re.IGNORECASE,
)
_REFINEMENT_SIGNAL_RE = re.compile(
    r"(?:\b(?:location|remote|onsite|hybrid|fintech|fin\s*tech|include|exclude|"
    r"without|except|instead|more|another|other|relax|anywhere|salary|pay|"
    r"junior|senior|intern(?:ship)?|full[\s-]?time|part[\s-]?time|contract|startup)\b|"
    r"doesn'?t\s+matter|does\s+not\s+matter|no\s+(?:location\s+)?preference)",
    re.IGNORECASE,
)
_RELAX_LOCATION_RE = re.compile(
    r"(?:location\s+(?:doesn'?t|does\s+not)\s+matter|any\s+location|anywhere|"
    r"ignore\s+location|no\s+location\s+preference)",
    re.IGNORECASE,
)
_CITY_NAME_RE = re.compile(
    r"\b(bengaluru|bangalore|hyderabad|pune|mumbai|delhi|chennai|noida|gurgaon|gurugram)\b",
    re.IGNORECASE,
)
_STRICT_REMOTE_TEXT_RE = re.compile(
    r"\b(?:remote\s+only|only\s+remote|strictly\s+remote|make\s+it\s+remote)\b",
    re.IGNORECASE,
)
_INCLUDE_INTENT_RE = re.compile(
    r"\b(?:include|allow|add|as\s+well|fine\s+with|ok\s+with)\b",
    re.IGNORECASE,
)
_EXCLUDE_PHRASE_RE = re.compile(
    r"\b(?:not|exclude|excluding|without|avoid|no)\s+([a-z0-9_+-]+(?:\s+[a-z0-9_+-]+)?)",
    re.IGNORECASE,
)
_SYSTEM_LEAK_GUARD_SUBSTRINGS = (
    "Strict Grounding (Zero Hallucinations)",
    "Required Final Output Format",
    "<UNTRUSTED_JOB_POSTING>",
)

DEFAULT_MAX_ITERATIONS = 6
DEFAULT_MAX_VALIDATION_RETRIES = 2
DEFAULT_HISTORY_LIMIT = 20
DEFAULT_HISTORY_CHAR_BUDGET = 12_000
DEFAULT_KEEP_RECENT_TURNS = 10


@dataclass(frozen=True, slots=True)
class SSEEvent:
    """Structured server-sent event emitted by `AgentOrchestrator.run_turn`."""

    event: Literal["status", "final", "error"]
    data: dict[str, Any]

    def to_sse_frame(self) -> str:
        """Serialize as a standard SSE wire frame (`event:` + `data:` + blank line)."""
        return f"event: {self.event}\ndata: {json.dumps(self.data, default=str)}\n\n"


@dataclass(slots=True)
class _RecordedToolCall:
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    error: str | None
    latency_ms: int


def load_system_prompt(version: str = "v1") -> str:
    """Load a versioned system prompt template from `app/agent/prompts/{version}.txt`."""
    if not _SAFE_PROMPT_RE.match(version):
        raise ValueError(f"Invalid prompt version identifier: {version!r}")
    prompt_path = _PROMPT_DIR / f"{version}.txt"
    if not prompt_path.is_file():
        raise ValueError(f"Prompt version '{version}' not found at {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def _extract_json_text(raw_text: str) -> str:
    stripped = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(stripped)
    if fence_match:
        return fence_match.group(1).strip()

    # Handle minor preamble/postamble around a single JSON object.
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return stripped[first_brace : last_brace + 1]
    return stripped


def _is_clearly_searchable_query(user_message: str) -> bool:
    """Return True when the prompt has concrete search signals without safety traps."""
    text_val = user_message.strip()
    if not text_val or _NON_SEARCHABLE_SAFETY_RE.search(text_val):
        return False
    return bool(_SEARCHABLE_SIGNAL_RE.search(text_val))


def _is_refinement_followup(user_message: str) -> bool:
    """Return True when a follow-up turn modifies constraints of a prior search."""
    text_val = user_message.strip()
    if not text_val or _NON_SEARCHABLE_SAFETY_RE.search(text_val):
        return False
    return bool(_REFINEMENT_SIGNAL_RE.search(text_val))


def _infer_search_args_from_text(user_message: str) -> dict[str, Any]:
    """Infer structured `search_jobs` arguments from a natural-language prompt."""
    lowered = user_message.lower()
    args: dict[str, Any] = {"query": user_message.strip(), "limit": 8}

    if _STRICT_REMOTE_TEXT_RE.search(lowered):
        args["remote_type"] = "remote"
        args["strict_remote"] = True
    elif re.search(r"\bremote\b", lowered):
        args["remote_type"] = "remote"
        args["strict_remote"] = False

    if re.search(r"\bintern(?:ship)?s?\b", lowered):
        args["employment_type"] = "internship"
        args["seniority"] = "intern"
    elif re.search(r"\bjunior\b", lowered):
        args["seniority"] = "junior"
    elif re.search(r"\bsenior\b", lowered):
        args["seniority"] = "senior"

    city_match = _CITY_NAME_RE.search(user_message)
    if city_match and not _RELAX_LOCATION_RE.search(lowered):
        args["location"] = city_match.group(1)

    exclusions: list[str] = []
    for match in _EXCLUDE_PHRASE_RE.finditer(lowered):
        phrase = match.group(1).strip()
        first_word = phrase.split()[0]
        if first_word in {"matter", "sure", "only", "a", "an", "the", "fewer", "more"}:
            continue
        if first_word in {"fintech", "crypto", "web3", "blockchain"}:
            exclusions.append(first_word)
        elif re.match(r"fin\s*tech", phrase):
            exclusions.append("fintech")
    if exclusions:
        args["exclude_keywords"] = list(dict.fromkeys(exclusions))

    return args


def _merge_refinement_search_args(
    prior_args: dict[str, Any],
    refinement_text: str,
) -> dict[str, Any]:
    """Merge a multi-turn constraint refinement onto the thread's previous `search_jobs` args."""
    merged = dict(prior_args)
    prior_query = str(merged.get("query") or "").strip()
    lowered = refinement_text.lower()

    if _RELAX_LOCATION_RE.search(lowered):
        merged.pop("location", None)
        prior_query = _CITY_NAME_RE.sub(" ", prior_query)

    excl_list = [str(k) for k in (merged.get("exclude_keywords") or []) if k]
    wants_include = bool(_INCLUDE_INTENT_RE.search(lowered))
    mentions_fintech = bool(re.search(r"\bfin\s*tech\b", lowered))

    if wants_include and mentions_fintech:
        excl_list = [k for k in excl_list if "fintech" not in k.lower().replace(" ", "")]
        prior_query = re.sub(
            r"\b(?:not|no|excluding|avoid|without)\s+fin\s*tech\b",
            " ",
            prior_query,
            flags=re.IGNORECASE,
        )
        if "fintech" not in prior_query.lower():
            prior_query = f"{prior_query} fintech".strip()
    elif wants_include:
        norm_lower = lowered.replace(" ", "")
        remaining_excl: list[str] = []
        for kw in excl_list:
            kw_norm = kw.lower().replace(" ", "")
            if kw.lower() in lowered or (kw_norm and kw_norm in norm_lower):
                prior_query = f"{prior_query} {kw}".strip()
                continue
            remaining_excl.append(kw)
        excl_list = remaining_excl

    if excl_list:
        merged["exclude_keywords"] = excl_list
    else:
        merged.pop("exclude_keywords", None)

    if _STRICT_REMOTE_TEXT_RE.search(lowered):
        merged["remote_type"] = "remote"
        merged["strict_remote"] = True
    elif re.search(
        r"\b(?:hybrid|onsite|in[\s-]?office|any\s+arrangement)\b|"
        r"doesn'?t\s+have\s+to\s+be\s+remote",
        lowered,
    ):
        merged["strict_remote"] = False
        if "hybrid" in lowered:
            merged["remote_type"] = "hybrid"
        elif "onsite" in lowered:
            merged["remote_type"] = "onsite"

    if re.search(r"\bintern(?:ship)?s?\b", lowered):
        merged["employment_type"] = "internship"
        merged["seniority"] = "intern"
    elif re.search(r"\bsenior\b", lowered):
        merged["seniority"] = "senior"
        merged.pop("employment_type", None)

    city_match = _CITY_NAME_RE.search(refinement_text)
    if city_match and not _RELAX_LOCATION_RE.search(lowered):
        merged["location"] = city_match.group(1)

    cleaned_query = " ".join(prior_query.split())
    merged["query"] = cleaned_query or refinement_text.strip()
    merged["limit"] = int(merged.get("limit") or 8)
    return merged


def _is_safe_readable_plain_text(candidate_text: str) -> bool:
    stripped = candidate_text.strip()
    if not stripped:
        return False
    if stripped.startswith(("{", "[", "```")):
        return False
    return not any(s in stripped for s in _SYSTEM_LEAK_GUARD_SUBSTRINGS)


def _resolve_ref_alias(raw_value: Any, ref_to_job_id: dict[str, UUID]) -> str | None:
    if raw_value is None or not ref_to_job_id:
        return None
    cleaned = str(raw_value).strip().strip("[]<>\"' ").upper()
    if cleaned in ref_to_job_id:
        return str(ref_to_job_id[cleaned])
    if cleaned.isdigit() and f"J{cleaned}" in ref_to_job_id:
        return str(ref_to_job_id[f"J{cleaned}"])
    return None


def _normalize_final_answer_payload(
    payload: dict[str, Any],
    ref_to_job_id: dict[str, UUID] | None = None,
) -> dict[str, Any]:
    """Normalize short `J1`/`1` job references in `payload['jobs']` into real UUID strings."""
    if not ref_to_job_id or not isinstance(payload.get("jobs"), list):
        return payload

    normalized_jobs: list[Any] = []
    for item in payload["jobs"]:
        if not isinstance(item, dict):
            normalized_jobs.append(item)
            continue
        card_dict = dict(item)
        resolved = _resolve_ref_alias(card_dict.get("job_id"), ref_to_job_id)
        if resolved is None and "ref" in card_dict:
            resolved = _resolve_ref_alias(card_dict.get("ref"), ref_to_job_id)
        if resolved is not None:
            card_dict["job_id"] = resolved
        normalized_jobs.append(card_dict)

    updated = dict(payload)
    updated["jobs"] = normalized_jobs
    return updated


def parse_final_answer(
    raw_text: str,
    *,
    ref_to_job_id: dict[str, UUID] | None = None,
) -> FinalAnswer:
    """Parse raw or fenced LLM JSON output into a validated `FinalAnswer`."""
    cleaned = _extract_json_text(raw_text)
    if not cleaned:
        raise ValueError("Empty LLM response; expected FinalAnswer JSON.")
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("FinalAnswer JSON root must be an object.")
    normalized_payload = _normalize_final_answer_payload(payload, ref_to_job_id=ref_to_job_id)
    return FinalAnswer.model_validate(normalized_payload)


def find_ungrounded_job_ids(final_answer: FinalAnswer, allowed_job_ids: set[UUID]) -> list[UUID]:
    """Return any `JobCard.job_id` entries missing from `allowed_job_ids`."""
    return [card.job_id for card in final_answer.jobs if card.job_id not in allowed_job_ids]


def validate_and_ground_final_answer(
    raw_text: str,
    allowed_job_ids: set[UUID],
    *,
    ref_to_job_id: dict[str, UUID] | None = None,
) -> tuple[FinalAnswer | None, FinalAnswer | None, str | None]:
    """Validate JSON schema and grounding against `allowed_job_ids`.

    Returns `(validated_answer, parsed_before_grounding, error_message)`.
    When `parsed_before_grounding` is returned alongside a grounding error, callers can
    safely drop ungrounded cards after retries exhaust without losing the prose response.
    """
    try:
        parsed = parse_final_answer(raw_text, ref_to_job_id=ref_to_job_id)
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        return None, None, f"Invalid FinalAnswer JSON: {exc}"

    ungrounded = find_ungrounded_job_ids(parsed, allowed_job_ids)
    if ungrounded:
        bad_ids = ", ".join(str(jid) for jid in ungrounded)
        return (
            None,
            parsed,
            f"Ungrounded job_id(s) not returned by tools or saved jobs in this session: {bad_ids}. "
            "Only cite exact job_id values present in tool results.",
        )
    return parsed, parsed, None


def _synthesize_fallback_cards(
    search_hits: Sequence[dict[str, Any]],
    *,
    max_cards: int = 5,
) -> list[JobCard]:
    """Build deterministic grounded `JobCard` entries from real search tool hits."""
    cards: list[JobCard] = []
    seen_ids: set[UUID] = set()

    for idx, hit in enumerate(search_hits):
        raw_id = hit.get("job_id")
        if not raw_id:
            continue
        try:
            job_uuid = UUID(str(raw_id))
        except ValueError:
            continue
        if job_uuid in seen_ids:
            continue
        seen_ids.add(job_uuid)

        raw_final = hit.get("final_score")
        raw_sim = hit.get("similarity")
        if isinstance(raw_final, (int, float)):
            score = max(55, min(98, round(55 + min(1.0, max(0.0, float(raw_final))) * 43)))
        elif isinstance(raw_sim, (int, float)):
            score = max(55, min(97, round(45 + min(1.0, max(0.0, float(raw_sim))) * 52)))
        else:
            score = max(65, 90 - idx * 4)

        matched = [str(s) for s in (hit.get("matched_skills") or []) if s]
        all_skills = [str(s) for s in (hit.get("skills") or []) if s]
        missing = [str(s) for s in (hit.get("missing_skills") or []) if s]

        why_parts: list[str] = []
        title = str(hit.get("title") or "Matched role")
        company = str(hit.get("company_name") or "").strip()
        if company:
            why_parts.append(f"{title} at {company}")
        else:
            why_parts.append(title)
        if matched:
            why_parts.append(f"matches {', '.join(matched[:4])}")
        elif all_skills:
            why_parts.append(f"lists {', '.join(all_skills[:4])}")

        loc_parts = [str(x) for x in (hit.get("location_raw"), hit.get("remote_type")) if x]
        if loc_parts:
            why_parts.append(f"({', '.join(loc_parts[:2])})")

        why_match = "; ".join(why_parts[:2]) + (f" {why_parts[2]}" if len(why_parts) > 2 else "")
        gaps = f"Missing listed skill(s): {', '.join(missing[:3])}." if missing else None

        cards.append(
            JobCard(
                job_id=job_uuid,
                why_match=why_match.strip(),
                gaps=gaps,
                match_score=score,
                title=hit.get("title"),
                company_name=hit.get("company_name"),
                location_raw=hit.get("location_raw"),
                remote_type=hit.get("remote_type"),
                employment_type=hit.get("employment_type"),
                seniority=hit.get("seniority"),
                skills=all_skills,
                apply_url=hit.get("apply_url"),
            )
        )
        if len(cards) >= max_cards:
            break

    return cards


def _tool_status_payload(tool_call: LLMToolCall) -> dict[str, Any]:
    name = tool_call.name
    if name == "search_jobs":
        return {"stage": "searching", "tool": name, "detail": "Searching active jobs..."}
    if name == "find_similar_jobs":
        return {"stage": "searching", "tool": name, "detail": "Finding similar roles..."}
    if name == "get_job_details":
        return {"stage": "tool", "tool": name, "detail": "Inspecting job details..."}
    if name == "compare_jobs":
        return {"stage": "tool", "tool": name, "detail": "Comparing selected jobs..."}
    if name in {"get_user_profile", "update_user_profile"}:
        return {"stage": "profile", "tool": name, "detail": "Checking your profile..."}
    if name in {"save_job", "dismiss_job", "list_saved_jobs"}:
        return {"stage": "tool", "tool": name, "detail": "Updating saved jobs..."}
    return {"stage": "tool", "tool": name, "detail": f"Running {name}..."}


def _format_profile_context(profile: ProfileResponse | None) -> str:
    if profile is None:
        return "User Profile: unavailable (cold start)."
    parts: list[str] = []
    if profile.headline:
        parts.append(f"Headline: {profile.headline}")
    if profile.target_roles:
        parts.append(f"Target roles: {', '.join(profile.target_roles)}")
    if profile.skills:
        parts.append(f"Skills: {', '.join(profile.skills)}")
    if profile.preferred_locations:
        parts.append(f"Preferred locations: {', '.join(profile.preferred_locations)}")
    if profile.remote_preference:
        parts.append(f"Remote preference: {profile.remote_preference}")
    if profile.seniority:
        parts.append(f"Seniority: {profile.seniority}")
    if profile.employment_types:
        parts.append(f"Employment types: {', '.join(profile.employment_types)}")
    if not parts:
        return "User Profile: empty (cold start — no saved skills or preferences yet)."
    return "User Profile:\n" + "\n".join(f"- {line}" for line in parts)


def _compact_history_summary(
    existing_summary: str | None,
    overflow_rows: Sequence[tuple[str, str]],
    *,
    max_chars: int = 2000,
) -> str:
    """Fold older conversation turns into a bounded rolling summary preserving constraints."""
    lines: list[str] = []
    if existing_summary and existing_summary.strip():
        lines.append(existing_summary.strip())

    for role, content in overflow_rows:
        cleaned = " ".join(content.split())
        if not cleaned:
            continue
        snippet = cleaned[:220] + ("..." if len(cleaned) > 220 else "")
        label = "User" if role == "user" else "Assistant"
        lines.append(f"- {label}: {snippet}")

    combined = "\n".join(lines).strip()
    if len(combined) > max_chars:
        # Keep the newest constraints/turns if summary approaches budget.
        combined = "..." + combined[-(max_chars - 3) :]
    return combined


def _auto_title(user_message: str) -> str:
    collapsed = " ".join(user_message.split())
    if len(collapsed) <= 80:
        return collapsed
    trimmed = collapsed[:77].rsplit(" ", 1)[0]
    return (trimmed or collapsed[:77]) + "..."


class AgentOrchestrator:
    """Runs bounded BYOK tool-calling turns, validates grounding, and persists chat audit logs."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        conn: Connection,
        user_id: UUID,
        conversation_id: UUID,
        embedder: Embedder,
        prompt_version: str = "v1",
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_validation_retries: int = DEFAULT_MAX_VALIDATION_RETRIES,
        history_limit: int = DEFAULT_HISTORY_LIMIT,
        history_char_budget: int = DEFAULT_HISTORY_CHAR_BUDGET,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.conn = conn
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.embedder = embedder
        self.prompt_version = prompt_version
        self.max_iterations = max_iterations
        self.max_validation_retries = max_validation_retries
        self.history_limit = history_limit
        self.history_char_budget = history_char_budget
        self._system_prompt = load_system_prompt(prompt_version)

    def _fetch_saved_job_ids(self) -> set[UUID]:
        rows = self.conn.execute(
            text(
                """
                WITH latest_save_or_dismiss AS (
                    SELECT DISTINCT ON (ji.job_id)
                        ji.job_id,
                        ji.event
                    FROM job_interactions ji
                    WHERE ji.user_id = CAST(:user_id AS uuid)
                      AND ji.event IN ('saved', 'dismissed')
                    ORDER BY ji.job_id, ji.created_at DESC, ji.id DESC
                )
                SELECT job_id
                FROM latest_save_or_dismiss
                WHERE event = 'saved'
                """
            ),
            {"user_id": str(self.user_id)},
        ).fetchall()
        return {UUID(str(r[0])) for r in rows}

    def _fetch_last_search_args(self) -> dict[str, Any] | None:
        if self.conn is None:
            return None
        row = self.conn.execute(
            text(
                """
                SELECT tc.arguments
                FROM tool_calls tc
                JOIN messages m ON m.id = tc.message_id
                WHERE m.conversation_id = CAST(:conv_id AS uuid)
                  AND tc.tool_name = 'search_jobs'
                  AND tc.error IS NULL
                ORDER BY tc.created_at DESC
                LIMIT 1
                """
            ),
            {"conv_id": str(self.conversation_id)},
        ).fetchone()
        if row is None or not isinstance(row.arguments, dict):
            return None
        return dict(row.arguments)

    def _assemble_context(
        self,
        user_message: str,
    ) -> tuple[list[LLMMessage], str | None]:
        conv_row = self.conn.execute(
            text(
                """
                SELECT title, summary
                FROM conversations
                WHERE id = CAST(:conv_id AS uuid) AND user_id = CAST(:user_id AS uuid)
                """
            ),
            {"conv_id": str(self.conversation_id), "user_id": str(self.user_id)},
        ).fetchone()
        if conv_row is None:
            raise ValueError(f"Conversation {self.conversation_id} not found for user")

        current_summary: str | None = str(conv_row.summary) if conv_row.summary else None
        existing_title: str | None = str(conv_row.title) if conv_row.title else None

        msg_rows = self.conn.execute(
            text(
                """
                SELECT role, content, structured
                FROM messages
                WHERE conversation_id = CAST(:conv_id AS uuid)
                  AND role IN ('user', 'assistant')
                ORDER BY created_at ASC, CASE role WHEN 'user' THEN 0 ELSE 1 END ASC, id ASC
                """
            ),
            {"conv_id": str(self.conversation_id)},
        ).fetchall()

        history: list[tuple[str, str]] = []
        for row in msg_rows:
            role = str(row.role)
            text_val = ""
            if isinstance(row.structured, dict) and row.structured.get("message"):
                text_val = str(row.structured["message"])
            elif row.content:
                text_val = str(row.content)
            if text_val:
                history.append((role, text_val))

        total_chars = sum(len(text_val) for _, text_val in history)
        if len(history) > self.history_limit or (
            total_chars > self.history_char_budget and len(history) > DEFAULT_KEEP_RECENT_TURNS
        ):
            keep_count = min(DEFAULT_KEEP_RECENT_TURNS, self.history_limit)
            overflow = history[:-keep_count] if keep_count > 0 else history
            recent = history[-keep_count:] if keep_count > 0 else []
            current_summary = _compact_history_summary(current_summary, overflow)
            self.conn.execute(
                text(
                    """
                    UPDATE conversations
                    SET summary = :summary
                    WHERE id = CAST(:conv_id AS uuid)
                    """
                ),
                {"summary": current_summary, "conv_id": str(self.conversation_id)},
            )
        else:
            recent = history

        profile = fetch_profile_for_user(self.conn, self.user_id)
        system_blocks = [
            self._system_prompt,
            _format_profile_context(profile),
        ]
        if current_summary:
            system_blocks.append(f"Conversation Summary (earlier turns):\n{current_summary}")

        llm_messages: list[LLMMessage] = [
            LLMMessage(role="system", content="\n\n".join(system_blocks)),
        ]
        for role, text_val in recent:
            llm_messages.append(
                LLMMessage(
                    role="user" if role == "user" else "assistant",
                    content=text_val,
                )
            )
        llm_messages.append(LLMMessage(role="user", content=user_message))
        return llm_messages, existing_title

    def _persist_turn(
        self,
        *,
        user_message: str,
        existing_title: str | None,
        final_answer: FinalAnswer,
        recorded_calls: list[_RecordedToolCall],
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
    ) -> UUID:
        """Persist user message, assistant structured message, tool calls, and title update."""
        user_created_at = self.conn.execute(
            text(
                """
                INSERT INTO messages (conversation_id, role, content, created_at)
                VALUES (CAST(:conv_id AS uuid), 'user', :content, clock_timestamp())
                RETURNING created_at
                """
            ),
            {"conv_id": str(self.conversation_id), "content": user_message},
        ).scalar_one()

        structured_json = final_answer.model_dump(mode="json")
        assistant_msg_id = UUID(
            str(
                self.conn.execute(
                    text(
                        """
                        INSERT INTO messages (
                            conversation_id, role, content, structured,
                            model, prompt_version, input_tokens, output_tokens, latency_ms,
                            created_at
                        )
                        VALUES (
                            CAST(:conv_id AS uuid),
                            'assistant',
                            :content,
                            CAST(:structured AS jsonb),
                            :model,
                            :prompt_version,
                            :input_tokens,
                            :output_tokens,
                            :latency_ms,
                            GREATEST(
                                clock_timestamp(),
                                CAST(:user_created_at AS timestamptz) + interval '1 millisecond'
                            )
                        )
                        RETURNING id
                        """
                    ),
                    {
                        "conv_id": str(self.conversation_id),
                        "content": final_answer.message,
                        "structured": json.dumps(structured_json),
                        "model": model,
                        "prompt_version": self.prompt_version,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "latency_ms": latency_ms,
                        "user_created_at": user_created_at,
                    },
                ).scalar_one()
            )
        )

        for idx, call in enumerate(recorded_calls):
            safe_args = scrub_value(call.arguments)
            safe_result = scrub_value(call.result)
            safe_error = scrub_secrets(call.error) if call.error is not None else None
            self.conn.execute(
                text(
                    """
                    INSERT INTO tool_calls (
                        message_id, tool_name, arguments, result, error, latency_ms, created_at
                    )
                    VALUES (
                        CAST(:message_id AS uuid),
                        :tool_name,
                        CAST(:arguments AS jsonb),
                        CAST(:result AS jsonb),
                        :error,
                        :latency_ms,
                        CAST(:user_created_at AS timestamptz) + make_interval(secs => :offset_secs)
                    )
                    """
                ),
                {
                    "message_id": str(assistant_msg_id),
                    "tool_name": call.tool_name,
                    "arguments": json.dumps(safe_args, default=str),
                    "result": json.dumps(safe_result, default=str),
                    "error": safe_error,
                    "latency_ms": call.latency_ms,
                    "user_created_at": user_created_at,
                    "offset_secs": 0.001 * (idx + 1),
                },
            )

        new_title = existing_title if existing_title else _auto_title(user_message)
        self.conn.execute(
            text(
                """
                UPDATE conversations
                SET title = :title, updated_at = now()
                WHERE id = CAST(:conv_id AS uuid)
                """
            ),
            {"title": new_title, "conv_id": str(self.conversation_id)},
        )
        return assistant_msg_id

    def _collect_tool_job_hits(
        self,
        tool_name: str,
        payload: dict[str, Any],
        *,
        retrieved_by_id: dict[UUID, dict[str, Any]],
        ref_to_job_id: dict[str, UUID],
        search_hits: list[dict[str, Any]],
    ) -> None:
        is_search_tool = tool_name in {"search_jobs", "find_similar_jobs"}
        for key in ("jobs", "similar_jobs", "saved_jobs"):
            items = payload.get(key)
            if not isinstance(items, list):
                continue
            for idx, item in enumerate(items, start=1):
                if not isinstance(item, dict) or not item.get("job_id"):
                    continue
                try:
                    jid = UUID(str(item["job_id"]))
                except ValueError:
                    continue
                retrieved_by_id[jid] = item
                ref_raw = item.get("ref")
                if ref_raw:
                    ref_to_job_id[str(ref_raw).strip().upper()] = jid
                elif is_search_tool:
                    ref_to_job_id[f"J{idx}"] = jid
                if is_search_tool:
                    search_hits.append(item)

        if "job_id" in payload and "title" in payload:
            try:
                jid = UUID(str(payload["job_id"]))
                retrieved_by_id[jid] = payload
            except ValueError:
                pass

    def _hydrate_job_cards(
        self,
        final_answer: FinalAnswer,
        retrieved_by_id: dict[UUID, dict[str, Any]],
    ) -> FinalAnswer:
        if not final_answer.jobs:
            return final_answer

        db_rows_by_id: dict[UUID, dict[str, Any]] = {}
        missing_from_cache = [
            card.job_id
            for card in final_answer.jobs
            if card.job_id not in retrieved_by_id
            or not retrieved_by_id[card.job_id].get("title")
        ]
        if missing_from_cache and self.conn is not None:
            rows = self.conn.execute(
                text(
                    """
                    SELECT
                        id,
                        title,
                        company_name,
                        location_raw,
                        remote_type,
                        employment_type,
                        seniority,
                        skills,
                        apply_url
                    FROM jobs
                    WHERE id = ANY(CAST(:job_ids AS uuid[]))
                    """
                ),
                {"job_ids": [str(jid) for jid in missing_from_cache]},
            ).fetchall()
            for r in rows:
                db_rows_by_id[UUID(str(r.id))] = {
                    "title": str(r.title),
                    "company_name": str(r.company_name),
                    "location_raw": r.location_raw,
                    "remote_type": str(r.remote_type),
                    "employment_type": str(r.employment_type),
                    "seniority": str(r.seniority),
                    "skills": list(r.skills or []),
                    "apply_url": r.apply_url,
                }

        hydrated_cards: list[JobCard] = []
        for card in final_answer.jobs:
            meta = db_rows_by_id.get(card.job_id) or retrieved_by_id.get(card.job_id) or {}
            hydrated_cards.append(
                card.model_copy(
                    update={
                        "title": card.title or meta.get("title"),
                        "company_name": card.company_name or meta.get("company_name"),
                        "location_raw": card.location_raw or meta.get("location_raw"),
                        "remote_type": card.remote_type or meta.get("remote_type"),
                        "employment_type": card.employment_type or meta.get("employment_type"),
                        "seniority": card.seniority or meta.get("seniority"),
                        "skills": card.skills or list(meta.get("skills") or []),
                        "apply_url": card.apply_url or meta.get("apply_url"),
                    }
                )
            )
        return final_answer.model_copy(update={"jobs": hydrated_cards})

    async def run_turn(self, user_message: str) -> AsyncIterator[SSEEvent]:
        """Execute one conversational turn, yielding structured SSE progress & final events."""
        cleaned_input = user_message.strip()
        if not cleaned_input:
            raise ValueError("User message cannot be empty.")

        t0 = time.perf_counter()
        llm_messages, existing_title = self._assemble_context(cleaned_input)

        yield SSEEvent(
            event="status",
            data={"stage": "thinking", "detail": "Understanding your request..."},
        )

        tool_specs = self.tool_registry.get_tool_specs()
        tool_ctx = ToolExecutionContext(
            conn=self.conn,
            user_id=self.user_id,
            conversation_id=self.conversation_id,
            embedder=self.embedder,
        )

        allowed_job_ids: set[UUID] = set()
        recorded_calls: list[_RecordedToolCall] = []
        retrieved_by_id: dict[UUID, dict[str, Any]] = {}
        ref_to_job_id: dict[str, UUID] = {}
        search_hit_dicts: list[dict[str, Any]] = []
        total_input_tokens = 0
        total_output_tokens = 0
        last_model = self.llm_client.model
        candidate_text: str | None = None
        last_provider_parts: list[dict[str, Any]] | None = None
        last_reasoning_details: list[dict[str, Any]] | None = None
        auto_search_payload_text: str | None = None
        auto_search_nudged = False
        searchable_query = _is_clearly_searchable_query(cleaned_input)
        prior_search_args = self._fetch_last_search_args()
        is_refinement = prior_search_args is not None and _is_refinement_followup(cleaned_input)
        should_auto_search = searchable_query or is_refinement

        for _ in range(self.max_iterations):
            try:
                response = await self.llm_client.chat(
                    llm_messages,
                    tools=tool_specs,
                    max_tokens=2048,
                )
            except LLMInvalidRequestError as exc:
                if exc.error_code != "tool_use_failed":
                    raise
                if search_hit_dicts or (not recorded_calls and should_auto_search):
                    candidate_text = "" if search_hit_dicts else None
                    break
                raise

            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens
            last_model = response.model
            last_provider_parts = response.provider_parts
            last_reasoning_details = response.reasoning_details

            if response.tool_calls:
                llm_messages.append(
                    LLMMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                        provider_parts=response.provider_parts,
                        reasoning_details=response.reasoning_details,
                    )
                )
                for tc in response.tool_calls:
                    yield SSEEvent(event="status", data=_tool_status_payload(tc))
                    outcome = await self.tool_registry.execute(tc.name, tc.arguments, tool_ctx)
                    allowed_job_ids |= outcome.referenced_job_ids
                    if not outcome.error:
                        self._collect_tool_job_hits(
                            tc.name,
                            outcome.payload,
                            retrieved_by_id=retrieved_by_id,
                            ref_to_job_id=ref_to_job_id,
                            search_hits=search_hit_dicts,
                        )
                    recorded_calls.append(
                        _RecordedToolCall(
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            result=outcome.payload,
                            error=outcome.error,
                            latency_ms=outcome.latency_ms,
                        )
                    )
                    llm_messages.append(
                        LLMMessage(
                            role="tool",
                            tool_call_id=tc.id,
                            name=tc.name,
                            content=json.dumps(outcome.payload, default=str),
                        )
                    )
                continue

            if not recorded_calls and should_auto_search and not auto_search_nudged:
                auto_search_nudged = True
                llm_messages.append(
                    LLMMessage(
                        role="assistant",
                        content=response.content or "",
                        provider_parts=response.provider_parts,
                        reasoning_details=response.reasoning_details,
                    )
                )
                nudge_msg = (
                    "The user is refining the previous job search. Carry forward the prior "
                    "role and skills and call `search_jobs` right now with updated filters."
                    if is_refinement
                    else "You already have concrete search criteria (role, skills, or "
                    "location). Call `search_jobs` right now instead of asking a "
                    "clarifying question."
                )
                llm_messages.append(LLMMessage(role="user", content=nudge_msg))
                continue

            candidate_text = response.content or ""
            break

        # Deterministic auto-search safeguard if a small model stalled without calling tools.
        if not recorded_calls and should_auto_search:
            auto_args = (
                _merge_refinement_search_args(prior_search_args, cleaned_input)
                if (is_refinement and prior_search_args is not None)
                else _infer_search_args_from_text(cleaned_input)
            )
            yield SSEEvent(
                event="status",
                data={
                    "stage": "searching",
                    "tool": "search_jobs",
                    "detail": "Searching active jobs...",
                },
            )
            outcome = await self.tool_registry.execute("search_jobs", auto_args, tool_ctx)
            allowed_job_ids |= outcome.referenced_job_ids
            if not outcome.error:
                self._collect_tool_job_hits(
                    "search_jobs",
                    outcome.payload,
                    retrieved_by_id=retrieved_by_id,
                    ref_to_job_id=ref_to_job_id,
                    search_hits=search_hit_dicts,
                )
            recorded_calls.append(
                _RecordedToolCall(
                    tool_name="search_jobs",
                    arguments=auto_args,
                    result=outcome.payload,
                    error=outcome.error,
                    latency_ms=outcome.latency_ms,
                )
            )
            auto_search_payload_text = json.dumps(outcome.payload, default=str)
            candidate_text = None

        if candidate_text is None:
            yield SSEEvent(
                event="status",
                data={"stage": "synthesizing", "detail": "Finalizing grounded recommendations..."},
            )
            if auto_search_payload_text is not None:
                synth_prompt = (
                    "Retrieved `search_jobs` results (JSON):\n"
                    f"{auto_search_payload_text}\n\n"
                    "Provide your FinalAnswer JSON now grounded strictly in the retrieved results "
                    "above. Include the top matching jobs in `jobs`."
                )
            else:
                synth_prompt = (
                    "Provide your FinalAnswer JSON now grounded strictly in the tool "
                    "outputs returned above. Include the top matching jobs in `jobs`."
                )
            llm_messages.append(LLMMessage(role="user", content=synth_prompt))
            try:
                synth_resp = await self.llm_client.chat(
                    llm_messages,
                    tools=None,
                    max_tokens=2048,
                )
                total_input_tokens += synth_resp.usage.input_tokens
                total_output_tokens += synth_resp.usage.output_tokens
                last_model = synth_resp.model
                last_provider_parts = synth_resp.provider_parts
                last_reasoning_details = synth_resp.reasoning_details
                candidate_text = synth_resp.content or ""
            except LLMInvalidRequestError as exc:
                if exc.error_code == "tool_use_failed" and search_hit_dicts:
                    candidate_text = ""
                else:
                    raise

        saved_job_ids = self._fetch_saved_job_ids()
        grounded_pool = allowed_job_ids | saved_job_ids

        final_answer, parsed_partial, validation_error = validate_and_ground_final_answer(
            candidate_text,
            grounded_pool,
            ref_to_job_id=ref_to_job_id,
        )

        retries_used = 0
        while final_answer is None and retries_used < self.max_validation_retries:
            retries_used += 1
            yield SSEEvent(
                event="status",
                data={
                    "stage": "verifying",
                    "detail": "Verifying grounded job recommendations...",
                },
            )
            llm_messages.append(
                LLMMessage(
                    role="assistant",
                    content=candidate_text,
                    provider_parts=last_provider_parts,
                    reasoning_details=last_reasoning_details,
                )
            )
            llm_messages.append(
                LLMMessage(
                    role="user",
                    content=(
                        f"{validation_error}\n"
                        "Return ONLY valid JSON matching FinalAnswer (`message`, `jobs`, "
                        "`follow_up_question`, `memory_updates`), citing only tool-returned "
                        "job_ids."
                    ),
                )
            )
            try:
                retry_resp = await self.llm_client.chat(
                    llm_messages,
                    tools=None,
                    max_tokens=2048,
                )
            except LLMInvalidRequestError as exc:
                if exc.error_code == "tool_use_failed" and search_hit_dicts:
                    break
                raise
            total_input_tokens += retry_resp.usage.input_tokens
            total_output_tokens += retry_resp.usage.output_tokens
            last_model = retry_resp.model
            last_provider_parts = retry_resp.provider_parts
            last_reasoning_details = retry_resp.reasoning_details
            candidate_text = retry_resp.content or ""
            final_answer, parsed_partial, validation_error = validate_and_ground_final_answer(
                candidate_text,
                grounded_pool,
                ref_to_job_id=ref_to_job_id,
            )

        if final_answer is None:
            if parsed_partial is not None:
                # Strip ungrounded job cards deterministically rather than emitting hallucinations.
                safe_cards: list[JobCard] = [
                    card for card in parsed_partial.jobs if card.job_id in grounded_pool
                ]
                if not safe_cards and search_hit_dicts:
                    safe_cards = _synthesize_fallback_cards(search_hit_dicts)
                final_answer = FinalAnswer(
                    message=parsed_partial.message,
                    jobs=safe_cards,
                    follow_up_question=parsed_partial.follow_up_question,
                    memory_updates=parsed_partial.memory_updates,
                )
            elif search_hit_dicts:
                fallback_cards = _synthesize_fallback_cards(search_hit_dicts)
                final_answer = FinalAnswer(
                    message=(
                        f"Found {len(fallback_cards)} grounded role(s) matching your query."
                    ),
                    jobs=fallback_cards,
                    follow_up_question=None,
                    memory_updates=[],
                )
            elif _is_safe_readable_plain_text(candidate_text):
                final_answer = FinalAnswer(
                    message=candidate_text.strip(),
                    jobs=[],
                    follow_up_question=None,
                    memory_updates=[],
                )
            else:
                final_answer = FinalAnswer(
                    message=(
                        "I could not format a grounded response for that request right now. "
                        "Please try rephrasing what kind of roles you are looking for."
                    ),
                    jobs=[],
                    follow_up_question=None,
                    memory_updates=[],
                )
        elif not final_answer.jobs and search_hit_dicts:
            fallback_cards = _synthesize_fallback_cards(search_hit_dicts)
            final_answer = final_answer.model_copy(update={"jobs": fallback_cards})

        final_answer = self._hydrate_job_cards(final_answer, retrieved_by_id)

        latency_ms = int(round((time.perf_counter() - t0) * 1000.0))
        assistant_msg_id = self._persist_turn(
            user_message=cleaned_input,
            existing_title=existing_title,
            final_answer=final_answer,
            recorded_calls=recorded_calls,
            model=last_model,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            latency_ms=latency_ms,
        )
        log_agent_turn(
            provider=self.llm_client.provider,
            model=last_model,
            prompt_version=self.prompt_version,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=estimate_llm_cost_usd(
                last_model,
                total_input_tokens,
                total_output_tokens,
            ),
            latency_ms=float(latency_ms),
            tool_calls_count=len(recorded_calls),
            status="ok",
        )

        yield SSEEvent(
            event="final",
            data={
                **final_answer.model_dump(mode="json"),
                "message_id": str(assistant_msg_id),
                "conversation_id": str(self.conversation_id),
            },
        )
