#!/usr/bin/env python3
"""Export and anonymize PostgreSQL ai_feedback rows into Workloop SFT v2 JSONL.

Supports live PostgreSQL queries (psycopg/psycopg2 or psql fallback) as well as
offline JSON/JSONL snapshots via --input-jsonl. Reconstructs Workloop DB-persisted
chat traces and already-ordered OpenAI/Qwen traces into validated Qwen2.5 SFT
records with dict-typed tool_calls arguments.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_baseline import FALSE_DB_MUTATION_PHRASES  # noqa: E402
from prompt_utils import (  # noqa: E402
    UUID_RE,
    extract_urls,
    extract_uuids,
    load_tool_schemas,
    parse_jakarta_iso,
    parse_system_runtime_context,
    render_system_prompt,
    validate_tool_call,
)

JAKARTA_TZ = timezone(timedelta(hours=7))

READ_TOOLS = {"listTasks", "getTaskRevisionHistory", "getWorkloadSummary"}
DRAFT_TOOLS = {"proposeTaskFromBrief", "proposeRevisionItems", "draftReviewMessage"}

DEFAULT_USER_TAGS: list[dict[str, str]] = [
    {"name": "Web Dev", "color": "#4F46E5"},
    {"name": "BI", "color": "#0D9488"},
    {"name": "Dashboard", "color": "#0284C7"},
    {"name": "Bug", "color": "#DC2626"},
    {"name": "Ad-hoc", "color": "#D97706"},
]

WORKLOOP_ENV_CANDIDATES = (
    Path("/home/rizalkurnia/Projects/workloop/.env"),
    Path("/home/rizalkurnia/Projects/workloop/.env.local"),
)

NON_SCRUB_ARG_KEYS = {
    "projectId",
    "taskId",
    "dueAt",
    "reminderAt",
    "status",
    "priority",
    "dueRange",
    "dateRange",
    "recurringCadence",
    "targetStatus",
    "channel",
}

_PERSISTED_TOOL_PREFIX_RE = re.compile(r"^\[([A-Za-z0-9_]+)\]\s*(.*)$", re.DOTALL)
_WORKLOOP_KEY_RE = re.compile(r"\bwl_live_[a-fA-F0-9]{16,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SHARE_TOKEN_RE = re.compile(r"(/(?:p|r)/)[A-Za-z0-9_-]{8,}")
_ID_PHONE_RE = re.compile(r"(?<![0-9a-fA-F-])(?:\+62|62|0)8\d{7,11}(?![0-9a-fA-F-])")


def resolve_database_url(cli_db_url: str | None) -> str:
    """Resolve DATABASE_URL from CLI flag, environment, or Workloop env files."""
    if cli_db_url and cli_db_url.strip():
        return cli_db_url.strip()

    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url

    for candidate in WORKLOOP_ENV_CANDIDATES:
        if not candidate.exists():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("DATABASE_URL="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value

    raise RuntimeError(
        "DATABASE_URL not found. Pass --database-url, set DATABASE_URL, or use --input-jsonl."
    )


def is_row_eligible(row: dict[str, Any], include_exported: bool = False) -> tuple[bool, str | None]:
    """Check whether an ai_feedback row qualifies for SFT export."""
    if not include_exported and row.get("exported_to_sft_at"):
        return False, "already_exported"

    corrected = row.get("corrected_tool_calls_json")
    has_correction = isinstance(corrected, list) and len(corrected) > 0
    rating = row.get("rating")
    if has_correction or rating == "up":
        return True, None
    if rating == "down":
        return False, "downvoted_without_correction"
    return False, "no_positive_signal"


def _run_pg_query_json(database_url: str, sql_query: str) -> list[dict[str, Any]]:
    """Execute a SQL query returning a single JSON array string via psycopg/psycopg2/psql."""
    for module_name in ("psycopg", "psycopg2"):
        try:
            pg = __import__(module_name)
        except ImportError:
            continue
        with pg.connect(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql_query)
                row = cur.fetchone()
                payload = row[0] if row and row[0] else "[]"
                return json.loads(payload) if isinstance(payload, str) else payload

    proc = subprocess.run(
        ["psql", database_url, "-X", "-A", "-t", "-c", sql_query],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"psql query failed: {proc.stderr.strip()}")
    raw_output = proc.stdout.strip() or "[]"
    return json.loads(raw_output)


def fetch_feedback_rows(
    database_url: str,
    limit: int,
    include_exported: bool = False,
    include_downvoted: bool = False,
) -> list[dict[str, Any]]:
    """Query ai_feedback rows from PostgreSQL without selecting owner_id."""
    conditions: list[str] = []
    if not include_exported:
        conditions.append("exported_to_sft_at IS NULL")
    if not include_downvoted:
        conditions.append(
            "(rating = 'up' OR (corrected_tool_calls_json IS NOT NULL "
            "AND jsonb_typeof(corrected_tool_calls_json) = 'array' "
            "AND jsonb_array_length(corrected_tool_calls_json) > 0))"
        )
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    sql_query = f"""
    SELECT COALESCE(json_agg(row_to_json(t)), '[]'::json)::text
    FROM (
      SELECT
        id::text AS id,
        message_id::text AS message_id,
        prompt_messages_json,
        raw_tool_calls_json,
        corrected_tool_calls_json,
        rating,
        notes,
        CASE
          WHEN exported_to_sft_at IS NOT NULL THEN
            to_char(exported_to_sft_at AT TIME ZONE 'Asia/Jakarta', 'YYYY-MM-DD"T"HH24:MI:SS"+07:00"')
          ELSE NULL
        END AS exported_to_sft_at,
        to_char(created_at AT TIME ZONE 'Asia/Jakarta', 'YYYY-MM-DD"T"HH24:MI:SS"+07:00"') AS created_at
      FROM ai_feedback
      {where_clause}
      ORDER BY created_at ASC, id ASC
      LIMIT {max(1, int(limit))}
    ) t;
    """
    return _run_pg_query_json(database_url, sql_query)


def load_feedback_rows_from_file(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load feedback rows from a JSONL or JSON array file, stripping owner_id."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if raw_text.startswith("["):
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array in {path}")
        rows = parsed
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    cleaned: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        item.pop("owner_id", None)
        item.pop("ownerId", None)
        cleaned.append(item)
        if limit is not None and len(cleaned) >= limit:
            break
    return cleaned


def mark_rows_exported(database_url: str, feedback_ids: list[str]) -> int:
    """Stamp exported_to_sft_at = NOW() for validated feedback UUIDs."""
    if not feedback_ids:
        return 0
    validated_ids: list[str] = []
    for fid in feedback_ids:
        if not isinstance(fid, str) or not UUID_RE.fullmatch(fid.strip()):
            raise ValueError(f"Invalid feedback UUID for mark_rows_exported: {fid!r}")
        validated_ids.append(fid.strip().lower())

    for module_name in ("psycopg", "psycopg2"):
        try:
            pg = __import__(module_name)
        except ImportError:
            continue
        with pg.connect(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE ai_feedback SET exported_to_sft_at = NOW() WHERE id = ANY(%s::uuid[])",
                    (validated_ids,),
                )
                updated = cur.rowcount or 0
            conn.commit()
        return int(updated)

    uuid_literals = ", ".join(f"'{fid}'::uuid" for fid in validated_ids)
    sql_stmt = (
        f"UPDATE ai_feedback SET exported_to_sft_at = NOW() "
        f"WHERE id IN ({uuid_literals});"
    )
    proc = subprocess.run(
        ["psql", database_url, "-X", "-A", "-t", "-c", sql_stmt],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"psql mark_rows_exported failed: {proc.stderr.strip()}")
    return len(validated_ids)


def normalize_tool_call(tc: dict[str, Any], idx: int) -> dict[str, Any]:
    """Normalize an OpenAI/Qwen tool_call dict so function.arguments is always a dict."""
    if not isinstance(tc, dict):
        raise ValueError("tool_call must be a dict")
    fn = tc.get("function")
    if not isinstance(fn, dict):
        raise ValueError("tool_call missing function dict")
    name = str(fn.get("name", "")).strip()
    if not name:
        raise ValueError("tool_call missing function.name")

    raw_args = fn.get("arguments")
    if raw_args is None:
        args: dict[str, Any] = {}
    elif isinstance(raw_args, str):
        parsed = json.loads(raw_args)
        if not isinstance(parsed, dict):
            raise ValueError(f"tool {name} stringified arguments did not parse to dict")
        args = parsed
    elif isinstance(raw_args, dict):
        args = copy.deepcopy(raw_args)
    else:
        raise ValueError(f"tool {name} arguments must be dict, got {type(raw_args).__name__}")

    tc_id = str(tc.get("id") or f"call_fb_{idx}")
    return {
        "id": tc_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args,
        },
    }


def parse_persisted_tool_message(msg: dict[str, Any]) -> tuple[str | None, str]:
    """Extract (tool_name, json_str) from either standard tool msg or '[name] {...}' DB row."""
    raw_content = msg.get("content", "")
    if isinstance(raw_content, (dict, list)):
        content_str = json.dumps(raw_content, ensure_ascii=False)
    else:
        content_str = str(raw_content or "").strip()

    explicit_name = msg.get("name")
    if isinstance(explicit_name, str) and explicit_name.strip():
        return explicit_name.strip(), content_str

    match = _PERSISTED_TOOL_PREFIX_RE.match(content_str)
    if match:
        return match.group(1), match.group(2).strip()
    return None, content_str


def synthesize_draft_tool_response(tc: dict[str, Any]) -> str:
    """Create compact grounded JSON tool response for draft confirmation tools."""
    fn = tc["function"]
    name = fn["name"]
    args = fn["arguments"]

    if name == "proposeTaskFromBrief":
        payload: dict[str, Any] = {
            "drafted": True,
            "kind": "task_brief",
            "title": args.get("title"),
        }
        for key in ("projectId", "priority", "dueAt", "recurringCadence"):
            if args.get(key) is not None:
                payload[key] = args[key]
        return json.dumps(payload, ensure_ascii=False)

    if name == "proposeRevisionItems":
        items = args.get("items")
        item_count = len(items) if isinstance(items, list) else 0
        return json.dumps(
            {
                "drafted": True,
                "kind": "revision_items",
                "taskId": args.get("taskId"),
                "itemCount": item_count,
                "targetStatus": args.get("targetStatus", "revision_needed"),
            },
            ensure_ascii=False,
        )

    if name == "draftReviewMessage":
        payload = {
            "drafted": True,
            "kind": "review_message",
            "taskId": args.get("taskId"),
            "channel": args.get("channel"),
        }
        if args.get("versionNumber") is not None:
            payload["versionNumber"] = args["versionNumber"]
        return json.dumps(payload, ensure_ascii=False)

    return json.dumps({"drafted": True, "tool": name}, ensure_ascii=False)


def _is_db_persisted_trace(raw_msgs: list[dict[str, Any]]) -> bool:
    """Detect Workloop DB persistence ordering (tool before assistant or assistant with prose+tool_calls)."""
    saw_pending_tool = False
    for msg in raw_msgs:
        role = msg.get("role")
        if role == "tool":
            saw_pending_tool = True
        elif role == "assistant":
            has_calls = bool(msg.get("tool_calls"))
            has_prose = bool(str(msg.get("content") or "").strip())
            if saw_pending_tool:
                return True
            if has_calls and has_prose:
                return True
        elif role == "user":
            saw_pending_tool = False
    return False


def _resolve_jakarta_timestamp(created_at: Any) -> tuple[str, str]:
    """Convert created_at string into Asia/Jakarta ISO timestamp and English day name."""
    dt: datetime | None = None
    if isinstance(created_at, str) and created_at.strip():
        raw = created_at.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=JAKARTA_TZ)
            dt = parsed.astimezone(JAKARTA_TZ)
        except ValueError:
            dt = None
    if dt is None:
        dt = datetime.now(JAKARTA_TZ)
    return dt.strftime("%Y-%m-%dT%H:%M:%S+07:00"), dt.strftime("%A")


def _extract_runtime_entities(messages: list[dict[str, Any]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Derive active_projects and user_tags from tool calls and tool outputs."""
    projects_by_id: dict[str, dict[str, str]] = {}
    tag_names_seen: list[str] = []

    def register_project(pid: Any, pname: Any = None) -> None:
        if not isinstance(pid, str) or not UUID_RE.fullmatch(pid.strip()):
            return
        norm_id = pid.strip().lower()
        name_str = str(pname).strip() if isinstance(pname, str) and pname.strip() else ""
        if norm_id not in projects_by_id:
            projects_by_id[norm_id] = {
                "id": pid.strip(),
                "name": name_str or f"Project {pid.strip()[:8]}",
                "category": "general",
            }
        elif name_str and projects_by_id[norm_id]["name"].startswith("Project "):
            projects_by_id[norm_id]["name"] = name_str

    for msg in messages:
        for tc in msg.get("tool_calls") or []:
            args = tc.get("function", {}).get("arguments") or {}
            if isinstance(args, dict):
                register_project(args.get("projectId"))
                for tag in args.get("tags") or []:
                    if isinstance(tag, str) and tag.strip():
                        tag_names_seen.append(tag.strip())

        if msg.get("role") == "tool":
            try:
                payload = json.loads(str(msg.get("content") or "{}"))
            except Exception:
                continue
            if isinstance(payload, dict):
                register_project(payload.get("projectId"), payload.get("projectName"))
                for item in payload.get("results") or []:
                    if isinstance(item, dict):
                        register_project(item.get("projectId"), item.get("projectName"))

    user_tags = [dict(t) for t in DEFAULT_USER_TAGS]
    known_lower = {t["name"].lower() for t in user_tags}
    for tag in tag_names_seen:
        if tag.lower() not in known_lower:
            user_tags.append({"name": tag, "color": "#4F46E5"})
            known_lower.add(tag.lower())

    return list(projects_by_id.values()), user_tags


def _pop_tool_output(
    pending_tools: list[tuple[str | None, str]],
    tool_name: str,
) -> str | None:
    """Pop the first matching persisted tool output for tool_name."""
    for idx, (pname, pbody) in enumerate(pending_tools):
        if pname == tool_name or pname is None:
            pending_tools.pop(idx)
            return pbody
    return None


def _build_db_persisted_messages(
    raw_msgs: list[dict[str, Any]],
    raw_calls_row: list[dict[str, Any]],
    corrected_calls_row: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconstruct SFT messages from Workloop DB-persisted trace ordering."""
    last_assistant_idx = max(
        (i for i, m in enumerate(raw_msgs) if m.get("role") == "assistant"),
        default=-1,
    )
    out: list[dict[str, Any]] = []
    pending_tools: list[tuple[str | None, str]] = []
    call_counter = 1

    for idx, msg in enumerate(raw_msgs):
        role = msg.get("role")
        if role == "system":
            out.append({"role": "system", "content": str(msg.get("content") or "").strip()})
            continue
        if role == "user":
            pending_tools.clear()
            out.append({"role": "user", "content": str(msg.get("content") or "").strip()})
            continue
        if role == "tool":
            pending_tools.append(parse_persisted_tool_message(msg))
            continue
        if role != "assistant":
            continue

        is_final_assistant = idx == last_assistant_idx
        msg_calls = msg.get("tool_calls")
        if msg_calls is None and is_final_assistant:
            msg_calls = raw_calls_row

        raw_norm = [
            normalize_tool_call(tc, call_counter + offset)
            for offset, tc in enumerate(msg_calls or [])
        ]
        call_counter += len(raw_norm)

        corrected_norm: list[dict[str, Any]] = []
        used_correction = False
        if is_final_assistant and corrected_calls_row:
            corrected_norm = [
                normalize_tool_call(tc, call_counter + offset)
                for offset, tc in enumerate(corrected_calls_row)
            ]
            call_counter += len(corrected_norm)
            used_correction = True

        if used_correction:
            all_corr_draft = all(tc["function"]["name"] in DRAFT_TOOLS for tc in corrected_norm)
            leading_reads = [tc for tc in raw_norm if tc["function"]["name"] in READ_TOOLS]
            if all_corr_draft and leading_reads:
                effective_calls = leading_reads + corrected_norm
            else:
                effective_calls = corrected_norm
        else:
            effective_calls = raw_norm

        read_round = [tc for tc in effective_calls if tc["function"]["name"] in READ_TOOLS]
        draft_round = [tc for tc in effective_calls if tc["function"]["name"] not in READ_TOOLS]

        rounds = [r for r in (read_round, draft_round) if r]
        for r_calls in rounds:
            out.append({"role": "assistant", "content": "", "tool_calls": r_calls})
            for tc in r_calls:
                tname = tc["function"]["name"]
                if used_correction and tname in DRAFT_TOOLS:
                    # Drop stale pre-correction draft response so we emit corrected draft payload.
                    _pop_tool_output(pending_tools, tname)
                    tcontent = synthesize_draft_tool_response(tc)
                else:
                    popped = _pop_tool_output(pending_tools, tname)
                    if popped is not None:
                        tcontent = popped
                    elif tname in DRAFT_TOOLS:
                        tcontent = synthesize_draft_tool_response(tc)
                    else:
                        tcontent = "{}"
                out.append({"role": "tool", "name": tname, "content": tcontent})

        prose = str(msg.get("content") or "").strip()
        if not prose and draft_round:
            prose = "Draft Confirmation Card sudah disiapkan. Silakan tinjau atau edit sebelum menyimpan."
        if prose:
            out.append({"role": "assistant", "content": prose})

    return out


def _build_ordered_messages(
    raw_msgs: list[dict[str, Any]],
    corrected_calls_row: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize an already-ordered OpenAI/Qwen message trace and apply corrections if any."""
    out: list[dict[str, Any]] = []
    call_counter = 1
    last_tool_assistant_out_idx = -1

    for msg in raw_msgs:
        role = msg.get("role")
        if role in ("system", "user"):
            out.append({"role": role, "content": str(msg.get("content") or "").strip()})
        elif role == "tool":
            tname, tbody = parse_persisted_tool_message(msg)
            entry: dict[str, Any] = {"role": "tool", "content": tbody}
            if tname:
                entry["name"] = tname
            out.append(entry)
        elif role == "assistant":
            calls = msg.get("tool_calls") or []
            if calls:
                norm_calls = [
                    normalize_tool_call(tc, call_counter + offset)
                    for offset, tc in enumerate(calls)
                ]
                call_counter += len(norm_calls)
                last_tool_assistant_out_idx = len(out)
                out.append(
                    {
                        "role": "assistant",
                        "content": str(msg.get("content") or ""),
                        "tool_calls": norm_calls,
                    }
                )
            else:
                out.append({"role": "assistant", "content": str(msg.get("content") or "").strip()})

    if corrected_calls_row:
        corrected_norm = [
            normalize_tool_call(tc, call_counter + offset)
            for offset, tc in enumerate(corrected_calls_row)
        ]
        if last_tool_assistant_out_idx >= 0:
            out[last_tool_assistant_out_idx]["tool_calls"] = corrected_norm
            out[last_tool_assistant_out_idx]["content"] = ""

            # Replace following tool messages before next non-tool message.
            replace_start = last_tool_assistant_out_idx + 1
            replace_end = replace_start
            while replace_end < len(out) and out[replace_end].get("role") == "tool":
                replace_end += 1

            new_tool_msgs: list[dict[str, Any]] = []
            for tc in corrected_norm:
                tname = tc["function"]["name"]
                if tname in DRAFT_TOOLS:
                    tbody = synthesize_draft_tool_response(tc)
                else:
                    tbody = "{}"
                new_tool_msgs.append({"role": "tool", "name": tname, "content": tbody})
            out[replace_start:replace_end] = new_tool_msgs
        else:
            # No tool-calling assistant turn existed; insert before final assistant prose if present.
            insert_at = len(out) - 1 if out and out[-1].get("role") == "assistant" else len(out)
            injected: list[dict[str, Any]] = [
                {"role": "assistant", "content": "", "tool_calls": corrected_norm}
            ]
            for tc in corrected_norm:
                tname = tc["function"]["name"]
                tbody = synthesize_draft_tool_response(tc) if tname in DRAFT_TOOLS else "{}"
                injected.append({"role": "tool", "name": tname, "content": tbody})
            out[insert_at:insert_at] = injected

    return out


def build_sft_messages(
    row: dict[str, Any],
    system_template: str,
) -> list[dict[str, Any]]:
    """Reconstruct a complete Qwen2.5 SFT message list from an ai_feedback row."""
    raw_msgs = row.get("prompt_messages_json")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("prompt_messages_json must be a non-empty list")

    raw_calls_row = row.get("raw_tool_calls_json") or []
    if not isinstance(raw_calls_row, list):
        raise ValueError("raw_tool_calls_json must be a list or null")

    corrected_calls_row = row.get("corrected_tool_calls_json") or []
    if not isinstance(corrected_calls_row, list):
        raise ValueError("corrected_tool_calls_json must be a list or null")

    if _is_db_persisted_trace(raw_msgs):
        messages = _build_db_persisted_messages(raw_msgs, raw_calls_row, corrected_calls_row)
    else:
        messages = _build_ordered_messages(raw_msgs, corrected_calls_row)

    if not messages or messages[0].get("role") != "system":
        current_ts, day_of_week = _resolve_jakarta_timestamp(row.get("created_at"))
        active_projects, user_tags = _extract_runtime_entities(messages)
        rendered_system = render_system_prompt(
            system_template,
            {
                "current_timestamp": current_ts,
                "day_of_week": day_of_week,
                "active_projects": active_projects,
                "user_tags": user_tags,
            },
        )
        messages.insert(0, {"role": "system", "content": rendered_system})

    return messages


def parse_scrub_rules(terms: list[str], scrub_file: Path | None) -> list[tuple[str, str]]:
    """Parse 'Old=New' or 'Old' replacement rules from CLI terms and optional file."""
    raw_entries: list[str] = list(terms)
    if scrub_file is not None:
        if not scrub_file.exists():
            raise FileNotFoundError(f"Scrub file not found: {scrub_file}")
        for line in scrub_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                raw_entries.append(stripped)

    rules: list[tuple[str, str]] = []
    auto_idx = 1
    for entry in raw_entries:
        if "=" in entry:
            src, dst = entry.split("=", 1)
            src = src.strip()
            dst = dst.strip()
        else:
            src = entry.strip()
            dst = f"[REDACTED_TERM_{auto_idx}]"
            auto_idx += 1
        if src:
            rules.append((src, dst))
    return rules


def scrub_text(text: str, custom_rules: list[tuple[str, str]]) -> str:
    """Redact API keys, tokens, JWTs, emails, share tokens, phones, and custom terms."""
    if not text:
        return text
    out = _WORKLOOP_KEY_RE.sub("[REDACTED_API_KEY]", text)
    out = _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", out)
    out = _JWT_RE.sub("[REDACTED_JWT]", out)
    out = _EMAIL_RE.sub("redacted@example.com", out)
    out = _SHARE_TOKEN_RE.sub(r"\1redacted-token", out)
    out = _ID_PHONE_RE.sub("[REDACTED_PHONE]", out)
    for src, dst in custom_rules:
        out = re.sub(re.escape(src), dst, out, flags=re.IGNORECASE)
    return out


def _scrub_json_value(
    value: Any,
    custom_rules: list[tuple[str, str]],
    skip_keys: set[str] | None = None,
) -> Any:
    """Recursively scrub string values inside JSON structures while protecting IDs/timestamps."""
    if isinstance(value, str):
        if UUID_RE.fullmatch(value.strip()) or parse_jakarta_iso(value.strip()) is not None:
            return value
        return scrub_text(value, custom_rules)
    if isinstance(value, list):
        return [_scrub_json_value(item, custom_rules, skip_keys=skip_keys) for item in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if skip_keys and k in skip_keys:
                out[k] = v
            else:
                out[k] = _scrub_json_value(v, custom_rules, skip_keys=skip_keys)
        return out
    return value


def _scrub_system_content(content: str, custom_rules: list[tuple[str, str]]) -> str:
    """Scrub system message safely without breaking Active Projects / Tags JSON."""
    lines = content.splitlines()
    scrubbed_lines: list[str] = []
    for line in lines:
        if line.startswith("- Current Timestamp:"):
            scrubbed_lines.append(line)
        elif line.startswith("- Active Projects:"):
            raw_json = line.split(":", 1)[1].strip()
            try:
                parsed = json.loads(raw_json)
                cleaned = _scrub_json_value(parsed, custom_rules, skip_keys={"id", "category"})
                scrubbed_lines.append(f"- Active Projects: {json.dumps(cleaned, ensure_ascii=False)}")
            except Exception:
                scrubbed_lines.append(line)
        elif line.startswith("- User Custom Tags:"):
            raw_json = line.split(":", 1)[1].strip()
            try:
                parsed = json.loads(raw_json)
                cleaned = _scrub_json_value(parsed, custom_rules, skip_keys={"color"})
                scrubbed_lines.append(f"- User Custom Tags: {json.dumps(cleaned, ensure_ascii=False)}")
            except Exception:
                scrubbed_lines.append(line)
        else:
            scrubbed_lines.append(scrub_text(line, custom_rules))
    return "\n".join(scrubbed_lines)


def scrub_sft_record(
    record: dict[str, Any],
    custom_rules: list[tuple[str, str]],
) -> dict[str, Any]:
    """Return a deep-copied SFT record with sensitive tokens, PII, and custom terms scrubbed."""
    cleaned = copy.deepcopy(record)
    for msg in cleaned.get("messages", []):
        role = msg.get("role")
        if role == "system":
            msg["content"] = _scrub_system_content(str(msg.get("content") or ""), custom_rules)
        elif role == "tool":
            raw_body = str(msg.get("content") or "")
            try:
                parsed = json.loads(raw_body)
                scrubbed_obj = _scrub_json_value(parsed, custom_rules)
                msg["content"] = json.dumps(scrubbed_obj, ensure_ascii=False)
            except Exception:
                msg["content"] = scrub_text(raw_body, custom_rules)
        else:
            if msg.get("content"):
                msg["content"] = scrub_text(str(msg["content"]), custom_rules)
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), dict):
                    fn["arguments"] = _scrub_json_value(
                        fn["arguments"],
                        custom_rules,
                        skip_keys=NON_SCRUB_ARG_KEYS,
                    )

    meta = cleaned.get("feedback_meta")
    if isinstance(meta, dict) and isinstance(meta.get("notes"), str):
        meta["notes"] = scrub_text(meta["notes"], custom_rules)
    return cleaned


def validate_sft_record(
    record: dict[str, Any],
    schema_by_name: dict[str, dict[str, Any]],
) -> list[str]:
    """Validate a single exported SFT record against Workloop Phase 3/5 invariants."""
    errors: list[str] = []
    rid = str(record.get("id", "<no-id>"))
    msgs = record.get("messages", [])
    if not isinstance(msgs, list) or not msgs or msgs[0].get("role") != "system":
        return [f"{rid}: first message must be system"]

    sys_ctx, sys_errs = parse_system_runtime_context(str(msgs[0].get("content") or ""))
    errors.extend(f"{rid}: {e}" for e in sys_errs)
    if sys_ctx is None:
        return errors

    active_proj_ids = {
        str(p["id"]).lower() for p in sys_ctx["active_projects"] if isinstance(p, dict) and p.get("id")
    }
    if not any(m.get("role") == "user" and str(m.get("content") or "").strip() for m in msgs):
        errors.append(f"{rid}: missing non-empty user message")

    last = msgs[-1]
    if last.get("role") != "assistant" or not str(last.get("content") or "").strip():
        errors.append(f"{rid}: final message must be non-empty assistant response")
    if last.get("tool_calls"):
        errors.append(f"{rid}: final message cannot contain dangling tool_calls")

    seen_uuids: set[str] = set(active_proj_ids)
    seen_urls: set[str] = set()
    seen_tool_uuids: set[str] = set()
    tool_rounds_in_turn = 0
    saw_draft_tool = False

    for idx, m in enumerate(msgs):
        role = m.get("role")
        content = str(m.get("content") or "")
        if role == "user":
            tool_rounds_in_turn = 0
            u_uuids = extract_uuids(content)
            seen_uuids |= u_uuids
            seen_tool_uuids |= u_uuids
            seen_urls |= extract_urls(content)
        elif role == "assistant" and m.get("tool_calls"):
            tool_rounds_in_turn += 1
            if tool_rounds_in_turn > 2:
                errors.append(f"{rid} msg[{idx}]: exceeded max 2 tool rounds in a user turn")

            for tc in m["tool_calls"]:
                for ve in validate_tool_call(tc, schema_by_name):
                    errors.append(f"{rid} msg[{idx}]: {ve}")
                fn = tc.get("function", {})
                tname = fn.get("name")
                targs = fn.get("arguments")
                if not isinstance(targs, dict):
                    continue
                if tname in DRAFT_TOOLS:
                    saw_draft_tool = True

                pid = targs.get("projectId")
                if isinstance(pid, str) and pid.lower() not in active_proj_ids:
                    errors.append(f"{rid} msg[{idx}]: projectId {pid} not in system Active Projects")

                tid = targs.get("taskId")
                if tname in ("getTaskRevisionHistory", "proposeRevisionItems", "draftReviewMessage"):
                    if isinstance(tid, str) and tid.lower() not in seen_tool_uuids:
                        errors.append(
                            f"{rid} msg[{idx}]: {tname}.taskId {tid} not grounded in prior user/tool context"
                        )

                if tname == "proposeTaskFromBrief":
                    due_str = targs.get("dueAt")
                    rem_str = targs.get("reminderAt")
                    if isinstance(due_str, str) and isinstance(rem_str, str):
                        due_dt = parse_jakarta_iso(due_str)
                        rem_dt = parse_jakarta_iso(rem_str)
                        if due_dt and rem_dt and rem_dt > due_dt:
                            errors.append(
                                f"{rid} msg[{idx}]: reminderAt ({rem_str}) > dueAt ({due_str})"
                            )
        elif role == "tool":
            try:
                json.loads(content)
            except Exception as exc:
                errors.append(f"{rid} msg[{idx}]: invalid tool JSON ({exc})")
                continue
            t_uuids = extract_uuids(content)
            seen_uuids |= t_uuids
            seen_tool_uuids |= t_uuids
            seen_urls |= extract_urls(content)
        elif role == "assistant" and not m.get("tool_calls"):
            extra_uuids = extract_uuids(content) - seen_uuids
            extra_urls = extract_urls(content) - seen_urls
            if extra_uuids:
                errors.append(f"{rid} msg[{idx}]: ungrounded UUID(s) in assistant prose: {sorted(extra_uuids)}")
            if extra_urls:
                errors.append(f"{rid} msg[{idx}]: ungrounded URL(s) in assistant prose: {sorted(extra_urls)}")
            if saw_draft_tool:
                low = content.lower()
                for phrase in FALSE_DB_MUTATION_PHRASES:
                    if phrase in low:
                        errors.append(f"{rid} msg[{idx}]: false DB mutation claim {phrase!r}")

    return errors


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("id"):
                ids.add(str(obj["id"]))
        except Exception:
            continue
    return ids


def export_feedback_records(
    rows: list[dict[str, Any]],
    system_template: str,
    schema_by_name: dict[str, dict[str, Any]],
    output_path: Path,
    rejected_output: Path | None = None,
    include_exported: bool = False,
    scrub: bool = True,
    custom_rules: list[tuple[str, str]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Transform, scrub, validate, and idempotently append feedback rows to output_path."""
    rules = custom_rules or []
    existing_ids = set() if overwrite else _load_existing_ids(output_path)

    accepted_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    exported_feedback_ids: list[str] = []
    skipped_duplicate = 0
    skipped_ineligible = 0
    rejected_validation = 0

    for row in rows:
        raw_id = str(row.get("id") or "unknown")
        record_id = f"fb_{raw_id}"
        sanitized_row = {k: v for k, v in row.items() if k not in ("owner_id", "ownerId")}

        eligible, reason = is_row_eligible(sanitized_row, include_exported=include_exported)
        if not eligible:
            skipped_ineligible += 1
            rejected_records.append(
                {
                    "id": record_id,
                    "reason": reason,
                    "errors": [],
                    "raw_row": sanitized_row,
                }
            )
            continue

        if record_id in existing_ids:
            skipped_duplicate += 1
            continue

        try:
            messages = build_sft_messages(sanitized_row, system_template)
        except Exception as exc:
            rejected_validation += 1
            rejected_records.append(
                {
                    "id": record_id,
                    "reason": "reconstruction_error",
                    "errors": [str(exc)],
                    "raw_row": sanitized_row,
                }
            )
            continue

        corrected = sanitized_row.get("corrected_tool_calls_json")
        has_correction = isinstance(corrected, list) and len(corrected) > 0
        record: dict[str, Any] = {
            "id": record_id,
            "category": "feedback_corrected_draft" if has_correction else "feedback_upvoted",
            "messages": messages,
            "feedback_meta": {
                "feedback_id": raw_id,
                "message_id": sanitized_row.get("message_id"),
                "rating": sanitized_row.get("rating"),
                "has_correction": has_correction,
                "notes": sanitized_row.get("notes"),
                "created_at": sanitized_row.get("created_at"),
            },
        }

        if scrub:
            record = scrub_sft_record(record, rules)

        val_errors = validate_sft_record(record, schema_by_name)
        if val_errors:
            rejected_validation += 1
            rejected_records.append(
                {
                    "id": record_id,
                    "reason": "validation_failed",
                    "errors": val_errors,
                    "raw_row": sanitized_row,
                }
            )
            continue

        existing_ids.add(record_id)
        accepted_records.append(record)
        exported_feedback_ids.append(raw_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "a"
    with output_path.open(mode, encoding="utf-8") as fh:
        for rec in accepted_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if rejected_output is not None:
        rejected_output.parent.mkdir(parents=True, exist_ok=True)
        with rejected_output.open(mode, encoding="utf-8") as rfh:
            for rej in rejected_records:
                rfh.write(json.dumps(rej, ensure_ascii=False) + "\n")

    return {
        "status": "ok",
        "total_input": len(rows),
        "exported": len(accepted_records),
        "corrected_count": sum(1 for r in accepted_records if r["feedback_meta"]["has_correction"]),
        "upvoted_only_count": sum(
            1 for r in accepted_records if not r["feedback_meta"]["has_correction"]
        ),
        "skipped_duplicate": skipped_duplicate,
        "skipped_ineligible": skipped_ineligible,
        "rejected_validation": rejected_validation,
        "output_path": str(output_path),
        "rejected_output_path": str(rejected_output) if rejected_output else None,
        "exported_feedback_ids": exported_feedback_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and anonymize Workloop ai_feedback rows into SFT v2 JSONL."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL connection URL (defaults to DATABASE_URL or workloop/.env)",
    )
    parser.add_argument(
        "--input-jsonl",
        default=None,
        help="Optional local JSON/JSONL file of ai_feedback rows instead of querying Postgres",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_DIR / "datasets" / "sft_v2" / "feedback_sft.jsonl"),
        help="Output SFT v2 JSONL path (default: datasets/sft_v2/feedback_sft.jsonl)",
    )
    parser.add_argument(
        "--rejected-output",
        default=None,
        help="Optional JSONL path to write ineligible or validation-failed rows",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum number of feedback rows to fetch/read (default: 500)",
    )
    parser.add_argument(
        "--include-exported",
        action="store_true",
        help="Include rows that already have exported_to_sft_at set",
    )
    parser.add_argument(
        "--include-downvoted",
        action="store_true",
        help="Fetch downvoted rows without corrections (logged to --rejected-output)",
    )
    parser.add_argument(
        "--no-scrub",
        action="store_true",
        help="Disable built-in and custom PII/secret scrubbing",
    )
    parser.add_argument(
        "--scrub-term",
        action="append",
        default=[],
        help="Sensitive replacement rule 'OldName=NewName' or 'OldName' (repeatable)",
    )
    parser.add_argument(
        "--scrub-file",
        default=None,
        help="Optional file containing one scrub rule per line",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite --output (and --rejected-output) instead of idempotent append",
    )
    parser.add_argument(
        "--mark-exported",
        action="store_true",
        help="Update ai_feedback.exported_to_sft_at = NOW() in Postgres for exported rows",
    )
    args = parser.parse_args()

    system_template = (PROJECT_DIR / "configs" / "system_prompt.txt").read_text(encoding="utf-8")
    _, schema_by_name = load_tool_schemas(PROJECT_DIR / "configs" / "tool_schemas.json")
    custom_rules = parse_scrub_rules(
        args.scrub_term,
        Path(args.scrub_file) if args.scrub_file else None,
    )

    db_url: str | None = None
    if args.input_jsonl:
        rows = load_feedback_rows_from_file(Path(args.input_jsonl), limit=args.limit)
    else:
        db_url = resolve_database_url(args.database_url)
        rows = fetch_feedback_rows(
            db_url,
            limit=args.limit,
            include_exported=args.include_exported,
            include_downvoted=args.include_downvoted,
        )

    summary = export_feedback_records(
        rows=rows,
        system_template=system_template,
        schema_by_name=schema_by_name,
        output_path=Path(args.output),
        rejected_output=Path(args.rejected_output) if args.rejected_output else None,
        include_exported=args.include_exported,
        scrub=not args.no_scrub,
        custom_rules=custom_rules,
        overwrite=args.overwrite,
    )

    marked_count = 0
    if args.mark_exported and not args.input_jsonl and summary["exported_feedback_ids"]:
        assert db_url is not None
        marked_count = mark_rows_exported(db_url, summary["exported_feedback_ids"])

    summary["marked_exported_db"] = marked_count
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[export_feedback_to_sft] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
