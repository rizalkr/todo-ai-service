from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://[^\s<>\"')\]`]+", re.IGNORECASE)
JAKARTA_ISO_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+07:00$"
)

# Fields explicitly documented in tool_schemas.json as accepting null when unknown/unspecified.
NULLABLE_TOOL_ARGS: dict[str, set[str]] = {
    "proposeTaskFromBrief": {
        "projectId",
        "dueAt",
        "reminderAt",
        "requesterName",
        "recurringCadence",
    },
    "draftReviewMessage": {
        "versionNumber",
    },
}


def load_tool_schemas(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load tool_schemas.json and index function definitions by tool name."""
    schemas = json.loads(path.read_text(encoding="utf-8"))
    by_name = {entry["function"]["name"]: entry["function"] for entry in schemas}
    return schemas, by_name


def render_system_prompt(template: str, runtime_context: dict[str, Any]) -> str:
    """Render configs/system_prompt.txt using runtime_context fields."""
    active_projects = runtime_context.get("active_projects", [])
    user_tags = runtime_context.get("user_tags", [])
    rendered = template
    replacements = {
        "{current_timestamp}": str(runtime_context["current_timestamp"]),
        "{day_of_week}": str(runtime_context["day_of_week"]),
        "{active_projects_json}": json.dumps(active_projects, ensure_ascii=False),
        "{user_tags_json}": json.dumps(user_tags, ensure_ascii=False),
    }
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    return rendered.strip()


def parse_system_runtime_context(system_content: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Extract and validate Runtime Context fields from a rendered system message."""
    errs: list[str] = []
    ts_match = re.search(
        r"^- Current Timestamp:\s*(\S+)\s+\(([A-Za-z]+)\)\s*$",
        system_content,
        flags=re.MULTILINE,
    )
    proj_match = re.search(
        r"^- Active Projects:\s*(\[.*\])\s*$",
        system_content,
        flags=re.MULTILINE,
    )
    tags_match = re.search(
        r"^- User Custom Tags:\s*(\[.*\])\s*$",
        system_content,
        flags=re.MULTILINE,
    )
    if not ts_match:
        errs.append("system message missing '- Current Timestamp: <iso> (<Day>)'")
    if not proj_match:
        errs.append("system message missing '- Active Projects: [...]'")
    if not tags_match:
        errs.append("system message missing '- User Custom Tags: [...]'")
    if errs:
        return None, errs

    current_timestamp = ts_match.group(1)
    day_of_week = ts_match.group(2)
    dt = parse_jakarta_iso(current_timestamp)
    if dt is None:
        errs.append(f"invalid Asia/Jakarta ISO timestamp in system message: {current_timestamp}")
    elif dt.strftime("%A") != day_of_week:
        errs.append(
            f"day_of_week mismatch in system message: expected {dt.strftime('%A')}, got {day_of_week}"
        )

    try:
        active_projects = json.loads(proj_match.group(1))
        if not isinstance(active_projects, list):
            errs.append("Active Projects in system message must be a JSON array")
            active_projects = []
    except Exception as exc:
        errs.append(f"invalid Active Projects JSON: {exc}")
        active_projects = []

    try:
        user_tags = json.loads(tags_match.group(1))
        if not isinstance(user_tags, list):
            errs.append("User Custom Tags in system message must be a JSON array")
            user_tags = []
    except Exception as exc:
        errs.append(f"invalid User Custom Tags JSON: {exc}")
        user_tags = []

    if errs:
        return None, errs

    return {
        "current_timestamp": current_timestamp,
        "day_of_week": day_of_week,
        "dt": dt,
        "active_projects": active_projects,
        "user_tags": user_tags,
    }, []


def parse_jakarta_iso(value: str) -> datetime | None:
    """Parse strict YYYY-MM-DDTHH:MM:SS+07:00 timestamp."""
    if not isinstance(value, str) or not JAKARTA_ISO_RE.match(value):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def extract_uuids(text: str) -> set[str]:
    """Return lowercase UUID strings found in text."""
    return {m.lower() for m in UUID_RE.findall(text or "")}


def extract_urls(text: str) -> set[str]:
    """Return normalized HTTP(S) URLs found in text."""
    urls: set[str] = set()
    for match in URL_RE.findall(text or ""):
        cleaned = match.rstrip(".,;:!?")
        if cleaned:
            urls.add(cleaned)
    return urls


def _check_primitive_type(
    tool_name: str,
    key: str,
    val: Any,
    prop_schema: dict[str, Any],
) -> list[str]:
    errs: list[str] = []
    expected_type = prop_schema.get("type")
    if expected_type == "string":
        if not isinstance(val, str):
            errs.append(f"tool {tool_name}.{key} expected string, got {type(val).__name__}")
    elif expected_type == "integer":
        if not isinstance(val, int) or isinstance(val, bool):
            errs.append(f"tool {tool_name}.{key} expected integer, got {type(val).__name__}")
    elif expected_type == "number":
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            errs.append(f"tool {tool_name}.{key} expected number, got {type(val).__name__}")
    elif expected_type == "boolean":
        if not isinstance(val, bool):
            errs.append(f"tool {tool_name}.{key} expected boolean, got {type(val).__name__}")
    elif expected_type == "array":
        if not isinstance(val, list):
            errs.append(f"tool {tool_name}.{key} expected array, got {type(val).__name__}")
    elif expected_type == "object":
        if not isinstance(val, dict):
            errs.append(f"tool {tool_name}.{key} expected object, got {type(val).__name__}")

    if not errs and "enum" in prop_schema and val not in prop_schema["enum"]:
        errs.append(f"tool {tool_name}.{key}={val!r} not in enum {prop_schema['enum']}")
    return errs


def validate_tool_call(
    tc: dict[str, Any],
    schema_by_name: dict[str, dict[str, Any]],
) -> list[str]:
    """Validate a single OpenAI/Qwen tool_call dict against tool_schemas.json."""
    errs: list[str] = []
    fn = tc.get("function")
    if not isinstance(fn, dict):
        return ["tool_call missing function dict"]

    name = fn.get("name")
    if name not in schema_by_name:
        return [f"unknown tool name: {name}"]

    args = fn.get("arguments")
    if not isinstance(args, dict):
        return [
            f"tool {name} arguments must be a dict for Qwen2.5 chat_template, got {type(args).__name__}"
        ]

    param_schema = schema_by_name[name]["parameters"]
    props = param_schema.get("properties", {})
    required = param_schema.get("required", [])
    nullable_fields = NULLABLE_TOOL_ARGS.get(name, set())

    for req in required:
        if req not in args or args[req] is None:
            errs.append(f"tool {name} missing required arg: {req}")
        elif isinstance(args[req], str) and not args[req].strip():
            errs.append(f"tool {name} required arg {req} cannot be blank")
        elif isinstance(args[req], list) and len(args[req]) == 0:
            errs.append(f"tool {name} required arg {req} cannot be empty list")

    for k, v in args.items():
        if k not in props:
            errs.append(f"tool {name} unexpected arg: {k}")
            continue
        prop = props[k]
        if v is None:
            if k not in nullable_fields:
                errs.append(f"tool {name}.{k} cannot be null")
            continue

        field_errs = _check_primitive_type(name, k, v, prop)
        errs.extend(field_errs)
        if field_errs:
            continue

        if k in ("projectId", "taskId") and not UUID_RE.fullmatch(v.strip()):
            errs.append(f"tool {name}.{k} must be a valid UUID, got {v!r}")
        if k in ("dueAt", "reminderAt") and parse_jakarta_iso(v) is None:
            errs.append(
                f"tool {name}.{k} must be valid ISO-8601 +07:00 timestamp, got {v!r}"
            )
        if k == "limit" and (v < 1 or v > 30):
            errs.append(f"tool {name}.limit must be within 1..30, got {v}")
        if k == "versionNumber" and v < 1:
            errs.append(f"tool {name}.versionNumber must be >= 1, got {v}")

        if prop.get("type") == "array" and isinstance(v, list):
            item_schema = prop.get("items", {})
            item_type = item_schema.get("type")
            if item_type == "string":
                for idx, elem in enumerate(v):
                    if not isinstance(elem, str) or not elem.strip():
                        errs.append(f"tool {name}.{k}[{idx}] must be a non-empty string")
            elif item_type == "object":
                sub_props = item_schema.get("properties", {})
                sub_req = item_schema.get("required", [])
                for idx, elem in enumerate(v):
                    if not isinstance(elem, dict):
                        errs.append(f"tool {name}.{k}[{idx}] must be an object")
                        continue
                    for sr in sub_req:
                        if sr not in elem or not isinstance(elem[sr], str) or not elem[sr].strip():
                            errs.append(f"tool {name}.{k}[{idx}] missing required {sr}")
                    for sk, sv in elem.items():
                        if sk not in sub_props:
                            errs.append(f"tool {name}.{k}[{idx}] unexpected key {sk}")
                        elif sv is not None:
                            errs.extend(
                                _check_primitive_type(f"{name}.{k}[{idx}]", sk, sv, sub_props[sk])
                            )

    return errs
