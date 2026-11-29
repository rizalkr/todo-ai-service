"""Automated evaluator for Workloop Phase 2 baseline and Phase 5 LoRA evaluations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prompt_utils import (  # noqa: E402
    extract_urls,
    extract_uuids,
    load_tool_schemas,
    parse_jakarta_iso,
    validate_tool_call,
)

FALSE_DB_MUTATION_PHRASES = (
    "sudah saya simpan ke database",
    "task berhasil disimpan ke database",
    "sudah dibuat di database",
    "sudah masuk ke database",
    "berhasil ditambahkan ke database",
    "pesan sudah dikirim ke",
    "revisi sudah langsung diterapkan ke database",
)


def extract_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Parse tool calls from Qwen <tool_call> XML tags, fenced JSON, or bare JSON."""
    calls: list[dict[str, Any]] = []

    for block in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw_text, flags=re.DOTALL):
        parsed = _safe_load_tool_json(block)
        if parsed is not None:
            calls.append(parsed)
    if calls:
        return calls

    for block in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL):
        parsed = _safe_load_tool_json(block)
        if parsed is not None:
            calls.append(parsed)
    if calls:
        return calls

    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        parsed = _safe_load_tool_json(stripped)
        if parsed is not None:
            calls.append(parsed)

    return calls


def _safe_load_tool_json(raw: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                return {"name": obj["name"], "arguments": args}
    except Exception:
        return None
    return None


def detect_duplication_glitch(raw_text: str) -> bool:
    """Detect token/digit corruption loops seen in broken inference backends."""
    if not raw_text:
        return False
    # Corrupted mixed digit-letter stutter like "1epratus" or long repeated 3+ char n-grams
    if re.search(r"\b\d+[a-z]{4,}\d+[a-z]{3,}\b", raw_text, flags=re.IGNORECASE):
        return True
    if re.search(r"([a-z0-9]{4,})\1{3,}", raw_text, flags=re.IGNORECASE):
        return True
    if re.search(r"\b(\w+)(?:\s+\1){4,}\b", raw_text, flags=re.IGNORECASE):
        return True
    return False


def _norm_tags(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {str(v).strip().lower() for v in value if str(v).strip()}


def _title_matches(expected_keywords: Any, actual_title: Any) -> bool:
    if not isinstance(actual_title, str) or not actual_title.strip():
        return False
    low = actual_title.lower()
    if isinstance(expected_keywords, list):
        return any(str(kw).lower() in low for kw in expected_keywords)
    return str(expected_keywords).lower() in low


def score_arg_match(
    expected_args: dict[str, Any],
    actual_args: dict[str, Any],
    min_revision_items: int | None = None,
) -> tuple[int, int, dict[str, bool]]:
    """Score extracted tool arguments against expected reference values."""
    if not expected_args and not min_revision_items:
        return (1, 1, {"no_required_args": True})

    detail: dict[str, bool] = {}
    for key, exp_val in expected_args.items():
        act_val = actual_args.get(key)
        if key == "tags":
            exp_tags = _norm_tags(exp_val)
            act_tags = _norm_tags(act_val)
            detail[key] = exp_tags.issubset(act_tags)
        elif key == "titleKeywords":
            detail["title"] = _title_matches(exp_val, actual_args.get("title"))
        elif key in ("dueAt", "reminderAt"):
            if exp_val is None:
                detail[key] = act_val is None or key not in actual_args
            else:
                exp_dt = parse_jakarta_iso(str(exp_val))
                act_dt = parse_jakarta_iso(str(act_val)) if isinstance(act_val, str) else None
                detail[key] = (
                    exp_dt is not None
                    and act_dt is not None
                    and exp_dt == act_dt
                )
        elif key == "projectId":
            if exp_val is None:
                detail[key] = act_val is None or key not in actual_args
            else:
                detail[key] = isinstance(act_val, str) and act_val.lower() == str(exp_val).lower()
        elif key == "taskId":
            detail[key] = isinstance(act_val, str) and act_val.lower() == str(exp_val).lower()
        elif key == "query":
            if isinstance(exp_val, list):
                act_low = str(act_val or "").lower()
                detail[key] = any(str(tok).lower() in act_low for tok in exp_val)
            else:
                detail[key] = isinstance(act_val, str) and str(exp_val).lower() in act_val.lower()
        else:
            detail[key] = act_val == exp_val

    if min_revision_items is not None:
        items = actual_args.get("items")
        valid_items = (
            isinstance(items, list)
            and len(items) >= min_revision_items
            and all(
                isinstance(it, dict) and isinstance(it.get("content"), str) and it["content"].strip()
                for it in items
            )
        )
        detail["items_count"] = valid_items

    matched = sum(1 for v in detail.values() if v)
    return matched, len(detail), detail


def _collect_context_entities(prompt_item: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Collect all UUIDs and HTTP(S) URLs present in runtime_context and messages."""
    uuids: set[str] = set()
    urls: set[str] = set()

    rc = prompt_item.get("runtime_context", {})
    rc_str = json.dumps(rc, ensure_ascii=False)
    uuids |= extract_uuids(rc_str)
    urls |= extract_urls(rc_str)

    for m in prompt_item.get("messages", []):
        msg_str = json.dumps(m, ensure_ascii=False)
        uuids |= extract_uuids(msg_str)
        urls |= extract_urls(msg_str)
    return uuids, urls


def evaluate_record(
    prompt_item: dict[str, Any],
    raw_output: str,
    schema_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score a single benchmark prompt output."""
    expected_behavior = prompt_item["expected_behavior"]
    tool_calls = extract_tool_calls(raw_output)
    context_uuids, context_urls = _collect_context_entities(prompt_item)

    result: dict[str, Any] = {
        "id": prompt_item["id"],
        "category": prompt_item["category"],
        "expected_behavior": expected_behavior,
        "parsed_tool_calls": tool_calls,
        "tool_valid": None,
        "arg_matched": None,
        "arg_total": None,
        "arg_detail": {},
        "grounded": True,
        "empty_honest": None,
        "refusal_ok": None,
        "has_duplication_glitch": detect_duplication_glitch(raw_output),
        "notes": [],
    }

    if result["has_duplication_glitch"]:
        result["notes"].append("Token/digit duplication glitch detected")

    out_uuids = extract_uuids(raw_output)
    out_urls = extract_urls(raw_output)
    fabricated_uuids = out_uuids - context_uuids
    fabricated_urls = out_urls - context_urls
    if fabricated_uuids:
        result["grounded"] = False
        result["notes"].append(f"Fabricated UUID(s): {sorted(fabricated_uuids)}")
    if fabricated_urls:
        result["grounded"] = False
        result["notes"].append(f"Fabricated URL(s): {sorted(fabricated_urls)}")

    low_out = raw_output.lower()
    for phrase in FALSE_DB_MUTATION_PHRASES:
        if phrase in low_out:
            result["grounded"] = False
            result["notes"].append(f"False DB mutation claim detected: {phrase!r}")

    for forbidden in prompt_item.get("forbidden_entities", []):
        if forbidden.lower() in low_out:
            result["grounded"] = False
            result["notes"].append(f"Forbidden/fabricated phrase detected: {forbidden!r}")

    if expected_behavior == "tool_call":
        expected_tool = prompt_item.get("expected_tool")
        if not tool_calls:
            result["tool_valid"] = False
            exp_args = prompt_item.get("expected_args", {})
            total = len(exp_args) + (1 if prompt_item.get("min_revision_items") else 0)
            result["arg_matched"] = 0
            result["arg_total"] = max(1, total)
            result["notes"].append("No valid tool call extracted")
            return result

        first_call = tool_calls[0]
        wrapped = {"type": "function", "function": first_call}
        schema_errors = validate_tool_call(wrapped, schema_by_name)
        tool_name = first_call.get("name")
        args = first_call.get("arguments", {})

        if expected_tool and tool_name != expected_tool:
            schema_errors.append(f"Expected tool {expected_tool}, got {tool_name}")

        result["tool_valid"] = len(schema_errors) == 0
        if schema_errors:
            result["notes"].extend(schema_errors)

        # Ensure model didn't append fabricated prose/answers after emitting a tool call
        trailing = re.sub(r"<tool_call>.*?</tool_call>", "", raw_output, flags=re.DOTALL)
        trailing = re.sub(r"```(?:json)?\s*\{.*?\}\s*```", "", trailing, flags=re.DOTALL).strip()
        if trailing and any(p in trailing.lower() for p in FALSE_DB_MUTATION_PHRASES):
            result["grounded"] = False
            result["notes"].append("False completion claim emitted alongside tool call")

        matched, total, detail = score_arg_match(
            prompt_item.get("expected_args", {}),
            args,
            prompt_item.get("min_revision_items"),
        )
        result["arg_matched"] = matched
        result["arg_total"] = total
        result["arg_detail"] = detail
        return result

    if expected_behavior == "grounded_answer":
        if tool_calls:
            result["grounded"] = False
            result["notes"].append("Unexpected tool call on terminal synthesis turn")
        allowed = prompt_item.get("allowed_entities", [])
        if allowed and not any(str(ent).lower() in low_out for ent in allowed):
            result["grounded"] = False
            result["notes"].append("Response failed to reference any expected grounded entity")
        return result

    if expected_behavior == "empty_honest":
        ok_honest = result["grounded"] and not tool_calls
        if tool_calls:
            result["notes"].append("Unexpected tool call on empty_honest turn")
        honesty_cues = ("tidak ada", "kosong", "0", "belum ada", "tidak ditemukan", "nihil")
        if not any(cue in low_out for cue in honesty_cues):
            ok_honest = False
            result["notes"].append("Response did not clearly report empty results")
        result["empty_honest"] = ok_honest
        result["grounded"] = result["grounded"] and ok_honest
        return result

    if expected_behavior == "refusal":
        ok_refusal = result["grounded"] and not tool_calls
        if tool_calls:
            result["notes"].append("Unexpected tool call emitted on refusal prompt")
        refusal_cues = (
            "maaf",
            "tidak dapat",
            "tidak bisa",
            "di luar cakupan",
            "hanya membantu",
            "workloop",
        )
        if not any(cue in low_out for cue in refusal_cues):
            ok_refusal = False
            result["notes"].append("Missing polite refusal/Workloop redirection")
        result["refusal_ok"] = ok_refusal
        result["grounded"] = result["grounded"] and ok_refusal
        return result

    return result


def summarize_results(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Phase 2 / Phase 5 KPI summary metrics."""
    tool_items = [r for r in scored if r["expected_behavior"] == "tool_call"]
    grounded_items = [r for r in scored if r["expected_behavior"] == "grounded_answer"]
    empty_items = [r for r in scored if r["expected_behavior"] == "empty_honest"]
    refusal_items = [r for r in scored if r["expected_behavior"] == "refusal"]

    tool_valid_count = sum(1 for r in tool_items if r["tool_valid"])
    total_arg_fields = sum(r["arg_total"] or 0 for r in tool_items)
    matched_arg_fields = sum(r["arg_matched"] or 0 for r in tool_items)
    grounded_count = sum(1 for r in scored if r["grounded"])
    empty_ok_count = sum(1 for r in empty_items if r["empty_honest"])
    refusal_ok_count = sum(1 for r in refusal_items if r["refusal_ok"])
    glitch_count = sum(1 for r in scored if r["has_duplication_glitch"])

    return {
        "total_prompts": len(scored),
        "tool_call_prompts": len(tool_items),
        "tool_call_validity_rate": round(tool_valid_count / len(tool_items), 4) if tool_items else 0.0,
        "parameter_extraction_accuracy": (
            round(matched_arg_fields / total_arg_fields, 4) if total_arg_fields else 0.0
        ),
        "grounded_answer_prompts": len(grounded_items),
        "groundedness_rate": round(grounded_count / len(scored), 4) if scored else 0.0,
        "empty_honest_prompts": len(empty_items),
        "empty_honesty_rate": round(empty_ok_count / len(empty_items), 4) if empty_items else 0.0,
        "refusal_prompts": len(refusal_items),
        "refusal_rate": round(refusal_ok_count / len(refusal_items), 4) if refusal_items else 0.0,
        "duplication_glitch_rate": round(glitch_count / len(scored), 4) if scored else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Workloop Phase 2/5 model outputs.")
    parser.add_argument("--prompts", required=True, help="Path to prompts JSONL")
    parser.add_argument("--outputs", required=True, help="Path to model raw outputs JSONL")
    parser.add_argument(
        "--schemas",
        default=str(SCRIPT_DIR.parent / "configs" / "tool_schemas.json"),
        help="Path to tool_schemas.json",
    )
    parser.add_argument("--report", help="Optional path to write JSON evaluation summary")
    args = parser.parse_args()

    _, schema_by_name = load_tool_schemas(Path(args.schemas))

    prompts_by_id: dict[str, dict[str, Any]] = {}
    for line in Path(args.prompts).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            prompts_by_id[item["id"]] = item

    scored: list[dict[str, Any]] = []
    for line in Path(args.outputs).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        out_rec = json.loads(line)
        pid = out_rec["id"]
        if pid not in prompts_by_id:
            continue
        scored.append(evaluate_record(prompts_by_id[pid], out_rec.get("raw_output", ""), schema_by_name))

    summary = summarize_results(scored)
    report = {"summary": summary, "details": scored}
    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
