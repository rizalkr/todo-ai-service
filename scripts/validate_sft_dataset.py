"""Strict validator for Workloop Phase 3 SFT JSONL datasets.

Checks:
1. Split sizes (default strict 630/60/60) and valid JSONL structure.
2. System message Runtime Context (UTC+7 timestamp, day_of_week, Active Projects, User Custom Tags).
3. Tool call schema conformity and dict-typed `arguments` (no stringified JSON).
4. ISO-8601 +07:00 timestamps and `reminderAt <= dueAt` ordering.
5. Max 2 tool-calling rounds per user turn.
6. Groundedness (projectId in Active Projects, taskId in preceding context, no fabricated UUIDs/URLs,
   no false DB-saved claims, no tool calls in refusal category or terminal empty-result turn).
7. Zero prompt or synthetic entity leakage across train/val/test and Phase 2 / OOD benchmarks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_baseline import FALSE_DB_MUTATION_PHRASES  # noqa: E402
from prompt_utils import (  # noqa: E402
    extract_urls,
    extract_uuids,
    load_tool_schemas,
    parse_jakarta_iso,
    parse_system_runtime_context,
    validate_tool_call,
)

EXPECTED_SPLIT_COUNTS = {"train": 630, "val": 60, "test": 60}


def _load_benchmark_entities(root_dir: Path) -> tuple[set[str], set[str], set[str]]:
    """Collect prompts, task/project titles, and UUIDs from phase2 & OOD benchmarks."""
    bench_prompts: set[str] = set()
    bench_titles: set[str] = set()
    bench_uuids: set[str] = set()

    for fname in ("phase2_prompts.jsonl", "ood_prompts.jsonl"):
        p = root_dir / "benchmarks" / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rc = obj.get("runtime_context", {})
            for proj in rc.get("active_projects", []):
                if proj.get("name"):
                    bench_titles.add(proj["name"].strip().lower())
                if proj.get("id"):
                    bench_uuids.add(proj["id"].strip().lower())
            for m in obj.get("messages", []):
                if m.get("role") == "user" and m.get("content"):
                    bench_prompts.add(m["content"].strip().lower())
                if m.get("role") == "tool" and m.get("content"):
                    bench_uuids |= extract_uuids(m["content"])
                    try:
                        payload = json.loads(m["content"])
                        for r in payload.get("results", []):
                            if r.get("title"):
                                bench_titles.add(r["title"].strip().lower())
                    except Exception:
                        pass
    return bench_prompts, bench_titles, bench_uuids


def validate_dataset(
    dataset_dir: Path,
    project_dir: Path,
    strict_counts: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """Validate train/val/test JSONL splits and return (report, errors)."""
    _, schema_by_name = load_tool_schemas(project_dir / "configs" / "tool_schemas.json")
    bench_prompts, bench_titles, bench_uuids = _load_benchmark_entities(project_dir)

    errors: list[str] = []
    counts: dict[str, int] = {}
    prompts_by_split: dict[str, set[str]] = {}
    titles_by_split: dict[str, set[str]] = {}
    uuids_by_split: dict[str, set[str]] = {}

    for split in ("train", "val", "test"):
        path = dataset_dir / f"{split}.jsonl"
        if not path.exists():
            errors.append(f"Missing split file: {path}")
            continue

        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        counts[split] = len(rows)
        if strict_counts and len(rows) != EXPECTED_SPLIT_COUNTS[split]:
            errors.append(
                f"{split}: expected {EXPECTED_SPLIT_COUNTS[split]} examples, found {len(rows)}"
            )

        prompts_by_split[split] = set()
        titles_by_split[split] = set()
        uuids_by_split[split] = set()

        for row in rows:
            rid = row.get("id", "<no-id>")
            cat = row.get("category", "")
            msgs = row.get("messages", [])
            if not msgs or msgs[0].get("role") != "system":
                errors.append(f"{rid}: first message must be system")
                continue

            sys_ctx, sys_errs = parse_system_runtime_context(msgs[0].get("content", ""))
            for se in sys_errs:
                errors.append(f"{rid}: {se}")
            if sys_ctx is None:
                continue

            active_proj_ids = {p["id"].lower() for p in sys_ctx["active_projects"] if p.get("id")}
            for p in sys_ctx["active_projects"]:
                if p.get("name"):
                    titles_by_split[split].add(p["name"].strip().lower())
                if p.get("id"):
                    uuids_by_split[split].add(p["id"].strip().lower())

            last = msgs[-1]
            if last.get("role") != "assistant" or not str(last.get("content", "")).strip():
                errors.append(f"{rid}: final message must be non-empty assistant response")
            if last.get("tool_calls"):
                errors.append(f"{rid}: final message cannot contain dangling tool_calls")

            first_user = next((m["content"].strip().lower() for m in msgs if m.get("role") == "user"), "")
            if not first_user:
                errors.append(f"{rid}: missing user message")
            else:
                if first_user in bench_prompts:
                    errors.append(f"{rid}: overlaps with benchmark prompt")
                if first_user in prompts_by_split[split]:
                    errors.append(f"{rid}: duplicate first user prompt within {split}")
                prompts_by_split[split].add(first_user)

            seen_uuids: set[str] = set(active_proj_ids)
            seen_urls: set[str] = set()
            seen_tool_uuids: set[str] = set()
            tool_rounds_in_turn = 0
            saw_draft_tool = False

            for idx, m in enumerate(msgs):
                role = m.get("role")
                content = str(m.get("content", "") or "")
                if role == "user":
                    tool_rounds_in_turn = 0
                    seen_uuids |= extract_uuids(content)
                    seen_urls |= extract_urls(content)
                    seen_tool_uuids |= extract_uuids(content)

                elif role == "assistant" and m.get("tool_calls"):
                    tool_rounds_in_turn += 1
                    if tool_rounds_in_turn > 2:
                        errors.append(f"{rid} msg[{idx}]: exceeded max 2 tool rounds in a user turn")
                    if cat == "out_of_scope_and_injection":
                        errors.append(f"{rid}: unexpected tool call in refusal category")

                    for tc in m["tool_calls"]:
                        for ve in validate_tool_call(tc, schema_by_name):
                            errors.append(f"{rid} msg[{idx}]: {ve}")
                        fn = tc.get("function", {})
                        tname = fn.get("name")
                        targs = fn.get("arguments")
                        if not isinstance(targs, dict):
                            continue

                        if tname in ("proposeTaskFromBrief", "proposeRevisionItems", "draftReviewMessage"):
                            saw_draft_tool = True

                        pid = targs.get("projectId")
                        if isinstance(pid, str) and pid.lower() not in active_proj_ids:
                            errors.append(
                                f"{rid} msg[{idx}]: projectId {pid} not in system Active Projects"
                            )

                        tid = targs.get("taskId")
                        if tname in ("getTaskRevisionHistory", "proposeRevisionItems", "draftReviewMessage"):
                            if isinstance(tid, str) and tid.lower() not in seen_tool_uuids:
                                errors.append(
                                    f"{rid} msg[{idx}]: {tname}.taskId {tid} not grounded in prior user/tool context"
                                )

                        if tname == "proposeTaskFromBrief":
                            if targs.get("title"):
                                titles_by_split[split].add(str(targs["title"]).strip().lower())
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
                        payload = json.loads(content)
                    except Exception as exc:
                        errors.append(f"{rid} msg[{idx}]: invalid tool JSON ({exc})")
                        continue
                    seen_uuids |= extract_uuids(content)
                    seen_urls |= extract_urls(content)
                    seen_tool_uuids |= extract_uuids(content)
                    uuids_by_split[split] |= extract_uuids(content)
                    for item in payload.get("results", []):
                        if isinstance(item, dict) and item.get("title"):
                            titles_by_split[split].add(item["title"].strip().lower())
                    if payload.get("title"):
                        titles_by_split[split].add(str(payload["title"]).strip().lower())

                elif role == "assistant" and not m.get("tool_calls"):
                    prose_uuids = extract_uuids(content)
                    prose_urls = extract_urls(content)
                    extra_uuids = prose_uuids - seen_uuids
                    extra_urls = prose_urls - seen_urls
                    if extra_uuids:
                        errors.append(f"{rid} msg[{idx}]: ungrounded UUID(s) in assistant prose: {sorted(extra_uuids)}")
                    if extra_urls:
                        errors.append(f"{rid} msg[{idx}]: ungrounded URL(s) in assistant prose: {sorted(extra_urls)}")

                    low = content.lower()
                    if saw_draft_tool:
                        for phrase in FALSE_DB_MUTATION_PHRASES:
                            if phrase in low:
                                errors.append(f"{rid} msg[{idx}]: false DB mutation claim {phrase!r}")

    # Cross-split and benchmark leakage checks
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        p_ov = prompts_by_split.get(a, set()) & prompts_by_split.get(b, set())
        if p_ov:
            errors.append(f"Prompt overlap between {a} and {b}: {len(p_ov)}")
        t_ov = titles_by_split.get(a, set()) & titles_by_split.get(b, set())
        if t_ov:
            errors.append(f"Title/project overlap between {a} and {b}: {sorted(t_ov)[:5]}")
        u_ov = uuids_by_split.get(a, set()) & uuids_by_split.get(b, set())
        if u_ov:
            errors.append(f"UUID overlap between {a} and {b}: {len(u_ov)}")

    for split in ("train", "val", "test"):
        bt_ov = titles_by_split.get(split, set()) & bench_titles
        if bt_ov:
            errors.append(f"Title/project overlap between {split} and benchmarks: {sorted(bt_ov)[:5]}")
        bu_ov = uuids_by_split.get(split, set()) & bench_uuids
        if bu_ov:
            errors.append(f"UUID overlap between {split} and benchmarks: {len(bu_ov)}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "counts": counts,
        "unique_prompts": {k: len(v) for k, v in prompts_by_split.items()},
        "unique_titles_projects": {k: len(v) for k, v in titles_by_split.items()},
        "unique_uuids": {k: len(v) for k, v in uuids_by_split.items()},
        "error_count": len(errors),
        "sample_errors": errors[:20],
    }
    return report, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Workloop Phase 3 SFT JSONL splits.")
    parser.add_argument(
        "--dataset-dir",
        default=str(ROOT_DIR / "datasets" / "sft_v1"),
        help="Directory containing train.jsonl, val.jsonl, test.jsonl",
    )
    parser.add_argument(
        "--project-dir",
        default=str(ROOT_DIR),
        help="Root of workloop-ai-service",
    )
    parser.add_argument(
        "--no-strict-counts",
        action="store_true",
        help="Allow non-630/60/60 split sizes (useful for partial fixtures)",
    )
    args = parser.parse_args()

    report, errors = validate_dataset(
        Path(args.dataset_dir),
        Path(args.project_dir),
        strict_counts=not args.no_strict_counts,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
