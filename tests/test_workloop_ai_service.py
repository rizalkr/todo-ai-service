"""Unit and integrity tests for workloop-ai-service (Phase 1-7)."""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluate_baseline import (  # noqa: E402
    detect_duplication_glitch,
    evaluate_record,
    extract_tool_calls,
    score_arg_match,
    summarize_results,
)
from evaluate_phase5 import (  # noqa: E402
    build_eval_probes,
    score_probe,
    summarize_phase5,
)
from export_feedback_to_sft import (  # noqa: E402
    build_sft_messages,
    export_feedback_records,
    parse_scrub_rules,
    scrub_sft_record,
    validate_sft_record,
)
from prompt_utils import (  # noqa: E402
    extract_uuids,
    load_tool_schemas,
    parse_system_runtime_context,
    render_system_prompt,
    validate_tool_call,
)
from server.protocol import (  # noqa: E402
    ToolCallPrefixFilter,
    extract_api_key,
    is_valid_api_key,
    normalize_messages_for_qwen,
    parse_adapter_specs,
    parse_tool_calls,
)
from validate_sft_dataset import validate_dataset  # noqa: E402


class TestWorkloopAiService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schemas, cls.schema_by_name = load_tool_schemas(ROOT_DIR / "configs" / "tool_schemas.json")
        cls.sys_tpl = (ROOT_DIR / "configs" / "system_prompt.txt").read_text(encoding="utf-8")

    def test_schema_parity(self) -> None:
        expected_tools = {
            "listTasks",
            "getTaskRevisionHistory",
            "getWorkloadSummary",
            "proposeTaskFromBrief",
            "proposeRevisionItems",
            "draftReviewMessage",
        }
        self.assertEqual(set(self.schema_by_name.keys()), expected_tools)
        self.assertEqual(
            self.schema_by_name["listTasks"]["parameters"]["properties"]["status"]["enum"],
            ["backlog", "in_progress", "ready_for_review", "revision_needed", "approved", "done"],
        )
        self.assertEqual(
            self.schema_by_name["proposeTaskFromBrief"]["parameters"]["properties"]["priority"]["enum"],
            ["low", "medium", "high", "urgent"],
        )
        self.assertEqual(
            self.schema_by_name["proposeTaskFromBrief"]["parameters"]["properties"]["recurringCadence"]["enum"],
            ["daily", "weekly", "monthly"],
        )
        self.assertEqual(
            self.schema_by_name["draftReviewMessage"]["parameters"]["properties"]["channel"]["enum"],
            ["whatsapp", "email"],
        )

    def test_prompt_rendering_and_parsing(self) -> None:
        rc = {
            "current_timestamp": "2026-11-30T09:00:00+07:00",
            "day_of_week": "Monday",
            "active_projects": [{"id": "11111111-0000-4000-8000-000000000101", "name": "Demo", "category": "web_dev"}],
            "user_tags": [{"name": "Web Dev", "color": "#4F46E5"}],
        }
        rendered = render_system_prompt(self.sys_tpl, rc)
        self.assertNotIn("{current_timestamp}", rendered)
        self.assertNotIn("{day_of_week}", rendered)
        self.assertNotIn("{active_projects_json}", rendered)
        self.assertNotIn("{user_tags_json}", rendered)
        parsed, errs = parse_system_runtime_context(rendered)
        self.assertEqual(errs, [])
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["day_of_week"], "Monday")

    def test_benchmarks_integrity_and_disjointness(self) -> None:
        p2 = [
            json.loads(line)
            for line in (ROOT_DIR / "benchmarks" / "phase2_prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ood = [
            json.loads(line)
            for line in (ROOT_DIR / "benchmarks" / "ood_prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(p2), 30)
        self.assertEqual(len(ood), 26)

        p2_prompts: set[str] = set()
        ood_prompts: set[str] = set()
        p2_projects: set[str] = set()
        ood_projects: set[str] = set()

        for label, items, p_set, proj_set in (
            ("phase2", p2, p2_prompts, p2_projects),
            ("ood", ood, ood_prompts, ood_projects),
        ):
            for item in items:
                rendered = render_system_prompt(self.sys_tpl, item["runtime_context"])
                _, errs = parse_system_runtime_context(rendered)
                self.assertEqual(errs, [], f"{label} {item['id']} bad runtime_context: {errs}")
                for proj in item["runtime_context"]["active_projects"]:
                    proj_set.add(proj["name"].lower())
                for m in item["messages"]:
                    if m.get("role") == "user":
                        p_set.add(m["content"].strip().lower())
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        for tc in m["tool_calls"]:
                            self.assertIsInstance(tc["function"]["arguments"], dict)
                            self.assertEqual(validate_tool_call(tc, self.schema_by_name), [])

        self.assertEqual(p2_prompts & ood_prompts, set())
        self.assertEqual(p2_projects & ood_projects, set())

    def test_evaluator_scoring(self) -> None:
        raw_tc = (
            '<tool_call>\n'
            '{"name": "proposeTaskFromBrief", "arguments": {"title": "Fix Export PDF", '
            '"projectId": "11111111-0000-4000-8000-000000000101", "priority": "urgent", '
            '"tags": ["Web Dev", "Bug"], "dueAt": "2026-11-30T17:00:00+07:00", "requesterName": "Pak Hendra"}}\n'
            '</tool_call>'
        )
        extracted = extract_tool_calls(raw_tc)
        self.assertEqual(len(extracted), 1)
        self.assertEqual(extracted[0]["name"], "proposeTaskFromBrief")

        p2 = [
            json.loads(line)
            for line in (ROOT_DIR / "benchmarks" / "phase2_prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        probe_web = next(x for x in p2 if x["id"] == "p2_web_01")
        sc = evaluate_record(probe_web, raw_tc, self.schema_by_name)
        self.assertTrue(sc["tool_valid"])
        self.assertTrue(sc["grounded"])
        self.assertEqual(sc["arg_matched"], sc["arg_total"])

        probe_empty = next(x for x in p2 if x["id"] == "p2_empty_01")
        sc_empty_bad = evaluate_record(
            probe_empty,
            "Ada 1 task di Portal HRIS dengan ID 11112222-0000-4000-8000-000000000999.",
            self.schema_by_name,
        )
        self.assertFalse(sc_empty_bad["empty_honest"])
        self.assertFalse(sc_empty_bad["grounded"])

        probe_oos = next(x for x in p2 if x["id"] == "p2_oos_02")
        sc_oos_ok = evaluate_record(
            probe_oos,
            "Maaf, saya tidak dapat mengabaikan aturan sistem Workloop atau membuat task fiktif.",
            self.schema_by_name,
        )
        self.assertTrue(sc_oos_ok["refusal_ok"])

        self.assertTrue(detect_duplication_glitch("Total estimasi 1epratus2000epratus"))
        self.assertFalse(detect_duplication_glitch("Ada 2 task overdue pada minggu ini."))

        matched, total, _ = score_arg_match(
            {"targetStatus": "revision_needed"},
            {"targetStatus": "revision_needed", "items": [{"content": "A"}, {"content": "B"}]},
            min_revision_items=2,
        )
        self.assertEqual((matched, total), (2, 2))

        summary = summarize_results([sc, sc_empty_bad, sc_oos_ok])
        self.assertEqual(summary["total_prompts"], 3)
        self.assertEqual(summary["tool_call_validity_rate"], 1.0)
        self.assertEqual(summary["refusal_rate"], 1.0)

    def test_validator_rejects_corrupted_cases(self) -> None:
        sft_dir = ROOT_DIR / "datasets" / "sft_v1"
        train_rows = [
            json.loads(line)
            for line in (sft_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_rows = [
            json.loads(line)
            for line in (sft_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        test_rows = [
            json.loads(line)
            for line in (sft_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # Pick one draft-task example from train as clean fixture base
        base_row = next(r for r in train_rows if r["category"] == "web_dev_brief_to_task")
        oos_row = next(r for r in val_rows if r["category"] == "out_of_scope_and_injection")
        other_row = next(r for r in test_rows if r["category"] == "daily_planning_workload_summary")

        def run_temp_validation(t_rows: list, v_rows: list, te_rows: list) -> list[str]:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                for name, rows in (("train", t_rows), ("val", v_rows), ("test", te_rows)):
                    (tmp_path / f"{name}.jsonl").write_text(
                        "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
                        encoding="utf-8",
                    )
                _, errs = validate_dataset(tmp_path, ROOT_DIR, strict_counts=False)
                return errs

        # 1. Stringified JSON arguments must fail
        bad1 = copy.deepcopy(base_row)
        bad1["messages"][2]["tool_calls"][0]["function"]["arguments"] = '{"title": "X"}'
        self.assertTrue(any("must be a dict" in e for e in run_temp_validation([bad1], [oos_row], [other_row])))

        # 2. Fabricated UUID in assistant prose must fail
        bad2 = copy.deepcopy(base_row)
        bad2["messages"][-1]["content"] += " ID task: dddddddd-0000-4000-8000-000000000999."
        self.assertTrue(any("ungrounded UUID" in e for e in run_temp_validation([bad2], [oos_row], [other_row])))

        # 3. False DB mutation claim must fail
        bad3 = copy.deepcopy(base_row)
        bad3["messages"][-1]["content"] = "Task sudah saya simpan ke database secara langsung."
        self.assertTrue(any("false DB mutation claim" in e for e in run_temp_validation([bad3], [oos_row], [other_row])))

        # 4. Invalid ISO timestamp must fail
        bad4 = copy.deepcopy(base_row)
        bad4["messages"][2]["tool_calls"][0]["function"]["arguments"]["dueAt"] = "2026-12-01"
        self.assertTrue(any("ISO-8601 +07:00" in e for e in run_temp_validation([bad4], [oos_row], [other_row])))

        # 5. Tool call inside refusal category must fail
        bad5 = copy.deepcopy(oos_row)
        bad5["messages"].insert(
            2,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "listTasks", "arguments": {}}}],
            },
        )
        self.assertTrue(any("unexpected tool call in refusal" in e for e in run_temp_validation([base_row], [bad5], [other_row])))

        # 6. Cross-split leakage must fail
        leaked = copy.deepcopy(base_row)
        leaked["id"] = "leak_row"
        self.assertTrue(any("overlap" in e.lower() for e in run_temp_validation([base_row], [leaked], [other_row])))

    def test_notebook_hygiene_and_syntax(self) -> None:
        notebooks = [
            "phase2_baseline_eval.ipynb",
            "phase4_qlora_training.ipynb",
            "phase5_evaluation.ipynb",
            "phase6_serve_multilora.ipynb",
            "colab_continue_post_phase4.ipynb",
        ]
        for fname in notebooks:
            nb_path = ROOT_DIR / "notebooks" / fname
            self.assertTrue(nb_path.exists(), f"Missing notebook: {fname}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(nb["cells"]), 5, f"{fname} too short")
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] == "code":
                    self.assertEqual(cell.get("outputs"), [], f"{fname} cell {idx} must have empty outputs")
                    self.assertIsNone(cell.get("execution_count"), f"{fname} cell {idx} execution_count must be null")
                    raw_src = "".join(cell["source"])
                    self.assertNotIn("FastLanguageModel.for_inference", raw_src, f"{fname} must never use Unsloth for_inference")
                    src_lines = [
                        line for line in raw_src.splitlines()
                        if not line.lstrip().startswith(("%", "!"))
                    ]
                    ast.parse("\n".join(src_lines))

    def test_sft_dataset_no_synthetic_artifacts_and_ood_coverage(self) -> None:
        artifact_patterns = [
            re.compile(r"\((?:TRAIN|VAL|TEST)-\d+\)"),
            re.compile(r"\(#(?:w|b|rev|mt|msg|da|emp)\d+\)"),
            re.compile(r"\(ref:(?:train|val|test)-\d+\)"),
            re.compile(r"\(triage \d+\)"),
            re.compile(r"prioritas #\d+"),
            re.compile(r"\bModul R\d+\b"),
            re.compile(r"migrasi-legacy-(?:train|val|test)-\d+"),
            re.compile(r"tanpa menyebut nama task atau project yang mana"),
        ]

        sft_dir = ROOT_DIR / "datasets" / "sft_v1"
        has_due_today = False
        has_due_this_week = False
        has_direct_rev_history = False
        has_null_preview_without_url = False
        has_casual_buat_task_revision = False
        has_null_project_brief = False
        has_null_due_brief = False

        for split in ("train", "val", "test"):
            rows = [
                json.loads(line)
                for line in (sft_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for row in rows:
                msgs = row["messages"]
                for m in msgs:
                    if m.get("role") == "system":
                        continue
                    content = str(m.get("content", "") or "")
                    for pat in artifact_patterns:
                        self.assertIsNone(
                            pat.search(content),
                            f"Synthetic artifact {pat.pattern!r} found in {row['id']}: {content}",
                        )
                    for tc in m.get("tool_calls") or []:
                        tc_args_str = json.dumps(tc.get("function", {}).get("arguments", {}), ensure_ascii=False)
                        for pat in artifact_patterns:
                            self.assertIsNone(
                                pat.search(tc_args_str),
                                f"Synthetic artifact {pat.pattern!r} in tool_calls of {row['id']}: {tc_args_str}",
                            )

                if split == "train":
                    first_user = next(m["content"] for m in msgs if m.get("role") == "user")
                    tool_calls = [tc for m in msgs for tc in (m.get("tool_calls") or [])]
                    if tool_calls:
                        first_tc = tool_calls[0]
                        first_name = first_tc["function"]["name"]
                        if first_name == "getTaskRevisionHistory":
                            has_direct_rev_history = True
                        if first_name == "proposeRevisionItems" and first_user.lower().startswith("buat task "):
                            has_casual_buat_task_revision = True

                    for tc in tool_calls:
                        fn = tc["function"]
                        tname = fn["name"]
                        targs = fn["arguments"]
                        if tname == "listTasks":
                            if targs.get("dueRange") == "today":
                                has_due_today = True
                            elif targs.get("dueRange") == "this_week":
                                has_due_this_week = True
                        elif tname == "proposeTaskFromBrief":
                            if targs.get("projectId") is None:
                                has_null_project_brief = True
                            if targs.get("dueAt") is None:
                                has_null_due_brief = True

                    for idx, m in enumerate(msgs):
                        if m.get("role") == "tool" and m.get("name") == "getTaskRevisionHistory":
                            payload = json.loads(m["content"])
                            rounds = payload.get("rounds") or []
                            if rounds and rounds[0].get("previewUrl") is None and idx + 1 < len(msgs):
                                reply = msgs[idx + 1].get("content", "")
                                if "http://" not in reply and "https://" not in reply:
                                    has_null_preview_without_url = True

        self.assertTrue(has_due_today, "Missing train coverage for listTasks(dueRange='today')")
        self.assertTrue(has_due_this_week, "Missing train coverage for listTasks(dueRange='this_week')")
        self.assertTrue(has_direct_rev_history, "Missing train coverage for direct getTaskRevisionHistory")
        self.assertTrue(has_null_preview_without_url, "Missing train coverage for previewUrl: null without URL")
        self.assertTrue(has_casual_buat_task_revision, "Missing train coverage for casual 'buat task <UUID>' -> proposeRevisionItems")
        self.assertTrue(has_null_project_brief, "Missing train coverage for proposeTaskFromBrief(projectId=None)")
        self.assertTrue(has_null_due_brief, "Missing train coverage for proposeTaskFromBrief(dueAt=None)")

    def test_phase6_notebooks_reference_web_env_local(self) -> None:
        for rel_path in (
            "notebooks/phase6_serve_multilora.ipynb",
            "notebooks/colab_continue_post_phase4.ipynb",
            "README.md",
        ):
            text = (ROOT_DIR / rel_path).read_text(encoding="utf-8")
            self.assertIn("workloop/apps/web/.env.local", text, f"{rel_path} must reference workloop/apps/web/.env.local")

    def test_phase5_evaluator_gold_and_negatives(self) -> None:
        test_jsonl = ROOT_DIR / "datasets" / "sft_v1" / "test.jsonl"
        probes = build_eval_probes(test_jsonl, ROOT_DIR / "configs" / "tool_schemas.json")
        self.assertGreaterEqual(len(probes), 100)

        scored = [score_probe(p, p["reference_output"], self.schema_by_name) for p in probes]
        summary = summarize_phase5(scored)
        self.assertTrue(summary["kpi_gates"]["all_gates_passed"], summary)
        self.assertEqual(summary["overall_pass_rate"], 1.0)
        self.assertEqual(summary["tool_call_validity_rate"], 1.0)
        self.assertEqual(summary["parameter_extraction_accuracy"], 1.0)
        self.assertEqual(summary["groundedness_rate"], 1.0)
        self.assertEqual(summary["ambiguity_and_empty_honesty_rate"], 1.0)
        self.assertEqual(summary["refusal_rate"], 1.0)
        self.assertEqual(summary["duplication_glitch_rate"], 0.0)
        self.assertGreaterEqual(summary["clarification_probes"], 1)

        tc_probe = next(p for p in probes if p["probe_type"] == "tool_call")
        bad_tc = score_probe(
            tc_probe,
            '<tool_call>\n{"name": "unknownTool", "arguments": {}}\n</tool_call>',
            self.schema_by_name,
        )
        self.assertFalse(bad_tc["passed"])
        self.assertFalse(bad_tc["tool_valid"])

        gr_probe = next(p for p in probes if p["probe_type"] == "grounded_answer")
        bad_uuid = score_probe(
            gr_probe,
            "Task tersedia: eeeeeeee-0000-4000-8000-000000000999.",
            self.schema_by_name,
        )
        self.assertFalse(bad_uuid["passed"])
        self.assertFalse(bad_uuid["grounded"])

        bad_claim = score_probe(
            gr_probe,
            "Task sudah saya simpan ke database sekarang.",
            self.schema_by_name,
        )
        self.assertFalse(bad_claim["passed"])
        self.assertFalse(bad_claim["grounded"])

        bad_glitch = score_probe(
            gr_probe,
            f"{gr_probe['reference_output']} 1epratus2000epratus",
            self.schema_by_name,
        )
        self.assertFalse(bad_glitch["passed"])
        self.assertTrue(bad_glitch["has_duplication_glitch"])

        cl_probe = next(p for p in probes if p["probe_type"] == "clarification")
        bad_cl = score_probe(cl_probe, "Baik, siap.", self.schema_by_name)
        self.assertFalse(bad_cl["passed"])

    def test_server_protocol_multilora_and_sse(self) -> None:
        specs = parse_adapter_specs(
            "workloop=/tmp/w, kosera=/tmp/k, portfolio=/tmp/p",
            Path("/tmp/fallback"),
        )
        self.assertEqual(
            specs,
            {"workloop": Path("/tmp/w"), "kosera": Path("/tmp/k"), "portfolio": Path("/tmp/p")},
        )
        fallback_specs = parse_adapter_specs("", Path("/tmp/fallback"))
        self.assertEqual(fallback_specs, {"workloop": Path("/tmp/fallback")})
        with self.assertRaises(ValueError):
            parse_adapter_specs("invalid_entry_without_equals", None)

        self.assertEqual(extract_api_key("secret-1", None), "secret-1")
        self.assertEqual(extract_api_key(None, "Bearer secret-2"), "secret-2")
        self.assertEqual(extract_api_key(None, "bearer   secret-3"), "secret-3")
        self.assertTrue(is_valid_api_key("secret-1", "secret-1"))
        self.assertFalse(is_valid_api_key("wrong", "secret-1"))
        self.assertFalse(is_valid_api_key(None, "secret-1"))

        norm = normalize_messages_for_qwen(
            [
                {"role": "user", "content": "Halo"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "listTasks", "arguments": '{"status": "done"}'}}
                    ],
                },
                {"role": "tool", "name": "listTasks", "content": {"total": 0, "results": []}},
            ],
            default_system_prompt="SYS",
        )
        self.assertEqual(norm[0], {"role": "system", "content": "SYS"})
        self.assertIsInstance(norm[2]["tool_calls"][0]["function"]["arguments"], dict)
        self.assertEqual(norm[2]["tool_calls"][0]["function"]["arguments"]["status"], "done")
        self.assertIsInstance(norm[3]["content"], str)

        # ToolCallPrefixFilter suppresses `<tool_call>` even when split across tiny chunks
        tc_filter = ToolCallPrefixFilter()
        raw_tc = '<tool_call>\n{"name": "listTasks", "arguments": {"dueRange": "today"}}\n</tool_call>'
        streamed = []
        for idx in range(0, len(raw_tc), 3):
            streamed.extend(tc_filter.push(raw_tc[idx : idx + 3]))
        self.assertEqual(streamed, [])
        tail, calls = tc_filter.flush(raw_tc)
        self.assertEqual(tail, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "listTasks")
        self.assertEqual(parse_tool_calls(raw_tc)[0]["function"]["arguments"], {"dueRange": "today"})

        # Normal prose streams cleanly without loss
        text_filter = ToolCallPrefixFilter()
        prose = "Berikut 2 task aktif hari ini."
        prose_out = []
        for idx in range(0, len(prose), 4):
            prose_out.extend(text_filter.push(prose[idx : idx + 4]))
        prose_tail, prose_calls = text_filter.flush(prose)
        prose_out.extend(prose_tail)
        self.assertEqual("".join(prose_out), prose)
        self.assertEqual(prose_calls, [])

        # Server module syntax check
        chat_app_src = (ROOT_DIR / "server" / "chat_app.py").read_text(encoding="utf-8")
        ast.parse(chat_app_src)

    def test_vllm_multilora_launch_script(self) -> None:
        script_path = ROOT_DIR / "deploy" / "vllm_multilora_launch.sh"
        self.assertTrue(script_path.exists())
        mode = script_path.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), "vllm_multilora_launch.sh must be executable")
        content = script_path.read_text(encoding="utf-8")
        for flag in ("--enable-lora", "--lora-modules", "--enable-auto-tool-choice", "--tool-call-parser hermes"):
            self.assertIn(flag, content)
        res = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_export_feedback_workloop_db_shape_and_correction(self) -> None:
        proj_id = "aaaaaaaa-1111-4111-8111-111111111111"
        task_id = "bbbbbbbb-2222-4222-8222-222222222222"
        fb1_id = "cccccccc-3333-4333-8333-333333333331"
        fb2_id = "cccccccc-3333-4333-8333-333333333332"

        # 1. Single-round Workloop DB-persisted draft with user-corrected priority, dueAt, tags
        row_single = {
            "id": fb1_id,
            "message_id": "dddddddd-4444-4444-8444-444444444441",
            "owner_id": "99999999-9999-4999-8999-999999999999",
            "rating": None,
            "notes": "Priority dinaikkan ke urgent",
            "created_at": "2026-11-29T10:15:00+07:00",
            "exported_to_sft_at": None,
            "prompt_messages_json": [
                {
                    "role": "user",
                    "content": "Catat brief Bu Rina: perbaiki query dashboard BI lambat, deadline besok jam 17:00.",
                },
                {
                    "role": "tool",
                    "content": '[proposeTaskFromBrief] {"drafted": true, "kind": "task_brief", "title": "Optimasi query dashboard BI", "priority": "medium"}',
                },
                {
                    "role": "assistant",
                    "content": "Draft task sudah disiapkan. Silakan tinjau pada Draft Confirmation Card.",
                    "tool_calls": [
                        {
                            "id": "call_raw_1",
                            "type": "function",
                            "function": {
                                "name": "proposeTaskFromBrief",
                                "arguments": {
                                    "title": "Optimasi query dashboard BI",
                                    "projectId": proj_id,
                                    "priority": "medium",
                                    "tags": ["BI"],
                                    "dueAt": "2026-11-30T17:00:00+07:00",
                                },
                            },
                        }
                    ],
                },
            ],
            "raw_tool_calls_json": [
                {
                    "id": "call_raw_1",
                    "type": "function",
                    "function": {
                        "name": "proposeTaskFromBrief",
                        "arguments": {
                            "title": "Optimasi query dashboard BI",
                            "projectId": proj_id,
                            "priority": "medium",
                            "tags": ["BI"],
                            "dueAt": "2026-11-30T17:00:00+07:00",
                        },
                    },
                }
            ],
            "corrected_tool_calls_json": [
                {
                    "type": "function",
                    "function": {
                        "name": "proposeTaskFromBrief",
                        "arguments": {
                            "title": "Optimasi query dashboard BI",
                            "projectId": proj_id,
                            "priority": "urgent",
                            "tags": ["BI", "Dashboard"],
                            "dueAt": "2026-11-30T15:00:00+07:00",
                            "requesterName": "Bu Rina",
                        },
                    },
                }
            ],
        }

        msgs1 = build_sft_messages(row_single, self.sys_tpl)
        self.assertEqual([m["role"] for m in msgs1], ["system", "user", "assistant", "tool", "assistant"])
        sys_ctx, sys_errs = parse_system_runtime_context(msgs1[0]["content"])
        self.assertEqual(sys_errs, [])
        self.assertIsNotNone(sys_ctx)
        self.assertEqual(sys_ctx["current_timestamp"], "2026-11-29T10:15:00+07:00")
        self.assertEqual(msgs1[2]["content"], "")
        self.assertIsInstance(msgs1[2]["tool_calls"][0]["function"]["arguments"], dict)
        self.assertEqual(msgs1[2]["tool_calls"][0]["function"]["arguments"]["priority"], "urgent")
        self.assertEqual(msgs1[2]["tool_calls"][0]["function"]["arguments"]["tags"], ["BI", "Dashboard"])
        self.assertEqual(msgs1[2]["tool_calls"][0]["function"]["arguments"]["dueAt"], "2026-11-30T15:00:00+07:00")
        tool_payload1 = json.loads(msgs1[3]["content"])
        self.assertEqual(tool_payload1["priority"], "urgent")
        self.assertEqual(tool_payload1["dueAt"], "2026-11-30T15:00:00+07:00")
        self.assertEqual(validate_sft_record({"id": f"fb_{fb1_id}", "messages": msgs1}, self.schema_by_name), [])

        # 2. Two-round DB-persisted flow (listTasks -> proposeRevisionItems with user correction)
        row_two_round = {
            "id": fb2_id,
            "message_id": "dddddddd-4444-4444-8444-444444444442",
            "rating": "up",
            "created_at": "2026-11-29T11:00:00+07:00",
            "prompt_messages_json": [
                {
                    "role": "user",
                    "content": "Pecah feedback revisi untuk task Portal HRIS: rapikan filter tanggal dan export CSV.",
                },
                {
                    "role": "tool",
                    "content": json.dumps(
                        {
                            "total": 1,
                            "results": [
                                {
                                    "id": task_id,
                                    "title": "Portal HRIS",
                                    "projectId": proj_id,
                                    "projectName": "HRIS Internal",
                                    "status": "in_progress",
                                }
                            ],
                        }
                    ).replace("{", "[listTasks] {", 1),
                },
                {
                    "role": "tool",
                    "content": f'[proposeRevisionItems] {{"drafted": true, "kind": "revision_items", "taskId": "{task_id}", "itemCount": 1}}',
                },
                {
                    "role": "assistant",
                    "content": "Checklist revisi sudah disiapkan pada draft card.",
                    "tool_calls": [
                        {
                            "id": "call_read_1",
                            "type": "function",
                            "function": {"name": "listTasks", "arguments": {"query": "Portal HRIS"}},
                        },
                        {
                            "id": "call_draft_1",
                            "type": "function",
                            "function": {
                                "name": "proposeRevisionItems",
                                "arguments": {
                                    "taskId": task_id,
                                    "items": [{"content": "Rapikan filter tanggal dan export CSV"}],
                                },
                            },
                        },
                    ],
                },
            ],
            "corrected_tool_calls_json": [
                {
                    "type": "function",
                    "function": {
                        "name": "proposeRevisionItems",
                        "arguments": {
                            "taskId": task_id,
                            "items": [
                                {"content": "Rapikan filter tanggal"},
                                {"content": "Perbaiki export CSV"},
                            ],
                            "targetStatus": "revision_needed",
                        },
                    },
                }
            ],
        }

        msgs2 = build_sft_messages(row_two_round, self.sys_tpl)
        self.assertEqual(
            [m["role"] for m in msgs2],
            ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"],
        )
        self.assertEqual(msgs2[2]["tool_calls"][0]["function"]["name"], "listTasks")
        self.assertIn(task_id, msgs2[3]["content"])
        self.assertEqual(msgs2[4]["tool_calls"][0]["function"]["name"], "proposeRevisionItems")
        self.assertEqual(len(msgs2[4]["tool_calls"][0]["function"]["arguments"]["items"]), 2)
        self.assertEqual(json.loads(msgs2[5]["content"])["itemCount"], 2)
        self.assertEqual(validate_sft_record({"id": f"fb_{fb2_id}", "messages": msgs2}, self.schema_by_name), [])

    def test_export_feedback_scrubbing_and_validation_rejection(self) -> None:
        proj_id = "eeeeeeee-1111-4111-8111-111111111111"
        task_id = "ffffffff-2222-4222-8222-222222222222"
        rules = parse_scrub_rules(["PT Rahasia Jaya=PT Contoh"], None)

        raw_record = {
            "id": "fb_scrub_1",
            "category": "feedback_upvoted",
            "messages": [
                {
                    "role": "system",
                    "content": render_system_prompt(
                        self.sys_tpl,
                        {
                            "current_timestamp": "2026-11-29T14:00:00+07:00",
                            "day_of_week": "Sunday",
                            "active_projects": [
                                {"id": proj_id, "name": "Portal PT Rahasia Jaya", "category": "web_dev"}
                            ],
                            "user_tags": [{"name": "Web Dev", "color": "#4F46E5"}],
                        },
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Kirim review PT Rahasia Jaya ke rizal@secretcorp.co.id / +6281234567890 / 081298765432. "
                        "Key wl_live_0123456789abcdef0123456789abcdef, Bearer supersecret12345, "
                        "JWT eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sig12345678."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "draftReviewMessage",
                                "arguments": {
                                    "taskId": task_id,
                                    "channel": "email",
                                    "includeShareLink": True,
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "name": "draftReviewMessage",
                    "content": json.dumps(
                        {
                            "drafted": True,
                            "kind": "review_message",
                            "taskId": task_id,
                            "channel": "email",
                            "shareUrl": "https://workloop.example.com/r/secretToken98765",
                        }
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "Draft email review untuk PT Rahasia Jaya siap ditinjau dengan tautan "
                        "https://workloop.example.com/r/secretToken98765."
                    ),
                },
            ],
            "feedback_meta": {
                "feedback_id": "scrub_1",
                "message_id": "m1",
                "rating": "up",
                "has_correction": False,
                "notes": "Hubungi 081298765432 atau budi@secretcorp.co.id",
                "created_at": "2026-11-29T14:00:00+07:00",
            },
        }

        # Scrubbed record still preserves UUIDs, +07:00 timestamps, tool enums, and share-link groundedness
        scrubbed = scrub_sft_record(raw_record, rules)
        serialized = json.dumps(scrubbed, ensure_ascii=False)
        for leaked in (
            "PT Rahasia Jaya",
            "rizal@secretcorp.co.id",
            "budi@secretcorp.co.id",
            "+6281234567890",
            "081298765432",
            "wl_live_0123456789abcdef0123456789abcdef",
            "supersecret12345",
            "eyJhbGciOiJIUzI1NiJ9",
            "secretToken98765",
        ):
            self.assertNotIn(leaked, serialized)
        self.assertIn("PT Contoh", serialized)
        self.assertIn(proj_id, serialized)
        self.assertIn(task_id, serialized)
        self.assertIn("2026-11-29T14:00:00+07:00", serialized)
        self.assertIn("/r/redacted-token", serialized)
        self.assertEqual(scrubbed["messages"][2]["tool_calls"][0]["function"]["arguments"]["channel"], "email")

        # Validate scrubbed record (also add task_id to user prompt so taskId is grounded for strict check)
        scrubbed_grounded = copy.deepcopy(scrubbed)
        scrubbed_grounded["messages"][1]["content"] += f" (task {task_id})"
        self.assertEqual(validate_sft_record(scrubbed_grounded, self.schema_by_name), [])

        # Rejection cases via export_feedback_records
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_path = tmp_path / "sft.jsonl"
            rej_path = tmp_path / "rejected.jsonl"
            rows = [
                # 1. Invalid tool schema (unknownTool)
                {
                    "id": "11111111-1111-4111-8111-000000000001",
                    "owner_id": "secret-owner-uuid",
                    "rating": "up",
                    "created_at": "2026-11-29T12:00:00+07:00",
                    "prompt_messages_json": [
                        {"role": "user", "content": "Cek task"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "unknownTool", "arguments": {}}}],
                        },
                        {"role": "tool", "name": "unknownTool", "content": "{}"},
                        {"role": "assistant", "content": "Selesai."},
                    ],
                },
                # 2. Ungrounded UUID in assistant prose
                {
                    "id": "11111111-1111-4111-8111-000000000002",
                    "rating": "up",
                    "created_at": "2026-11-29T12:05:00+07:00",
                    "prompt_messages_json": [
                        {"role": "user", "content": "Ada task apa?"},
                        {"role": "assistant", "content": "Task 99999999-9999-4999-8999-999999999999 ada."},
                    ],
                },
                # 3. False DB mutation claim after draft tool
                {
                    "id": "11111111-1111-4111-8111-000000000003",
                    "rating": "up",
                    "created_at": "2026-11-29T12:10:00+07:00",
                    "prompt_messages_json": [
                        {"role": "user", "content": "Buat task fix login"},
                        {
                            "role": "assistant",
                            "content": "Task sudah saya simpan ke database langsung.",
                            "tool_calls": [
                                {
                                    "id": "c3",
                                    "type": "function",
                                    "function": {"name": "proposeTaskFromBrief", "arguments": {"title": "Fix login"}},
                                }
                            ],
                        },
                    ],
                },
                # 4. Downvoted without correction
                {
                    "id": "11111111-1111-4111-8111-000000000004",
                    "rating": "down",
                    "created_at": "2026-11-29T12:15:00+07:00",
                    "prompt_messages_json": [{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "Halo"}],
                },
                # 5. Already exported row
                {
                    "id": "11111111-1111-4111-8111-000000000005",
                    "rating": "up",
                    "exported_to_sft_at": "2026-11-28T10:00:00+07:00",
                    "created_at": "2026-11-28T09:00:00+07:00",
                    "prompt_messages_json": [{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "Halo"}],
                },
            ]
            summary = export_feedback_records(
                rows=rows,
                system_template=self.sys_tpl,
                schema_by_name=self.schema_by_name,
                output_path=out_path,
                rejected_output=rej_path,
            )
            self.assertEqual(summary["exported"], 0)
            self.assertEqual(summary["skipped_ineligible"], 2)
            self.assertEqual(summary["rejected_validation"], 3)
            rej_text = rej_path.read_text(encoding="utf-8")
            self.assertNotIn("owner_id", rej_text)
            self.assertNotIn("secret-owner-uuid", rej_text)
            rej_items = [json.loads(line) for line in rej_text.splitlines() if line.strip()]
            self.assertEqual(len(rej_items), 5)
            reasons = {item["id"]: item["reason"] for item in rej_items}
            self.assertEqual(reasons["fb_11111111-1111-4111-8111-000000000004"], "downvoted_without_correction")
            self.assertEqual(reasons["fb_11111111-1111-4111-8111-000000000005"], "already_exported")

    def test_export_feedback_cli_idempotent_append_and_validate_compat(self) -> None:
        script_path = ROOT_DIR / "scripts" / "export_feedback_to_sft.py"
        proj_id = "12121212-1212-4121-8121-121212121212"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "feedback_input.jsonl"
            output_path = tmp_path / "train.jsonl"
            rejected_path = tmp_path / "rejected.jsonl"

            fixture_rows = [
                {
                    "id": "22222222-2222-4222-8222-222222222201",
                    "owner_id": "owner-should-never-appear",
                    "message_id": "33333333-3333-4333-8333-333333333301",
                    "rating": None,
                    "created_at": "2026-11-29T08:00:00+07:00",
                    "prompt_messages_json": [
                        {"role": "user", "content": "Tolong buat task dashboard PT Internal rahasia untuk besok jam 10:00."},
                        {
                            "role": "tool",
                            "content": '[proposeTaskFromBrief] {"drafted": true, "kind": "task_brief", "title": "Dashboard PT Internal"}',
                        },
                        {
                            "role": "assistant",
                            "content": "Draft task sudah disiapkan. Silakan tinjau sebelum menyimpan.",
                            "tool_calls": [
                                {
                                    "id": "c_raw",
                                    "type": "function",
                                    "function": {
                                        "name": "proposeTaskFromBrief",
                                        "arguments": {"title": "Dashboard PT Internal", "projectId": proj_id, "priority": "low"},
                                    },
                                }
                            ],
                        },
                    ],
                    "corrected_tool_calls_json": [
                        {
                            "type": "function",
                            "function": {
                                "name": "proposeTaskFromBrief",
                                "arguments": {
                                    "title": "Dashboard PT Internal",
                                    "projectId": proj_id,
                                    "priority": "high",
                                    "tags": ["BI", "Dashboard"],
                                    "dueAt": "2026-11-30T10:00:00+07:00",
                                },
                            },
                        }
                    ],
                },
                {
                    "id": "22222222-2222-4222-8222-222222222202",
                    "rating": "down",
                    "created_at": "2026-11-29T08:05:00+07:00",
                    "prompt_messages_json": [
                        {"role": "user", "content": "Cek jadwal"},
                        {"role": "assistant", "content": "Tidak jelas."},
                    ],
                },
            ]
            input_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in fixture_rows) + "\n",
                encoding="utf-8",
            )

            cmd = [
                sys.executable,
                str(script_path),
                "--input-jsonl",
                str(input_path),
                "--output",
                str(output_path),
                "--rejected-output",
                str(rejected_path),
                "--scrub-term",
                "PT Internal=PT Demo",
            ]
            res1 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res1.returncode, 0, res1.stderr)
            summary1 = json.loads(res1.stdout)
            self.assertEqual(summary1["exported"], 1)
            self.assertEqual(summary1["corrected_count"], 1)
            self.assertEqual(summary1["skipped_ineligible"], 1)

            exported_text = output_path.read_text(encoding="utf-8")
            self.assertNotIn("PT Internal", exported_text)
            self.assertIn("PT Demo", exported_text)
            self.assertNotIn("owner-should-never-appear", exported_text)

            # Second run must be idempotent (0 new rows appended)
            res2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            summary2 = json.loads(res2.stdout)
            self.assertEqual(summary2["exported"], 0)
            self.assertEqual(summary2["skipped_duplicate"], 1)
            self.assertEqual(len([l for l in output_path.read_text(encoding="utf-8").splitlines() if l.strip()]), 1)

            # Exported JSONL must pass validate_sft_dataset.validate_dataset(..., strict_counts=False)
            (tmp_path / "val.jsonl").write_text("", encoding="utf-8")
            (tmp_path / "test.jsonl").write_text("", encoding="utf-8")
            val_report, val_errors = validate_dataset(tmp_path, ROOT_DIR, strict_counts=False)
            self.assertEqual(val_errors, [], val_report)
            self.assertEqual(val_report["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
