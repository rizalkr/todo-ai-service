# Graph Report - workloop-ai-service  (2026-11-29)

## Corpus Check
- 20 files · ~44,866 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 17 file(s) not represented in the graph (top: .jsonl 9, .ipynb 5, .csv 2)

## Summary
- 313 nodes · 730 edges · 15 communities (12 shown, 3 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 81 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `5c3f6e8c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- json
- evaluate_baseline.py
- prompt_utils.py
- PRD: Workloop AI Service (`workloop-ai-service`, renamed from `todo-ai-service`)
- generate_sft_dataset.py
- test_workloop_ai_service.py
- chat_app.py
- MultiLoraRuntime
- run_phase5_hf_eval.py
- parse_tool_calls
- _stream_chat_sse
- Workloop AI Service (`workloop-ai-service`)
- parse_adapter_specs

## God Nodes (most connected - your core abstractions)
1. `TestWorkloopAiService` - 17 edges
2. `validate_dataset()` - 15 edges
3. `evaluate_record()` - 14 edges
4. `make_runtime_context()` - 14 edges
5. `score_probe()` - 12 edges
6. `validate_sft_record()` - 12 edges
7. `export_feedback_records()` - 12 edges
8. `make_system_msg()` - 12 edges
9. `pick_ref_dt()` - 12 edges
10. `load_tool_schemas()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `run_temp_validation()` --calls--> `validate_dataset()`  [INFERRED]
  tests/test_workloop_ai_service.py → scripts/validate_sft_dataset.py
- `TestWorkloopAiService` --uses--> `ToolCallPrefixFilter`  [INFERRED]
  tests/test_workloop_ai_service.py → server/protocol.py
- `score_arg_match()` --calls--> `parse_jakarta_iso()`  [INFERRED]
  scripts/evaluate_baseline.py → scripts/prompt_utils.py
- `evaluate_record()` --calls--> `validate_tool_call()`  [INFERRED]
  scripts/evaluate_baseline.py → scripts/prompt_utils.py
- `run_ood_eval()` --calls--> `evaluate_record()`  [INFERRED]
  scripts/run_phase5_hf_eval.py → scripts/evaluate_baseline.py

## Import Cycles
- None detected.

## Communities (15 total, 3 thin omitted)

### Community 0 - "json"
Cohesion: 0.08
Nodes (24): _build_db_persisted_messages(), _build_ordered_messages(), build_sft_messages(), export_feedback_records(), _extract_runtime_entities(), fetch_feedback_rows(), _is_db_persisted_trace(), is_row_eligible() (+16 more)

### Community 1 - "evaluate_baseline.py"
Cohesion: 0.09
Nodes (21): _collect_context_entities(), detect_duplication_glitch(), evaluate_record(), extract_tool_calls(), main(), _norm_tags(), _safe_load_tool_json(), score_arg_match() (+13 more)

### Community 2 - "prompt_utils.py"
Cohesion: 0.08
Nodes (12): validate_sft_record(), _check_primitive_type(), load_tool_schemas(), parse_jakarta_iso(), parse_system_runtime_context(), render_system_prompt(), validate_tool_call(), _load_benchmark_entities() (+4 more)

### Community 3 - "PRD: Workloop AI Service (`workloop-ai-service`, renamed from `todo-ai-service`)"
Cohesion: 0.06
Nodes (31): 1.1 Domain Context, 1.2 Problem Statement, 1.3 Proposed Solution, 1. Executive Summary & Problem Statement, 2.1 Goals, 2.2 Non-Goals (v1 Scope), 2.3 Evaluation KPIs (Phase 5 Exit Gate), 2. Goals, Non-Goals, and Quantitative Success Metrics (+23 more)

### Community 4 - "generate_sft_dataset.py"
Cohesion: 0.32
Nodes (18): det_uuid(), fmt_date_id(), gen_bi_recurring_brief(), gen_daily_planning(), gen_empty_result_honesty(), gen_multiturn_read_then_act(), gen_out_of_scope_refusal(), gen_relative_date_ambiguity() (+10 more)

### Community 5 - "test_workloop_ai_service.py"
Cohesion: 0.14
Nodes (5): _get_expected_api_key(), verify_auth_headers(), extract_api_key(), is_valid_api_key(), normalize_messages_for_qwen()

### Community 6 - "chat_app.py"
Cohesion: 0.13
Nodes (4): ChatMessageIn, lifespan(), ToolCallPayload, ToolFunctionPayload

### Community 7 - "MultiLoraRuntime"
Cohesion: 0.14
Nodes (5): health(), _load_default_system_prompt(), _load_default_tool_schemas(), MultiLoraRuntime, ready()

### Community 8 - "run_phase5_hf_eval.py"
Cohesion: 0.27
Nodes (7): load_hf_model(), main(), _release_gpu(), run_evaluation(), run_heldout_eval(), run_ood_eval(), _save_phase5_artifacts()

### Community 9 - "parse_tool_calls"
Cohesion: 0.21
Nodes (3): format_sse(), parse_tool_calls(), ToolCallPrefixFilter

### Community 10 - "_stream_chat_sse"
Cohesion: 0.22
Nodes (6): chat_endpoint(), ChatRequest, _generate_sync(), _stream_chat_sse(), _producer(), strip_tool_call_blocks()

### Community 11 - "Workloop AI Service (`workloop-ai-service`)"
Cohesion: 0.25
Nodes (6): vllm_multilora_launch.sh script, Phase 1–5 Local Commands, Phase 4–6 Colab Pro & Multi-LoRA Serving, Phase 7 Feedback-to-SFT Flywheel, Repository Layout, Workloop AI Service (`workloop-ai-service`)

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `TestWorkloopAiService` connect `prompt_utils.py` to `json`, `parse_tool_calls`, `test_workloop_ai_service.py`, `evaluate_baseline.py`?**
  _High betweenness centrality (0.050) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `validate_dataset()` (e.g. with `extract_urls()` and `extract_uuids()`) actually correct?**
  _`validate_dataset()` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Should `json` be split into smaller, more focused modules?**
  _Cohesion score 0.07727272727272727 - nodes in this community are weakly interconnected._
- **Why does `MultiLoraRuntime` connect `MultiLoraRuntime` to `parse_adapter_specs`, `chat_app.py`?**
  _High betweenness centrality (0.048) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `evaluate_record()` (e.g. with `extract_urls()` and `extract_uuids()`) actually correct?**
  _`evaluate_record()` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `evaluate_baseline.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08973172987974098 - nodes in this community are weakly interconnected._
- **Why does `ToolCallPrefixFilter` connect `parse_tool_calls` to `_stream_chat_sse`, `prompt_utils.py`, `test_workloop_ai_service.py`, `chat_app.py`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._