# Workloop AI Service (`workloop-ai-service`)

Domain-specialized AI assistant service for **Workloop** (`/home/rizalkurnia/Projects/workloop`), a personal-first task, recurring BI schedule, and versioned revision tracker for dual-role Web Developers & BI Analysts.

- **Base Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Adapter Name:** `workloop` (`workloop-qwen2.5-7b`, 4-bit QLoRA via Unsloth + TRL for training; standard HF `transformers` + `peft` / `vLLM` Multi-LoRA for evaluation & serving)
- **Serving Strategy:** Shared Multi-LoRA GPU host alongside `kosera` and `portfolio` adapters

## Repository Layout

```text
workloop-ai-service/
├── docs/
│   └── PRD.md                           # Architecture, SFT v1 strategy, and 7-phase roadmap
├── configs/
│   ├── system_prompt.txt                # Locked Workloop system prompt template (Asia/Jakarta UTC+7)
│   └── tool_schemas.json                # 6 read & draft tool JSON schemas (exact gateway parity)
├── benchmarks/
│   ├── phase2_prompts.jsonl             # 30 zero-shot Indonesian/mixed Web Dev & BI probes
│   └── ood_prompts.jsonl                # 26 unseen messy WhatsApp-style OOD evaluation probes
├── datasets/
│   └── sft_v1/                          # 750 validated multi-turn conversations (630 train / 60 val / 60 test)
├── scripts/
│   ├── prompt_utils.py                  # Shared prompt rendering, schema validation & groundedness helpers
│   ├── evaluate_baseline.py             # Automated scorer for Phase 2 / OOD evaluations
│   ├── evaluate_phase5.py               # Automated Phase 5 Base vs LoRA scorer + KPI exit gate checker
│   ├── export_feedback_to_sft.py        # PostgreSQL ai_feedback -> anonymized SFT v2 JSONL exporter
│   ├── generate_sft_dataset.py          # Deterministic SFT v1 dataset generator (--seed 42)
│   └── validate_sft_dataset.py          # Schema, ISO-8601 UTC+7, groundedness & anti-leakage validator
├── notebooks/
│   ├── phase2_baseline_eval.ipynb       # Colab Pro 4-bit NF4 zero-shot baseline evaluation
│   ├── phase4_qlora_training.ipynb      # Colab Pro 4-bit QLoRA training (Unsloth + response-only masking)
│   ├── phase5_evaluation.ipynb          # Colab Pro HF + PEFT pre/post evaluation (test.jsonl + OOD)
│   ├── phase6_serve_multilora.ipynb     # Colab Pro Multi-LoRA FastAPI + cloudflared launcher
│   └── colab_continue_post_phase4.ipynb # Combined Phase 5 + Phase 6 continuation (reuse active Phase 4 GPU)
├── server/
│   ├── protocol.py                      # Stdlib-only auth, adapter spec, Qwen normalization & SSE filter
│   ├── chat_app.py                      # Multi-LoRA FastAPI server (workloop + kosera + portfolio)
│   └── requirements.txt                 # Server runtime dependencies
├── deploy/
│   └── vllm_multilora_launch.sh         # Persistent vLLM Multi-LoRA OpenAI-compatible launcher
└── tests/
    └── test_workloop_ai_service.py      # Unit & integrity test suite (stdlib unittest)
```

## Phase 1–5 Local Commands

All local scripts and tests use Python 3.12 standard library (no external dependencies required locally):

```bash
# Generate SFT v1 dataset (630 train / 60 val / 60 test = 750 conversations)
python3 scripts/generate_sft_dataset.py --seed 42

# Validate SFT v1 dataset (schema, UTC+7 dates, groundedness, zero cross-split/benchmark leakage)
python3 scripts/validate_sft_dataset.py

# Score Phase 2 model outputs locally against benchmarks/phase2_prompts.jsonl
python3 scripts/evaluate_baseline.py \
  --prompts benchmarks/phase2_prompts.jsonl \
  --outputs outputs-phase-2/Qwen__Qwen2.5-7B-Instruct_outputs.jsonl \
  --report outputs-phase-2/phase2_baseline_report.json

# Self-test Phase 5 evaluator on gold test.jsonl references (or pass --outputs <jsonl>)
python3 scripts/evaluate_phase5.py

# Run unit and integrity tests
python3 -m unittest discover -s tests -v
```

## Phase 4–6 Colab Pro & Multi-LoRA Serving

1. **Phase 4 QLoRA Training ([`notebooks/phase4_qlora_training.ipynb`](notebooks/phase4_qlora_training.ipynb)):**
   Trains `workloop` LoRA (`r=16`, `lora_alpha=32`, `lr=1e-4`, `2` epochs, `MAX_SEQ_LENGTH=4096`) with `train_on_responses_only` and saves `outputs-phase-4/lora_adapter/`, `training_metrics.json`, and `loss_curve.png`.
2. **Phase 5 HF + PEFT Evaluation ([`notebooks/phase5_evaluation.ipynb`](notebooks/phase5_evaluation.ipynb)):**
   Benchmarks Base `Qwen/Qwen2.5-7B-Instruct` vs `workloop` LoRA on `datasets/sft_v1/test.jsonl` and `benchmarks/ood_prompts.jsonl` using standard HuggingFace `transformers` + `peft.PeftModel` (`do_sample=False`), checking PRD section 2.3 KPI exit gates.
3. **Phase 6 Multi-LoRA Colab Serving ([`notebooks/phase6_serve_multilora.ipynb`](notebooks/phase6_serve_multilora.ipynb)):**
   Launches [`server/chat_app.py`](server/chat_app.py) via `uvicorn` with `LORA_ADAPTERS` (`workloop`, plus optional `kosera` and `portfolio` if present) and opens a Cloudflare Quick Tunnel. Copy the printed env vars into `workloop/apps/web/.env.local` (or `workloop/.env` if symlinked) (`LLM_PROVIDER=custom-fastapi`, `LLM_MODEL_NAME=workloop`).
   To run Phase 5 and Phase 6 back-to-back on the exact same active Phase 4 GPU VM (without queuing for a second Colab GPU), copy-paste or run [`notebooks/colab_continue_post_phase4.ipynb`](notebooks/colab_continue_post_phase4.ipynb).
4. **Persistent vLLM Multi-LoRA Hosting ([`deploy/vllm_multilora_launch.sh`](deploy/vllm_multilora_launch.sh)):**
   Serves `Qwen/Qwen2.5-7B-Instruct` with `--enable-lora` and `--tool-call-parser hermes` on persistent GPU hosts (`LLM_PROVIDER=openai-compatible`, `LLM_MODEL_NAME=workloop`).

## Phase 7 Feedback-to-SFT Flywheel

[`scripts/export_feedback_to_sft.py`](scripts/export_feedback_to_sft.py) exports eligible `ai_feedback` rows (`rating = 'up'` or non-empty `corrected_tool_calls_json`), reconstructs Qwen2.5 multi-round traces with `dict`-typed `arguments`, scrubs PII/secrets and custom terms, validates against [`configs/tool_schemas.json`](configs/tool_schemas.json), and idempotently appends to `datasets/sft_v2/feedback_sft.jsonl`:

```bash
# Dry-run export from PostgreSQL (reads DATABASE_URL or workloop/.env) without marking rows
python3 scripts/export_feedback_to_sft.py \
  --scrub-term "PT Rahasia=PT Contoh" \
  --rejected-output datasets/sft_v2/rejected_feedback.jsonl

# Export from Postgres and stamp ai_feedback.exported_to_sft_at = NOW()
python3 scripts/export_feedback_to_sft.py --mark-exported

# Export from an offline JSON/JSONL snapshot
python3 scripts/export_feedback_to_sft.py \
  --input-jsonl path/to/ai_feedback_dump.jsonl \
  --output datasets/sft_v2/feedback_sft.jsonl
```
