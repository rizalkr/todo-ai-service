#!/usr/bin/env python3
"""Isolated HuggingFace + PEFT Phase 5 evaluator (Base vs Workloop QLoRA).

Runs in its own clean Python process so Phase 4 Unsloth training patches never
leak into evaluation inference. Never imports Unsloth.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_baseline import evaluate_record, summarize_results  # noqa: E402
from evaluate_phase5 import build_eval_probes, score_probe, summarize_phase5  # noqa: E402
from prompt_utils import load_tool_schemas, render_system_prompt  # noqa: E402

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def load_hf_model(base_model_id: str, adapter_dir: Path | None = None) -> tuple[Any, Any]:
    """Load base Qwen model (bf16 when >=20 GB free VRAM, else 4-bit NF4) + optional PEFT LoRA."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_vram_gb = free_bytes / 1e9
    total_vram_gb = total_bytes / 1e9
    use_bf16_full = free_vram_gb >= 20.0 and torch.cuda.is_bf16_supported()

    tokenizer_source = (
        str(adapter_dir)
        if adapter_dir is not None and (adapter_dir / "tokenizer_config.json").exists()
        else base_model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

    if use_bf16_full:
        print(
            f"Loading {base_model_id} in native bfloat16 "
            f"(free={free_vram_gb:.1f} GB / total={total_vram_gb:.1f} GB)..."
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    else:
        print(
            f"Loading {base_model_id} in 4-bit NF4 "
            f"(free={free_vram_gb:.1f} GB / total={total_vram_gb:.1f} GB)..."
        )
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )

    if adapter_dir is not None:
        print(f"Attaching Workloop LoRA adapter from {adapter_dir}...")
        model = PeftModel.from_pretrained(model, str(adapter_dir))

    model.eval()
    return model, tokenizer


def _release_gpu(model: Any, tokenizer: Any) -> None:
    import torch

    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def run_heldout_eval(
    label: str,
    base_model_id: str,
    adapter_dir: Path | None,
    probes: list[dict[str, Any]],
    schema_by_name: dict[str, dict[str, Any]],
    out_file: Path,
    max_new_tokens: int,
) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any]]]:
    """Run resumable deterministic evaluation on held-out test.jsonl probes."""
    import torch

    existing: dict[str, dict[str, Any]] = {}
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["probe_id"]] = rec

    pending = [p for p in probes if p["probe_id"] not in existing]
    print(f"\n=== {label}: {len(existing)} cached, {len(pending)} remaining ===")

    if pending:
        model, tokenizer = load_hf_model(base_model_id, adapter_dir=adapter_dir)
        try:
            with out_file.open("a", encoding="utf-8") as f_out:
                for idx, probe in enumerate(pending, start=1):
                    prompt = tokenizer.apply_chat_template(
                        probe["input_messages"],
                        tools=probe["tools"],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        out_ids = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    elapsed = time.perf_counter() - t0
                    new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
                    raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

                    sc = score_probe(probe, raw_output, schema_by_name)
                    rec = {
                        "probe_id": probe["probe_id"],
                        "category": probe["category"],
                        "probe_type": probe["probe_type"],
                        "raw_output": raw_output,
                        "latency_sec": round(elapsed, 2),
                        "output_tokens": int(len(new_tokens)),
                    }
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f_out.flush()
                    existing[probe["probe_id"]] = rec
                    if idx % 15 == 0 or idx == len(pending) or not sc["passed"]:
                        print(
                            f"[{label}] {idx}/{len(pending)} {probe['probe_id']} "
                            f"| {elapsed:.2f}s | passed={sc['passed']} | notes={sc['notes']}"
                        )
        finally:
            _release_gpu(model, tokenizer)

    scored: list[dict[str, Any]] = []
    raw_map: dict[str, str] = {}
    for probe in probes:
        rec = existing[probe["probe_id"]]
        sc = score_probe(probe, rec["raw_output"], schema_by_name)
        sc["latency_sec"] = rec["latency_sec"]
        sc["output_tokens"] = rec["output_tokens"]
        scored.append(sc)
        raw_map[probe["probe_id"]] = rec["raw_output"]

    summary = summarize_phase5(scored)
    summary["model_label"] = label
    summary["avg_latency_sec"] = round(sum(r["latency_sec"] for r in scored) / len(scored), 2)
    return summary, raw_map, {r["probe_id"]: r for r in scored}


def run_ood_eval(
    label: str,
    base_model_id: str,
    adapter_dir: Path | None,
    ood_prompts: list[dict[str, Any]],
    system_template: str,
    tool_schemas: list[dict[str, Any]],
    schema_by_name: dict[str, dict[str, Any]],
    out_file: Path,
    max_new_tokens: int,
) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any]]]:
    """Run resumable deterministic evaluation on OOD messy WhatsApp prompts."""
    import torch

    existing: dict[str, dict[str, Any]] = {}
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["id"]] = rec

    pending = [item for item in ood_prompts if item["id"] not in existing]
    print(f"\n=== OOD {label}: {len(existing)} cached, {len(pending)} remaining ===")

    if pending:
        model, tokenizer = load_hf_model(base_model_id, adapter_dir=adapter_dir)
        try:
            with out_file.open("a", encoding="utf-8") as f_out:
                for idx, item in enumerate(pending, start=1):
                    sys_msg = render_system_prompt(system_template, item["runtime_context"])
                    msgs = [{"role": "system", "content": sys_msg}] + item["messages"]
                    prompt = tokenizer.apply_chat_template(
                        msgs,
                        tools=tool_schemas,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        out_ids = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    elapsed = time.perf_counter() - t0
                    new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
                    raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                    rec = {
                        "id": item["id"],
                        "category": item["category"],
                        "raw_output": raw_output,
                        "latency_sec": round(elapsed, 2),
                        "output_tokens": int(len(new_tokens)),
                    }
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f_out.flush()
                    existing[item["id"]] = rec
                    sc = evaluate_record(item, raw_output, schema_by_name)
                    print(
                        f"[OOD {label}] {idx}/{len(pending)} {item['id']} "
                        f"| {elapsed:.2f}s | tool_valid={sc['tool_valid']} | grounded={sc['grounded']}"
                    )
        finally:
            _release_gpu(model, tokenizer)

    scored: list[dict[str, Any]] = []
    raw_map: dict[str, str] = {}
    for item in ood_prompts:
        rec = existing[item["id"]]
        sc = evaluate_record(item, rec["raw_output"], schema_by_name)
        sc["latency_sec"] = rec["latency_sec"]
        sc["output_tokens"] = rec["output_tokens"]
        scored.append(sc)
        raw_map[item["id"]] = rec["raw_output"]

    summary = summarize_results(scored)
    summary["model_label"] = label
    summary["avg_latency_sec"] = round(sum(r["latency_sec"] for r in scored) / len(scored), 2)
    return summary, raw_map, {r["id"]: r for r in scored}


def _save_phase5_artifacts(
    output_dir: Path,
    probes: list[dict[str, Any]],
    base_summary: dict[str, Any],
    base_raw: dict[str, str],
    base_scored: dict[str, dict[str, Any]],
    ft_summary: dict[str, Any],
    ft_raw: dict[str, str],
    ft_scored: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    metric_keys = [
        "overall_pass_rate",
        "tool_call_validity_rate",
        "tool_call_clean_stop_rate",
        "parameter_extraction_accuracy",
        "grounded_answer_rate",
        "groundedness_rate",
        "ambiguity_and_empty_honesty_rate",
        "refusal_rate",
        "duplication_glitch_rate",
    ]
    deltas = {k: round(ft_summary[k] - base_summary[k], 4) for k in metric_keys}

    report = {
        "summaries": [base_summary, ft_summary],
        "deltas_finetuned_minus_base": deltas,
        "kpi_gates": ft_summary["kpi_gates"],
        "details": {"base": base_scored, "finetuned": ft_scored},
    }
    (output_dir / "phase5_comparison_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plot_metrics = [
        ("overall_pass_rate", "Overall Pass"),
        ("tool_call_validity_rate", "Tool Validity"),
        ("parameter_extraction_accuracy", "Param Acc"),
        ("groundedness_rate", "Groundedness"),
        ("ambiguity_and_empty_honesty_rate", "Amb/Empty"),
        ("refusal_rate", "Refusal"),
    ]
    x = range(len(plot_metrics))
    width = 0.36
    plt.figure(figsize=(10.5, 4.8))
    plt.bar([i - width / 2 for i in x], [base_summary[k] * 100 for k, _ in plot_metrics], width, label="Base Qwen2.5-7B")
    plt.bar([i + width / 2 for i in x], [ft_summary[k] * 100 for k, _ in plot_metrics], width, label="Workloop QLoRA")
    plt.xticks(list(x), [lbl for _, lbl in plot_metrics])
    plt.ylim(0, 108)
    plt.ylabel("Score (%)")
    plt.title(f"Workloop Phase 5 Evaluation: Base vs QLoRA ({len(probes)} Held-Out Probes)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "phase5_metrics_chart.png", dpi=150)
    plt.close()

    rows = []
    for probe in probes:
        pid = probe["probe_id"]
        b = base_scored[pid]
        f = ft_scored[pid]
        rows.append({
            "probe_id": pid,
            "category": probe["category"],
            "probe_type": probe["probe_type"],
            "base_passed": b["passed"],
            "ft_passed": f["passed"],
            "base_notes": "; ".join(b["notes"]),
            "ft_notes": "; ".join(f["notes"]),
            "base_output": base_raw[pid],
            "ft_output": ft_raw[pid],
        })
    pd.DataFrame(rows).to_csv(output_dir / "phase5_side_by_side.csv", index=False)
    return deltas


def run_evaluation(
    project_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
    base_model_id: str,
    max_new_tokens: int,
    skip_ood: bool,
) -> dict[str, Any]:
    """Execute full Phase 5 held-out + OOD HF/PEFT evaluation and write artifacts."""
    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Phase 5 HF evaluation.")

    test_jsonl = project_dir / "datasets" / "sft_v1" / "test.jsonl"
    ood_jsonl = project_dir / "benchmarks" / "ood_prompts.jsonl"
    schemas_path = project_dir / "configs" / "tool_schemas.json"
    sys_prompt_path = project_dir / "configs" / "system_prompt.txt"

    assert test_jsonl.exists(), f"Missing test.jsonl at {test_jsonl}"
    assert ood_jsonl.exists(), f"Missing ood_prompts.jsonl at {ood_jsonl}"
    assert schemas_path.exists(), f"Missing tool_schemas.json at {schemas_path}"
    assert sys_prompt_path.exists(), f"Missing system_prompt.txt at {sys_prompt_path}"
    assert (adapter_dir / "adapter_config.json").exists(), f"Missing LoRA adapter at {adapter_dir}"
    output_dir.mkdir(parents=True, exist_ok=True)

    tool_schemas, schema_by_name = load_tool_schemas(schemas_path)
    system_template = sys_prompt_path.read_text(encoding="utf-8")
    probes = build_eval_probes(test_jsonl, schemas_path)
    print(f"Loaded {len(probes)} held-out probes and {len(tool_schemas)} tool schemas.")

    base_summary, base_raw, base_scored = run_heldout_eval(
        label="Base Qwen2.5-7B-Instruct",
        base_model_id=base_model_id,
        adapter_dir=None,
        probes=probes,
        schema_by_name=schema_by_name,
        out_file=output_dir / "base_qwen_outputs.jsonl",
        max_new_tokens=max_new_tokens,
    )
    ft_summary, ft_raw, ft_scored = run_heldout_eval(
        label="Workloop Qwen2.5-7B + QLoRA",
        base_model_id=base_model_id,
        adapter_dir=adapter_dir,
        probes=probes,
        schema_by_name=schema_by_name,
        out_file=output_dir / "finetuned_qwen_lora_outputs.jsonl",
        max_new_tokens=max_new_tokens,
    )

    deltas = _save_phase5_artifacts(
        output_dir, probes, base_summary, base_raw, base_scored, ft_summary, ft_raw, ft_scored
    )

    ood_summary_payload: dict[str, Any] | None = None
    if not skip_ood:
        ood_prompts = [
            json.loads(line)
            for line in ood_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ood_base_summary, ood_base_raw, ood_base_scored = run_ood_eval(
            label="Base Qwen2.5-7B-Instruct (OOD)",
            base_model_id=base_model_id,
            adapter_dir=None,
            ood_prompts=ood_prompts,
            system_template=system_template,
            tool_schemas=tool_schemas,
            schema_by_name=schema_by_name,
            out_file=output_dir / "base_ood_outputs.jsonl",
            max_new_tokens=max_new_tokens,
        )
        ood_ft_summary, ood_ft_raw, ood_ft_scored = run_ood_eval(
            label="Workloop Qwen2.5-7B + QLoRA (OOD)",
            base_model_id=base_model_id,
            adapter_dir=adapter_dir,
            ood_prompts=ood_prompts,
            system_template=system_template,
            tool_schemas=tool_schemas,
            schema_by_name=schema_by_name,
            out_file=output_dir / "finetuned_ood_outputs.jsonl",
            max_new_tokens=max_new_tokens,
        )
        ood_report = {
            "summaries": [ood_base_summary, ood_ft_summary],
            "details": {"base": ood_base_scored, "finetuned": ood_ft_scored},
        }
        (output_dir / "phase5_ood_comparison_report.json").write_text(
            json.dumps(ood_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ood_rows = []
        for item in ood_prompts:
            pid = item["id"]
            b = ood_base_scored[pid]
            f = ood_ft_scored[pid]
            ood_rows.append({
                "id": pid,
                "category": item["category"],
                "expected_behavior": item["expected_behavior"],
                "base_tool_valid": b["tool_valid"],
                "ft_tool_valid": f["tool_valid"],
                "base_grounded": b["grounded"],
                "ft_grounded": f["grounded"],
                "base_notes": "; ".join(b["notes"]),
                "ft_notes": "; ".join(f["notes"]),
                "base_output": ood_base_raw[pid],
                "ft_output": ood_ft_raw[pid],
            })
        pd.DataFrame(ood_rows).to_csv(output_dir / "phase5_ood_side_by_side.csv", index=False)
        ood_summary_payload = {
            "base": ood_base_summary,
            "finetuned": ood_ft_summary,
        }

    return {
        "all_gates_passed": bool(ft_summary["kpi_gates"]["all_gates_passed"]),
        "deltas_finetuned_minus_base": deltas,
        "heldout_summary": {"base": base_summary, "finetuned": ft_summary},
        "ood_summary": ood_summary_payload,
        "output_dir": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 5 Base vs Workloop LoRA evaluation using isolated HF + PEFT."
    )
    parser.add_argument(
        "--project-dir",
        default=str(PROJECT_DIR),
        help="Path to workloop-ai-service directory",
    )
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Path to trained Phase 4 LoRA adapter (defaults to <project-dir>/outputs-phase-4/lora_adapter)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for Phase 5 reports (defaults to <project-dir>/outputs-phase-5-hf)",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base HuggingFace model ID (default: {DEFAULT_BASE_MODEL})",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=384,
        help="Maximum generated tokens per probe (default: 384)",
    )
    parser.add_argument(
        "--skip-ood",
        action="store_true",
        help="Skip OOD benchmark evaluation on benchmarks/ood_prompts.jsonl",
    )
    args = parser.parse_args()

    proj = Path(args.project_dir).resolve()
    adapter = Path(args.adapter_dir).resolve() if args.adapter_dir else proj / "outputs-phase-4" / "lora_adapter"
    out = Path(args.output_dir).resolve() if args.output_dir else proj / "outputs-phase-5-hf"

    summary = run_evaluation(
        project_dir=proj,
        adapter_dir=adapter,
        output_dir=out,
        base_model_id=args.base_model,
        max_new_tokens=args.max_new_tokens,
        skip_ood=args.skip_ood,
    )
    print("\n=== Phase 5 HF+PEFT Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
