"""
Workloop Multi-LoRA GPU Chat Inference Server (Phase 6)

Serves a single `Qwen/Qwen2.5-7B-Instruct` base model in VRAM with multiple
hot-swappable PEFT LoRA adapters (`workloop`, `kosera`, `portfolio`) using
standard HuggingFace `transformers` + `peft.PeftModel` (never Unsloth
`for_inference()`, which causes token-duplication bugs, and never
`merge_and_unload()`, which would collapse Multi-LoRA isolation).

Endpoints:
- GET  /health : Liveness and loaded adapters metadata.
- GET  /ready  : Readiness probe returning 503 until model + adapters finish loading.
- POST /chat   : Multi-LoRA conversational + tool-call endpoint supporting JSON
                 and Server-Sent Events (SSE) streaming via TextIteratorStreamer.

Environment Variables:
- BASE_MODEL_ID      : HuggingFace base model ID (default: Qwen/Qwen2.5-7B-Instruct)
- LORA_ADAPTERS      : Comma-separated `name=/path` adapter registry
- LORA_ADAPTER_PATH  : Fallback single-adapter path (default: outputs-phase-4/lora_adapter)
- DEFAULT_ADAPTER    : Default adapter name when request omits `adapter`/`model` (default: workloop)
- SYSTEM_PROMPT_PATH : Default Workloop system prompt template (default: configs/system_prompt.txt)
- TOOL_SCHEMAS_PATH  : Default Workloop tool schemas JSON (default: configs/tool_schemas.json)
- LLM_API_KEY        : Shared secret checked via X-API-Key or Authorization Bearer (fallback: AI_API_KEY)
- DEFAULT_MAX_NEW_TOKENS : Default generation token budget (default: 768)
- CORS_ALLOW_ORIGINS : Comma-separated allowed CORS origins (default: *)
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Iterator, Literal

import torch
from fastapi import FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from peft import PeftModel
from pydantic import BaseModel, ConfigDict, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

from server.protocol import (
    ToolCallPrefixFilter,
    extract_api_key,
    format_sse,
    is_valid_api_key,
    normalize_messages_for_qwen,
    parse_adapter_specs,
    parse_tool_calls,
    strip_tool_call_blocks,
)

# =============================================================================
# Configuration
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
LORA_ADAPTER_PATH = Path(
    os.getenv("LORA_ADAPTER_PATH", str(REPO_ROOT / "outputs-phase-4" / "lora_adapter"))
)
LORA_ADAPTERS_ENV = os.getenv("LORA_ADAPTERS", "")
DEFAULT_ADAPTER_NAME = os.getenv("DEFAULT_ADAPTER", "workloop").strip() or "workloop"
SYSTEM_PROMPT_PATH = Path(
    os.getenv("SYSTEM_PROMPT_PATH", str(REPO_ROOT / "configs" / "system_prompt.txt"))
)
TOOL_SCHEMAS_PATH = Path(
    os.getenv("TOOL_SCHEMAS_PATH", str(REPO_ROOT / "configs" / "tool_schemas.json"))
)
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("DEFAULT_MAX_NEW_TOKENS", "768"))


def _get_expected_api_key() -> str:
    return (os.getenv("LLM_API_KEY") or os.getenv("AI_API_KEY") or "").strip()


def _load_default_system_prompt() -> str:
    if SYSTEM_PROMPT_PATH.exists():
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return (
        "You are Workloop Assistant, the domain AI helper for a dual-role Web Developer "
        "& BI Analyst personal workspace."
    )


def _load_default_tool_schemas() -> list[dict[str, Any]]:
    if TOOL_SCHEMAS_PATH.exists():
        return json.loads(TOOL_SCHEMAS_PATH.read_text(encoding="utf-8"))
    return []


# =============================================================================
# Multi-LoRA Model Runtime
# =============================================================================


class MultiLoraRuntime:
    """Holds one base Qwen2.5-7B-Instruct model + named PEFT adapters."""

    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.device_name: str = "unloaded"
        self.vram_gb: float = 0.0
        self.dtype_label: str = "unloaded"
        self.loaded_adapters: list[str] = []
        self.default_adapter: str = DEFAULT_ADAPTER_NAME
        self.adapter_merged: bool = False  # Always False for Multi-LoRA isolation
        self.loaded_at: float | None = None
        self.default_system_prompt: str = _load_default_system_prompt()
        self.default_tools: list[dict[str, Any]] = _load_default_tool_schemas()
        self.generation_semaphore = asyncio.Semaphore(1)

    @property
    def adapter_loaded(self) -> bool:
        return len(self.loaded_adapters) > 0

    def load(self) -> None:
        """Load base model once and attach all valid named PEFT LoRA adapters."""
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required to run Workloop Multi-LoRA server.")

        self.device_name = torch.cuda.get_device_name(0)
        self.vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        use_4bit = self.vram_gb < 22.0

        print(
            f"[workloop-llm] Loading {BASE_MODEL_ID} on {self.device_name} "
            f"({self.vram_gb} GB VRAM, mode={'4-bit NF4' if use_4bit else 'bfloat16'})"
        )

        adapter_specs = parse_adapter_specs(
            LORA_ADAPTERS_ENV,
            LORA_ADAPTER_PATH,
            default_name=DEFAULT_ADAPTER_NAME,
        )
        valid_specs = {
            name: path
            for name, path in adapter_specs.items()
            if (path / "adapter_config.json").exists()
        }
        for name, path in adapter_specs.items():
            if name not in valid_specs:
                print(
                    f"[workloop-llm] WARNING: Skipping adapter '{name}' "
                    f"(missing adapter_config.json at {path})"
                )

        tokenizer_source = BASE_MODEL_ID
        for candidate in valid_specs.values():
            if (candidate / "tokenizer_config.json").exists():
                tokenizer_source = str(candidate)
                break

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if use_4bit:
            compute_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                quantization_config=bnb_config,
                device_map="auto",
            )
            self.dtype_label = "nf4-4bit"
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            self.dtype_label = "bfloat16"

        loaded_names: list[str] = []
        peft_model: PeftModel | None = None
        for name, adapter_dir in valid_specs.items():
            print(f"[workloop-llm] Loading PEFT adapter '{name}' from {adapter_dir}")
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(
                    base_model,
                    str(adapter_dir),
                    adapter_name=name,
                )
            else:
                peft_model.load_adapter(str(adapter_dir), adapter_name=name)
            loaded_names.append(name)

        if peft_model is not None:
            self.model = peft_model
            self.loaded_adapters = loaded_names
            if DEFAULT_ADAPTER_NAME in loaded_names:
                self.default_adapter = DEFAULT_ADAPTER_NAME
            else:
                self.default_adapter = loaded_names[0]
            self.model.set_adapter(self.default_adapter)
        else:
            print("[workloop-llm] WARNING: No valid LoRA adapters found; serving base model only.")
            self.model = base_model
            self.loaded_adapters = []
            self.default_adapter = "base"

        self.adapter_merged = False
        self.model.eval()
        self.loaded_at = time.time()
        print(
            f"[workloop-llm] Ready! dtype={self.dtype_label}, "
            f"adapters={self.loaded_adapters}, default={self.default_adapter}"
        )

    def resolve_adapter(self, requested: str | None) -> str:
        """Resolve requested adapter/model alias or fail cleanly with HTTP 400."""
        name = (requested or "").strip()
        if not name:
            return self.default_adapter
        if name == "base" or name == BASE_MODEL_ID:
            return "base"
        if name in self.loaded_adapters:
            return name
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown adapter '{name}'. Available adapters: "
                f"{self.loaded_adapters + ['base']}"
            ),
        )

    @contextmanager
    def adapter_context(self, adapter_name: str) -> Iterator[None]:
        """Activate a named PEFT adapter (or disable adapters for base mode) during generation."""
        if isinstance(self.model, PeftModel):
            if adapter_name == "base":
                with self.model.disable_adapter():
                    yield
                return
            self.model.set_adapter(adapter_name)
        yield

    def build_prompt_inputs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        adapter_name: str,
    ) -> dict[str, torch.Tensor]:
        fallback_sys = (
            self.default_system_prompt if adapter_name == "workloop" else None
        )
        normalized = normalize_messages_for_qwen(messages, fallback_sys)
        if tools is not None:
            active_tools = tools
        elif adapter_name == "workloop":
            active_tools = self.default_tools
        else:
            active_tools = []

        prompt_text = self.tokenizer.apply_chat_template(
            normalized,
            tools=active_tools if active_tools else None,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        return {k: v.to(self.model.device) for k, v in encoded.items()}

    def build_generate_kwargs(
        self,
        inputs: dict[str, torch.Tensor],
        max_new_tokens: int,
        temperature: float,
        streamer: TextIteratorStreamer | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0.0:
            kwargs["do_sample"] = True
            kwargs["temperature"] = temperature
            kwargs["top_p"] = 0.9
        else:
            kwargs["do_sample"] = False
        if streamer is not None:
            kwargs["streamer"] = streamer
        return kwargs


runtime = MultiLoraRuntime()


# =============================================================================
# FastAPI Schemas & Security (Pydantic v2)
# =============================================================================


class ToolFunctionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class ToolCallPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str | None = None
    type: str = "function"
    function: ToolFunctionPayload


class ChatMessageIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "user", "assistant", "tool"]
    content: Any = ""
    name: str | None = None
    tool_calls: list[ToolCallPayload] | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    adapter: str | None = None
    model: str | None = None
    messages: list[ChatMessageIn] = Field(..., min_length=1)
    tools: list[dict[str, Any]] | None = None
    stream: bool = True
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=16, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


def verify_auth_headers(
    x_api_key: str | None,
    authorization: str | None,
) -> None:
    expected = _get_expected_api_key()
    provided = extract_api_key(x_api_key, authorization)
    if not is_valid_api_key(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


# =============================================================================
# FastAPI App
# =============================================================================


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("SKIP_MODEL_LOAD", "").strip().lower() not in {"1", "true"}:
        runtime.load()
    yield


app = FastAPI(
    title="Workloop Multi-LoRA LLM Chat Service",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if runtime.model is not None else "loading",
        "model": BASE_MODEL_ID,
        "adapter": runtime.default_adapter if runtime.adapter_loaded else None,
        "default_adapter": runtime.default_adapter,
        "adapters": runtime.loaded_adapters,
        "loaded_adapters": runtime.loaded_adapters,
        "multi_lora": True,
        "adapter_loaded": runtime.adapter_loaded,
        "adapter_merged": runtime.adapter_merged,
        "dtype": runtime.dtype_label,
        "device": runtime.device_name,
        "vram_gb": runtime.vram_gb,
        "default_tools": [t["function"]["name"] for t in runtime.default_tools],
    }


@app.get("/ready")
async def ready() -> dict[str, Any]:
    if runtime.model is None or runtime.tokenizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM model is still loading",
        )
    return {
        "ready": True,
        "model": BASE_MODEL_ID,
        "adapters": runtime.loaded_adapters,
        "default_adapter": runtime.default_adapter,
    }


@app.post("/chat")
async def chat_endpoint(
    payload: ChatRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
):
    verify_auth_headers(x_api_key, authorization)

    if runtime.model is None or runtime.tokenizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM model is still loading",
        )

    target_adapter = runtime.resolve_adapter(payload.adapter or payload.model)
    raw_messages = [m.model_dump(exclude_none=True) for m in payload.messages]

    if not payload.stream:
        async with runtime.generation_semaphore:
            return await asyncio.to_thread(
                _generate_sync,
                raw_messages,
                payload.tools,
                target_adapter,
                payload.max_new_tokens,
                payload.temperature,
            )

    return StreamingResponse(
        _stream_chat_sse(
            raw_messages,
            payload.tools,
            target_adapter,
            payload.max_new_tokens,
            payload.temperature,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _generate_sync(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    adapter_name: str,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    inputs = runtime.build_prompt_inputs(messages, tools, adapter_name)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    gen_kwargs = runtime.build_generate_kwargs(inputs, max_new_tokens, temperature)
    with runtime.adapter_context(adapter_name), torch.inference_mode():
        output_ids = runtime.model.generate(**gen_kwargs)

    new_ids = output_ids[0][prompt_tokens:]
    completion_tokens = int(len(new_ids))
    raw_output = runtime.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    tool_calls = parse_tool_calls(raw_output)
    clean_content = strip_tool_call_blocks(raw_output) if tool_calls else raw_output
    latency_sec = round(time.perf_counter() - started, 3)

    return {
        "adapter": adapter_name,
        "content": clean_content,
        "tool_calls": tool_calls,
        "raw_output": raw_output,
        "finish_reason": "tool_calls" if tool_calls else "stop",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "latency_sec": latency_sec,
    }


async def _stream_chat_sse(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    adapter_name: str,
    max_new_tokens: int,
    temperature: float,
) -> AsyncGenerator[str, None]:
    """Stream SSE events (`token`, `tool_call`, `done`, `error`) without leaking `<tool_call>` XML."""
    async with runtime.generation_semaphore:
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _producer() -> None:
            try:
                inputs = runtime.build_prompt_inputs(messages, tools, adapter_name)
                streamer = TextIteratorStreamer(
                    runtime.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                )
                gen_kwargs = runtime.build_generate_kwargs(
                    inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    streamer=streamer,
                )

                gen_error: list[BaseException] = []

                def _run_generate() -> None:
                    try:
                        with runtime.adapter_context(adapter_name), torch.inference_mode():
                            runtime.model.generate(**gen_kwargs)
                    except BaseException as exc:  # noqa: BLE001
                        gen_error.append(exc)
                        streamer.end()

                gen_thread = threading.Thread(target=_run_generate, daemon=True)
                gen_thread.start()

                for text_chunk in streamer:
                    if text_chunk:
                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", text_chunk))

                gen_thread.join()
                if gen_error:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", str(gen_error[0])))
                else:
                    loop.call_soon_threadsafe(queue.put_nowait, ("eof", None))
            except BaseException as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

        producer_thread = threading.Thread(target=_producer, daemon=True)
        producer_thread.start()

        prefix_filter = ToolCallPrefixFilter()
        full_output_parts: list[str] = []

        while True:
            kind, value = await queue.get()
            if kind == "error":
                yield format_sse("error", {"detail": value})
                return
            if kind == "eof":
                break

            chunk = str(value)
            full_output_parts.append(chunk)
            for delta in prefix_filter.push(chunk):
                yield format_sse("token", {"delta": delta})

        raw_output = "".join(full_output_parts).strip()
        latency_sec = round(time.perf_counter() - started, 3)

        fallback_deltas, tool_calls = prefix_filter.flush(raw_output)
        for delta in fallback_deltas:
            yield format_sse("token", {"delta": delta})

        if tool_calls:
            yield format_sse(
                "tool_call",
                {"tool_calls": tool_calls, "raw_output": raw_output, "adapter": adapter_name},
            )
            yield format_sse(
                "done",
                {
                    "finish_reason": "tool_calls",
                    "content": strip_tool_call_blocks(raw_output),
                    "latency_sec": latency_sec,
                    "adapter": adapter_name,
                },
            )
            return

        yield format_sse(
            "done",
            {
                "finish_reason": "stop",
                "content": raw_output,
                "latency_sec": latency_sec,
                "adapter": adapter_name,
            },
        )
