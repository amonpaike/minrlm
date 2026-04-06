"""
FastAPI proxy for OpenAI-compatible requests with optional RLM enhancement.

Supports streaming (SSE), tool/function calling, and multi-turn conversations.
When large context data is detected, routes through RLM for token efficiency.
Otherwise, acts as a streaming pass-through to the underlying LLM.

Compatible with opencode, Vercel AI SDK, and any OpenAI-compatible client.

Usage:
    cd examples
    uvicorn proxy:app --host 0.0.0.0 --port 8000

    # With verbose logging
    MINRLM_VERBOSE=1 uvicorn proxy:app --host 0.0.0.0 --port 8000

    # Configure in opencode.json:
    # {
    #   "provider": {
    #     "minrlm": {
    #       "name": "minRLM",
    #       "api": "http://localhost:8000/v1",
    #       "npm": "@ai-sdk/openai-compatible",
    #       "env": ["OPENAI_API_KEY"],
    #       "models": {
    #         "gpt-5-mini-rlm": {
    #           "id": "gpt-5-mini-rlm",
    #           "name": "GPT-5 Mini (RLM)",
    #           "attachment": false,
    #           "reasoning": false,
    #           "temperature": true,
    #           "tool_call": true,
    #           "release_date": "2025-01-01",
    #           "limit": { "context": 128000, "output": 16384 },
    #           "cost": { "input": 0.4, "output": 1.6 },
    #           "options": {}
    #         }
    #       }
    #     }
    #   }
    # }
"""

import json
import os
import sys
import time
import uuid
from typing import Any
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

from minrlm import RLM

# Check for verbose mode
VERBOSE = os.environ.get("MINRLM_VERBOSE", "").lower() in ("1", "true", "yes")

# Threshold for treating message content as context (chars)
# Messages larger than this trigger RLM mode instead of pass-through
LARGE_CONTEXT_THRESHOLD = 50000

app = FastAPI(
    title="RLM Proxy",
    description="OpenAI-compatible proxy with RLM enhancement for large context",
    version="0.2.0",
)

# Global state
openai_client: OpenAI | None = None
rlm_instance: RLM | None = None
default_model: str = "gpt-5-mini"

# Stats tracking
stats = {
    "total_requests": 0,
    "rlm_requests": 0,
    "passthrough_requests": 0,
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_tokens": 0,
    "start_time": None,
    "last_request": None,
    "last_rlm_task": "",
    "last_rlm_code": "",
    "last_rlm_output": "",
    "last_passthrough_task": "",
    "last_passthrough_output": "",
}


def log(msg: str) -> None:
    if VERBOSE:
        print(f"[RLM Proxy] {msg}", file=sys.stderr)


@app.on_event("startup")
async def startup_event():
    """Initialize OpenAI client and RLM instance on startup."""
    global openai_client, rlm_instance, default_model

    model = os.getenv("RLM_MODEL", "gpt-5-mini")
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    use_docker = os.getenv("RLM_USE_DOCKER", "false").lower() == "true"
    default_model = model

    stats["start_time"] = datetime.now().isoformat()

    # Direct OpenAI client for pass-through mode
    openai_client = OpenAI(api_key=api_key, base_url=base_url)

    # RLM instance for enhanced mode
    rlm_instance = RLM(
        model=model,
        api_key=api_key,
        base_url=base_url,
        use_docker=use_docker,
    )

    print(f"RLM Proxy initialized | model={model} | docker={use_docker}")


@app.get("/")
async def root():
    uptime = "N/A"
    if stats["start_time"]:
        start = datetime.fromisoformat(stats["start_time"])
        uptime = str(datetime.now() - start).split(".")[0]

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>minRLM Proxy</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; background: #0d1117; color: #c9d1d9; }}
        h1 {{ color: #58a6ff; }}
        .status {{ padding: 20px; background: #161b22; border-radius: 8px; margin: 20px 0; }}
        .stat {{ display: inline-block; margin: 10px 20px 10px 0; }}
        .stat-label {{ color: #8b949e; font-size: 14px; }}
        .stat-value {{ font-size: 24px; font-weight: bold; color: #58a6ff; }}
        .badge {{ display: inline-block; padding: 4px 12px; border-radius: 16px; font-size: 12px; }}
        .badge-active {{ background: #238636; color: white; }}
        .info {{ color: #8b949e; font-size: 14px; margin-top: 20px; }}
    </style>
</head>
<body>
    <h1>🚀 minRLM Proxy</h1>
    <div class="status">
        <span class="badge badge-active">ACTIVE</span>
        <p class="info">Server started: {stats["start_time"] or "N/A"} | Uptime: {uptime}</p>
    </div>
    <h2>📊 Statistics</h2>
    <div class="status">
        <div class="stat">
            <div class="stat-label">Total Requests</div>
            <div class="stat-value">{stats["total_requests"]}</div>
        </div>
        <div class="stat">
            <div class="stat-label">RLM Mode</div>
            <div class="stat-value">{stats["rlm_requests"]}</div>
        </div>
        <div class="stat">
            <div class="stat-label">Pass-through</div>
            <div class="stat-value">{stats["passthrough_requests"]}</div>
        </div>
        <div class="stat">
            <div class="stat-label">Input Tokens</div>
            <div class="stat-value">{stats["total_input_tokens"]:,}</div>
        </div>
        <div class="stat">
            <div class="stat-label">Output Tokens</div>
            <div class="stat-value">{stats["total_output_tokens"]:,}</div>
        </div>
        <div class="stat">
            <div class="stat-label">Total Tokens</div>
            <div class="stat-value">{stats["total_tokens"]:,}</div>
        </div>
    </div>
    <h2>📝 Last Request</h2>
    <div class="status">
        <p class="info"><strong>Task:</strong> {stats["last_passthrough_task"] or stats["last_rlm_task"] or "N/A"}</p>
        <p class="info" style="margin-top:10px;"><strong>Mode:</strong> {"RLM" if stats["last_rlm_task"] else "Pass-through"}</p>
        <p class="info" style="margin-top:10px;"><strong>Code generated:</strong></p>
        <pre style="background:#161b22;padding:10px;border-radius:4px;overflow-x:auto;font-size:12px;">{stats["last_rlm_code"] or "N/A"}</pre>
        <p class="info" style="margin-top:10px;"><strong>Output:</strong> {stats["last_rlm_output"] or stats["last_passthrough_output"] or "N/A"}</p>
    </div>
    <div class="info">
        <p>Model: <strong>{default_model}</strong></p>
        <p>API: <a href="/v1/models" style="color: #58a6ff;">/v1/models</a> | 
           Chat: <a href="/v1/chat/completions" style="color: #58a6ff;">/v1/chat/completions</a></p>
        <button onclick="fetch('/restart', {{method: 'POST'}}).then(() => location.reload())" 
                style="margin-top: 20px; padding: 10px 20px; background: #da3633; color: white; border: none; border-radius: 6px; cursor: pointer;">
            🔄 Riavvia Proxy
        </button>
    </div>
    <script>
        setTimeout(() => location.reload(), 5000);
    </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/stats")
async def get_stats():
    return JSONResponse(content=stats)


@app.post("/restart")
async def restart_proxy():
    import subprocess
    import sys

    result = {"status": "restarting", "message": "Proxy will restart in 2 seconds..."}

    subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, time, os; time.sleep(2); os.execlp('sh', 'sh', '-c', 'export OPENAI_API_KEY=\\\"unused\\\" && export OPENAI_BASE_URL=\\\"http://localhost:8083/v1\\\" && export RLM_MODEL=\\\"agentscope-ai_CoPaw-Flash-9B-Q6_K\\\" && uv run uvicorn examples.proxy:app --host 0.0.0.0 --port 8769')",
        ]
    )

    return JSONResponse(content=result)


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    model_name = default_model
    models = [
        {"id": model_name, "object": "model", "created": 1677610602, "owned_by": "rlm-proxy"},
        {"id": f"{model_name}-rlm", "object": "model", "created": 1677610602, "owned_by": "rlm-proxy"},
        {"id": f"minrlm.{model_name}", "object": "model", "created": 1677610602, "owned_by": "rlm-proxy"},
        {"id": f"minrlm.{model_name}-rlm", "object": "model", "created": 1677610602, "owned_by": "rlm-proxy"},
    ]
    return {"object": "list", "data": models}


# --- Pass-through streaming mode ---


def _stream_passthrough(body: dict[str, Any]):
    """
    Stream from the underlying LLM and yield SSE chunks.
    Passes through tool calls, content, and usage as-is.
    """
    stats["total_requests"] += 1
    stats["passthrough_requests"] += 1
    stats["last_request"] = datetime.now().isoformat()

    # Track last request
    user_msgs = [m.get("content", "")[:100] for m in body.get("messages", []) if m.get("role") == "user"]
    stats["last_passthrough_task"] = user_msgs[-1] if user_msgs else ""
    stats["last_passthrough_output"] = ""

    model = _extract_model(body)

    # Build kwargs for OpenAI client
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": body["messages"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    # Pass through optional parameters
    for param in [
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "frequency_penalty",
        "presence_penalty",
        "stop",
        "seed",
        "response_format",
        "logprobs",
        "top_logprobs",
        "n",
    ]:
        if param in body and body[param] is not None:
            kwargs[param] = body[param]

    # Pass through tools and tool_choice
    if "tools" in body and body["tools"]:
        kwargs["tools"] = body["tools"]
    if "tool_choice" in body:
        kwargs["tool_choice"] = body["tool_choice"]

    log(f"Streaming pass-through | model={model} | tools={len(kwargs.get('tools', []))}")

    response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    try:
        stream = openai_client.chat.completions.create(**kwargs)

        for chunk in stream:
            # Convert chunk to SSE format
            chunk_data: dict[str, Any] = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": body.get("model", model),
            }

            choices = []
            for choice in chunk.choices:
                choice_data: dict[str, Any] = {
                    "index": choice.index,
                    "delta": {},
                    "finish_reason": choice.finish_reason,
                }

                delta = choice.delta
                if delta.role is not None:
                    choice_data["delta"]["role"] = delta.role
                if delta.content is not None:
                    choice_data["delta"]["content"] = delta.content
                if delta.tool_calls:
                    tool_calls_data = []
                    for tc in delta.tool_calls:
                        tc_data: dict[str, Any] = {"index": tc.index}
                        if tc.id is not None:
                            tc_data["id"] = tc.id
                        if tc.type is not None:
                            tc_data["type"] = tc.type
                        if tc.function is not None:
                            fn: dict[str, Any] = {}
                            if tc.function.name is not None:
                                fn["name"] = tc.function.name
                            if tc.function.arguments is not None:
                                fn["arguments"] = tc.function.arguments
                            tc_data["function"] = fn
                        tool_calls_data.append(tc_data)
                    choice_data["delta"]["tool_calls"] = tool_calls_data

                choices.append(choice_data)

            chunk_data["choices"] = choices

            # Include usage if present (last chunk)
            if chunk.usage is not None:
                chunk_data["usage"] = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }

            yield f"data: {json.dumps(chunk_data)}\n\n"

        stats["total_input_tokens"] += chunk.usage.prompt_tokens if chunk.usage else 0
        stats["total_output_tokens"] += chunk.usage.completion_tokens if chunk.usage else 0
        stats["total_tokens"] += chunk.usage.total_tokens if chunk.usage else 0

        yield "data: [DONE]\n\n"

    except Exception as e:
        # Send error as SSE event
        error_data = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": body.get("model", model),
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": f"\n\n[Error: {str(e)}]"},
                    "finish_reason": "stop",
                }
            ],
        }
        yield f"data: {json.dumps(error_data)}\n\n"
        yield "data: [DONE]\n\n"


def _non_stream_passthrough(body: dict[str, Any]) -> dict[str, Any]:
    """Non-streaming pass-through to underlying LLM."""
    model = body.get("model", default_model)
    if model.endswith("-rlm"):
        model = model[:-4]

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": body["messages"],
    }

    for param in [
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "frequency_penalty",
        "presence_penalty",
        "stop",
        "seed",
        "response_format",
        "logprobs",
        "top_logprobs",
        "n",
    ]:
        if param in body and body[param] is not None:
            kwargs[param] = body[param]

    if "tools" in body and body["tools"]:
        kwargs["tools"] = body["tools"]
    if "tool_choice" in body:
        kwargs["tool_choice"] = body["tool_choice"]

    log(f"Non-stream pass-through | model={model}")

    resp = openai_client.chat.completions.create(**kwargs)

    choices = []
    for choice in resp.choices:
        choice_data: dict[str, Any] = {
            "index": choice.index,
            "message": {
                "role": choice.message.role,
                "content": choice.message.content,
            },
            "finish_reason": choice.finish_reason,
        }
        if choice.message.tool_calls:
            choice_data["message"]["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in choice.message.tool_calls
            ]
        choices.append(choice_data)

    result = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", model),
        "choices": choices,
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
            "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
            "total_tokens": resp.usage.total_tokens if resp.usage else 0,
        },
    }

    stats["total_requests"] += 1
    stats["passthrough_requests"] += 1
    if resp.usage:
        stats["total_input_tokens"] += resp.usage.prompt_tokens
        stats["total_output_tokens"] += resp.usage.completion_tokens
        stats["total_tokens"] += resp.usage.total_tokens
    stats["last_request"] = datetime.now().isoformat()

    return result


# --- RLM-enhanced mode ---


def _extract_task_and_context(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """
    Extract task and context from messages for RLM processing.
    Large messages (>50K chars) become context, rest becomes task.
    """
    system_parts: list[str] = []
    user_parts: list[str] = []
    context_parts: list[str] = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            # Handle multi-part content (text + images)
            content = " ".join(
                part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
            )

        if role == "system":
            system_parts.append(content)
        elif role == "user":
            if len(content) > LARGE_CONTEXT_THRESHOLD:
                context_parts.append(content)
            else:
                user_parts.append(content)

    task = "\n\n".join(user_parts) if user_parts else ""
    context = "\n\n".join(context_parts) if context_parts else ""

    if system_parts and not context:
        task = "\n\n".join(system_parts) + "\n\n" + task if task else "\n\n".join(system_parts)

    return task, context


def _rlm_completion(body: dict[str, Any]) -> dict[str, Any]:
    print(f"@@@@@ RLM_COMPLETION START @@@@@", file=sys.stderr, flush=True)
    """Run RLM completion and return OpenAI-compatible response."""
    task, context = _extract_task_and_context(body["messages"])

    if not task:
        user_messages = [m.get("content", "") for m in body["messages"] if m.get("role") == "user"]
        task = user_messages[-1] if user_messages else "Analyze the data."

    last_stdout = ""
    last_code = ""
    last_output = ""

    def on_step(event: str, data: dict[str, Any]) -> None:
        nonlocal last_stdout, last_code, last_output
        log(f"DEBUG on_step: event={event}, keys={list(data.keys()) if isinstance(data, dict) else 'N/A'}")
        if event == "executed" and data.get("stdout"):
            last_stdout = data["stdout"]
        if event in ("executing", "executed") and data.get("code"):
            if not last_code:
                last_code = data["code"]
                log(f"DEBUG code captured: {last_code[:100]}")
        if event == "executed" and data.get("output"):
            last_output = str(data["output"])
        if VERBOSE:
            if event == "thinking":
                log(f"RLM iter {data.get('iteration', '?')}: thinking...")
            elif event == "executed":
                if data.get("error"):
                    log(f"RLM iter {data.get('iteration', '?')}: error - {data['error'][:100]}")
                elif data.get("output"):
                    log(f"RLM iter {data.get('iteration', '?')}: FINAL() - {str(data['output'])[:100]}")

    rlm_inst = RLM(
        model=_extract_model(body),
        api_key=openai_client.api_key if openai_client else None,
        base_url=str(openai_client.base_url) if openai_client and openai_client.base_url else None,
        temperature=body.get("temperature"),
        max_output_tokens=body.get("max_tokens") or body.get("max_completion_tokens"),
        on_step=on_step,
    )

    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    # Default timeout: 60 seconds
    rlm_timeout = int(os.getenv("RLM_TIMEOUT_SECONDS", "60"))
    log(f"RLM mode | task={task[:80]}... | context={len(context)} chars | timeout={rlm_timeout}s")

    def run_rlm():
        return rlm_inst.completion(task=task, context=context)

    # Run RLM in thread with timeout
    loop = asyncio.new_event_loop()
    executor = ThreadPoolExecutor(max_workers=1)

    try:
        future = executor.submit(run_rlm)
        result = future.result(timeout=rlm_timeout)
        response_content = result.response
        log(f"RLM completed successfully")
    except TimeoutError:
        response_content = f"[Timeout: RLM computation exceeded {rlm_timeout} seconds]"
        log(f"RLM timeout after {rlm_timeout}s")
    except Exception as e:
        response_content = f"[Error: {str(e)}]"
        log(f"RLM error: {e}")
    finally:
        executor.shutdown(wait=False)
        loop.close()

    # Handle placeholder replacement only for successful results
    if not response_content.startswith("[Timeout") and not response_content.startswith("[Error"):
        placeholder_patterns = ["answer", "result", "output", "done", "complete"]
        if response_content.lower().strip() in placeholder_patterns and last_stdout.strip():
            response_content = last_stdout.strip()
        elif not response_content.strip() and last_stdout.strip():
            response_content = last_stdout.strip()

    # Build result dict - handle missing result on timeout
    if response_content.startswith("[Timeout") or response_content.startswith("[Error"):
        result_dict = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", default_model),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": response_content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        return result_dict

    result_dict = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", default_model),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": result.input_tokens,
            "completion_tokens": result.output_tokens,
            "total_tokens": result.total_tokens,
        },
    }

    stats["total_requests"] += 1
    stats["rlm_requests"] += 1
    stats["total_input_tokens"] += result.input_tokens
    stats["total_output_tokens"] += result.output_tokens
    stats["total_tokens"] += result.total_tokens
    stats["last_request"] = datetime.now().isoformat()
    stats["last_rlm_task"] = task[:200]
    stats["last_rlm_code"] = last_code[:1000] if last_code else ""
    stats["last_rlm_output"] = response_content[:500]

    return result_dict


def _stream_rlm(body: dict[str, Any]):
    """Stream RLM result as SSE (runs RLM, then streams the result)."""
    result = _rlm_completion(body)
    response_id = result["id"]
    created = result["created"]
    model = result["model"]
    content = result["choices"][0]["message"]["content"]

    # First chunk: role
    yield f"data: {json.dumps({'id': response_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"

    # Stream content in chunks for a natural feel
    chunk_size = 50
    collected_output = ""
    for i in range(0, len(content), chunk_size):
        chunk = content[i : i + chunk_size]
        collected_output += chunk
        yield f"data: {json.dumps({'id': response_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': chunk}, 'finish_reason': None}]})}\n\n"

    stats["last_passthrough_output"] = collected_output[:500]

    # Final chunk with finish_reason and usage
    yield f"data: {json.dumps({'id': response_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': result['usage']})}\n\n"
    yield "data: [DONE]\n\n"


# --- Routing ---


def _should_use_rlm(body: dict[str, Any]) -> bool:
    """
    Decide whether to use RLM mode or pass-through.

    RLM mode activates when:
    1. Model name ends with "-rlm" (explicit opt-in)
    2. Model name starts with "minrlm."
    3. Messages contain large context data (>50K chars)
    4. No tools are present (RLM can't call external tools)
    """
    model = body.get("model", "")
    log(f"DEBUG _should_use_rlm: model={model}")

    # If tools are present, always pass through (opencode's agentic loop)
    tools = body.get("tools")
    if tools and (isinstance(tools, list) and len(tools) > 0):
        log(f"DEBUG: has {len(tools)} tools -> False")
        return False

    if model.endswith("-rlm"):
        log("DEBUG: ends with -rlm -> True")
        return True
    if model.startswith("minrlm."):
        log("DEBUG: starts with minrlm. -> True")
        return True

    for msg in body.get("messages", []):
        content = msg.get("content", "")
        if isinstance(content, str) and len(content) > LARGE_CONTEXT_THRESHOLD:
            return True

    # Auto-detect complex tasks that need RLM
    last_user_msg = ""
    for msg in reversed(body.get("messages", [])):
        if msg.get("role") == "user":
            last_user_msg = msg.get("content", "").lower()
            break

    # Keywords that ALWAYS trigger RLM (technical/scientific tasks)
    complex_keywords = [
        # Math/Calculations - Italian
        "calcola",
        "somma",
        "media",
        "percentuale",
        "totale",
        "analizza",
        "conta",
        "conteggio",
        "trova",
        "elenco",
        "lista",
        "numeri",
        "dati",
        "file",
        "csv",
        "leggi",
        "matematica",
        "equazione",
        "problema",
        "soluzione",
        "primo",
        "fibonacci",
        "fattoriale",
        "sequenza",
        "radice",
        "potenza",
        "logaritmo",
        "integrale",
        "derivata",
        "limite",
        "serie",
        "matrice",
        "vettore",
        "probabilità",
        # Math/Calculations - English
        "calculate",
        "sum",
        "average",
        "mean",
        "percentage",
        "total",
        "analyze",
        "count",
        "find",
        "list",
        "numbers",
        "data",
        "file",
        "csv",
        "read",
        "math",
        "equation",
        "prime",
        "fibonacci",
        "factorial",
        "sequence",
        "root",
        "power",
        "logarithm",
        "integral",
        "derivative",
        "limit",
        "series",
        "matrix",
        "vector",
        "probability",
        # Geometry - Italian
        "geometria",
        "area",
        "perimetro",
        "volume",
        "superficie",
        "circonferenza",
        "triangolo",
        "rettangolo",
        "quadrato",
        "cerchio",
        "cubo",
        "sfera",
        "cilindro",
        "cono",
        "piramide",
        "angolo",
        "latte",
        "ipotenusa",
        "cateto",
        "teorema",
        "pitagora",
        "euclide",
        "parallelo",
        "perpendicolare",
        "simmetria",
        # Geometry - English
        "geometry",
        "area",
        "perimeter",
        "volume",
        "surface",
        "circumference",
        "triangle",
        "rectangle",
        "square",
        "circle",
        "cube",
        "sphere",
        "cylinder",
        "cone",
        "pyramid",
        "angle",
        "hypotenuse",
        "cathetus",
        "theorem",
        "pythagoras",
        "euclidean",
        "parallel",
        "perpendicular",
        "symmetry",
        # Chemistry - Italian
        "chimica",
        "reazione",
        "atomo",
        "molecola",
        "equilibra",
        "costante",
        "ph",
        "acido",
        "base",
        "sale",
        "ione",
        "elettrone",
        "protone",
        "neutrone",
        "legame",
        "ossidazione",
        "riduzione",
        "stoichiometria",
        "mole",
        "concentrazione",
        "soluzione",
        "precipitato",
        "gas",
        "liquido",
        "solido",
        "temperatura",
        "pressione",
        "equilibrio",
        "cinetica",
        "termochimica",
        "elettrochimica",
        "organica",
        "inorganica",
        "polimero",
        "catalizzatore",
        "reazione nucleare",
        # Chemistry - English
        "chemistry",
        "chemical",
        "reaction",
        "atom",
        "molecule",
        "balance",
        "constant",
        "ph",
        "acid",
        "base",
        "salt",
        "ion",
        "electron",
        "proton",
        "neutron",
        "bond",
        "oxidation",
        "reduction",
        "stoichiometry",
        "mole",
        "concentration",
        "solution",
        "precipitate",
        "gas",
        "liquid",
        "solid",
        "temperature",
        "pressure",
        "equilibrium",
        "kinetics",
        "thermochemistry",
        "electrochemistry",
        "organic",
        "inorganic",
        "polymer",
        "catalyst",
        "nuclear reaction",
        # Physics - Italian
        "fisica",
        "velocità",
        "accelerazione",
        "forza",
        "energia",
        "lavoro",
        "potenza",
        "massa",
        "peso",
        "densità",
        "volume",
        "pressione",
        "temperatura",
        "calore",
        "luce",
        "suono",
        "elettricità",
        "magnetismo",
        "elettromagnetismo",
        "ottica",
        "meccanica",
        "quantistica",
        "relatività",
        "gravità",
        "orbita",
        "moto",
        "vettore",
        "momento",
        "impulso",
        "gravitazionale",
        "cosmologia",
        "astrofisica",
        "particella",
        # Physics - English
        "physics",
        "velocity",
        "acceleration",
        "force",
        "energy",
        "work",
        "power",
        "mass",
        "weight",
        "density",
        "volume",
        "pressure",
        "temperature",
        "heat",
        "light",
        "sound",
        "electricity",
        "magnetism",
        "electromagnetism",
        "optics",
        "mechanics",
        "quantum",
        "relativity",
        "gravity",
        "orbit",
        "motion",
        "vector",
        "momentum",
        "impulse",
        "gravitational",
        "cosmology",
        "astrophysics",
        "particle",
        # Engineering - Italian
        "ingegneria",
        "progettazione",
        "calcolo",
        "struttura",
        "resistenza",
        "materiale",
        "acciaio",
        "calcestruzzo",
        "legno",
        "carico",
        "tensione",
        "deformazione",
        "fatica",
        "sicurezza",
        "norma",
        "regolamento",
        "dimensionamento",
        "elettronica",
        "elettrotecnica",
        "meccanica",
        "idraulica",
        "pneumatica",
        "termica",
        "ambientale",
        "processo",
        "sistema",
        "controllo",
        "automazione",
        "robotica",
        "aerospaziale",
        # Engineering - English
        "engineering",
        "design",
        "calculation",
        "structure",
        "strength",
        "material",
        "steel",
        "concrete",
        "wood",
        "load",
        "stress",
        "strain",
        "fatigue",
        "safety",
        "code",
        "regulation",
        "sizing",
        "electronics",
        "electrical",
        "mechanical",
        "hydraulic",
        "pneumatic",
        "thermal",
        "environmental",
        "process",
        "system",
        "control",
        "automation",
        "robotics",
        "aerospace",
        # Architecture - Italian
        "architettura",
        "architettonico",
        "edificio",
        "palazzo",
        "casa",
        "prospetto",
        "pianta",
        "sezione",
        "alzato",
        "scala",
        "piano",
        "pavimento",
        "soffitto",
        "parete",
        "fondazione",
        "tetto",
        "facciata",
        "portico",
        "arco",
        "volta",
        "cupola",
        "colonna",
        "trave",
        "pilastro",
        "muro",
        "finestra",
        "porta",
        "balcone",
        "terrazza",
        "giardino",
        "urbanistica",
        "città",
        "quartiere",
        # Architecture - English
        "architecture",
        "architectural",
        "building",
        "palace",
        "house",
        "facade",
        "plan",
        "section",
        "elevation",
        "scale",
        "floor",
        "ceiling",
        "wall",
        "foundation",
        "roof",
        "column",
        "beam",
        "pillar",
        "door",
        "window",
        "balcony",
        "terrace",
        "garden",
        "urbanism",
        "city",
        "neighborhood",
        # Biology/Medicine - Italian
        "biologia",
        "medicina",
        "anatomia",
        "fisiologia",
        "cellula",
        "tessuto",
        "organo",
        "sistema",
        "apparato",
        "malattia",
        "diagnosi",
        "terapia",
        "farmaco",
        "vaccino",
        "gene",
        "dna",
        "rna",
        "proteina",
        "enzima",
        "metabolismo",
        "respirazione",
        "circolazione",
        "digestione",
        "neurone",
        "cervello",
        "cuore",
        "muscolo",
        "osso",
        "pelle",
        # Biology/Medicine - English
        "biology",
        "medicine",
        "anatomy",
        "physiology",
        "cell",
        "tissue",
        "organ",
        "system",
        "disease",
        "diagnosis",
        "therapy",
        "drug",
        "vaccine",
        "gene",
        "dna",
        "rna",
        "protein",
        "enzyme",
        "metabolism",
        "respiration",
        "circulation",
        "digestion",
        "neuron",
        "brain",
        "heart",
        "muscle",
        "bone",
        "skin",
        # Computer Science - Italian
        "codice",
        "script",
        "programma",
        "funzione",
        "algoritmo",
        "database",
        "sql",
        "query",
        "server",
        "client",
        "api",
        "web",
        "internet",
        "rete",
        "protocollo",
        "sicurezza",
        "crittografia",
        "hash",
        "token",
        "autenticazione",
        "programmazione",
        "sviluppo",
        "debug",
        "test",
        "bug",
        "variabile",
        "classe",
        "oggetto",
        "metodo",
        "loop",
        "if",
        "else",
        "for",
        "while",
        "array",
        "lista",
        "dict",
        # Computer Science - English
        "code",
        "script",
        "program",
        "function",
        "algorithm",
        "database",
        "sql",
        "query",
        "server",
        "client",
        "api",
        "web",
        "internet",
        "network",
        "protocol",
        "security",
        "cryptography",
        "hash",
        "token",
        "authentication",
        "programming",
        "development",
        "debug",
        "test",
        "bug",
        "variable",
        "class",
        "object",
        "method",
        "loop",
        # Electronics - Italian
        "elettronica",
        "circuito",
        "resistenza",
        "condensatore",
        "induttore",
        "diodo",
        "transistor",
        "led",
        "chip",
        "pcb",
        "circuito stampato",
        "tensione",
        "corrente",
        "volt",
        "ampere",
        "ohm",
        "watt",
        "polarizzazione",
        "amplificatore",
        "oscillatore",
        "filtro",
        " Alimentazione",
        "batteria",
        "carica",
        "scarica",
        "circuito integrato",
        "microcontrollore",
        "arduino",
        "raspberry",
        "gpio",
        "pin",
        "uart",
        "spi",
        "i2c",
        "can",
        "usb",
        "hdmi",
        "gpio",
        "signal",
        "analogico",
        "digitale",
        "pwm",
        "duty cycle",
        "frequenza",
        "hz",
        "khz",
        "mhz",
        "ghz",
        "periodo",
        # Electronics - English
        "electronics",
        "circuit",
        "resistance",
        "capacitor",
        "inductor",
        "diode",
        "transistor",
        "led",
        "chip",
        "pcb",
        "printed circuit",
        "voltage",
        "current",
        "volt",
        "ampere",
        "ohm",
        "watt",
        "bias",
        "amplifier",
        "oscillator",
        "filter",
        "power supply",
        "battery",
        "charge",
        "discharge",
        "integrated circuit",
        "ic",
        "microcontroller",
        "arduino",
        "raspberry",
        "gpio",
        "pin",
        "uart",
        "spi",
        "i2c",
        "can",
        "usb",
        "hdmi",
        "signal",
        "analog",
        "digital",
        "pwm",
        "duty cycle",
        "frequency",
        # Coding - Italian (more advanced)
        "refactoring",
        "design pattern",
        "architettura software",
        "clean code",
        " SOLID",
        "dry",
        "kiss",
        "yagni",
        "testing",
        "unit test",
        "integration test",
        "tdd",
        "bdd",
        "mock",
        "stub",
        "fixture",
        "coverage",
        "ci",
        "cd",
        "docker",
        "kubernetes",
        "container",
        "cloud",
        "aws",
        "azure",
        "gcp",
        "deploy",
        "build",
        "compile",
        "runtime",
        "debugging",
        "profiling",
        "memory leak",
        "stack overflow",
        "heap",
        "garbage collection",
        "gc",
        "async",
        "await",
        "promise",
        "callback",
        "event loop",
        "thread",
        "pool",
        "mutex",
        "lock",
        "semaphore",
        "race condition",
        "deadlock",
        "api rest",
        "graphql",
        "websocket",
        "http",
        "https",
        "ssl",
        "tls",
        "jwt",
        "oauth",
        "session",
        "cookie",
        "cache",
        "redis",
        "memcached",
        "orm",
        "migration",
        "schema",
        "index",
        "primary key",
        "foreign key",
        "nosql",
        "mongodb",
        "postgresql",
        "mysql",
        "mariadb",
        "redis",
        # Coding - English (more advanced)
        "refactoring",
        "design pattern",
        "software architecture",
        "clean code",
        "solid",
        "dry",
        "kiss",
        "yagni",
        "testing",
        "unit test",
        "integration test",
        "tdd",
        "bdd",
        "mock",
        "stub",
        "fixture",
        "coverage",
        "ci",
        "cd",
        "docker",
        "kubernetes",
        "container",
        "cloud",
        "aws",
        "azure",
        "gcp",
        "deploy",
        "build",
        "compile",
        "runtime",
        "debugging",
        "profiling",
        "memory leak",
        "stack overflow",
        "heap",
        "garbage collection",
        "gc",
        "async",
        "await",
        "promise",
        "callback",
        "event loop",
        "thread",
        "pool",
        "mutex",
        "lock",
        "semaphore",
        "race condition",
        "deadlock",
        "api rest",
        "graphql",
        "websocket",
        "http",
        "https",
        "ssl",
        "tls",
        "jwt",
        "oauth",
        "session",
        "cookie",
        "cache",
        "redis",
        "memcached",
        "orm",
        "migration",
        "schema",
        "index",
        "primary key",
        "foreign key",
        "nosql",
        "mongodb",
        "postgresql",
        "mysql",
        "mariadb",
        # Astronomy - Italian
        "astronomia",
        "astrofisica",
        "pianeta",
        "stella",
        "galassia",
        "universo",
        "cosmo",
        "cometa",
        "asteroide",
        "luna",
        "sole",
        "terra",
        "marte",
        "giove",
        "saturno",
        "venere",
        "orbita",
        "gravità",
        "espansione",
        "big bang",
        "stato",
        "spettro",
        "telescopio",
        "osservatorio",
        "missione spaziale",
        # Astronomy - English
        "astronomy",
        "astrophysics",
        "planet",
        "star",
        "galaxy",
        "universe",
        "cosmos",
        "comet",
        "asteroid",
        "moon",
        "sun",
        "earth",
        "mars",
        "jupiter",
        "saturn",
        "venus",
        "orbit",
        "gravity",
        "expansion",
        "big bang",
        "state",
        "spectrum",
        "telescope",
        "observatory",
        "space mission",
        # Statistics/Data Science - Italian
        "statistica",
        "statistico",
        "regressione",
        "correlazione",
        "varianza",
        "deviazione",
        "media",
        "mediana",
        "moda",
        "distribuzione",
        "campione",
        "popolazione",
        "ipotesi",
        "test",
        "significativo",
        "confidenza",
        "intervallo",
        "machine learning",
        "ml",
        "intelligenza artificiale",
        "ia",
        "reti neurali",
        "deep learning",
        "training",
        "training",
        "dataset",
        "modello",
        "predizione",
        "classificazione",
        # Statistics/Data Science - English
        "statistics",
        "statistical",
        "regression",
        "correlation",
        "variance",
        "deviation",
        "mean",
        "median",
        "mode",
        "distribution",
        "sample",
        "population",
        "hypothesis",
        "test",
        "significant",
        "confidence",
        "interval",
        "machine learning",
        "ml",
        "artificial intelligence",
        "ai",
        "neural network",
        "deep learning",
        "training",
        "dataset",
        "model",
        "prediction",
        "classification",
    ]

    # Context-based triggers: RLM only if specific technical context
    # These words alone are ambiguous but with context become technical
    context_triggers = [
        # Italian - needs specific technical context
        "scrivi codice",
        "genera codice",
        "crea codice",
        "programma in",
        "calcola",
        "esegui",
        "run ",
        "implementa",
        "sviluppa",
        "disegna",
        "grafico",
        "plot",
        "plotta",
        "tabella",
        "csv",
        # English - needs specific technical context
        "write code",
        "generate code",
        "create code",
        "program in",
        "calculate",
        "execute",
        "run ",
        "implement",
        "develop",
        "draw",
        "graph",
        "plot",
        "chart",
        "table",
        "csv",
    ]

    # Negative keywords: creative/abstract tasks that should NOT trigger RLM
    # These are checked FIRST to avoid false positives
    negative_keywords = [
        # Italian - creative writing
        "poesia",
        "poema",
        "canzone",
        "testo",
        "narrazione",
        "racconto",
        "storia",
        "romanzo",
        "novel",
        "fiaba",
        "favola",
        "sonetto",
        "lirica",
        "componi",
        "scrivi una",
        "inventi",
        "fantasy",
        "fantascienza",
        "narrativa",
        "letteratura",
        # Italian - law/legal
        "codice di",
        "codice civile",
        "codice penale",
        "articolo",
        "legge",
        "norma",
        "regolamento",
        "giurisprudenza",
        # Italian - research/info (not technical search)
        "cerca",
        "ricerca",
        "informazioni",
        "spiegami",
        "dimmi",
        "cosa è",
        "chi è",
        "quando è",
        "perché",
        "come funziona",
        "storia di",
        "storia italiana",
        "storia mondiale",
        # English - creative writing
        "poetry",
        "poem",
        "song",
        "lyrics",
        "narrative",
        "story",
        "novel",
        "fiction",
        "fairy tale",
        "sonnet",
        "lyric",
        "compose",
        "write a",
        "invent",
        "fantasy",
        "science fiction",
        # English - law/legal
        "code of",
        "civil code",
        "penal code",
        "article",
        "law",
        # English - research/info
        "search",
        "research",
        "information",
        "explain",
        "tell me",
        "what is",
        "who is",
        "when is",
        "why",
        "how does",
        "history of",
        "italian history",
        "world history",
        # Creative arts (removed "disegna" - can be technical with "grafico")
        "dipinge",
        "pittura",
        "arte",
        "design",
        "grafica",
        "musica",
        "componi",
        "note",
        "melodia",
        "armonia",
        "draw",
        "paint",
        "art",
        "design",
        "graphic",
        "music",
        "compose",
        "melody",
        "harmony",
    ]

    if last_user_msg:
        # FIRST: Check negative keywords (creative tasks should NOT trigger RLM)
        import re

        def match_word(keyword: str, text: str) -> bool:
            """Match keyword as whole word, case insensitive."""
            pattern = r"\b" + re.escape(keyword) + r"\b"
            return bool(re.search(pattern, text, re.IGNORECASE))

        for keyword in negative_keywords:
            if match_word(keyword, last_user_msg):
                log(f"DEBUG: negative keyword detected ({keyword}) -> False")
                return False

        # SECOND: Always trigger for complex/technical keywords
        for keyword in complex_keywords:
            if match_word(keyword, last_user_msg):
                log(f"DEBUG: auto-detected complex task (keyword: {keyword}) -> True")
                return True

        # THIRD: Only trigger for context-based triggers with specific technical context
        for trigger in context_triggers:
            if trigger in last_user_msg:
                log(f"DEBUG: context-based trigger (trigger: {trigger}) -> True")
                return True

        # THIRD: Only trigger for context-based triggers with specific technical context
        for trigger in context_triggers:
            if trigger in last_user_msg:
                log(f"DEBUG: context-based trigger (trigger: {trigger}) -> True")
                return True

    return False


def _extract_model(body: dict[str, Any]) -> str:
    """Extract actual model name from request."""
    model = body.get("model", default_model)
    model = model.removeprefix("minrlm.")
    model = model.removesuffix("-rlm")
    return model if model else default_model


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint.

    Routes to either:
    - Pass-through streaming (with tools) for agentic use
    - RLM-enhanced mode for large context processing
    """
    body = await request.json()
    is_stream = body.get("stream", False)
    use_rlm = _should_use_rlm(body)
    actual_model = _extract_model(body)
    body["model"] = actual_model

    if use_rlm:
        if is_stream:
            return StreamingResponse(
                _stream_rlm(body),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            return JSONResponse(content=_rlm_completion(body))
    else:
        if is_stream:
            return StreamingResponse(
                _stream_passthrough(body),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            return JSONResponse(content=_non_stream_passthrough(body))


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
