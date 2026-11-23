"""
Thin adapter that lets meta_reviewer work with either:
  - Anthropic API (default)
  - Any OpenAI-compatible API  (set OPENAI_BASE_URL + OPENAI_API_KEY)
  - Custom Anthropic-compatible endpoint (set ANTHROPIC_BASE_URL)

Usage:
    export OPENAI_BASE_URL=https://api.openai.com/v1
    export OPENAI_API_KEY=sk-...
    export AGENT_MODEL=gpt-4o          # optional, sensible default chosen if omitted

Or for Anthropic (default, no env needed):
    export ANTHROPIC_API_KEY=sk-ant-...

Adapted from structllm/agent/llm_client.py.
meta_reviewer uses pure JSON calls (no tool-calling), so make_tool_schemas() returns [].
"""
from __future__ import annotations

import json
import os
import sys
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Token usage tracking
# ---------------------------------------------------------------------------

@dataclass
class TokenUsage:
    """Accumulated token counts for one agent session (multiple API calls)."""
    prompt_tokens:     int = 0
    completion_tokens: int = 0
    total_tokens:      int = 0
    api_calls:         int = 0

    def add(self, prompt: int, completion: int) -> None:
        self.prompt_tokens     += prompt
        self.completion_tokens += completion
        self.total_tokens      += prompt + completion
        self.api_calls         += 1

    def __str__(self) -> str:
        return (f"calls={self.api_calls}  "
                f"prompt={self.prompt_tokens:,}  "
                f"completion={self.completion_tokens:,}  "
                f"total={self.total_tokens:,}")


# Auto-load .env from the repo root (if present).
# Before loading, clear all related env vars so that leftover shell exports
# don't bleed into a different backend (e.g. OPENAI_BASE_URL set in shell
# won't accidentally activate OpenAI mode when .env only sets ANTHROPIC_*).
_ENV_KEYS_TO_CLEAR = [
    "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_USER_AGENT",
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_REASONING_EFFORT",
    "OPENAI_USE_RESPONSES_API",
    "AGENT_MODEL", "AGENT_MAX_TOKENS", "AGENT_DIAG_MAX_TOKENS",
    "AGENT_COLD_MAX_TOKENS", "AGENT_EXP_MAX_TOKENS", "AGENT_REPORT_MAX_TOKENS",
]
try:
    from dotenv import load_dotenv as _load_dotenv
    _env_path = Path(os.getenv(
        "AGENT_ENV_FILE", Path(__file__).parent.parent / ".env"
    ))
    if _env_path.exists():
        for _k in _ENV_KEYS_TO_CLEAR:
            os.environ.pop(_k, None)
    _load_dotenv(_env_path, override=True)
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class EmptyLLMResponseError(RuntimeError):
    """An OpenAI-compatible endpoint returned no usable completion choice."""


def _with_retry(
    fn,
    max_retries: int = 10,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
):
    """Retry transient provider failures with bounded exponential backoff.

    ``max_retries`` counts retries after the initial request. The bounded delay
    gives rate-limited proxy endpoints time to recover without turning one
    failed request into an hours-long sleep.
    """
    delay = base_delay
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            status = getattr(e, "status_code", None)
            is_retryable = (
                type(e).__name__ in {
                    "RateLimitError", "APITimeoutError",
                    "APIConnectionError", "InternalServerError",
                    "EmptyLLMResponseError",
                }
                or status in _RETRYABLE_STATUS
            )
            if not is_retryable or attempt == max_retries:
                raise
            wait = min(delay * (2 ** attempt), max_delay)
            logger.warning(
                "API error (%s), retrying in %.1fs (attempt %d/%d)...",
                type(e).__name__, wait, attempt + 1, max_retries,
            )
            print(f"[llm_client] API error ({type(e).__name__}), retrying in {wait:.1f}s ({attempt+1}/{max_retries})...")
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Mode detection
# ---------------------------------------------------------------------------

def _anthropic_custom_mode() -> bool:
    return bool(os.getenv("ANTHROPIC_BASE_URL"))


def _openai_mode() -> bool:
    return bool(os.getenv("OPENAI_BASE_URL")) and not _anthropic_custom_mode()


def _responses_mode() -> bool:
    return _openai_mode() and os.getenv("OPENAI_USE_RESPONSES_API", "").strip() == "1"


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def make_client():
    """Return an initialised Anthropic or OpenAI client."""
    if _anthropic_custom_mode():
        import anthropic
        kwargs = dict(
            base_url=os.environ["ANTHROPIC_BASE_URL"],
            api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            timeout=120.0,
        )
        ua = os.getenv("ANTHROPIC_USER_AGENT")
        if ua:
            kwargs["default_headers"] = {"User-Agent": ua}
        return anthropic.Anthropic(**kwargs)
    if _openai_mode():
        import openai
        return openai.OpenAI(
            base_url=os.environ["OPENAI_BASE_URL"],
            api_key=os.getenv("OPENAI_API_KEY", ""),
            timeout=600.0,
        )
    import anthropic
    return anthropic.Anthropic()


def default_model() -> str:
    env = os.getenv("AGENT_MODEL")
    if env:
        return env
    if _anthropic_custom_mode():
        return "kimi-for-coding"
    return "gpt-4o" if _openai_mode() else "claude-sonnet-4-6"


def make_tool_schemas(tool_names: list[str]) -> list[dict]:
    """meta_reviewer uses pure JSON output — no tool-calling needed."""
    return []


def run_loop(
    client,
    model: str,
    system: str,
    tools: list[dict],
    messages: list[dict],
    on_tool_call: Callable[[str, dict], str],
    max_tokens: int = 0,
    usage: TokenUsage | None = None,
    conversation_log: list | None = None,
) -> str:
    if max_tokens <= 0:
        max_tokens = int(os.getenv("AGENT_MAX_TOKENS", "32768"))
    if _responses_mode():
        return _run_responses(client, model, system, tools, messages, on_tool_call,
                              max_tokens, usage, conversation_log)
    if _openai_mode():
        return _run_openai(client, model, system, tools, messages, on_tool_call,
                           max_tokens, usage, conversation_log)
    return _run_anthropic(client, model, system, tools, messages, on_tool_call,
                          max_tokens, usage, conversation_log)


def _annotate_tool_result(result_json: str, tool_name: str,
                           fail_counts: dict[str, int]) -> str:
    try:
        r = json.loads(result_json)
    except Exception:
        return result_json
    if r.get("success") is not False:
        return result_json
    count = fail_counts.get(tool_name, 0) + 1
    fail_counts[tool_name] = count
    if count <= 3:
        hint = (
            f"\n⚠️  {tool_name} failed (attempt {count}/3). "
            "Read the error above, identify the wrong parameter, fix it, and retry."
        )
    else:
        hint = (
            f"\n⛔  {tool_name} has failed {count} times. "
            "Stop retrying this approach. Diagnose the root cause and use a different strategy."
        )
    return result_json.rstrip() + hint


# ---------------------------------------------------------------------------
# Anthropic backend
# ---------------------------------------------------------------------------

def _run_anthropic(client, model, system, tools, messages, on_tool_call, max_tokens,
                   usage: TokenUsage | None = None,
                   conversation_log: list | None = None) -> str:
    fail_counts: dict[str, int] = {}
    known_tool_names = {
        (t.get("name") or t.get("function", {}).get("name"))
        for t in (tools or [])
    }
    known_tool_names.discard(None)
    consecutive_unknown_only = 0
    while True:
        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
        if tools:
            kwargs["tools"] = tools

        final_message: dict = {}
        _trailing_newlines = 0

        def _do_stream():
            nonlocal _trailing_newlines
            with client.messages.stream(**kwargs) as stream:
                for event in stream:
                    if type(event).__name__ != "RawContentBlockDeltaEvent":
                        continue
                    delta = event.delta
                    if getattr(delta, "type", "") != "text_delta":
                        continue
                    chunk = delta.text or ""
                    for ch in chunk:
                        if ch == "\n":
                            _trailing_newlines += 1
                            if _trailing_newlines <= 2:
                                print(ch, end="", flush=True)
                        else:
                            _trailing_newlines = 0
                            print(ch, end="", flush=True)
                final_message["msg"] = stream.get_final_message()

        _with_retry(_do_stream)
        print()

        final = final_message["msg"]
        stop_reason = final.stop_reason
        if usage:
            usage.add(getattr(final.usage, "input_tokens", 0),
                      getattr(final.usage, "output_tokens", 0))

        full_text = ""
        tool_calls: list[dict] = []
        for block in final.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                full_text += getattr(block, "text", "") or ""
            elif btype == "tool_use":
                tool_calls.append({"id": block.id, "name": block.name,
                                   "input": block.input or {}})

        content_blocks: list = []
        if full_text:
            content_blocks.append({"type": "text", "text": full_text})
        for tc in tool_calls:
            content_blocks.append({"type": "tool_use", "id": tc["id"],
                                    "name": tc["name"], "input": tc["input"]})
        messages.append({"role": "assistant", "content": content_blocks})

        unknown_calls = [tc for tc in tool_calls if tc["name"] not in known_tool_names]
        known_calls   = [tc for tc in tool_calls if tc["name"] in known_tool_names]

        if not known_calls and not unknown_calls:
            if stop_reason == "tool_use":
                logger.warning("stop_reason=tool_use but no tool blocks found — returning text")
            if conversation_log is not None:
                conversation_log.append({"role": "assistant", "content": full_text,
                                         "stop_reason": stop_reason})
            return full_text

        if not known_calls:
            for tc in unknown_calls:
                logger.warning("model called unoffered tool '%s' — refusing", tc["name"])
            if known_tool_names == set():
                if conversation_log is not None:
                    conversation_log.append({"role": "assistant", "content": full_text,
                                             "stop_reason": stop_reason})
                return full_text
            consecutive_unknown_only += 1
            if consecutive_unknown_only >= 3:
                logger.warning("3 consecutive unknown-only tool turns — stopping")
                if conversation_log is not None:
                    conversation_log.append({"role": "assistant", "content": full_text,
                                             "stop_reason": "unknown_tool_loop"})
                return full_text
        else:
            consecutive_unknown_only = 0

        results = []
        for tc in known_calls:
            if conversation_log is not None:
                conversation_log.append({"role": "assistant_tool_call",
                                          "name": tc["name"], "input": tc["input"]})
            result = on_tool_call(tc["name"], tc["input"])
            result = _annotate_tool_result(result, tc["name"], fail_counts)
            if conversation_log is not None:
                conversation_log.append({"role": "tool_result",
                                          "name": tc["name"], "content": result[:500]})
            results.append({
                "type": "tool_result",
                "tool_use_id": tc["id"],
                "content": result,
            })
        for tc in unknown_calls:
            results.append({
                "type": "tool_result",
                "tool_use_id": tc["id"],
                "content": json.dumps({
                    "success": False,
                    "error": f"Tool '{tc['name']}' is not available.",
                }),
            })
        messages.append({"role": "user", "content": results})


# ---------------------------------------------------------------------------
# OpenAI Responses API backend
# ---------------------------------------------------------------------------

def _run_responses(client, model, system, tools, messages, on_tool_call, max_tokens,
                   usage: TokenUsage | None = None,
                   conversation_log: list | None = None) -> str:
    resp_tools = []
    for t in tools:
        fn = t.get("function", t)
        resp_tools.append({
            "type":        "function",
            "name":        fn["name"],
            "description": fn.get("description", ""),
            "parameters":  fn.get("parameters", {}),
        })

    def _chat_to_input(msgs: list[dict]) -> list[dict]:
        items = []
        for m in msgs:
            role = m.get("role")
            if role in ("user", "assistant") and isinstance(m.get("content"), str):
                items.append({"type": "message", "role": role, "content": m["content"]})
            elif role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    items.append({
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    })
            elif role == "tool":
                items.append({
                    "type": "function_call_output",
                    "call_id": m["tool_call_id"],
                    "output": m["content"],
                })
        return items

    input_items = _chat_to_input(messages)
    all_input_items: list[dict] = list(input_items)
    fail_counts: dict[str, int] = {}
    max_iterations = 60

    for _iter in range(max_iterations):
        kwargs: dict = dict(
            model=model,
            instructions=system,
            input=all_input_items,
            max_output_tokens=max_tokens,
        )
        if resp_tools:
            kwargs["tools"] = resp_tools
        else:
            kwargs["tool_choice"] = "none"
        reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT")
        if reasoning_effort:
            kwargs["reasoning"] = {"effort": reasoning_effort}

        resp = _with_retry(lambda: client.responses.create(**kwargs))

        if usage and hasattr(resp, "usage") and resp.usage:
            u = resp.usage
            usage.add(getattr(u, "input_tokens", 0) or 0,
                      getattr(u, "output_tokens", 0) or 0)

        text_content = ""
        tool_calls = []
        for item in (resp.output or []):
            itype = getattr(item, "type", None)
            if itype == "message":
                for part in (getattr(item, "content", None) or []):
                    ptype = getattr(part, "type", None) or (part.get("type") if isinstance(part, dict) else None)
                    ptext = getattr(part, "text", None) or (part.get("text") if isinstance(part, dict) else None)
                    if ptype == "output_text" and ptext:
                        text_content += ptext
            elif itype == "function_call":
                tool_calls.append(item)

        if not tool_calls:
            if conversation_log is not None:
                conversation_log.append({"role": "assistant", "content": text_content})
            messages.append({"role": "assistant", "content": text_content})
            return text_content

        known_tool_names = {t.get("name") or t.get("function", {}).get("name") for t in tools}
        unknown = [tc for tc in tool_calls if tc.name not in known_tool_names]
        tool_calls = [tc for tc in tool_calls if tc.name in known_tool_names]

        for tc in tool_calls + unknown:
            all_input_items.append({
                "type": "function_call", "call_id": tc.call_id,
                "name": tc.name, "arguments": tc.arguments,
            })
        for tc in unknown:
            all_input_items.append({
                "type": "function_call_output", "call_id": tc.call_id,
                "output": json.dumps({"error": f"Tool '{tc.name}' is not available."}),
            })
        if not tool_calls:
            continue
        for tc in tool_calls:
            try:
                args = json.loads(tc.arguments)
            except json.JSONDecodeError:
                args = {}
            result = on_tool_call(tc.name, args)
            result = _annotate_tool_result(result, tc.name, fail_counts)
            all_input_items.append({
                "type": "function_call_output", "call_id": tc.call_id, "output": result,
            })

    return text_content


# ---------------------------------------------------------------------------
# OpenAI-compatible backend
# ---------------------------------------------------------------------------

def _run_openai(client, model, system, tools, messages, on_tool_call, max_tokens,
                usage: TokenUsage | None = None,
                conversation_log: list | None = None) -> str:
    oa_tools = [{"type": "function", "function": t} for t in tools]
    sys_msg = {"role": "system", "content": system}
    fail_counts: dict[str, int] = {}

    while True:
        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[sys_msg] + messages,
        )
        if oa_tools:
            kwargs["tools"] = oa_tools
            kwargs["tool_choice"] = "auto"
        reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT")
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

        def _create_completion():
            response = client.chat.completions.create(**kwargs)
            choices = getattr(response, "choices", None)
            if not choices:
                raise EmptyLLMResponseError(
                    "OpenAI-compatible endpoint returned no completion choices"
                )
            if getattr(choices[0], "message", None) is None:
                raise EmptyLLMResponseError(
                    "OpenAI-compatible endpoint returned a choice without a message"
                )
            return response

        resp = _with_retry(_create_completion)
        choice = resp.choices[0]
        msg = choice.message

        if usage and resp.usage:
            usage.add(resp.usage.prompt_tokens, resp.usage.completion_tokens)

        assistant_entry: dict = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        messages.append(assistant_entry)

        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                if conversation_log is not None:
                    conversation_log.append({"role": "assistant_tool_call",
                                              "name": tc.function.name, "input": args})
                result = on_tool_call(tc.function.name, args)
                result = _annotate_tool_result(result, tc.function.name, fail_counts)
                if conversation_log is not None:
                    conversation_log.append({"role": "tool_result",
                                              "name": tc.function.name, "content": result[:500]})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
            continue

        text = msg.content or ""
        if choice.finish_reason not in ("stop", None):
            logger.warning("finish_reason=%s — returning text as-is", choice.finish_reason)
        if conversation_log is not None:
            conversation_log.append({"role": "assistant", "content": text,
                                     "finish_reason": choice.finish_reason})
        return text
