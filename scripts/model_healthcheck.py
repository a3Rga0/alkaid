"""Model provider healthcheck.

Three probe paths per candidate:
  1. plain      - single non-streaming reply
  2. streaming  - token stream (+ usage if the endpoint supports stream_options)
  3. tool_call  - forced invocation of a probe tool, validating the
                  AIMessage.tool_calls structure (name/args/id)

Only candidates whose API key is present in the environment are probed;
if none is, a candidate whose base URL matches the configured ALKAI_BASE_URL
falls back to the ALKAI_API_KEY / ALKAI_MODEL from settings (.env).
The scorecard reports: tool_calls structure / streaming / usage_metadata /
median latency over 3 short calls. Exit code 0 iff at least one candidate
passes all three paths.

Usage:  uv run python scripts/model_healthcheck.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from alkaid.config import Settings, chat_model_kwargs  # noqa: E402

PROBE_SYSTEM = "You are a connectivity probe for the Alkaid project. Follow the instructions exactly."


@tool
def echo_probe(text: str) -> str:
    """Echo the given text back. Exists only to probe tool-calling support."""
    return f"echo: {text}"


CANDIDATES: dict[str, dict] = {
    "glm": {
        "key_env": "ZHIPUAI_API_KEY",
        "model_env": "GLM_MODEL",
        "defaults": {
            "base_url": "https://open.bigmodel.cn/api/paas/v4",
            "model": "glm-5.3-flash",
            # Disable deep-thinking for cheap, fast probes.
            "extra_body": {"thinking": {"type": "disabled"}},
        },
    },
    "minimax": {
        "key_env": "MINIMAX_API_KEY",
        "model_env": "MINIMAX_MODEL",  # no default model id: the env var is required
        "defaults": {
            "base_url": "https://api.minimaxi.com/v1",
            "model": "",
            "extra_body": {},
        },
    },
}

BuildFn = Callable[..., ChatOpenAI]


def _same_endpoint(a: str, b: str) -> bool:
    """Compare base URLs ignoring a trailing slash."""
    return a.rstrip("/") == b.rstrip("/")


def _build(over: dict, stream_usage: bool | None = None) -> ChatOpenAI:
    kwargs: dict = chat_model_kwargs(Settings())
    kwargs["model"] = over.get("model") or kwargs["model"]
    kwargs["api_key"] = over.get("api_key") or kwargs["api_key"]
    kwargs["base_url"] = over.get("base_url") or kwargs["base_url"]
    # extra_body is provider-specific: the candidate's spec wins, and an empty
    # spec means none at all (never inherit settings for a different provider).
    if over.get("extra_body"):
        kwargs["extra_body"] = over["extra_body"]
    else:
        kwargs.pop("extra_body", None)
    kwargs["timeout"] = 60
    kwargs["max_retries"] = 1
    if stream_usage is not None:
        kwargs["stream_usage"] = stream_usage
    return ChatOpenAI(**kwargs)


def check_plain(build: BuildFn) -> dict:
    t0 = time.perf_counter()
    try:
        resp = build().invoke(
            [SystemMessage(content=PROBE_SYSTEM), HumanMessage(content="Reply with exactly: OK")]
        )
    except Exception as e:  # noqa: BLE001 - diagnostics script, report everything
        return {"pass": False, "reason": f"{type(e).__name__}: {e}"}
    dt = round(time.perf_counter() - t0, 3)
    ok = isinstance(resp, AIMessage) and bool(str(resp.content).strip())
    return {
        "pass": bool(ok),
        "latency_s": dt,
        "content_preview": str(resp.content)[:80],
        "usage": bool(resp.usage_metadata),
    }


def check_streaming(build: BuildFn) -> dict:
    prompt = [HumanMessage(content="Count slowly from 1 to 5, one number per line.")]
    try:
        parts: list = []
        text: list[str] = []
        for chunk in build(stream_usage=True).stream(prompt):
            parts.append(chunk)
            if isinstance(chunk.content, str):
                text.append(chunk.content)
        usage = bool(getattr(parts[-1], "usage_metadata", None)) if parts else False
        return {
            "pass": bool(parts) and bool("".join(text).strip()),
            "chunks": len(parts),
            "text_preview": "".join(text)[:60],
            "usage": usage,
            "note": "" if usage else "usage absent in stream (endpoint may not support stream_options)",
        }
    except Exception as e:  # noqa: BLE001
        # Retry without stream_usage - some compatible servers reject stream_options.
        try:
            text = []
            for chunk in build().stream(prompt):
                if isinstance(chunk.content, str):
                    text.append(chunk.content)
            return {
                "pass": bool("".join(text).strip()),
                "chunks": -1,
                "usage": False,
                "note": f"stream_usage attempt failed ({type(e).__name__}); retried plain stream",
            }
        except Exception as e2:  # noqa: BLE001
            return {"pass": False, "reason": f"{type(e2).__name__}: {e2}"}


_TRANSIENT_ERROR_NAMES = {
    "TimeoutError",
    "APITimeoutError",
    "APIConnectionError",
    "RateLimitError",
    "ConnectTimeout",
    "ReadTimeout",
}


def _is_transient(e: BaseException) -> bool:
    """Network trouble is unrelated to tool_choice support (see check_tool_call)."""
    return type(e).__name__ in _TRANSIENT_ERROR_NAMES or isinstance(e, (TimeoutError, ConnectionError))


def check_tool_call(build: BuildFn) -> dict:
    prompt = [
        SystemMessage(content=PROBE_SYSTEM),
        HumanMessage(content="Call the echo_probe tool with text='ping-42'. Do not reply in plain text."),
    ]
    resp = None
    enforcement = None
    last_err = None
    # Escalating fallbacks: strictest enforcement first, relax until the endpoint accepts it.
    for tc in ({"type": "function", "name": "echo_probe"}, "required", "auto"):
        try:
            bound = build().bind_tools([echo_probe], tool_choice=tc)
            resp = bound.invoke(prompt)
            enforcement = tc if isinstance(tc, str) else "function:name"
            break
        except Exception as e:  # noqa: BLE001
            if _is_transient(e):
                # A network failure says nothing about tool_choice support:
                # report it instead of silently relaxing enforcement.
                return {
                    "pass": False,
                    "reason": f"transient {type(e).__name__}: {e} (no tool_choice conclusion)",
                }
            last_err = f"{type(e).__name__}: {e}"
            continue
    if resp is None:
        return {"pass": False, "reason": f"all tool_choice attempts failed; last: {last_err}"}
    calls = list(resp.tool_calls or [])
    structure_ok = bool(calls) and all(
        c.get("name") and c.get("id") and isinstance(c.get("args"), dict) for c in calls
    )
    hit = any(
        c.get("name") == "echo_probe" and "ping-42" in str(c.get("args", {}).get("text", ""))
        for c in calls
    )
    return {
        "pass": structure_ok,
        "called_echo_probe": hit,
        "enforcement": enforcement,
        "tool_calls": [
            {"name": c.get("name"), "args": c.get("args"), "id": c.get("id")} for c in calls
        ],
        "usage_metadata": bool(resp.usage_metadata),
    }


def probe_candidate(name: str, spec: dict) -> dict:
    s = Settings()
    key = os.environ.get(spec["key_env"], "")
    model = os.environ.get(spec["model_env"], "") or spec["defaults"].get("model", "")
    # A .env file feeds the Settings fields, never os.environ, so fall back to
    # the configured key/model when this candidate targets the same endpoint.
    if (
        not key
        and s.api_key.get_secret_value()
        and _same_endpoint(s.base_url, spec["defaults"]["base_url"])
    ):
        key = s.api_key.get_secret_value()
        model = model or s.model
    if not key:
        return {"skipped": f"no {spec['key_env']} in environment and no matching ALKAI_API_KEY"}
    if not model:
        return {"skipped": f"model id unknown - set {spec['model_env']} to enable this candidate"}
    over = {**spec["defaults"], "api_key": key, "model": model}
    print(f"\n=== candidate: {name} (model={model}) ===", flush=True)
    result: dict = {
        "plain": check_plain(lambda: _build(over)),
        "streaming": check_streaming(lambda **kw: _build(over, **kw)),
        "tool_call": check_tool_call(lambda: _build(over)),
    }
    latencies = []
    for _ in range(3):
        t0 = time.perf_counter()
        try:
            _build(over).invoke([HumanMessage(content="Reply with exactly: OK")])
            latencies.append(time.perf_counter() - t0)
        except Exception:  # noqa: BLE001
            continue
    result["latency_median_s"] = round(statistics.median(latencies), 3) if latencies else None
    return result


def main() -> int:
    # Windows: redirected stdout can default to the locale codec (e.g. gbk),
    # which cannot encode arbitrary model output; force UTF-8 with replacement
    # so printing the scorecard never crashes after the probes have run.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    results = {name: probe_candidate(name, spec) for name, spec in CANDIDATES.items()}

    print("\n===== scorecard =====")
    print(f"{'candidate':<10} {'plain':<6} {'stream':<7} {'usage':<6} {'tools':<6} {'latency_s':<10} notes")
    best: tuple[str, float] | None = None
    for name, r in results.items():
        if "skipped" in r:
            print(f"{name:<10} {'-':<6} {'-':<7} {'-':<6} {'-':<6} {'-':<10} SKIPPED: {r['skipped']}")
            continue
        ok_all = r["plain"]["pass"] and r["streaming"]["pass"] and r["tool_call"]["pass"]
        usage = r["plain"].get("usage") or r["streaming"].get("usage")
        lat = r["latency_median_s"]
        print(
            f"{name:<10} {str(r['plain']['pass']):<6} {str(r['streaming']['pass']):<7} "
            f"{str(bool(usage)):<6} {str(r['tool_call']['pass']):<6} {str(lat):<10} "
            f"{'ALL PASS' if ok_all else 'see json below'}"
        )
        if ok_all and (best is None or (lat or 99) < best[1]):
            best = (name, lat or 99.0)

    print("\n===== full details (json) =====")
    print(json.dumps(results, ensure_ascii=False, indent=2, default=str))

    if best:
        print(f"\nrecommendation: default candidate = '{best[0]}'")
        return 0
    print("\nrecommendation: NO fully-passing candidate - inspect errors above")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
