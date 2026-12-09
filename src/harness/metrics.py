"""Serving-layer measurement: token counts and latency read from the model server's
own HTTP responses through httpx event hooks, identical across both frameworks.

    meter = ServingMeter(role="agent", model="qwen3.5-35b-a3b")
    http_client = meter.make_async_client()   # pass to AsyncOpenAI / ChatOpenAI

The hooks parse non-streaming JSON, so agents run with stream=False.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, asdict, field

import httpx


@dataclass
class CallRecord:
    role: str                 # the role that made the call (agent, supervisor, lookup, ...)
    model: str
    prompt_tokens: int
    cached_tokens: int        # prompt tokens served from prefix cache (subset of prompt_tokens)
    completion_tokens: int
    latency_s: float          # wall-clock request latency, measured client-side
    ts: float


@dataclass
class ServingMeter:
    """Collects one CallRecord per chat-completions request, thread-safe."""

    role: str
    model: str
    records: list[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- hook plumbing ------------------------------------------------------

    def _on_request(self, request: httpx.Request) -> None:
        request.extensions["_t0"] = time.perf_counter()

    async def _on_request_async(self, request: httpx.Request) -> None:
        self._on_request(request)

    def _record(self, request: httpx.Request, body: bytes,
                status: int = 200) -> None:
        if "/chat/completions" not in str(request.url):
            return
        # Only successful completions count: a 429 or 5xx carries no usage
        # block and would add a zero-token call to n_llm_calls.
        if not 200 <= status < 300:
            return
        t0 = request.extensions.get("_t0")
        latency = time.perf_counter() - t0 if t0 is not None else float("nan")
        try:
            usage = json.loads(body).get("usage") or {}
        except Exception:
            usage = {}
        details = usage.get("prompt_tokens_details") or {}
        rec = CallRecord(
            role=self.role,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            cached_tokens=int(details.get("cached_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=latency,
            ts=time.time(),
        )
        with self._lock:
            self.records.append(rec)

    def _on_response_sync(self, response: httpx.Response) -> None:
        response.read()
        self._record(response.request, response.content, response.status_code)

    async def _on_response_async(self, response: httpx.Response) -> None:
        await response.aread()
        self._record(response.request, response.content, response.status_code)

    def make_sync_client(self) -> httpx.Client:
        return httpx.Client(
            event_hooks={
                "request": [self._on_request],
                "response": [self._on_response_sync],
            },
            timeout=120.0,
        )

    def make_async_client(self) -> httpx.AsyncClient:
        """An httpx client whose hooks record every chat-completions response;
        pass it to the framework's OpenAI client."""
        return httpx.AsyncClient(
            event_hooks={
                "request": [self._on_request_async],
                "response": [self._on_response_async],
            },
            timeout=120.0,
        )

    # -- reporting ----------------------------------------------------------

    def drain(self) -> list[dict]:
        """Return and clear all records (call once per episode)."""
        with self._lock:
            out = [asdict(r) for r in self.records]
            self.records = []
        return out


def summarize_calls(calls: list[dict], pricing: dict[str, dict[str, float]]) -> dict:
    """Aggregate an episode's calls into totals. Cost uses the pricing table
    (USD per 1M tokens); unknown models get cost 0 and are flagged.
    If a model's pricing entry has a "cached_input" price, cached prompt
    tokens are billed at that rate instead of the full input rate."""
    total_in = sum(c["prompt_tokens"] for c in calls)
    total_cached = sum(c.get("cached_tokens", 0) for c in calls)
    total_out = sum(c["completion_tokens"] for c in calls)
    latency = sum(c["latency_s"] for c in calls)
    cost = 0.0
    unpriced: set[str] = set()
    for c in calls:
        p = pricing.get(c["model"])
        if p is None:
            unpriced.add(c["model"])
            continue
        cached = c.get("cached_tokens", 0)
        uncached = c["prompt_tokens"] - cached
        cost += uncached * p["input"] / 1e6
        cost += cached * p.get("cached_input", p["input"]) / 1e6
        cost += c["completion_tokens"] * p["output"] / 1e6
    return {
        "n_llm_calls": len(calls),
        "prompt_tokens": total_in,
        "cached_tokens": total_cached,
        "completion_tokens": total_out,
        "sum_llm_latency_s": round(latency, 3),
        "cost_usd": round(cost, 6),
        "unpriced_models": sorted(unpriced),
    }
