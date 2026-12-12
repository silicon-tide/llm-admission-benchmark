"""Streaming benchmark client for vLLM's OpenAI-compatible completions API."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import aiohttp

from scheduler.admission import WorkloadRequest, run_batch_gated, run_continuous
from workloads.synthetic import SyntheticRequest, TokenPrompt


@dataclass
class RequestResult:
    request_id: str
    scheduled_arrival_s: float
    actual_arrival_s: float | None = None
    dispatch_s: float | None = None
    first_token_s: float | None = None
    last_token_s: float | None = None
    text_chunk_count: int = 0
    completion_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    status: str = "pending"
    error: str | None = None
    token_count_source: str | None = None
    timing_resolution: str = "client_sse_chunk_observation"

    @property
    def ttft_s(self) -> float | None:
        if self.first_token_s is None:
            return None
        return self.first_token_s - self.scheduled_arrival_s

    @property
    def queue_wait_s(self) -> float | None:
        if self.dispatch_s is None or self.actual_arrival_s is None:
            return None
        return self.dispatch_s - self.actual_arrival_s

    @property
    def actual_arrival_delay_s(self) -> float | None:
        if self.actual_arrival_s is None:
            return None
        return self.actual_arrival_s - self.scheduled_arrival_s

    @property
    def scheduled_to_dispatch_s(self) -> float | None:
        if self.dispatch_s is None:
            return None
        return self.dispatch_s - self.scheduled_arrival_s

    @property
    def tpot_s(self) -> float | None:
        return None

    @property
    def observed_chunk_interval_s(self) -> float | None:
        if self.text_chunk_count <= 1 or self.first_token_s is None or self.last_token_s is None:
            return None
        return (self.last_token_s - self.first_token_s) / (self.text_chunk_count - 1)

    @property
    def e2e_s(self) -> float | None:
        if self.last_token_s is None:
            return None
        return self.last_token_s - self.scheduled_arrival_s


class VLLMStreamingClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        temperature: float = 0.0,
        timeout_s: float = 3600,
        max_connections: int = 64,
    ) -> None:
        self.url = base_url.rstrip("/") + "/v1/completions"
        self.model = model
        self.temperature = temperature
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)
        self.connector = aiohttp.TCPConnector(limit=max_connections)
        self.session: aiohttp.ClientSession | None = None
        self.clock_zero = 0.0
        self.records: dict[str, RequestResult] = {}

    async def __aenter__(self) -> Self:
        self.session = aiohttp.ClientSession(timeout=self.timeout, connector=self.connector)
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        if self.session is not None:
            await self.session.close()
        self.session = None

    def record_arrival(
        self, request: WorkloadRequest[TokenPrompt], scheduler_elapsed_s: float
    ) -> None:
        actual_s = scheduler_elapsed_s
        self.records[request.request_id] = RequestResult(
            request_id=request.request_id,
            scheduled_arrival_s=request.scheduled_arrival_s,
            actual_arrival_s=actual_s,
            input_tokens=len(request.payload.token_ids),
        )

    def record_completion(
        self, request: WorkloadRequest[TokenPrompt], result: RequestResult
    ) -> None:
        self.records[request.request_id] = result

    async def submit(self, request: WorkloadRequest[TokenPrompt]) -> RequestResult:
        if self.session is None:
            raise RuntimeError("client must be used as an async context manager")
        loop = asyncio.get_running_loop()
        record = self.records.setdefault(
            request.request_id,
            RequestResult(
                request_id=request.request_id,
                scheduled_arrival_s=request.scheduled_arrival_s,
                input_tokens=len(request.payload.token_ids),
            ),
        )
        record.dispatch_s = loop.time() - self.clock_zero
        body = {
            "model": self.model,
            "prompt": list(request.payload.token_ids),
            "max_tokens": self._output_length(request.request_id),
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
        }
        try:
            async with self.session.post(self.url, json=body) as response:
                if response.status >= 400:
                    detail = (await response.text())[:1000]
                    raise RuntimeError(f"HTTP {response.status}: {detail}")
                async for line in response.content:
                    decoded = line.decode("utf-8").strip()
                    if not decoded or not decoded.startswith("data:"):
                        continue
                    data = decoded[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    now_s = loop.time() - self.clock_zero
                    choices = event.get("choices", [])
                    if choices and choices[0].get("text"):
                        if record.first_token_s is None:
                            record.first_token_s = now_s
                        record.last_token_s = now_s
                        record.text_chunk_count += 1
                    usage = event.get("usage")
                    if usage:
                        record.input_tokens = usage.get("prompt_tokens", record.input_tokens)
                        record.output_tokens = usage.get("completion_tokens")
                        record.token_count_source = "server_usage"

            record.completion_s = loop.time() - self.clock_zero
            if record.output_tokens is None:
                record.token_count_source = "missing_server_usage"
                record.status = "invalid_missing_usage"
                record.error = "stream ended without server-reported completion token usage"
            else:
                record.status = "success"
            return record
        except asyncio.CancelledError:
            record.status = "cancelled"
            raise
        except (TimeoutError, aiohttp.ClientError, RuntimeError, ValueError) as exc:
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
            record.completion_s = loop.time() - self.clock_zero
            return record

    def _output_length(self, request_id: str) -> int:
        return self.output_lengths[request_id]

    def bind_output_lengths(self, requests: list[SyntheticRequest]) -> None:
        self.output_lengths = {request.request_id: request.output_length for request in requests}


async def run_workload(
    requests: list[SyntheticRequest],
    *,
    policy: str,
    base_url: str,
    model: str,
    temperature: float = 0.0,
    batch_size: int = 8,
) -> list[RequestResult]:
    if policy not in {"batch_gated", "continuous"}:
        raise ValueError("policy must be 'batch_gated' or 'continuous'")
    workload = [request.as_workload_request() for request in requests]
    async with VLLMStreamingClient(base_url, model, temperature=temperature) as client:
        client.clock_zero = asyncio.get_running_loop().time()
        client.bind_output_lengths(requests)
        kwargs = {
            "on_arrival": client.record_arrival,
            "on_result": client.record_completion,
            "clock_zero_s": client.clock_zero,
        }
        if policy == "batch_gated":
            await run_batch_gated(workload, client.submit, batch_size=batch_size, **kwargs)
        else:
            await run_continuous(workload, client.submit, **kwargs)
        return [client.records[request.request_id] for request in requests]


def save_results_jsonl(path: str, results: list[RequestResult]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        for result in results:
            record = asdict(result)
            record.update(
                {
                    "actual_arrival_delay_s": result.actual_arrival_delay_s,
                    "client_queue_wait_s": result.queue_wait_s,
                    "scheduled_to_dispatch_s": result.scheduled_to_dispatch_s,
                    "ttft_s": result.ttft_s,
                    "tpot_s": result.tpot_s,
                    "observed_chunk_interval_s": result.observed_chunk_interval_s,
                    "e2e_s": result.e2e_s,
                }
            )
            output.write(json.dumps(record, separators=(",", ":")) + "\n")


def summarize_results(results: list[RequestResult], *, experiment_duration_s: float) -> dict:
    if experiment_duration_s <= 0:
        raise ValueError("experiment_duration_s must be positive")
    successful = [result for result in results if result.status == "success"]

    def percentile(values: list[float], quantile: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
        return ordered[index]

    ttft = [result.ttft_s for result in successful if result.ttft_s is not None]
    e2e = [result.e2e_s for result in successful if result.e2e_s is not None]
    output_tokens = sum(result.output_tokens or 0 for result in successful)
    return {
        "planned_requests": len(results),
        "successful_requests": len(successful),
        "failed_requests": len(results) - len(successful),
        "output_tokens": output_tokens,
        "output_throughput_tokens_s": output_tokens / experiment_duration_s,
        "ttft_p50_s": statistics.median(ttft) if ttft else None,
        "ttft_p95_s": percentile(ttft, 0.95),
        "e2e_p50_s": statistics.median(e2e) if e2e else None,
        "e2e_p95_s": percentile(e2e, 0.95),
        "slo_attainment": None,
        "slo_note": "TPOT is not available from chunked text SSE; do not infer SLO attainment",
        "tpot_available": False,
        "tpot_note": "SSE text chunks are not guaranteed to correspond one-to-one with tokens",
    }


def main() -> None:
    from workloads.synthetic import load_workload

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--policy", choices=["batch_gated", "continuous"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", help="summary JSON path (default: OUTPUT.summary.json)")
    args = parser.parse_args()
    requests = load_workload(args.workload)
    wall_started = time.monotonic()
    results = asyncio.run(
        run_workload(
            requests,
            policy=args.policy,
            base_url=args.base_url,
            model=args.model,
            batch_size=args.batch_size,
        )
    )
    save_results_jsonl(args.output, results)
    summary_path = Path(args.summary or f"{args.output}.summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            summarize_results(
                results, experiment_duration_s=time.monotonic() - wall_started
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
