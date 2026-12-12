import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from benchmark import RequestResult, VLLMStreamingClient, summarize_results
from collect_metrics import collect_metrics, parse_vllm_metrics
from scheduler.admission import WorkloadRequest
from workloads.synthetic import (
    SyntheticRequest,
    TokenPrompt,
    generate_synthetic_workload,
    load_workload,
    save_workload,
)


class WorkloadTests(unittest.TestCase):
    def test_seeded_generation_is_reproducible_and_prompt_tokens_are_frozen(self):
        kwargs = {
            "count": 8,
            "arrival_rate_rps": 2.5,
            "input_length": 16,
            "output_lengths": [128],
            "seed": 23,
        }
        first = generate_synthetic_workload(**kwargs)
        second = generate_synthetic_workload(**kwargs)
        self.assertEqual(first, second)
        self.assertTrue(all(len(item.prompt_token_ids) == 16 for item in first))
        self.assertEqual(
            [item.scheduled_arrival_s for item in first],
            sorted(item.scheduled_arrival_s for item in first),
        )

    def test_uniform_and_mixed_keep_arrivals_and_prompts_paired(self):
        base = {
            "count": 6,
            "arrival_rate_rps": 1.0,
            "input_length": 4,
            "output_lengths": [128],
            "seed": 11,
        }
        uniform = generate_synthetic_workload(**base)
        mixed = generate_synthetic_workload(
            **base, mixed_output_lengths=[32, 32, 32, 224, 224, 224]
        )
        self.assertEqual(
            [(x.prompt_token_ids, x.scheduled_arrival_s) for x in uniform],
            [(x.prompt_token_ids, x.scheduled_arrival_s) for x in mixed],
        )
        self.assertEqual(sorted(x.output_length for x in mixed), [32, 32, 32, 224, 224, 224])

    def test_jsonl_round_trip(self):
        workload = generate_synthetic_workload(
            count=2,
            arrival_rate_rps=1,
            input_length=3,
            output_lengths=[5],
            seed=101,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "workload.jsonl"
            save_workload(path, workload)
            self.assertEqual(load_workload(path), workload)


class MetricsParserTests(unittest.TestCase):
    def test_parses_and_sums_vllm_gauges(self):
        text = """
# HELP vllm:num_requests_running Number of running requests.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0"} 2
vllm:num_requests_running{engine="1"} 3
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0"} 0.42
vllm:kv_cache_usage_perc{engine="1"} 0.62
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0"} 7
"""
        parsed = parse_vllm_metrics(text)
        self.assertEqual(parsed["running_requests"], 5)
        self.assertEqual(parsed["kv_cache_usage"], 0.52)
        self.assertEqual(parsed["preemption_count"], 7)


class MetricsCollectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_writes_samples_and_handles_unavailable_server(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            with patch("collect_metrics.NVMLSampler.sample", return_value={"gpu3_utilization_pct": 0}):
                await collect_metrics(
                    "http://127.0.0.1:1/metrics",
                    path,
                    interval_s=0.01,
                    duration_s=0.02,
                    device_indices=[3],
                )
            contents = path.read_text(encoding="utf-8")
            self.assertIn("metrics_http_status", contents)
            self.assertIn("unavailable", contents)
            self.assertIn("gpu3_utilization_pct", contents)


class SummaryTests(unittest.TestCase):
    def test_summary_uses_only_valid_usage_and_does_not_invent_tpot(self):
        valid = RequestResult(
            request_id="ok",
            scheduled_arrival_s=0,
            first_token_s=0.2,
            last_token_s=0.4,
            completion_s=0.4,
            input_tokens=3,
            output_tokens=5,
            status="success",
        )
        invalid = RequestResult(request_id="bad", scheduled_arrival_s=0, status="failed")
        summary = summarize_results([valid, invalid], experiment_duration_s=2)
        self.assertEqual(summary["successful_requests"], 1)
        self.assertEqual(summary["output_tokens"], 5)
        self.assertEqual(summary["output_throughput_tokens_s"], 2.5)
        self.assertFalse(summary["tpot_available"])
        self.assertIsNone(summary["slo_attainment"])


class StreamingClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_arrival_records_scheduler_time_on_shared_clock(self):
        client = VLLMStreamingClient("http://127.0.0.1:8000", "test-model")
        request = WorkloadRequest("r0", 0.0, TokenPrompt((11, 12, 13)))

        client.record_arrival(request, 0.5)

        actual_arrival = client.records["r0"].actual_arrival_s
        self.assertEqual(actual_arrival, 0.5)

    async def test_sse_usage_and_token_timestamps(self):
        async def completions(request):
            body = await request.json()
            self.assertEqual(body["prompt"], [11, 12, 13])
            self.assertEqual(body["max_tokens"], 4)
            response = web.StreamResponse(
                status=200, headers={"Content-Type": "text/event-stream"}
            )
            await response.prepare(request)
            chunks = [
                {"choices": [{"text": "A"}]},
                {"choices": [{"text": "B"}]},
                {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
            ]
            for event in chunks:
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response

        app = web.Application()
        app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        client = VLLMStreamingClient(
            f"http://127.0.0.1:{port}", "test-model"
        )
        request = WorkloadRequest("r0", 0.0, TokenPrompt((11, 12, 13)))
        client.bind_output_lengths([SyntheticRequest("r0", (11, 12, 13), 3, 4, 0.0)])
        client.clock_zero = asyncio.get_running_loop().time()
        client.record_arrival(request, 0.0)
        try:
            async with client:
                result = await client.submit(request)
            self.assertEqual(result.status, "success")
            self.assertEqual(result.input_tokens, 3)
            self.assertEqual(result.output_tokens, 2)
            self.assertEqual(result.token_count_source, "server_usage")
            self.assertIsNotNone(result.first_token_s)
            self.assertIsNotNone(result.last_token_s)
            self.assertGreaterEqual(result.last_token_s, result.first_token_s)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
