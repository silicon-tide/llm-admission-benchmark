"""Sample vLLM Prometheus metrics and NVML device telemetry."""

from __future__ import annotations

import argparse
import asyncio
import csv
import time
from pathlib import Path
from typing import Any

import aiohttp
from prometheus_client.parser import text_string_to_metric_families

VLLM_METRIC_NAMES = {
    "vllm:num_requests_running": "running_requests",
    "vllm:num_requests_waiting": "waiting_requests",
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:num_preemptions_total": "preemption_count",
}


def parse_vllm_metrics(text: str) -> dict[str, float]:
    samples: dict[str, list[float]] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name in VLLM_METRIC_NAMES:
                key = VLLM_METRIC_NAMES[sample.name]
                samples.setdefault(key, []).append(float(sample.value))
    return {
        key: (sum(values) / len(values) if key == "kv_cache_usage" else sum(values))
        for key, values in samples.items()
    }


class NVMLSampler:
    def __init__(self, device_indices: list[int] | None = None) -> None:
        self.nvml: Any = None
        self.handles: list[tuple[int, Any]] = []
        self.device_indices: list[int] = []
        try:
            import pynvml
        except ImportError:
            return
        self.nvml = pynvml
        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            selected = device_indices if device_indices is not None else list(range(count))
            self.handles = [
                (index, pynvml.nvmlDeviceGetHandleByIndex(index)) for index in selected
            ]
            self.device_indices = list(selected)
        except pynvml.NVMLError:
            self.close()

    def sample(self) -> dict[str, float]:
        values: dict[str, float] = {}
        if self.nvml is None:
            return values
        for index, handle in self.handles:
            prefix = f"gpu{index}_"
            try:
                values[prefix + "utilization_pct"] = float(
                    self.nvml.nvmlDeviceGetUtilizationRates(handle).gpu
                )
                memory = self.nvml.nvmlDeviceGetMemoryInfo(handle)
                values[prefix + "memory_used_bytes"] = float(memory.used)
                values[prefix + "memory_total_bytes"] = float(memory.total)
                try:
                    values[prefix + "power_w"] = (
                        self.nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    )
                except self.nvml.NVMLError:
                    pass
            except self.nvml.NVMLError:
                continue
        return values

    def close(self) -> None:
        if self.nvml is not None:
            try:
                self.nvml.nvmlShutdown()
            except self.nvml.NVMLError:
                pass
            self.nvml = None
            self.handles = []
            self.device_indices = []


async def collect_metrics(
    metrics_url: str,
    output_csv: str | Path,
    *,
    interval_s: float = 0.5,
    duration_s: float | None = None,
    device_indices: list[int] | None = None,
) -> None:
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sampler = NVMLSampler(device_indices)
    started = time.monotonic()
    next_sample = started
    selected_devices = device_indices if device_indices is not None else sampler.device_indices
    fields = ["timestamp_unix", "elapsed_s", "metrics_http_status"]
    fields.extend(VLLM_METRIC_NAMES.values())
    for index in selected_devices:
        prefix = f"gpu{index}_"
        fields.extend(
            [
                prefix + "utilization_pct",
                prefix + "memory_used_bytes",
                prefix + "memory_total_bytes",
                prefix + "power_w",
            ]
        )
    timeout = aiohttp.ClientTimeout(total=5)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            with destination.open("w", newline="", encoding="utf-8") as output:  # noqa: ASYNC230
                writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                while True:
                    now = time.monotonic()
                    row: dict[str, float | int | str] = {
                        "timestamp_unix": time.time(),
                        "elapsed_s": now - started,
                    }
                    try:
                        async with session.get(metrics_url) as response:
                            row["metrics_http_status"] = response.status
                            if response.status == 200:
                                row.update(parse_vllm_metrics(await response.text()))
                    except (aiohttp.ClientError, TimeoutError):
                        row["metrics_http_status"] = "unavailable"
                    row.update(sampler.sample())
                    writer.writerow(row)
                    output.flush()
                    if duration_s is not None and time.monotonic() - started >= duration_s:
                        break
                    next_sample += interval_s
                    await asyncio.sleep(max(0.0, next_sample - time.monotonic()))
    finally:
        sampler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--devices", type=int, nargs="*")
    args = parser.parse_args()
    asyncio.run(
        collect_metrics(
            args.metrics_url,
            args.output,
            interval_s=args.interval,
            duration_s=args.duration,
            device_indices=args.devices,
        )
    )


if __name__ == "__main__":
    main()
