"""Build a compact CSV from paired admission-policy calibration runs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def metric_max(rows: list[dict[str, str]], name: str) -> float | None:
    values = [float(v) for row in rows for k, v in row.items() if v and fnmatchcase(k, name)]
    return max(values) if values else None


def summarize_run(directory: Path, policy: str) -> dict[str, Any]:
    summary_path = directory / f"{policy}.summary.json"
    requests_path = directory / f"{policy}.jsonl"
    metrics_path = directory / f"{policy}.metrics.csv"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    requests = [
        json.loads(line)
        for line in requests_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if metrics_path.exists():
        with metrics_path.open(encoding="utf-8", newline="") as metrics_file:
            metric_rows = list(csv.DictReader(metrics_file))
    else:
        metric_rows = []
    halfway = len(requests) // 2
    delay_field = "ttft_s" if policy == "continuous" else "client_queue_wait_s"
    delays = [float(item[delay_field]) for item in requests if item[delay_field] is not None]
    queue_waits = [
        float(item["client_queue_wait_s"])
        for item in requests
        if item["client_queue_wait_s"] is not None
    ]
    return {
        "arrival_rate_rps": float(
            re.fullmatch(r"rate_([0-9]+(?:p[0-9]+)?)rps", directory.name)
            .group(1)
            .replace("p", ".")
        ),
        "policy": policy,
        "planned_requests": summary["planned_requests"],
        "successful_requests": summary["successful_requests"],
        "failed_requests": summary["failed_requests"],
        "output_tokens": summary["output_tokens"],
        "output_throughput_tokens_s": summary["output_throughput_tokens_s"],
        "ttft_p50_s": summary["ttft_p50_s"],
        "ttft_p95_s": summary["ttft_p95_s"],
        "e2e_p95_s": summary["e2e_p95_s"],
        "delay_first_half_p50_s": median(delays[:halfway]),
        "delay_second_half_p50_s": median(delays[halfway:]),
        "client_queue_wait_p50_s": median(queue_waits),
        "client_queue_wait_max_s": max(queue_waits, default=None),
        "vllm_running_max": metric_max(metric_rows, "running_requests"),
        "vllm_waiting_max": metric_max(metric_rows, "waiting_requests"),
        "preemption_count_max": metric_max(metric_rows, "preemption_count"),
        "gpu_utilization_max_pct": metric_max(metric_rows, "gpu[0-9]*_utilization_pct"),
        "metrics_samples": len(metric_rows),
    }


def summarize_calibration(root: Path) -> list[dict[str, Any]]:
    rows = []
    for directory in sorted(root.glob("rate_*rps")):
        for policy in ("continuous", "batch_gated"):
            if (directory / f"{policy}.summary.json").exists():
                rows.append(summarize_run(directory, policy))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/calibration"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize_calibration(args.root)
    if not rows:
        parser.error(f"no calibration summaries found under {args.root}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} policy summaries to {args.output}")


if __name__ == "__main__":
    main()
