"""Summarize paired uniform/mixed output-length pilot runs."""

from __future__ import annotations

import argparse
import csv
import json
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any


def metric_max(path: Path, name: str) -> float | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        values = [float(v) for row in rows for k, v in row.items() if v and fnmatchcase(k, name)]
    return max(values) if values else None


def summarize(root: Path) -> list[dict[str, Any]]:
    rows = []
    for workload in ("uniform", "mixed"):
        for policy in ("continuous", "batch_gated"):
            stem = f"{workload}_{policy}"
            summary_path = root / f"{stem}.summary.json"
            if not summary_path.exists():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "workload": workload,
                    "policy": policy,
                    "planned_requests": summary["planned_requests"],
                    "successful_requests": summary["successful_requests"],
                    "failed_requests": summary["failed_requests"],
                    "output_tokens": summary["output_tokens"],
                    "output_throughput_tokens_s": summary[
                        "output_throughput_tokens_s"
                    ],
                    "ttft_p50_s": summary["ttft_p50_s"],
                    "ttft_p95_s": summary["ttft_p95_s"],
                    "e2e_p50_s": summary["e2e_p50_s"],
                    "e2e_p95_s": summary["e2e_p95_s"],
                    "slo_attainment": summary["slo_attainment"],
                    "vllm_running_max": metric_max(
                        root / f"{stem}.metrics.csv", "running_requests"
                    ),
                    "vllm_waiting_max": metric_max(
                        root / f"{stem}.metrics.csv", "waiting_requests"
                    ),
                    "preemption_count_max": metric_max(
                        root / f"{stem}.metrics.csv", "preemption_count"
                    ),
                    "gpu_utilization_max_pct": metric_max(
                        root / f"{stem}.metrics.csv", "gpu[0-9]*_utilization_pct"
                    ),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.root)
    if len(rows) != 4:
        parser.error(f"expected 4 complete pilot summaries under {args.root}; found {len(rows)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} paired policy summaries to {args.output}")


if __name__ == "__main__":
    main()
