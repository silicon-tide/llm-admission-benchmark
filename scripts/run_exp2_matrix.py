"""Run the paired 12-round ShareGPT workload experiment."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        process.kill()
        await process.wait()


def completed(result: Path, summary_path: Path, metrics: Path, expected: int) -> bool:
    if not all(path.exists() for path in (result, summary_path, metrics)):
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        records = [
            json.loads(line)
            for line in result.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError):
        return False
    return (
        summary.get("planned_requests") == expected
        and summary.get("successful_requests") == expected
        and summary.get("failed_requests") == 0
        and len(records) == expected
        and all(item.get("status") == "success" for item in records)
        and all(item.get("output_tokens") is not None for item in records)
    )


async def run_round(
    *,
    workload: Path,
    output_root: Path,
    label: str,
    seed: int,
    rate_name: str,
    rate: float,
    policy: str,
    count: int,
    batch_size: int,
    base_url: str,
    model: str,
    device: int,
    resume: bool,
) -> None:
    run_dir = (
        output_root / "pilot"
        if label == "pilot"
        else output_root / label / f"seed_{seed}" / rate_name
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_dir / f"{policy}.jsonl"
    summary = run_dir / f"{policy}.summary.json"
    metrics = run_dir / f"{policy}.metrics.csv"
    if resume and completed(result, summary, metrics, count):
        print(f"SKIP {label} seed={seed} rate={rate_name} policy={policy}", flush=True)
        return

    metadata_path = run_dir / f"{policy}.run.json"
    metadata = {
        "experiment": label,
        "seed": seed,
        "arrival_rate_name": rate_name,
        "arrival_rate_rps": rate,
        "policy": policy,
        "request_count": count,
        "batch_size": batch_size,
        "model": model,
        "gpu_index": device,
        "started_unix": time.time(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    collector_log = (run_dir / f"{policy}.collector.log").open("w", encoding="utf-8")
    benchmark_log = (run_dir / f"{policy}.benchmark.log").open("w", encoding="utf-8")
    collector = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "collect_metrics.py",
        "--metrics-url",
        base_url.rstrip("/") + "/metrics",
        "--devices",
        str(device),
        "--interval",
        "0.5",
        "--output",
        str(metrics),
        stdout=collector_log,
        stderr=subprocess.STDOUT,
    )
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "benchmark.py",
            "--workload",
            str(workload),
            "--policy",
            policy,
            "--batch-size",
            str(batch_size),
            "--base-url",
            base_url,
            "--model",
            model,
            "--output",
            str(result),
            "--summary",
            str(summary),
            stdout=benchmark_log,
            stderr=subprocess.STDOUT,
        )
        status = await process.wait()
        if status:
            raise RuntimeError(f"{label} {seed=} {rate_name=} {policy=} failed; see {benchmark_log.name}")
    finally:
        await stop_process(collector)
        collector_log.close()
        benchmark_log.close()
    metadata["finished_unix"] = time.time()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    data = json.loads(summary.read_text(encoding="utf-8"))
    print(
        f"DONE {label} seed={seed} rate={rate_name} policy={policy} "
        f"success={data['successful_requests']}/{data['planned_requests']} "
        f"TTFTp95={data['ttft_p95_s']} tok/s={data['output_throughput_tokens_s']:.2f}",
        flush=True,
    )


async def run(args: argparse.Namespace) -> None:
    workload_root = args.workload_root
    pilot_workload = workload_root / "pilot_workload.jsonl"
    jobs: list[tuple[str, int, str, float, Path, int]] = [
        ("pilot", 101, "high", args.high_rate, pilot_workload, 60)
    ]
    for seed in args.seeds:
        for rate_name, rate in (("high", args.high_rate), ("low", args.low_rate)):
            jobs.append(
                (
                    "formal",
                    seed,
                    rate_name,
                    rate,
                    workload_root / f"seed_{seed}" / rate_name / "workload.jsonl",
                    240,
                )
            )

    for label, seed, rate_name, rate, workload, count in jobs:
        if not workload.exists():
            raise FileNotFoundError(workload)
        for policy in ("continuous", "batch_gated"):
            if label == "pilot" and args.pilot_policy == "continuous" and policy != "continuous":
                continue
            await run_round(
                workload=workload,
                output_root=args.output_root,
                label=label,
                seed=seed,
                rate_name=rate_name,
                rate=rate,
                policy=policy,
                count=count,
                batch_size=args.batch_size,
                base_url=args.base_url,
                model=args.model,
                device=args.device,
                resume=args.resume,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-root", type=Path, default=Path("workloads/sharegpt"))
    parser.add_argument("--output-root", type=Path, default=Path("runs/exp2_sharegpt"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--high-rate", type=float, default=1.25)
    parser.add_argument("--low-rate", type=float, default=0.375)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--pilot-policy", choices=["both", "continuous"], default="both")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        raise SystemExit("interrupted; completed rounds are preserved and can be resumed")


if __name__ == "__main__":
    main()
