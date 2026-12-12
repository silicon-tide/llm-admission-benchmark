"""Run the paired 24-round output-length heterogeneity experiment."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from workloads.synthetic import generate_synthetic_workload, save_workload


def workload_pair(
    *, count: int, rate: float, input_length: int, seed: int, mixed_short_count: int
):
    common = {
        "count": count,
        "arrival_rate_rps": rate,
        "input_length": input_length,
        "output_lengths": [128],
        "seed": seed,
    }
    uniform = generate_synthetic_workload(**common)
    mixed = generate_synthetic_workload(
        **common,
        mixed_output_lengths=[32] * mixed_short_count
        + [224] * (count - mixed_short_count),
    )
    if [(r.prompt_token_ids, r.scheduled_arrival_s) for r in uniform] != [
        (r.prompt_token_ids, r.scheduled_arrival_s) for r in mixed
    ]:
        raise RuntimeError("uniform and mixed workload inputs/arrivals are not paired")
    if sum(r.output_length for r in uniform) != sum(r.output_length for r in mixed):
        raise RuntimeError("uniform and mixed output token budgets differ")
    return uniform, mixed


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        process.kill()
        await process.wait()


async def run_round(
    *,
    root: Path,
    workload_path: Path,
    rate_name: str,
    rate: float,
    seed: int,
    workload_name: str,
    policy: str,
    batch_size: int,
    base_url: str,
    model: str,
    device: int,
    resume: bool,
) -> None:
    run_dir = root / f"seed_{seed}" / rate_name / workload_name
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{policy}"
    result_path = run_dir / f"{stem}.jsonl"
    summary_path = run_dir / f"{stem}.summary.json"
    metrics_path = run_dir / f"{stem}.metrics.csv"
    benchmark_log = run_dir / f"{stem}.benchmark.log"
    collector_log = run_dir / f"{stem}.collector.log"

    if resume and result_path.exists() and summary_path.exists() and metrics_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            records = [
                json.loads(line)
                for line in result_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if (
                summary.get("planned_requests") == 240
                and summary.get("successful_requests") == 240
                and summary.get("failed_requests") == 0
                and len(records) == 240
                and all(record.get("status") == "success" for record in records)
                and all(record.get("output_tokens") is not None for record in records)
            ):
                print(f"SKIP complete seed={seed} rate={rate} workload={workload_name} policy={policy}", flush=True)
                return
        except (OSError, json.JSONDecodeError):
            pass

    metadata = {
        "seed": seed,
        "arrival_rate_rps": rate,
        "workload": workload_name,
        "policy": policy,
        "request_count": 240,
        "input_length": 512,
        "uniform_output_length": 128,
        "mixed_output_lengths": [32, 224],
        "batch_size": batch_size,
        "model": model,
        "base_url": base_url,
        "gpu_index": device,
        "started_unix": time.time(),
    }
    metadata_path = run_dir / f"{stem}.run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    with collector_log.open("w", encoding="utf-8") as collector_output:
        collector = await asyncio.create_subprocess_exec(
            *[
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
                str(metrics_path),
            ],
            stdout=collector_output,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
        try:
            with benchmark_log.open("w", encoding="utf-8") as benchmark_output:
                command = [
                    sys.executable,
                    "benchmark.py",
                    "--workload",
                    str(workload_path),
                    "--policy",
                    policy,
                    "--batch-size",
                    str(batch_size),
                    "--base-url",
                    base_url,
                    "--model",
                    model,
                    "--output",
                    str(result_path),
                    "--summary",
                    str(summary_path),
                ]
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=benchmark_output,
                    stderr=subprocess.STDOUT,
                )
                status = await process.wait()
                if status != 0:
                    raise RuntimeError(
                        f"benchmark failed with exit status {status}; see {benchmark_log}"
                    )
        finally:
            await stop_process(collector)
        collector_output.flush()

    metadata["finished_unix"] = time.time()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(
        "DONE "
        f"seed={seed} rate={rate} workload={workload_name} policy={policy} "
        f"success={summary['successful_requests']}/{summary['planned_requests']} "
        f"TTFTp95={summary['ttft_p95_s']} "
        f"tokens_per_s={summary['output_throughput_tokens_s']:.2f}",
        flush=True,
    )


async def run_matrix(args: argparse.Namespace) -> None:
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "matrix.json"
    manifest = {
        "experiment": "exp1_output_length_heterogeneity",
        "seeds": args.seeds,
        "arrival_rates_rps": {"high": args.high_rate, "low": args.low_rate},
        "request_count_per_run": args.count,
        "input_length": args.input_length,
        "uniform_output_length": 128,
        "mixed_output_lengths": {"short_count": args.mixed_short_count, "short": 32, "long": 224},
        "policies": ["continuous", "batch_gated"],
        "batch_size": args.batch_size,
        "model": args.model,
        "base_url": args.base_url,
        "gpu_index": args.device,
        "started_unix": time.time(),
        "pilot_calibration": {"candidate_high_rate_rps": args.high_rate, "low_rate_fraction": 0.3},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for seed in args.seeds:
        for rate_name, rate in (("high", args.high_rate), ("low", args.low_rate)):
            pair_dir = root / f"seed_{seed}" / rate_name
            pair_dir.mkdir(parents=True, exist_ok=True)
            uniform_path = pair_dir / "uniform.workload.jsonl"
            mixed_path = pair_dir / "mixed.workload.jsonl"
            uniform, mixed = workload_pair(
                count=args.count,
                rate=rate,
                input_length=args.input_length,
                seed=seed,
                mixed_short_count=args.mixed_short_count,
            )
            if not (args.resume and uniform_path.exists() and mixed_path.exists()):
                save_workload(uniform_path, uniform)
                save_workload(mixed_path, mixed)
            for workload_name, workload_path in (
                ("uniform", uniform_path),
                ("mixed", mixed_path),
            ):
                for policy in ("continuous", "batch_gated"):
                    await run_round(
                        root=root,
                        workload_path=workload_path,
                        rate_name=rate_name,
                        rate=rate,
                        seed=seed,
                        workload_name=workload_name,
                        policy=policy,
                        batch_size=args.batch_size,
                        base_url=args.base_url,
                        model=args.model,
                        device=args.device,
                        resume=args.resume,
                    )
    manifest["finished_unix"] = time.time()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("runs/exp1_formal"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--high-rate", type=float, default=1.25)
    parser.add_argument("--low-rate", type=float, default=0.375)
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--input-length", type=int, default=512)
    parser.add_argument("--mixed-short-count", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.count != 240 or args.input_length != 512 or args.mixed_short_count != 120:
        parser.error("the formal matrix requires 240 requests, 512 input tokens, and 120 short outputs")
    if args.low_rate <= 0 or args.high_rate <= args.low_rate:
        parser.error("arrival rates must satisfy 0 < low-rate < high-rate")
    try:
        asyncio.run(run_matrix(args))
    except KeyboardInterrupt:
        raise SystemExit("interrupted; completed rounds are preserved and can be resumed")


if __name__ == "__main__":
    main()
