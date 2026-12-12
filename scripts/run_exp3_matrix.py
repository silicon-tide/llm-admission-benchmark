"""Validate and run the paired KV-cache capacity experiment."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from workloads.synthetic import generate_synthetic_workload, save_workload


def generate_tokenizer_workload(
    *,
    tokenizer_path: str,
    count: int,
    arrival_rate_rps: float,
    input_length: int,
    output_length: int,
    seed: int,
):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    special_ids = set(tokenizer.all_special_ids)
    vocab_ids = [
        token_id
        for token_id in range(len(tokenizer))
        if token_id not in special_ids and tokenizer.convert_ids_to_tokens(token_id)
    ]
    return generate_synthetic_workload(
        count=count,
        arrival_rate_rps=arrival_rate_rps,
        input_length=input_length,
        output_lengths=[output_length],
        seed=seed,
        vocab_size=len(vocab_ids),
        token_id_pool=vocab_ids,
    )


def parse_model_kv(path: Path) -> dict[str, int]:
    config = json.loads(path.read_text(encoding="utf-8"))
    layers = int(config["num_hidden_layers"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]))
    dtype = str(config.get("torch_dtype", "bfloat16"))
    if "16" in dtype or "bfloat16" in dtype:
        bytes_per_element = 2
    elif "32" in dtype:
        bytes_per_element = 4
    else:
        raise ValueError(f"unsupported KV cache dtype in model config: {dtype}")
    return {
        "num_hidden_layers": layers,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "bytes_per_element": bytes_per_element,
        "kv_bytes_per_token": 2 * layers * kv_heads * head_dim * bytes_per_element,
    }


def block_count_from_log(path: Path) -> int | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    patterns = (
        r"GPU KV cache size:\s*([0-9,]+)\s*tokens",
        r"# GPU blocks:\s*([0-9,]+)",
        r"GPU blocks:\s*([0-9,]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            amount = int(match.group(1).replace(",", ""))
            if "tokens" in pattern:
                return amount
            return amount
    return None


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=15)
    except TimeoutError:
        process.kill()
        await process.wait()


async def start_server(args: argparse.Namespace, label: str, cache_bytes: int) -> tuple[asyncio.subprocess.Process, Path]:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as session:
        try:
            async with session.get(f"http://127.0.0.1:{args.port}/health") as response:
                raise RuntimeError(
                    f"port {args.port} already serves HTTP {response.status}; "
                    "refusing to mistake an existing vLLM server for this run"
                )
        except (aiohttp.ClientError, TimeoutError):
            pass

    run_dir = args.output_root / "servers"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{label}.log"
    output = log_path.open("w", encoding="utf-8")
    command = [
        str(Path(sys.executable).with_name("vllm")),
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--no-enable-prefix-caching",
        "--generation-config",
        "vllm",
        "--kv-cache-memory-bytes",
        str(cache_bytes),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.device)
    process = await asyncio.create_subprocess_exec(
        *command, stdout=output, stderr=subprocess.STDOUT, env=env
    )
    deadline = time.monotonic() + args.server_timeout_s
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as session:
        while time.monotonic() < deadline:
            if process.returncode is not None:
                output.close()
                raise RuntimeError(f"vLLM {label} failed; see {log_path}")
            try:
                async with session.get(f"http://127.0.0.1:{args.port}/health") as response:
                    if response.status == 200:
                        output.flush()
                        output.close()
                        return process, log_path
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(5)
    await stop_process(process)
    output.close()
    raise TimeoutError(f"vLLM {label} did not become healthy; see {log_path}")


async def stop_server(process: asyncio.subprocess.Process, args: argparse.Namespace) -> None:
    await stop_process(process)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as session:
        for _ in range(30):
            try:
                async with session.get(f"http://127.0.0.1:{args.port}/health"):
                    pass
            except (aiohttp.ClientError, TimeoutError):
                break
            await asyncio.sleep(1)


async def run_workload(
    args: argparse.Namespace,
    *,
    workload_path: Path,
    output_dir: Path,
    policy: str,
    expected_count: int,
    label: str,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = output_dir / f"{label}.metrics.csv"
    collector_log_path = output_dir / f"{label}.collector.log"
    collector_log = collector_log_path.open("w", encoding="utf-8")
    collector = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "collect_metrics.py",
        "--metrics-url",
        f"http://127.0.0.1:{args.port}/metrics",
        "--devices",
        str(args.device),
        "--interval",
        "0.25",
        "--output",
        str(metrics),
        stdout=collector_log,
        stderr=subprocess.STDOUT,
    )
    result_path = output_dir / f"{label}.jsonl"
    summary_path = output_dir / f"{label}.summary.json"
    bench_log = (output_dir / f"{label}.benchmark.log").open("w", encoding="utf-8")
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "benchmark.py",
            "--workload",
            str(workload_path),
            "--policy",
            policy,
            "--batch-size",
            str(args.batch_size),
            "--base-url",
            f"http://127.0.0.1:{args.port}",
            "--model",
            args.model,
            "--output",
            str(result_path),
            "--summary",
            str(summary_path),
            stdout=bench_log,
            stderr=subprocess.STDOUT,
        )
        status = await process.wait()
        if status:
            raise RuntimeError(f"benchmark {label} failed; see {output_dir}")
    finally:
        await stop_process(collector)
        collector_log.close()
        bench_log.close()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["planned_requests"] != expected_count or summary["failed_requests"]:
        raise RuntimeError(f"incomplete requests in {label}: {summary}")
    print(
        f"DONE {label} success={summary['successful_requests']}/{expected_count} "
        f"TTFTp95={summary['ttft_p95_s']} tok/s={summary['output_throughput_tokens_s']:.2f}",
        flush=True,
    )
    return summary


async def run_capacity_probe(args: argparse.Namespace, kv: dict[str, int]) -> None:
    output_root = args.output_root / "capacity_probe"
    output_root.mkdir(parents=True, exist_ok=True)
    result_manifest = {"model_kv": kv, "block_size_tokens": args.block_size}
    for label, gib in (("low", args.low_gib), ("high", args.high_gib)):
        cache_bytes = int(gib * (1024**3))
        server, server_log = await start_server(args, f"probe_{label}", cache_bytes)
        try:
            log_text = server_log.read_text(encoding="utf-8", errors="replace")
            token_match = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", log_text)
            deadline = time.monotonic() + args.server_timeout_s
            while token_match is None and time.monotonic() < deadline:
                await asyncio.sleep(2)
                log_text = server_log.read_text(encoding="utf-8", errors="replace")
                token_match = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", log_text)
            if token_match is None:
                raise RuntimeError(f"KV cache token count absent from {server_log}")
            actual_tokens = int(token_match.group(1).replace(",", ""))
            result_manifest[label] = {
                "requested_kv_cache_bytes": cache_bytes,
                "reported_kv_cache_tokens": actual_tokens,
                "actual_capacity_gib_from_model_formula": actual_tokens * kv["kv_bytes_per_token"] / (1024**3),
                "log_path": str(server_log),
            }
            prompt_length = args.prompt_tokens
            output_length = args.output_tokens
            requests = generate_tokenizer_workload(
                tokenizer_path=args.model,
                count=8,
                arrival_rate_rps=1000,
                input_length=prompt_length,
                output_length=output_length,
                seed=101,
            )
            workload_path = output_root / f"{label}.workload.jsonl"
            save_workload(workload_path, requests)
            result_manifest[label]["probe_continuous"] = await run_workload(
                args,
                workload_path=workload_path,
                output_dir=output_root / label,
                policy="continuous",
                expected_count=8,
                label="continuous",
            )
        finally:
            await stop_server(server, args)
    (output_root / "capacity_probe.json").write_text(
        json.dumps(result_manifest, indent=2) + "\n", encoding="utf-8"
    )
    if result_manifest["high"]["reported_kv_cache_tokens"] <= result_manifest["low"]["reported_kv_cache_tokens"]:
        raise RuntimeError("KV cache capacity settings did not change reported token capacity")


async def calibrate_rate(args: argparse.Namespace, kv: dict[str, int]) -> float:
    cache_bytes = int(args.high_gib * (1024**3))
    server, server_log = await start_server(args, "calibration_high", cache_bytes)
    try:
        requests = generate_synthetic_workload(
            count=args.calibration_count,
            arrival_rate_rps=args.initial_rate,
            input_length=args.prompt_tokens,
            output_lengths=[args.output_tokens],
            seed=101,
        )
        path = args.output_root / "arrival_calibration" / "high_capacity_workload.jsonl"
        save_workload(path, requests)
        summary = await run_workload(
            args,
            workload_path=path,
            output_dir=args.output_root / "arrival_calibration",
            policy="continuous",
            expected_count=args.calibration_count,
            label="high_capacity_continuous",
        )
        rate = summary["output_throughput_tokens_s"] / args.output_tokens * 1.2
        data = {
            "workload_arrival_rate_rps": args.initial_rate,
            "completed_requests": summary["successful_requests"],
            "experiment_duration_s": args.calibration_count * args.output_tokens / summary["output_throughput_tokens_s"],
            "output_throughput_tokens_s": summary["output_throughput_tokens_s"],
            "candidate_exp3_arrival_rate_rps": rate,
            "method": "1.2 * observed completed requests per second under a saturated high-cache continuous run",
            "server_log": str(server_log),
            "model_kv": kv,
        }
        (args.output_root / "arrival_calibration.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        return rate
    finally:
        await stop_server(server, args)


async def run_formal(args: argparse.Namespace, kv: dict[str, int], rate: float) -> None:
    workload_dir = args.output_root / "workloads"
    workload_dir.mkdir(parents=True, exist_ok=True)
    summary_root = args.output_root / "formal"
    manifest = {
        "experiment": "exp3_kv_cache_capacity",
        "model": args.model,
        "model_kv": kv,
        "kv_cache_low_gib": args.low_gib,
        "kv_cache_high_gib": args.high_gib,
        "arrival_rate_rps": rate,
        "seeds": args.seeds,
        "request_count": args.count,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "max_num_seqs": args.max_num_seqs,
        "started_unix": time.time(),
    }
    (summary_root / "matrix.json").parent.mkdir(parents=True, exist_ok=True)
    (summary_root / "matrix.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for seed in args.seeds:
        path = workload_dir / f"seed_{seed}.jsonl"
        if not path.exists():
            save_workload(
                path,
                generate_tokenizer_workload(
                    tokenizer_path=args.model,
                    count=args.count,
                    arrival_rate_rps=rate,
                    input_length=args.prompt_tokens,
                    output_length=args.output_tokens,
                    seed=seed,
                ),
            )
    for label, gib in (("low", args.low_gib), ("high", args.high_gib)):
        server, server_log = await start_server(args, f"formal_{label}", int(gib * 1024**3))
        try:
            for seed in args.seeds:
                workload = workload_dir / f"seed_{seed}.jsonl"
                output_dir = summary_root / label / f"seed_{seed}"
                for policy in ("continuous", "batch_gated"):
                    if args.resume and (
                        output_dir / f"{policy}.summary.json"
                    ).exists():
                        try:
                            summary = json.loads((output_dir / f"{policy}.summary.json").read_text())
                            results = [
                                json.loads(line)
                                for line in (output_dir / f"{policy}.jsonl").read_text().splitlines()
                                if line
                            ]
                            if (
                                summary.get("planned_requests") == args.count
                                and summary.get("successful_requests") == args.count
                                and summary.get("failed_requests") == 0
                                and len(results) == args.count
                                and all(r.get("status") == "success" for r in results)
                                and all(r.get("output_tokens") is not None for r in results)
                                and (output_dir / f"{policy}.metrics.csv").is_file()
                            ):
                                print(f"SKIP {label} seed={seed} policy={policy}", flush=True)
                                continue
                        except (OSError, json.JSONDecodeError, KeyError):
                            pass
                    await run_workload(
                        args,
                        workload_path=workload,
                        output_dir=output_dir,
                        policy=policy,
                        expected_count=args.count,
                        label=policy,
                    )
        finally:
            await stop_server(server, args)
        manifest[f"{label}_server_log"] = str(server_log)
    manifest["finished_unix"] = time.time()
    (summary_root / "matrix.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


async def main_async(args: argparse.Namespace) -> None:
    kv = parse_model_kv(Path(args.model) / "config.json")
    if args.block_size != 16:
        raise ValueError("Qwen3 vLLM setup expects block size 16 for the recorded capacity formula")
    if args.mode in {"probe", "all"}:
        await run_capacity_probe(args, kv)
    rate = args.arrival_rate
    if rate is None and args.mode in {"calibrate", "all"}:
        rate = await calibrate_rate(args, kv)
    if args.mode in {"formal", "all"}:
        if rate is None:
            raise ValueError("formal mode requires --arrival-rate or a previous calibration rate")
        await run_formal(args, kv, rate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["probe", "calibrate", "formal", "all"], default="all")
    parser.add_argument("--output-root", type=Path, default=Path("runs/exp3_kv_cache"))
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-timeout-s", type=float, default=900)
    parser.add_argument("--low-gib", type=float, default=1.25)
    parser.add_argument("--high-gib", type=float, default=2.5)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--calibration-count", type=int, default=96)
    parser.add_argument("--initial-rate", type=float, default=100.0)
    parser.add_argument("--arrival-rate", type=float)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        raise SystemExit("interrupted; saved rounds remain on disk")


if __name__ == "__main__":
    main()
