"""Verify the formal replay pairs using only the Python standard library."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def check_run(directory, policy, expected):
    path = directory / f"{policy}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    summary = json.loads((directory / f"{policy}.summary.json").read_text())
    trace = {
        row["request_id"]: (row["scheduled_arrival_s"], row["input_tokens"], row["output_tokens"])
        for row in records
    }
    if len(records) != expected or len(trace) != expected:
        raise ValueError(f"Unexpected request count or duplicate ID in {path}")
    if any(row["status"] != "success" for row in records) or summary["failed_requests"] != 0:
        raise ValueError(f"Failed requests in {path}")
    if summary["successful_requests"] != expected or summary["planned_requests"] != expected:
        raise ValueError(f"Summary count disagrees with trace in {path}")
    if sum(row["output_tokens"] for row in records) != summary["output_tokens"]:
        raise ValueError(f"Output token count disagrees with summary in {path}")
    first_text = sorted(row["first_token_s"] - row["scheduled_arrival_s"] for row in records)
    p95 = first_text[math.ceil(0.95 * expected) - 1]
    if not math.isclose(p95, summary["ttft_p95_s"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Nearest-rank P95 disagrees with summary in {path}")
    return trace, p95


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the three formal matrices")
    root = parser.parse_args().results
    pairs = total = 0
    print("Workload      Level   Mean run P95 in seconds (batch-gated / continuous)")
    for name in ("uniform", "mixed", "ShareGPT", "long-prompt"):
        for level in ("low", "high"):
            gated, immediate = [], []
            for seed in (11, 23, 37):
                seed_dir = f"seed_{seed}"
                if name == "long-prompt":
                    directory = root / "exp3_kv_cache/formal" / level / seed_dir
                    expected = 96
                elif name == "ShareGPT":
                    directory = root / "exp2_sharegpt/formal" / seed_dir / level
                    expected = 240
                else:
                    directory = root / "exp1_formal" / seed_dir / level / name
                    expected = 240
                a, p95_a = check_run(directory, "batch_gated", expected)
                b, p95_b = check_run(directory, "continuous", expected)
                if a != b:
                    raise ValueError(f"Policies replay different requests at {directory}")
                gated.append(p95_a)
                immediate.append(p95_b)
                pairs += 1
                total += 2 * expected
            print(f"{name:<13} {level:<6} {mean(gated):8.3f} / {mean(immediate):.3f}")
    print(f"Verified {pairs} pairs, {2 * pairs} runs and {total:,} successful request executions.")


if __name__ == "__main__":
    main()
