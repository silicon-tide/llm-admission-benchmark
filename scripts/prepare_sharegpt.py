"""Prepare fixed pilot/formal ShareGPT workload splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from workloads.sharegpt import (
    load_eligible_sharegpt,
    materialize_sharegpt_workload,
    save_sharegpt_records,
    select_sharegpt_splits,
)
from workloads.synthetic import save_workload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--dataset-repo", default="anon8231489123/ShareGPT_Vicuna_unfiltered")
    parser.add_argument(
        "--dataset-file", default="ShareGPT_V3_unfiltered_cleaned_split.json"
    )
    parser.add_argument("--revision", default="192ab2185289094fc556ec8ce5ce1e8e587154ca")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--output-root", type=Path, default=Path("workloads/sharegpt"))
    parser.add_argument("--high-rate", type=float, default=1.25)
    parser.add_argument("--low-rate", type=float, default=0.375)
    parser.add_argument("--pilot-seed", type=int, default=101)
    parser.add_argument("--formal-seeds", type=int, nargs="+", default=[11, 23, 37])
    args = parser.parse_args()

    dataset_path = args.dataset_path or Path(
        hf_hub_download(
            repo_id=args.dataset_repo,
            filename=args.dataset_file,
            repo_type="dataset",
            revision=args.revision,
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    records = load_eligible_sharegpt(dataset_path, tokenizer)
    pilot, formal = select_sharegpt_splits(
        records, pilot_seed=args.pilot_seed, formal_seeds=tuple(args.formal_seeds)
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    manifest = {
        "dataset_repo": args.dataset_repo,
        "dataset_file": args.dataset_file,
        "dataset_revision": args.revision,
        "dataset_sha256": dataset_hash,
        "tokenizer_model": args.model,
        "eligible_records": len(records),
        "input_token_limits": [16, 2048],
        "output_token_limits": [16, 256],
        "pilot_count": len(pilot),
        "pilot_seed": args.pilot_seed,
        "formal_sample_count": len(next(iter(formal.values()))),
        "formal_records_reused_across_seeds": True,
        "arrival_rates_rps": {"high": args.high_rate, "low": args.low_rate},
        "selection": "seeded random sample without replacement across pilot/formal splits",
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    save_sharegpt_records(args.output_root / "pilot_records.jsonl", pilot)
    save_workload(
        args.output_root / "pilot_workload.jsonl",
        materialize_sharegpt_workload(
            pilot, arrival_rate_rps=args.high_rate, seed=args.pilot_seed
        ),
    )
    for seed, samples in formal.items():
        seed_root = args.output_root / f"seed_{seed}"
        save_sharegpt_records(seed_root / "records.jsonl", samples)
        for rate_name, rate in (("high", args.high_rate), ("low", args.low_rate)):
            save_workload(
                seed_root / rate_name / "workload.jsonl",
                materialize_sharegpt_workload(
                    samples, arrival_rate_rps=rate, seed=seed
                ),
            )
    print(f"eligible={len(records)} pilot={len(pilot)} formal={sum(map(len, formal.values()))}")


if __name__ == "__main__":
    main()
