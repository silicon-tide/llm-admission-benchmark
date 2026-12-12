"""Command-line entry point for creating a frozen synthetic workload."""

from __future__ import annotations

import argparse

from workloads.synthetic import generate_synthetic_workload, save_workload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--arrival-rate", type=float, required=True)
    parser.add_argument("--input-length", type=int, required=True)
    parser.add_argument("--output-length", type=int, default=128)
    parser.add_argument("--mixed-short-length", type=int, default=32)
    parser.add_argument("--mixed-short-count", type=int)
    parser.add_argument("--mixed-long-length", type=int, default=224)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.mixed:
        if args.mixed_short_count is None:
            parser.error("--mixed requires --mixed-short-count")
        if not 0 <= args.mixed_short_count <= args.count:
            parser.error("--mixed-short-count must be between zero and count")
        mixed_lengths = [args.mixed_short_length] * args.mixed_short_count
        mixed_lengths += [args.mixed_long_length] * (args.count - args.mixed_short_count)
    else:
        mixed_lengths = None
    workload = generate_synthetic_workload(
        count=args.count,
        arrival_rate_rps=args.arrival_rate,
        input_length=args.input_length,
        output_lengths=[args.output_length],
        seed=args.seed,
        mixed_output_lengths=mixed_lengths,
    )
    save_workload(args.output, workload)
    print(f"saved {len(workload)} requests to {args.output}")


if __name__ == "__main__":
    main()
