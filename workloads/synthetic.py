"""Deterministic synthetic token workloads with Poisson arrivals."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scheduler.admission import WorkloadRequest


@dataclass(frozen=True)
class TokenPrompt:
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class SyntheticRequest:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    input_length: int
    output_length: int
    scheduled_arrival_s: float

    def as_workload_request(self) -> WorkloadRequest[TokenPrompt]:
        return WorkloadRequest(
            request_id=self.request_id,
            scheduled_arrival_s=self.scheduled_arrival_s,
            payload=TokenPrompt(self.prompt_token_ids),
        )


def generate_synthetic_workload(
    *,
    count: int,
    arrival_rate_rps: float,
    input_length: int,
    output_lengths: list[int] | tuple[int, ...],
    seed: int,
    vocab_size: int = 151_936,
    token_id_pool: list[int] | tuple[int, ...] | None = None,
    mixed_output_lengths: list[int] | tuple[int, ...] | None = None,
) -> list[SyntheticRequest]:
    """Generate token IDs and scheduled arrivals using a seeded Poisson process.

    ``output_lengths`` is the uniform pattern when ``mixed_output_lengths`` is
    omitted. For a mixed pattern, the supplied lengths are shuffled with the
    same seeded RNG before requests are emitted.
    """
    if count < 1:
        raise ValueError("count must be positive")
    if not math.isfinite(arrival_rate_rps) or arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be finite and positive")
    if input_length < 1:
        raise ValueError("input_length must be positive")
    if token_id_pool is None and vocab_size < 2:
        raise ValueError("vocab_size must be at least 2")
    if token_id_pool is not None and not token_id_pool:
        raise ValueError("token_id_pool must not be empty")
    if len(output_lengths) != 1 or output_lengths[0] < 1:
        raise ValueError("output_lengths must contain one positive uniform length")

    output_rng = random.Random(seed + 2)
    arrival_rng = random.Random(seed + 1)
    token_rng = random.Random(seed + 3)
    if mixed_output_lengths is None:
        selected_output_lengths = [output_lengths[0]] * count
    else:
        if len(mixed_output_lengths) != count:
            raise ValueError("mixed_output_lengths must contain one length per request")
        if any(length < 1 for length in mixed_output_lengths):
            raise ValueError("mixed output lengths must be positive")
        selected_output_lengths = list(mixed_output_lengths)
        output_rng.shuffle(selected_output_lengths)

    arrivals: list[float] = []
    elapsed = 0.0
    for _ in range(count):
        elapsed += arrival_rng.expovariate(arrival_rate_rps)
        arrivals.append(elapsed)

    requests = []
    for index, (arrival_s, output_length) in enumerate(
        zip(arrivals, selected_output_lengths, strict=True)
    ):
        if token_id_pool is None:
            token_ids = tuple(token_rng.randrange(1, vocab_size) for _ in range(input_length))
        else:
            token_ids = tuple(token_rng.choice(token_id_pool) for _ in range(input_length))
        requests.append(
            SyntheticRequest(
                request_id=f"req-{index:05d}",
                prompt_token_ids=token_ids,
                input_length=input_length,
                output_length=output_length,
                scheduled_arrival_s=arrival_s,
            )
        )
    return requests


def save_workload(path: str | Path, requests: list[SyntheticRequest]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        for request in requests:
            output.write(json.dumps(asdict(request), separators=(",", ":")) + "\n")


def load_workload(path: str | Path) -> list[SyntheticRequest]:
    requests: list[SyntheticRequest] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record: dict[str, Any] = json.loads(line)
                request = SyntheticRequest(
                    request_id=str(record["request_id"]),
                    prompt_token_ids=tuple(int(token) for token in record["prompt_token_ids"]),
                    input_length=int(record["input_length"]),
                    output_length=int(record["output_length"]),
                    scheduled_arrival_s=float(record["scheduled_arrival_s"]),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid workload record on line {line_number}") from exc
            if request.input_length != len(request.prompt_token_ids):
                raise ValueError(f"input length mismatch on line {line_number}")
            requests.append(request)
    if [request.scheduled_arrival_s for request in requests] != sorted(
        request.scheduled_arrival_s for request in requests
    ):
        raise ValueError("workload arrivals must be nondecreasing")
    if len({request.request_id for request in requests}) != len(requests):
        raise ValueError("workload request IDs must be unique")
    return requests
