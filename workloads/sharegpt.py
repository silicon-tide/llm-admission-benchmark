"""Reproducible ShareGPT first-turn sampling and tokenized workloads."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from workloads.synthetic import SyntheticRequest


@dataclass(frozen=True)
class ShareGPTRecord:
    conversation_id: str
    prompt_token_ids: tuple[int, ...]
    input_length: int
    output_length: int


def _first_valid_pair(conversation: dict[str, Any]) -> tuple[str, str] | None:
    turns = conversation.get("conversations")
    if not isinstance(turns, list):
        return None
    for index, turn in enumerate(turns[:-1]):
        if not isinstance(turn, dict):
            continue
        user_role = str(turn.get("from", turn.get("role", ""))).lower()
        user_text = turn.get("value", turn.get("content", ""))
        answer = turns[index + 1]
        if not isinstance(answer, dict):
            continue
        assistant_role = str(answer.get("from", answer.get("role", ""))).lower()
        answer_text = answer.get("value", answer.get("content", ""))
        if (
            user_role in {"human", "user"}
            and assistant_role in {"gpt", "assistant"}
            and isinstance(user_text, str)
            and user_text.strip()
            and isinstance(answer_text, str)
            and answer_text.strip()
        ):
            return user_text.strip(), answer_text.strip()
    return None


def load_eligible_sharegpt(
    dataset_path: str | Path,
    tokenizer: PreTrainedTokenizerBase,
    *,
    min_input_tokens: int = 16,
    max_input_tokens: int = 2048,
    min_output_tokens: int = 16,
    max_output_tokens: int = 256,
) -> list[ShareGPTRecord]:
    """Load records whose first valid turn pair is within token-length limits."""
    with Path(dataset_path).open(encoding="utf-8") as source:
        conversations = json.load(source)
    if not isinstance(conversations, list):
        raise TypeError("ShareGPT source must be a JSON array")

    eligible: list[ShareGPTRecord] = []
    seen_ids: set[str] = set()
    for item in conversations:
        if not isinstance(item, dict):
            continue
        pair = _first_valid_pair(item)
        if pair is None:
            continue
        question, answer = pair
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
        )
        answer_length = len(tokenizer.encode(answer, add_special_tokens=False))
        if not (min_input_tokens <= len(prompt_ids) <= max_input_tokens):
            continue
        if not (min_output_tokens <= answer_length <= max_output_tokens):
            continue
        source_id = item.get("id")
        if source_id is None:
            canonical = json.dumps(item, sort_keys=True, ensure_ascii=False)
            source_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]
        conversation_id = str(source_id)
        if conversation_id in seen_ids:
            continue
        seen_ids.add(conversation_id)
        eligible.append(
            ShareGPTRecord(
                conversation_id=conversation_id,
                prompt_token_ids=tuple(int(token) for token in prompt_ids),
                input_length=len(prompt_ids),
                output_length=answer_length,
            )
        )
    return eligible


def select_sharegpt_splits(
    records: list[ShareGPTRecord],
    *,
    pilot_seed: int = 101,
    formal_seeds: tuple[int, ...] = (11, 23, 37),
    pilot_count: int = 60,
    formal_count: int = 240,
) -> tuple[list[ShareGPTRecord], dict[int, list[ShareGPTRecord]]]:
    required = pilot_count + formal_count
    if len(records) < required:
        raise ValueError(f"need at least {required} eligible records; found {len(records)}")
    pilot_indices = set(random.Random(pilot_seed).sample(range(len(records)), pilot_count))
    remaining_indices = [i for i in range(len(records)) if i not in pilot_indices]
    formal_indices = random.Random(pilot_seed + 1).sample(remaining_indices, formal_count)
    formal_records = [records[i] for i in formal_indices]
    formal = {seed: formal_records for seed in formal_seeds}
    pilot = [records[i] for i in sorted(pilot_indices)]
    return pilot, formal


def materialize_sharegpt_workload(
    records: list[ShareGPTRecord], *, arrival_rate_rps: float, seed: int
) -> list[SyntheticRequest]:
    if arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be positive")
    rng = random.Random(seed + 1)
    elapsed = 0.0
    requests = []
    for index, record in enumerate(records):
        elapsed += rng.expovariate(arrival_rate_rps)
        requests.append(
            SyntheticRequest(
                request_id=f"sharegpt-{index:03d}",
                prompt_token_ids=record.prompt_token_ids,
                input_length=record.input_length,
                output_length=record.output_length,
                scheduled_arrival_s=elapsed,
            )
        )
    return requests


def save_sharegpt_records(path: str | Path, records: list[ShareGPTRecord]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(asdict(record), separators=(",", ":")) + "\n")
