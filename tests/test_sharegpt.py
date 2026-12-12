import json
import tempfile
import unittest
from pathlib import Path

from workloads.sharegpt import (
    ShareGPTRecord,
    load_eligible_sharegpt,
    materialize_sharegpt_workload,
    select_sharegpt_splits,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = messages[0]["content"]
        return [len(text)] * 16

    def encode(self, text, *, add_special_tokens):
        return list(range(16))


class ShareGPTTests(unittest.TestCase):
    def test_loads_first_valid_turn_with_chat_template_lengths(self):
        source = [
            {
                "id": "ok",
                "conversations": [
                    {"from": "human", "value": "question"},
                    {"from": "gpt", "value": "answer"},
                ],
            },
            {"id": "empty", "conversations": []},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sharegpt.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            records = load_eligible_sharegpt(path, FakeTokenizer())
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].conversation_id, "ok")
        self.assertEqual(records[0].input_length, 16)
        self.assertEqual(records[0].output_length, 16)

    def test_splits_pilot_and_reuses_disjoint_formal_records(self):
        records = [ShareGPTRecord(str(i), (i,), 16, 16) for i in range(30)]
        pilot, formal = select_sharegpt_splits(
            records, formal_seeds=(11, 23, 37), pilot_count=6, formal_count=12
        )
        self.assertEqual(len(pilot), 6)
        self.assertEqual(len(formal[11]), 12)
        self.assertEqual(formal[11], formal[23])
        self.assertFalse({x.conversation_id for x in pilot} & {x.conversation_id for x in formal[11]})

    def test_materializes_deterministic_arrivals_and_request_lengths(self):
        records = [ShareGPTRecord(str(i), (i, 2), 2, 16) for i in range(5)]
        first = materialize_sharegpt_workload(records, arrival_rate_rps=2, seed=11)
        second = materialize_sharegpt_workload(records, arrival_rate_rps=2, seed=11)
        self.assertEqual(first, second)
        self.assertTrue(all(r.input_length == 2 and r.output_length == 16 for r in first))


if __name__ == "__main__":
    unittest.main()
