import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_calibration import summarize_calibration


class CalibrationSummaryTests(unittest.TestCase):
    def test_summarizes_policy_runs_and_late_queue_growth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "rate_1p25rps"
            run.mkdir()
            summary = {
                "planned_requests": 2,
                "successful_requests": 2,
                "failed_requests": 0,
                "output_tokens": 8,
                "output_throughput_tokens_s": 2.0,
                "ttft_p50_s": 1.5,
                "ttft_p95_s": 2.0,
                "e2e_p95_s": 3.0,
            }
            (run / "batch_gated.summary.json").write_text(json.dumps(summary))
            requests = [
                {"ttft_s": 1.0, "client_queue_wait_s": 0.5},
                {"ttft_s": 2.0, "client_queue_wait_s": 1.5},
            ]
            (run / "batch_gated.jsonl").write_text(
                "".join(json.dumps(item) + "\n" for item in requests)
            )
            with (run / "batch_gated.metrics.csv").open("w", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["running_requests", "waiting_requests", "preemption_count"],
                )
                writer.writeheader()
                writer.writerow(
                    {"running_requests": 3, "waiting_requests": 1, "preemption_count": 0}
                )

            rows = summarize_calibration(root)

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["arrival_rate_rps"], 1.25)
            self.assertEqual(rows[0]["delay_first_half_p50_s"], 0.5)
            self.assertEqual(rows[0]["delay_second_half_p50_s"], 1.5)
            self.assertEqual(rows[0]["vllm_waiting_max"], 1.0)


if __name__ == "__main__":
    unittest.main()
