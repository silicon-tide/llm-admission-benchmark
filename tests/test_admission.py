import asyncio
import unittest

from scheduler.admission import WorkloadRequest, run_batch_gated, run_continuous


class AdmissionPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def exercise_three_requests(self, run_policy, *, batch_size=None):
        requests = [
            WorkloadRequest(request_id=f"r{i}", scheduled_arrival_s=0, payload=i)
            for i in range(3)
        ]
        started = {request.request_id: asyncio.Event() for request in requests}
        release = {request.request_id: asyncio.Event() for request in requests}
        reported = {request.request_id: asyncio.Event() for request in requests}

        def on_result(request, result):
            self.assertEqual(result, f"result-{request.request_id}")
            reported[request.request_id].set()

        async def submit(request):
            started[request.request_id].set()
            await release[request.request_id].wait()
            return f"result-{request.request_id}"

        if batch_size is None:
            runner = asyncio.create_task(
                run_policy(requests, submit, on_result=on_result)
            )
        else:
            runner = asyncio.create_task(
                run_policy(
                    requests, submit, batch_size=batch_size, on_result=on_result
                )
            )
        await asyncio.wait_for(asyncio.gather(started["r0"].wait(), started["r1"].wait()), 1)
        return requests, started, release, reported, runner

    async def test_batch_gated_waits_for_entire_batch_before_next_admission(self):
        requests, started, release, reported, runner = await self.exercise_three_requests(
            run_batch_gated, batch_size=2
        )
        try:
            await asyncio.sleep(0)
            self.assertFalse(started["r2"].is_set())

            release["r0"].set()
            await asyncio.wait_for(reported["r0"].wait(), 1)
            self.assertFalse(started["r2"].is_set())
            self.assertFalse(reported["r1"].is_set())

            release["r1"].set()
            await asyncio.wait_for(started["r2"].wait(), 1)
            release["r2"].set()
            results = await asyncio.wait_for(runner, 1)
            self.assertEqual(
                results, [f"result-{request.request_id}" for request in requests]
            )
        finally:
            for event in release.values():
                event.set()
            if not runner.done():
                runner.cancel()
                await asyncio.gather(runner, return_exceptions=True)

    async def test_continuous_admits_every_arrived_request_without_batch_barrier(self):
        requests, started, release, reported, runner = await self.exercise_three_requests(
            run_continuous
        )
        try:
            await asyncio.wait_for(started["r2"].wait(), 1)
            release["r0"].set()
            release["r1"].set()
            release["r2"].set()
            results = await asyncio.wait_for(runner, 1)
            self.assertTrue(all(event.is_set() for event in reported.values()))
            self.assertEqual(
                results, [f"result-{request.request_id}" for request in requests]
            )
        finally:
            for event in release.values():
                event.set()
            if not runner.done():
                runner.cancel()
                await asyncio.gather(runner, return_exceptions=True)

    async def test_continuous_reports_completion_before_later_scheduled_arrival(self):
        requests = [
            WorkloadRequest("early", 0, "a"),
            WorkloadRequest("late", 0.2, "b"),
        ]
        early_reported = asyncio.Event()
        late_started = asyncio.Event()

        async def submit(request):
            if request.request_id == "early":
                return "done"
            late_started.set()
            return "done"

        def on_result(request, result):
            if request.request_id == "early":
                early_reported.set()

        runner = asyncio.create_task(
            run_continuous(requests, submit, on_result=on_result)
        )
        try:
            await asyncio.wait_for(early_reported.wait(), 0.1)
            self.assertFalse(late_started.is_set())
            await asyncio.wait_for(runner, 1)
        finally:
            if not runner.done():
                runner.cancel()
                await asyncio.gather(runner, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
