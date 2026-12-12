"""Client-side admission policies used to replay a fixed request workload."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

Payload = TypeVar("Payload")
Result = TypeVar("Result")
Submit = Callable[["WorkloadRequest[Payload]"], Awaitable[Result]]
OnResult = Callable[["WorkloadRequest[Payload]", Result], None]
OnArrival = Callable[["WorkloadRequest[Payload]", float], None]


@dataclass(frozen=True)
class WorkloadRequest(Generic[Payload]):
    request_id: str
    scheduled_arrival_s: float
    payload: Payload


def _validate_requests(requests: Sequence[WorkloadRequest[Any]]) -> None:
    ids = [request.request_id for request in requests]
    if len(ids) != len(set(ids)):
        raise ValueError("request_id values must be unique")
    arrivals = [request.scheduled_arrival_s for request in requests]
    if any(not math.isfinite(arrival) or arrival < 0 for arrival in arrivals):
        raise ValueError("scheduled_arrival_s values must be finite and non-negative")
    if arrivals != sorted(arrivals):
        raise ValueError("requests must be ordered by scheduled_arrival_s")


async def _wait_for_arrival(start_s: float, arrival_s: float) -> None:
    delay = start_s + arrival_s - asyncio.get_running_loop().time()
    if delay > 0:
        await asyncio.sleep(delay)


async def run_batch_gated(
    requests: Sequence[WorkloadRequest[Payload]],
    submit: Submit[Payload, Result],
    *,
    batch_size: int,
    on_result: OnResult | None = None,
    on_arrival: OnArrival | None = None,
    clock_zero_s: float | None = None,
) -> list[Result]:
    """Submit up to ``batch_size`` arrived requests, then wait for the whole batch.

    Later arrivals queue client-side until every request in the active batch has
    completed. Results are returned in the same order as the workload.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    _validate_requests(requests)
    if not requests:
        return []

    queue: asyncio.Queue[WorkloadRequest[Payload] | None] = asyncio.Queue()
    start_s = (
        asyncio.get_running_loop().time() if clock_zero_s is None else clock_zero_s
    )

    async def produce_arrivals() -> None:
        for request in requests:
            await _wait_for_arrival(start_s, request.scheduled_arrival_s)
            if on_arrival is not None:
                on_arrival(request, asyncio.get_running_loop().time() - start_s)
            await queue.put(request)
        await queue.put(None)

    producer = asyncio.create_task(produce_arrivals())
    results: dict[str, Result] = {}
    active_tasks: set[asyncio.Task[Result]] = set()
    producer_finished = False
    try:
        while not producer_finished:
            first = await queue.get()
            if first is None:
                break
            batch = [first]
            while len(batch) < batch_size:
                try:
                    next_request = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if next_request is None:
                    producer_finished = True
                    break
                batch.append(next_request)

            tasks = {
                asyncio.create_task(submit(request)): request for request in batch
            }
            active_tasks = set(tasks)
            pending = set(tasks)
            while pending:
                completed, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in completed:
                    request = tasks[task]
                    result = task.result()
                    results[request.request_id] = result
                    if on_result is not None:
                        on_result(request, result)
            active_tasks.clear()
    finally:
        for task in active_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*active_tasks, return_exceptions=True)
        if not producer.done():
            producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)

    return [results[request.request_id] for request in requests]


async def run_continuous(
    requests: Sequence[WorkloadRequest[Payload]],
    submit: Submit[Payload, Result],
    *,
    on_result: OnResult | None = None,
    on_arrival: OnArrival | None = None,
    clock_zero_s: float | None = None,
) -> list[Result]:
    """Submit each request as soon as its scheduled arrival time is reached."""
    _validate_requests(requests)
    if not requests:
        return []

    start_s = (
        asyncio.get_running_loop().time() if clock_zero_s is None else clock_zero_s
    )
    tasks: list[asyncio.Task[Result]] = []
    results: dict[str, Result] = {}

    async def await_result(
        task: asyncio.Task[Result], request: WorkloadRequest[Payload]
    ) -> None:
        result = await task
        results[request.request_id] = result
        if on_result is not None:
            on_result(request, result)

    result_tasks: list[asyncio.Task[None]] = []
    try:
        for request in requests:
            await _wait_for_arrival(start_s, request.scheduled_arrival_s)
            if on_arrival is not None:
                on_arrival(request, asyncio.get_running_loop().time() - start_s)
            task = asyncio.create_task(submit(request))
            tasks.append(task)
            result_tasks.append(asyncio.create_task(await_result(task, request)))
        await asyncio.gather(*result_tasks)
        return [results[request.request_id] for request in requests]
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in result_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, *result_tasks, return_exceptions=True)
        raise
