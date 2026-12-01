from __future__ import annotations

import asyncio
import queue
import time
from collections.abc import AsyncIterator, Iterator

import httpx
import orjson

from langgraph_sdk.client import LangGraphClient, SyncLangGraphClient
from streaming._events import lifecycle_event


class _ApprovalStream(httpx.AsyncByteStream, httpx.SyncByteStream):
    def __init__(self) -> None:
        self.frames: queue.Queue[bytes | None] = queue.Queue()
        self.answers: list[str] = []

    def __iter__(self) -> Iterator[bytes]:
        while (frame := self.frames.get(timeout=2)) is not None:
            yield frame

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while (frame := await asyncio.to_thread(self.frames.get, True, 2)) is not None:
            yield frame

    def request_approval(self, seq: int, interrupt_id: str) -> None:
        requested = {
            "type": "event",
            "method": "input.requested",
            "params": {"namespace": [], "data": {"interrupt_id": interrupt_id}},
            "event_id": f"evt-{seq}",
            "seq": seq,
        }
        paused = lifecycle_event(seq + 1, event="interrupted")
        for event in (requested, paused):
            self.frames.put(b"event: message\ndata: " + orjson.dumps(event) + b"\n\n")

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/stream/events"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=self
            )
        assert request.url.path.endswith("/commands"), request.url
        command = orjson.loads(request.content)
        if command["method"] == "input.respond":
            self.answers.append(command["params"]["interrupt_id"])
        else:
            assert command["method"] == "run.start"
        return httpx.Response(
            200, json={"id": command["id"], "type": "success", "result": {}}
        )


async def test_async_respond_to_two_successive_approvals():
    stream = _ApprovalStream()
    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(stream.handle), base_url="http://test"
        ) as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):

        async def wait_for_approval(interrupt_id: str) -> None:
            while not thread.interrupted or not any(
                item["interrupt_id"] == interrupt_id for item in thread.interrupts
            ):
                await asyncio.sleep(0.001)

        try:
            await thread.run.start(input={})
            stream.request_approval(1, "approval-1")
            await asyncio.wait_for(wait_for_approval("approval-1"), timeout=1)
            await thread.run.respond("yes")
            after_first = (thread.interrupted, list(thread.interrupts))

            stream.request_approval(3, "approval-2")
            await asyncio.wait_for(wait_for_approval("approval-2"), timeout=1)
            await thread.run.respond("yes")

            assert after_first == (False, [])
            assert not thread.interrupted
            assert thread.interrupts == []
        finally:
            stream.frames.put(None)
    assert stream.answers == ["approval-1", "approval-2"]


def test_sync_respond_to_two_successive_approvals():
    stream = _ApprovalStream()
    with (
        httpx.Client(
            transport=httpx.MockTransport(stream.handle), base_url="http://test"
        ) as raw,
        SyncLangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):

        def wait_for_approval(interrupt_id: str) -> None:
            deadline = time.monotonic() + 1
            while not thread.interrupted or not any(
                item["interrupt_id"] == interrupt_id for item in thread.interrupts
            ):
                assert time.monotonic() < deadline, "missing approval"
                time.sleep(0.001)

        try:
            thread.run.start(input={})
            stream.request_approval(1, "approval-1")
            wait_for_approval("approval-1")
            thread.run.respond("yes")
            after_first = (thread.interrupted, list(thread.interrupts))

            stream.request_approval(3, "approval-2")
            wait_for_approval("approval-2")
            thread.run.respond("yes")

            assert after_first == (False, [])
            assert not thread.interrupted
            assert thread.interrupts == []
        finally:
            stream.frames.put(None)
    assert stream.answers == ["approval-1", "approval-2"]
