"""Tests for `thread.tool_calls` - typed async tool-call projection."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, suppress
from typing import Any, cast

import httpx
import orjson
import pytest

from langgraph_sdk._async.http import HttpClient
from langgraph_sdk._async.stream import ToolCallHandle
from langgraph_sdk._async.threads import ThreadsClient
from langgraph_sdk.client import LangGraphClient
from streaming._events import (
    lifecycle_completed_event,
    lifecycle_errored_event,
    lifecycle_started_event,
    tool_error_event,
    tool_finished_event,
    tool_output_delta_event,
    tool_started_event,
)
from streaming._fake_server import FakeServer


class _GatedEvents(httpx.AsyncByteStream):
    def __init__(self, events: list[dict[str, Any]], finish: asyncio.Event) -> None:
        self._events = events
        self._finish = finish

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i, event in enumerate(self._events, start=1):
            if i == len(self._events):
                await self._finish.wait()
            yield b"event: message\ndata: " + orjson.dumps(event) + b"\n\n"
            await asyncio.sleep(0)


class _GatedToolServer(FakeServer):
    """Keep the tool and lifecycle streams open until the test permits completion."""

    def __init__(self, tool_events: list[dict[str, Any]] | None = None) -> None:
        super().__init__()
        self.finish_tool = asyncio.Event()
        self.tool_events = tool_events or [
            tool_started_event(seq=1),
            tool_output_delta_event(seq=2, delta="partial"),
            tool_finished_event(seq=3, output="result"),
        ]

    async def _handle_request(self, request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/stream/events"):
            return await super()._handle_request(request)
        channels = orjson.loads(request.content)["channels"]
        events = [lifecycle_completed_event(seq=4)]
        if "tools" in channels:
            events = self.tool_events
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_GatedEvents(events, self.finish_tool),
        )


async def test_tool_calls_subscribes_to_tools_channel():
    fake = FakeServer()
    fake.script([lifecycle_completed_event(seq=1)])
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            _ = [call async for call in thread.tool_calls]

    assert any(
        "tools" in body.get("channels", []) for body in fake.stream_request_bodies
    )


async def test_tool_calls_yields_handle_deltas_and_output():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            tool_started_event(
                seq=1,
                tool_call_id="call-1",
                tool_name="search",
                input={"query": "sf weather"},
            ),
            tool_output_delta_event(seq=2, tool_call_id="call-1", delta="part "),
            tool_output_delta_event(seq=3, tool_call_id="call-1", delta="two"),
            tool_finished_event(
                seq=4,
                tool_call_id="call-1",
                output={"temperature": 68},
            ),
            lifecycle_completed_event(seq=5),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            calls = [call async for call in thread.tool_calls]

    assert len(calls) == 1
    call = calls[0]
    assert call.tool_call_id == "call-1"
    assert call.name == "search"
    assert call.input == {"query": "sf weather"}
    assert call.namespace == []
    assert call.done is True
    assert [delta async for delta in call.deltas] == ["part ", "two"]
    assert await call.output == {"temperature": 68}


@pytest.mark.parametrize("read_deltas", [False, True], ids=["output", "deltas"])
async def test_tool_calls_can_be_consumed_inside_projection_loop(read_deltas: bool):
    fake = _GatedToolServer()
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        calls = cast("AsyncGenerator[ToolCallHandle, None]", aiter(thread.tool_calls))

        async def consume():
            results = []
            async for call in calls:
                assert not call.output.done()
                if read_deltas:
                    deltas = []
                    async for delta in call.deltas:
                        assert not call.output.done()
                        deltas.append(delta)
                        fake.finish_tool.set()
                    assert deltas == ["partial"]
                else:
                    fake.finish_tool.set()
                results.append(await call.output)
            return results

        async with aclosing(calls):
            assert await asyncio.wait_for(consume(), timeout=1) == ["result"]


async def test_tool_calls_multiple_concurrent_calls_route_by_id():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            tool_started_event(seq=1, tool_call_id="call-a", tool_name="alpha"),
            tool_started_event(seq=2, tool_call_id="call-b", tool_name="beta"),
            tool_output_delta_event(seq=3, tool_call_id="call-b", delta="b1"),
            tool_output_delta_event(seq=4, tool_call_id="call-a", delta="a1"),
            tool_finished_event(seq=5, tool_call_id="call-b", output="B"),
            tool_finished_event(seq=6, tool_call_id="call-a", output="A"),
            lifecycle_completed_event(seq=7),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            calls = [call async for call in thread.tool_calls]

    assert [call.tool_call_id for call in calls] == ["call-a", "call-b"]
    by_id = {call.tool_call_id: call for call in calls}
    assert [delta async for delta in by_id["call-a"].deltas] == ["a1"]
    assert [delta async for delta in by_id["call-b"].deltas] == ["b1"]
    assert await by_id["call-a"].output == "A"
    assert await by_id["call-b"].output == "B"


async def test_tool_calls_ignores_nested_namespace_for_root_projection():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            tool_started_event(seq=1, namespace=["child:1"], tool_call_id="nested"),
            tool_finished_event(seq=2, namespace=["child:1"], tool_call_id="nested"),
            lifecycle_completed_event(seq=3),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            calls = [call async for call in thread.tool_calls]

    assert calls == []


async def test_tool_calls_error_event_fails_output_and_deltas():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            tool_started_event(seq=1, tool_call_id="call-1"),
            tool_output_delta_event(seq=2, tool_call_id="call-1", delta="before"),
            tool_error_event(seq=3, tool_call_id="call-1", message="boom"),
            lifecycle_completed_event(seq=4),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            calls = [call async for call in thread.tool_calls]

    assert len(calls) == 1
    assert [delta async for delta in calls[0].deltas] == ["before"]
    with pytest.raises(RuntimeError, match="boom"):
        await calls[0].output


async def test_tool_calls_run_error_fails_active_handle():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            tool_started_event(seq=1, tool_call_id="call-1"),
            lifecycle_errored_event(seq=2, error="run failed"),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            calls = [call async for call in thread.tool_calls]

    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="Run errored: run failed"):
        await calls[0].output


async def test_tool_calls_stream_end_fails_active_handle():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            tool_started_event(seq=1, tool_call_id="call-1"),
            lifecycle_completed_event(seq=2),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            calls = [call async for call in thread.tool_calls]

    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="closed before terminal tool event"):
        await calls[0].output


async def test_tool_calls_explicit_aclose_does_not_block_1s():
    """Explicitly closing the tool_calls iterator must return in <500ms.

    The old finally block did `await asyncio.wait_for(asyncio.shield(run_done),
    timeout=1.0)` unconditionally. When the caller explicitly calls aclose() on
    the generator before any lifecycle terminal event arrives, this caused a
    mandatory 1-second stall per iterator close.
    """
    fake = _GatedToolServer()
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        calls = cast("AsyncGenerator[ToolCallHandle, None]", aiter(thread.tool_calls))
        call = await asyncio.wait_for(anext(calls), timeout=1)
        start = time.monotonic()
        await calls.aclose()
        elapsed = time.monotonic() - start
        assert not thread._projection_tasks
        assert not thread._subscriptions
        with pytest.raises(RuntimeError, match="closed before terminal tool event"):
            await asyncio.wait_for(call.output, timeout=1)
        assert await asyncio.wait_for(anext(calls, None), timeout=1) is None
    assert elapsed < 0.5, f"tool_calls aclose() took {elapsed:.3f}s (expected <0.5s)"


async def test_thread_close_releases_suspended_tool_projection():
    fake = _GatedToolServer()
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        calls = cast("AsyncGenerator[ToolCallHandle, None]", aiter(thread.tool_calls))
        async with aclosing(calls):
            call = await asyncio.wait_for(anext(calls), timeout=1)
            await asyncio.wait_for(thread.close(), timeout=1)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(call.output, timeout=1)
            assert await asyncio.wait_for(anext(calls, None), timeout=1) is None
            assert not thread._projection_tasks
            assert not thread._subscriptions


async def test_tool_calls_propagates_run_start_cancellation():
    command_started = asyncio.Event()

    async def block_start(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/commands")
        command_started.set()
        await asyncio.Event().wait()
        raise AssertionError("run.start should be cancelled")

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(block_start), base_url="http://test"
        ) as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        calls = cast("AsyncGenerator[ToolCallHandle, None]", aiter(thread.tool_calls))

        async def wait_for_subscription() -> None:
            while not thread._subscriptions:
                await asyncio.sleep(0)

        async with aclosing(calls):
            start = asyncio.create_task(thread.run.start(input={}))
            read = asyncio.create_task(anext(calls))
            try:
                await asyncio.wait_for(command_started.wait(), timeout=1)
                await asyncio.wait_for(wait_for_subscription(), timeout=1)
                start.cancel()
                results = await asyncio.wait_for(
                    asyncio.gather(start, read, return_exceptions=True), timeout=1
                )
            finally:
                start.cancel()
                read.cancel()
                await asyncio.gather(start, read, return_exceptions=True)

    assert [type(result) for result in results] == [asyncio.CancelledError] * 2


async def test_tool_calls_teardown_settles_other_outputs_when_one_delta_queue_is_full():
    fake = _GatedToolServer(
        [
            tool_started_event(seq=1, tool_call_id="call-a"),
            tool_started_event(seq=2, tool_call_id="call-b"),
            *(
                tool_output_delta_event(seq=seq, tool_call_id="call-a", delta="a")
                for seq in range(3, 1027)
            ),
            tool_started_event(seq=1027, tool_call_id="call-c"),
            tool_finished_event(seq=1028, tool_call_id="call-a"),
        ]
    )
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        calls = cast("AsyncGenerator[ToolCallHandle, None]", aiter(thread.tool_calls))
        async with aclosing(calls):
            handles = [
                await asyncio.wait_for(anext(calls), timeout=1) for _ in range(3)
            ]
            # The baseline can raise on the first handle's full delta queue.
            # Its later thread close must still settle every handle's output.
            with suppress(asyncio.QueueFull):
                await calls.aclose()

    assert [handle.tool_call_id for handle in handles] == ["call-a", "call-b", "call-c"]
    for handle in handles:
        if handle.output.done():
            handle.output.exception()
    assert all(handle.output.done() for handle in handles)


def test_tool_call_handle_deltas_queue_is_bounded():
    """ToolCallHandle._deltas must be constructed with a bounded asyncio.Queue.

    Unbounded queues allow producers to enqueue indefinitely, causing memory
    growth when consumers are slow.
    """

    # We need a running loop to create the Future inside ToolCallHandle.__init__.
    async def _make() -> None:

        handle_default = ToolCallHandle(tool_call_id="tc1", name="foo")
        assert handle_default._deltas.maxsize > 0, (
            "default maxsize must be positive (bounded)"
        )

        handle_custom = ToolCallHandle(tool_call_id="tc2", name="bar", max_queue_size=8)
        assert handle_custom._deltas.maxsize == 8

    asyncio.run(_make())


def test_tool_call_handle_deltas_single_consumer_guard():
    """Accessing `handle.deltas` a second time must raise immediately.

    `_deltas` is a single-consumer queue; fanning out to multiple consumers
    would cause each consumer to miss events already consumed by the other.
    The property must raise before returning the iterator so the caller
    sees the error even without iterating.
    """

    async def _run() -> None:

        handle = ToolCallHandle(tool_call_id="tc1", name="foo")

        # First access: fine — returns the iterator.
        _iter_1 = handle.deltas

        # Second access: must raise immediately (before any iteration).
        with pytest.raises(RuntimeError, match="single consumer"):
            _ = handle.deltas

    asyncio.run(_run())
