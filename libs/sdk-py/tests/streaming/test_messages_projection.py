"""Tests for `thread.messages` - typed async message projection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from typing import Any, cast

import httpx
import orjson
import pytest
from langchain_core.language_models.chat_model_stream import AsyncChatModelStream
from langchain_core.messages import AIMessage

from langgraph_sdk._async.http import HttpClient
from langgraph_sdk._async.stream import ScopedStreamHandle
from langgraph_sdk._async.threads import ThreadsClient
from langgraph_sdk.client import LangGraphClient
from streaming._events import (
    lifecycle_completed_event,
    lifecycle_started_event,
    message_error_event,
    message_finish_event,
    message_start_event,
    message_text_delta_event,
    message_text_finish_event,
    tasks_start_event,
)
from streaming._fake_server import FakeServer


class _MessageFrames(httpx.AsyncByteStream):
    def __init__(
        self, frames: list[tuple[dict[str, Any], asyncio.Event | None]]
    ) -> None:
        self.frames = frames

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event, gate in self.frames:
            if gate is not None:
                await gate.wait()
            yield b"event: message\ndata: " + orjson.dumps(event) + b"\n\n"


class _GatedMessageServer(FakeServer):
    def __init__(self) -> None:
        super().__init__()
        self.send_delta = asyncio.Event()
        self.finish_message = asyncio.Event()

    async def _handle_request(self, request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/stream/events"):
            return await super()._handle_request(request)
        frames: list[tuple[dict[str, Any], asyncio.Event | None]] = [
            (lifecycle_completed_event(seq=5), self.finish_message)
        ]
        if "messages" in orjson.loads(request.content)["channels"]:
            frames = [
                (message_start_event(seq=1), None),
                (message_text_delta_event(seq=2, text="hello"), self.send_delta),
                (message_text_finish_event(seq=3, text="hello"), self.finish_message),
                (message_finish_event(seq=4), None),
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_MessageFrames(frames),
        )


async def test_messages_can_read_live_text_and_output_inside_outer_iteration():
    fake = _GatedMessageServer()
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        messages = cast(
            "AsyncGenerator[AsyncChatModelStream, None]", aiter(thread.messages)
        )
        async with aclosing(messages):
            message = await asyncio.wait_for(anext(messages), timeout=1)
            assert not message.output.done
            fake.send_delta.set()
            assert (
                await asyncio.wait_for(anext(aiter(message.text)), timeout=1) == "hello"
            )
            assert not message.output.done
            fake.finish_message.set()
            assert await asyncio.wait_for(message.text, timeout=1) == "hello"
            assert (await asyncio.wait_for(message.output, timeout=1)).text == "hello"
            assert await asyncio.wait_for(anext(messages, None), timeout=1) is None


@pytest.mark.parametrize("close_thread", [False, True], ids=["iterator", "thread"])
async def test_closing_messages_releases_a_suspended_projection(close_thread: bool):
    fake = _GatedMessageServer()
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        messages = cast(
            "AsyncGenerator[AsyncChatModelStream, None]", aiter(thread.messages)
        )
        async with aclosing(messages):
            message = await asyncio.wait_for(anext(messages), timeout=1)
            close = thread.close if close_thread else messages.aclose
            await asyncio.wait_for(close(), timeout=1)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(message.output, timeout=1)
            assert not thread._subscriptions
            assert await asyncio.wait_for(anext(messages, None), timeout=1) is None


async def test_thread_close_preserves_completed_message_output():
    fake = FakeServer()
    fake.script(
        [
            message_start_event(seq=1, message_id="completed"),
            message_text_delta_event(seq=2, text="hello", message_id="completed"),
            message_finish_event(seq=3, message_id="completed"),
            message_start_event(seq=4, message_id="next"),
            lifecycle_completed_event(seq=5),
        ]
    )
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        messages = cast(
            "AsyncGenerator[AsyncChatModelStream, None]", aiter(thread.messages)
        )
        async with aclosing(messages):
            completed = await asyncio.wait_for(anext(messages), timeout=1)
            assert (
                await asyncio.wait_for(anext(messages), timeout=1)
            ).message_id == "next"
            assert completed.output.done
            await asyncio.wait_for(thread.close(), timeout=1)
            assert (await asyncio.wait_for(completed.output, timeout=1)).text == "hello"


async def test_messages_stream_end_fails_unfinished_output():
    fake = FakeServer()
    fake.script(
        [
            message_start_event(seq=1, message_id="completed"),
            message_text_delta_event(seq=2, text="hello", message_id="completed"),
            message_finish_event(seq=3, message_id="completed"),
            message_start_event(seq=4, message_id="unfinished"),
            lifecycle_completed_event(seq=5),
        ]
    )
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        completed, unfinished = [message async for message in thread.messages]
        assert await asyncio.wait_for(completed.text, timeout=1) == "hello"
        with pytest.raises(RuntimeError, match="closed before terminal message event"):
            await asyncio.wait_for(unfinished.output, timeout=1)


async def test_messages_started_first_do_not_wait_for_subgraphs_to_advance():
    fake = FakeServer()
    fake.script(
        [
            tasks_start_event(seq=1, namespace=["worker:abc"], task_id="t-child"),
            message_start_event(seq=2, message_id="root"),
            message_text_delta_event(seq=3, text="hello"),
            message_text_finish_event(seq=4, text="hello"),
            message_finish_event(seq=5),
            lifecycle_completed_event(seq=6),
        ]
    )
    async with (
        httpx.AsyncClient(transport=fake.transport, base_url="http://test") as raw,
        LangGraphClient(raw).threads.stream(assistant_id="agent") as thread,
    ):
        await thread.run.start(input={})
        messages = cast(
            "AsyncGenerator[AsyncChatModelStream, None]", aiter(thread.messages)
        )
        children = cast(
            "AsyncGenerator[ScopedStreamHandle, None]", aiter(thread.subgraphs)
        )
        async with aclosing(messages), aclosing(children):
            root_read = asyncio.create_task(anext(messages))
            child_read = asyncio.create_task(anext(children))
            try:
                child = await asyncio.wait_for(child_read, timeout=1)
                assert child.path == ("worker:abc",)
                # The subgraphs cursor stays suspended at its first handle.
                root = await asyncio.wait_for(root_read, timeout=1)
                assert root.message_id == "root"
            finally:
                root_read.cancel()
                child_read.cancel()
                await asyncio.gather(root_read, child_read, return_exceptions=True)


async def test_messages_subscribes_to_messages_channel():
    fake = FakeServer()
    fake.script([lifecycle_completed_event(seq=1)])
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            _ = [message async for message in thread.messages]

    assert any(
        "messages" in body.get("channels", []) for body in fake.stream_request_bodies
    )


async def test_messages_yields_async_chat_model_stream_and_text_deltas():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            message_start_event(seq=1, message_id="msg-1", run_id="run-1"),
            message_text_delta_event(seq=2, text="hel", message_id="msg-1"),
            message_text_delta_event(seq=3, text="lo", message_id="msg-1"),
            message_text_finish_event(seq=4, text="hello", message_id="msg-1"),
            message_finish_event(
                seq=5, input_tokens=2, output_tokens=3, message_id="msg-1"
            ),
            lifecycle_completed_event(seq=6),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            streams = [message async for message in thread.messages]

    assert len(streams) == 1
    message = streams[0]
    assert isinstance(message, AsyncChatModelStream)
    assert message.message_id == "msg-1"
    assert [delta async for delta in message.text] == ["hel", "lo"]
    assert await message.text == "hello"
    output = await message.output
    assert isinstance(output, AIMessage)
    assert output.id == "msg-1"
    assert output.content == [{"type": "text", "text": "hello", "index": 0}]
    assert output.usage_metadata == {
        "input_tokens": 2,
        "output_tokens": 3,
        "total_tokens": 5,
    }


async def test_messages_multiple_messages_are_distinct_streams():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            message_start_event(seq=1, message_id="msg-1", run_id="run-1"),
            message_text_delta_event(seq=2, text="one", message_id="msg-1"),
            message_text_finish_event(seq=3, text="one", message_id="msg-1"),
            message_finish_event(seq=4, message_id="msg-1"),
            message_start_event(seq=5, message_id="msg-2", run_id="run-2"),
            message_text_delta_event(seq=6, text="two", message_id="msg-2"),
            message_text_finish_event(seq=7, text="two", message_id="msg-2"),
            message_finish_event(seq=8, message_id="msg-2"),
            lifecycle_completed_event(seq=9),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            streams = [message async for message in thread.messages]

    assert [stream.message_id for stream in streams] == ["msg-1", "msg-2"]
    assert [await stream.text for stream in streams] == ["one", "two"]


async def test_messages_ignores_nested_namespace_for_root_projection():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            message_start_event(seq=1, namespace=["child:1"], message_id="nested"),
            message_text_delta_event(seq=2, namespace=["child:1"], text="nested"),
            message_finish_event(seq=3, namespace=["child:1"]),
            lifecycle_completed_event(seq=4),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            streams = [message async for message in thread.messages]

    assert streams == []


async def test_messages_error_event_fails_active_stream():
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            message_start_event(seq=1, message_id="msg-1"),
            message_error_event(seq=2, message="model failed", message_id="msg-1"),
            lifecycle_completed_event(seq=3),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            streams = [message async for message in thread.messages]

    assert len(streams) == 1
    with pytest.raises(RuntimeError, match="model failed"):
        await streams[0].output


async def test_messages_concurrent_same_run_id_route_independently():
    """Two messages sharing a run_id must route to independent streams.

    The old `_message_route_key` keyed on `run_id` when present, so both
    message-start events mapped to the same `active` slot and the second
    overwrote the first. Subsequent deltas and finish events all routed to
    the wrong (or missing) stream.
    """
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            # Both messages share run_id="run-1" (same agent turn)
            message_start_event(seq=1, message_id="msg-A", run_id="run-1"),
            message_start_event(seq=2, message_id="msg-B", run_id="run-1"),
            message_text_delta_event(seq=3, text="alpha", message_id="msg-A"),
            message_text_delta_event(seq=4, text="beta", message_id="msg-B"),
            message_finish_event(seq=5, message_id="msg-A"),
            message_finish_event(seq=6, message_id="msg-B"),
            lifecycle_completed_event(seq=7),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            streams = [msg async for msg in thread.messages]

    assert [s.message_id for s in streams] == ["msg-A", "msg-B"]
    assert [await s.text for s in streams] == ["alpha", "beta"]


async def test_messages_orphan_delta_without_matching_key_is_dropped():
    """A delta whose message_id doesn't match any active stream must be dropped.

    The old code fell back to routing the event to the only active stream when
    `len(active) == 1`, causing orphan/mismatched deltas to silently corrupt
    an unrelated stream's content.
    """
    fake = FakeServer()
    fake.script(
        [
            lifecycle_started_event(seq=0),
            message_start_event(seq=1, message_id="msg-A"),
            # Delta with a mismatched message_id — must be dropped, not routed to msg-A.
            message_text_delta_event(seq=2, text="orphan", message_id="msg-UNKNOWN"),
            message_text_delta_event(seq=3, text="real", message_id="msg-A"),
            message_finish_event(seq=4, message_id="msg-A"),
            lifecycle_completed_event(seq=5),
        ]
    )
    asgi = httpx.ASGITransport(app=fake.app)
    async with httpx.AsyncClient(transport=asgi, base_url="http://test") as raw:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(thread_id="t-1", assistant_id="agent") as thread:
            await thread.run.start(input={})
            streams = [msg async for msg in thread.messages]

    assert len(streams) == 1
    # Only the correctly-keyed delta "real" must appear; "orphan" must be dropped.
    assert await streams[0].text == "real"
