"""Unit tests for Workstream 4C: Mid-Run Cancellation (DELETE /v1/runs/{id})."""

import asyncio
import json
import pytest
from httpx import AsyncClient, ASGITransport

import server
from core.models import Message, StreamEvent, StreamEventType
from server import app


class _SessionStoreStub:
    def load_session(self, session_id): return None
    def save_session(self, session): pass


def _sse_events(response_text: str):
    return [
        json.loads(line.removeprefix("data: "))
        for line in response_text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


@pytest.mark.asyncio
async def test_cancel_nonexistent_run_returns_404():
    """Verify that attempting to cancel an unknown run returns a 404 error."""
    server.active_run_event_queues.clear()
    server.active_run_tasks.clear()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.delete("/v1/runs/non_existent_run_99999")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_cancel_active_run_emits_cancelled_event(monkeypatch):
    """Verify that deleting an in-flight run cancels the background task and emits run.cancelled."""
    cancel_entered = asyncio.Event()

    async def slow_stream(self, **kwargs):
        yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta="Starting long task...")
        cancel_entered.set()
        try:
            await asyncio.sleep(10.0)  # Long running task to be aborted
            yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta="Finished")
        except asyncio.CancelledError:
            raise

    monkeypatch.setattr(server, "SessionStore", _SessionStoreStub)
    monkeypatch.setattr(server, "MemoryStore", lambda: object())
    monkeypatch.setattr(server, "_get_provider_instance", lambda *_: (object(), "gemini-flash-latest", "gemini"))
    monkeypatch.setattr(server, "_build_server_tool_registry", lambda **_: object())
    monkeypatch.setattr(server.ReActEngine, "run_turn_stream", slow_stream)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        create_resp = await ac.post("/v1/runs", json={
            "input": "Run long task",
            "model": "gemini-flash-latest",
            "session_id": "aich_cancel_test",
        })
        assert create_resp.status_code == 200
        run_id = create_resp.json()["run_id"]

        # Wait until runner has started
        async def cancel_after_start():
            await cancel_entered.wait()
            del_resp = await ac.delete(f"/v1/runs/{run_id}")
            assert del_resp.status_code == 200
            assert del_resp.json()["status"] == "cancelling"

        asyncio.create_task(cancel_after_start())

        # Stream events and verify run.cancelled is received
        events_resp = await ac.get(f"/v1/runs/{run_id}/events")
        assert events_resp.status_code == 200
        events = _sse_events(events_resp.text)

        cancelled_events = [e for e in events if e.get("event") == "run.cancelled"]
        assert len(cancelled_events) == 1
        assert cancelled_events[0]["status"] == "cancelled"
        assert cancelled_events[0]["run_id"] == run_id


@pytest.mark.asyncio
async def test_host_mode_cancel_one_run_does_not_stop_other_concurrent_runs(monkeypatch):
    """Regression test for B-741: stopping Chat A in Host mode must never cancel Chat B.

    Covers both failure modes in Host mode:
    1. SSE stream for Run A closes before DELETE /v1/runs/{run_a} arrives (e.g. Tauri abortRun).
       Run A's background task must still be cancelled by exact run_id, while Run B keeps running.
    2. A stale/duplicate DELETE /v1/runs/{run_a} arriving after Run A is cleaned up (when Run B is
       the sole remaining run and shares the same 10-digit timestamp prefix) must return 404 and
       never fall back to cancelling Run B.
    """
    monkeypatch.setenv("VALSTORM_AGENT_MODE", "host")
    server.active_run_event_queues.clear()
    server.active_run_tasks.clear()
    server.active_chat_runs.clear()
    server.active_run_tenants.clear()

    gate_a = asyncio.Event()
    gate_b = asyncio.Event()
    started_a = asyncio.Event()
    started_b = asyncio.Event()

    async def slow_stream(self, **kwargs):
        user_msg = kwargs.get("user_input", "")
        if "Chat A" in user_msg:
            started_a.set()
            yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta="Working on A...")
            await asyncio.wait_for(gate_a.wait(), timeout=5.0)
            yield StreamEvent(
                event_type=StreamEventType.TURN_COMPLETE,
                message=Message(role="assistant", content="Done A"),
            )
        else:
            started_b.set()
            yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta="Working on B...")
            await asyncio.wait_for(gate_b.wait(), timeout=5.0)
            yield StreamEvent(
                event_type=StreamEventType.TURN_COMPLETE,
                message=Message(role="assistant", content="Done B"),
            )

    monkeypatch.setattr(server, "SessionStore", _SessionStoreStub)
    monkeypatch.setattr(server, "MemoryStore", lambda: object())
    monkeypatch.setattr(server, "_get_provider_instance", lambda *_: (object(), "gemini-flash-latest", "gemini"))
    monkeypatch.setattr(server, "_build_server_tool_registry", lambda **_: object())
    monkeypatch.setattr(server.ReActEngine, "run_turn_stream", slow_stream)

    # Same 10-digit millisecond timestamp prefix (1796659532) — realistic when 2 chats start within ~16 min
    run_a = "run_1796659532100_aaaaaa"
    run_b = "run_1796659532200_bbbbbb"

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp_a = await ac.post("/v1/runs", json={
            "input": "Long task for Chat A",
            "run_id": run_a,
            "chat_id": "aich_chat_a",
            "session_id": "aich_chat_a",
        })
        resp_b = await ac.post("/v1/runs", json={
            "input": "Long task for Chat B",
            "run_id": run_b,
            "chat_id": "aich_chat_b",
            "session_id": "aich_chat_b",
        })
        assert resp_a.status_code == 200
        assert resp_b.status_code == 200

        await asyncio.wait_for(started_a.wait(), timeout=2.0)
        await asyncio.wait_for(started_b.wait(), timeout=2.0)

        # Simulate Client A closing its SSE stream first (only Run B left in active_run_event_queues)
        server.active_run_event_queues.pop(run_a, None)
        assert list(server.active_run_event_queues.keys()) == [run_b]

        # DELETE /v1/runs/{run_a} must cancel Run A's task and NEVER touch Run B
        del_a = await ac.delete(f"/v1/runs/{run_a}")
        assert del_a.status_code == 200
        assert del_a.json()["run_id"] == run_a

        # Give Run A's task a tick to process cancellation and clean up
        await asyncio.sleep(0.05)
        assert run_a not in server.active_run_tasks
        assert run_b in server.active_run_tasks
        assert not server.active_run_tasks[run_b].done()

        # A stale/duplicate DELETE for run_a while only run_b is active must return 404 (not hijack run_b)
        stale_del = await ac.delete(f"/v1/runs/{run_a}")
        assert stale_del.status_code == 404
        assert not server.active_run_tasks[run_b].done()

        # Release Run B and verify it completes cleanly without cancellation
        gate_b.set()
        events_b_resp = await ac.get(f"/v1/runs/{run_b}/events")
        assert events_b_resp.status_code == 200
        events_b = _sse_events(events_b_resp.text)
        assert not any(e.get("event") == "run.cancelled" for e in events_b)
        completed_b = [e for e in events_b if e.get("event") == "run.completed"]
        assert len(completed_b) == 1
        assert completed_b[0]["output"] == "Done B"


@pytest.mark.asyncio
async def test_host_mode_cancel_by_chat_id_only_stops_target_chat(monkeypatch):
    """Cancelling by chat_id in Host mode must stop only that chat and leave sibling chats running."""
    monkeypatch.setenv("VALSTORM_AGENT_MODE", "host")
    server.active_run_event_queues.clear()
    server.active_run_tasks.clear()
    server.active_chat_runs.clear()
    server.active_run_tenants.clear()

    gate_a = asyncio.Event()
    gate_b = asyncio.Event()
    started_a = asyncio.Event()
    started_b = asyncio.Event()

    async def slow_stream(self, **kwargs):
        user_msg = kwargs.get("user_input", "")
        if "Alpha" in user_msg:
            started_a.set()
            await asyncio.wait_for(gate_a.wait(), timeout=5.0)
            yield StreamEvent(
                event_type=StreamEventType.TURN_COMPLETE,
                message=Message(role="assistant", content="Alpha done"),
            )
        else:
            started_b.set()
            await asyncio.wait_for(gate_b.wait(), timeout=5.0)
            yield StreamEvent(
                event_type=StreamEventType.TURN_COMPLETE,
                message=Message(role="assistant", content="Beta done"),
            )

    monkeypatch.setattr(server, "SessionStore", _SessionStoreStub)
    monkeypatch.setattr(server, "MemoryStore", lambda: object())
    monkeypatch.setattr(server, "_get_provider_instance", lambda *_: (object(), "gemini-flash-latest", "gemini"))
    monkeypatch.setattr(server, "_build_server_tool_registry", lambda **_: object())
    monkeypatch.setattr(server.ReActEngine, "run_turn_stream", slow_stream)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp_a = await ac.post("/v1/runs", json={
            "input": "Alpha task",
            "chat_id": "aich_alpha",
            "session_id": "aich_alpha",
        })
        resp_b = await ac.post("/v1/runs", json={
            "input": "Beta task",
            "chat_id": "aich_beta",
            "session_id": "aich_beta",
        })
        run_a = resp_a.json()["run_id"]
        run_b = resp_b.json()["run_id"]

        await asyncio.wait_for(started_a.wait(), timeout=2.0)
        await asyncio.wait_for(started_b.wait(), timeout=2.0)

        del_alpha = await ac.delete("/v1/runs/aich_alpha")
        assert del_alpha.status_code == 200
        assert del_alpha.json()["run_id"] == run_a

        events_a = _sse_events((await ac.get(f"/v1/runs/{run_a}/events")).text)
        assert any(e.get("event") == "run.cancelled" for e in events_a)

        # Beta must still be alive and complete normally
        assert run_b in server.active_run_tasks
        assert not server.active_run_tasks[run_b].done()
        gate_b.set()
        events_b = _sse_events((await ac.get(f"/v1/runs/{run_b}/events")).text)
        assert any(e.get("event") == "run.completed" and e.get("output") == "Beta done" for e in events_b)

