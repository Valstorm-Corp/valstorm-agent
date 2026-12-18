"""Cross-replica Redis run metadata, SSE event streaming, and cancellation bus.

In multi-replica AKS deployments (`replicas >= 2`), `POST /v1/runs` can land on
Pod A while `GET /v1/runs/{run_id}/events` or `DELETE /v1/runs/{run_id}` lands
on Pod B. This module mirrors run lifecycle events to a short-TTL Redis List
paired with a Redis Pub/Sub wakeup channel so any replica can stream events in
exact order without race conditions, enforce tenant ownership, and cancel
in-flight runs across pods.

When `REDIS_URL` is unset (e.g. local desktop daemon or offline unit tests), all
operations degrade gracefully to no-ops and the server uses its local in-process
`asyncio.Queue` dictionaries as before.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
from typing import Any, AsyncIterator, Dict, Optional, Tuple

logger = logging.getLogger("vsagent.run_event_bus")

DONE_SENTINEL_KEY = "__vsagent_stream_done__"
DEFAULT_RUN_TTL_SEC = int(os.environ.get("VALSTORM_RUN_EVENT_TTL_SEC", "1800"))


class RedisRunEventBus:
    """Async Redis-backed event bus for multi-replica agent runs."""

    def __init__(self, redis_url: Optional[str] = None, ttl_sec: int = DEFAULT_RUN_TTL_SEC):
        self._explicit_url = redis_url
        self._ttl_sec = ttl_sec
        self._client: Any = None
        self._client_loop: Any = None
        self._injected_client: bool = False
        self._pod_name = os.environ.get("HOSTNAME") or socket.gethostname()
        # Process-local waiters for browser/client tool RPC results: (run_id, request_id) -> Future
        self._local_client_rpc_futures: Dict[Tuple[str, str], asyncio.Future] = {}
        # Buffer results that arrive slightly before waiter registration (e.g., ultra-fast loopback)
        self._local_client_rpc_results: Dict[Tuple[str, str], Dict[str, Any]] = {}

    @property
    def redis_url(self) -> str:
        if self._explicit_url is not None:
            return self._explicit_url.strip()
        return (os.environ.get("REDIS_URL") or "").strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.redis_url)

    def _key_meta(self, run_id: str) -> str:
        return f"vsagent:run:{run_id}:meta"

    def _key_events(self, run_id: str) -> str:
        return f"vsagent:run:{run_id}:events"

    def _key_notify(self, run_id: str) -> str:
        return f"vsagent:run:{run_id}:notify"

    def _key_cancel(self, run_id: str) -> str:
        return f"vsagent:run:{run_id}:cancel"

    def _key_chat(self, cid: str) -> str:
        return f"vsagent:chat_run:{cid}"

    def _key_client_rpc(self, run_id: str, request_id: str) -> str:
        return f"vsagent:client_rpc:{run_id}:{request_id}"

    def _key_client_rpc_notify(self, run_id: str, request_id: str) -> str:
        return f"vsagent:client_rpc_notify:{run_id}:{request_id}"

    def register_client_rpc_waiter(self, run_id: str, request_id: str) -> asyncio.Future:
        """Registers an in-process waiter Future for a client-side browser tool RPC response."""
        key = (run_id, request_id)
        loop = asyncio.get_running_loop()
        existing = self._local_client_rpc_futures.get(key)
        if existing is not None and not existing.done():
            return existing
        fut: asyncio.Future = loop.create_future()
        buffered = self._local_client_rpc_results.pop(key, None)
        if buffered is not None:
            fut.set_result(buffered)
        else:
            self._local_client_rpc_futures[key] = fut
        return fut

    async def publish_client_tool_result(
        self,
        run_id: str,
        request_id: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> bool:
        """Delivers a browser/client tool result to both process-local waiters and cross-replica Redis."""
        envelope: Dict[str, Any] = {
            "run_id": run_id,
            "request_id": request_id,
            "result": result if isinstance(result, dict) else ({"value": result} if result is not None else {}),
            "error": error,
            "received_at": time.time(),
        }
        key = (run_id, request_id)
        delivered_local = False
        fut = self._local_client_rpc_futures.pop(key, None)
        if fut is not None and not fut.done():
            fut.set_result(envelope)
            delivered_local = True
        else:
            self._local_client_rpc_results[key] = envelope
            # Cap buffer size to avoid unbounded memory growth on stale/abandoned requests
            if len(self._local_client_rpc_results) > 256:
                oldest_key = next(iter(self._local_client_rpc_results))
                self._local_client_rpc_results.pop(oldest_key, None)

        client = self._get_client()
        if client is None:
            return delivered_local or True

        try:
            data_key = self._key_client_rpc(run_id, request_id)
            notify_ch = self._key_client_rpc_notify(run_id, request_id)
            serialized = json.dumps(envelope, default=str)
            await client.set(data_key, serialized, ex=min(self._ttl_sec, 120))
            await client.publish(notify_ch, "ready")
            return True
        except Exception as exc:
            logger.warning("[%s] Failed to publish client RPC result to Redis: %s", run_id, exc)
            return delivered_local

    async def wait_client_tool_result(
        self,
        run_id: str,
        request_id: str,
        *,
        timeout_sec: float = 10.0,
    ) -> Optional[Dict[str, Any]]:
        """Awaits a browser/client tool result locally or across AKS replicas via Redis."""
        key = (run_id, request_id)
        fut = self._local_client_rpc_futures.get(key)
        if fut is None:
            fut = self.register_client_rpc_waiter(run_id, request_id)
        if fut.done():
            try:
                return fut.result()
            except Exception:
                return None

        client = self._get_client()
        if client is None:
            try:
                return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_sec)
            except asyncio.TimeoutError:
                return None
            finally:
                self._local_client_rpc_futures.pop(key, None)
                self._local_client_rpc_results.pop(key, None)

        data_key = self._key_client_rpc(run_id, request_id)
        notify_ch = self._key_client_rpc_notify(run_id, request_id)

        async def _wait_redis() -> Optional[Dict[str, Any]]:
            pubsub = client.pubsub()
            try:
                await pubsub.subscribe(notify_ch)
                raw = await client.get(data_key)
                if raw:
                    return json.loads(raw)
                deadline = time.monotonic() + timeout_sec
                while time.monotonic() < deadline:
                    remaining = max(0.05, min(0.5, deadline - time.monotonic()))
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=remaining)
                    if msg is not None:
                        raw = await client.get(data_key)
                        if raw:
                            return json.loads(raw)
                    await asyncio.sleep(0.02)
                raw = await client.get(data_key)
                if raw:
                    return json.loads(raw)
                return None
            except asyncio.CancelledError:
                return None
            except Exception as exc:
                logger.debug("[%s] Redis client RPC wait error: %s", run_id, exc)
                return None
            finally:
                try:
                    await pubsub.unsubscribe(notify_ch)
                    await pubsub.aclose()
                except Exception:
                    pass

        redis_task = asyncio.create_task(_wait_redis())
        try:
            done, pending = await asyncio.wait(
                {fut, redis_task},
                timeout=timeout_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                if p is redis_task:
                    p.cancel()
            if fut in done and not fut.cancelled():
                return fut.result()
            if redis_task in done and not redis_task.cancelled():
                return redis_task.result()
            return None
        finally:
            if not redis_task.done():
                redis_task.cancel()
            self._local_client_rpc_futures.pop(key, None)
            self._local_client_rpc_results.pop(key, None)

    def _get_client(self) -> Any:
        if self._injected_client and self._client is not None:
            return self._client
        url = self.redis_url
        if not url:
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if self._client is not None and self._client_loop is loop:
            return self._client

        try:
            import redis.asyncio as aioredis
        except ImportError:
            logger.warning("redis package not installed; cross-replica run bus disabled.")
            return None

        self._client = aioredis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=3.0,
            socket_timeout=5.0,
            health_check_interval=30,
        )
        self._client_loop = loop
        return self._client

    def set_client_for_testing(self, client: Any) -> None:
        """Injects a fake/mock async Redis client for deterministic unit tests."""
        self._client = client
        self._injected_client = client is not None
        try:
            self._client_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._client_loop = None
        if self._explicit_url is None and client is not None:
            self._explicit_url = "redis://mock"

    async def ping(self) -> bool:
        client = self._get_client()
        if client is None:
            return False
        try:
            return bool(await asyncio.wait_for(client.ping(), timeout=2.5))
        except Exception as exc:
            logger.debug("Redis ping failed: %s", exc)
            return False

    async def register_run(
        self,
        run_id: str,
        *,
        chat_id: Optional[str] = None,
        session_id: Optional[str] = None,
        owner_org: Optional[str] = None,
        owner_user: Optional[str] = None,
    ) -> bool:
        client = self._get_client()
        if client is None:
            return False
        meta = {
            "run_id": run_id,
            "pod": self._pod_name,
            "chat_id": chat_id,
            "session_id": session_id,
            "owner_org": owner_org,
            "owner_user": owner_user,
            "status": "running",
            "created_at": time.time(),
        }
        try:
            await client.set(self._key_meta(run_id), json.dumps(meta), ex=self._ttl_sec)
            for cid in (chat_id, session_id):
                if cid:
                    await client.set(self._key_chat(cid), run_id, ex=self._ttl_sec)
            return True
        except Exception as exc:
            logger.warning("[%s] Failed to register run in Redis: %s", run_id, exc)
            return False

    async def publish_event(self, run_id: str, item: Optional[Dict[str, Any]]) -> bool:
        client = self._get_client()
        if client is None:
            return False
        payload = json.dumps({DONE_SENTINEL_KEY: True} if item is None else item, default=str)
        try:
            events_key = self._key_events(run_id)
            await client.rpush(events_key, payload)
            await client.expire(events_key, self._ttl_sec)
            await client.publish(self._key_notify(run_id), "done" if item is None else "evt")
            return True
        except Exception as exc:
            logger.debug("[%s] Failed to publish run event to Redis: %s", run_id, exc)
            return False

    async def get_run_meta(self, run_id: str) -> Optional[Dict[str, Any]]:
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = await client.get(self._key_meta(run_id))
            if not raw:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.debug("[%s] Failed to read run meta from Redis: %s", run_id, exc)
            return None

    async def resolve_run_id(self, target_id: str) -> Optional[str]:
        client = self._get_client()
        if client is None or not target_id:
            return None
        try:
            if await client.exists(self._key_meta(target_id)):
                return target_id
            mapped = await client.get(self._key_chat(target_id))
            if mapped and await client.exists(self._key_meta(mapped)):
                return str(mapped)
        except Exception as exc:
            logger.debug("Redis resolve_run_id failed for %s: %s", target_id, exc)
        return None

    async def get_run_owner(self, run_id: str) -> Optional[Tuple[Optional[str], Optional[str]]]:
        meta = await self.get_run_meta(run_id)
        if not meta:
            return None
        owner_org = meta.get("owner_org")
        owner_user = meta.get("owner_user")
        if owner_org or owner_user:
            return (owner_org, owner_user)
        return None

    async def request_cancel(self, run_id: str) -> bool:
        client = self._get_client()
        if client is None:
            return False
        try:
            cancel_key = self._key_cancel(run_id)
            await client.set(cancel_key, "1", ex=self._ttl_sec)
            await client.publish(cancel_key, "cancel")
            return True
        except Exception as exc:
            logger.warning("[%s] Failed to publish cancel to Redis: %s", run_id, exc)
            return False

    async def watch_cancel(self, run_id: str, task: asyncio.Task) -> None:
        """Listens on Redis cancel channel so another replica can cancel `task`."""
        client = self._get_client()
        if client is None:
            return
        pubsub = None
        try:
            pubsub = client.pubsub()
            await pubsub.subscribe(self._key_cancel(run_id))
            if await client.get(self._key_cancel(run_id)):
                if not task.done():
                    task.cancel()
                return
            while not task.done():
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if msg is not None:
                    if not task.done():
                        logger.info("[%s] Received cross-replica cancel signal via Redis", run_id)
                        task.cancel()
                    return
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.debug("[%s] Redis cancel watcher stopped: %s", run_id, exc)
        finally:
            if pubsub is not None:
                try:
                    await pubsub.unsubscribe(self._key_cancel(run_id))
                    await pubsub.aclose()
                except Exception:
                    pass

    async def stream_events(
        self,
        run_id: str,
        *,
        keepalive_sec: float = 15.0,
        poll_interval_sec: float = 0.5,
    ) -> AsyncIterator[Optional[Dict[str, Any]]]:
        """Yields ordered event dicts for `run_id`, `None` on keepalive tick, and stops on terminal sentinel.

        Uses subscribe-before-drain (`SUBSCRIBE notify` then `LRANGE events cursor -1`)
        so zero events can be lost between initial read and live wakeups.
        """
        client = self._get_client()
        if client is None:
            return

        events_key = self._key_events(run_id)
        notify_ch = self._key_notify(run_id)
        pubsub = client.pubsub()
        cursor = 0
        last_activity = time.monotonic()

        try:
            await pubsub.subscribe(notify_ch)
            while True:
                batch = await client.lrange(events_key, cursor, -1)
                if batch:
                    cursor += len(batch)
                    last_activity = time.monotonic()
                    for raw in batch:
                        try:
                            parsed = json.loads(raw)
                        except Exception:
                            continue
                        if isinstance(parsed, dict) and parsed.get(DONE_SENTINEL_KEY) is True:
                            return
                        yield parsed
                    continue

                # Wait briefly for a pubsub wakeup; fall back to periodic poll + keepalive
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=poll_interval_sec)
                if msg is not None:
                    continue

                now = time.monotonic()
                if now - last_activity >= keepalive_sec:
                    last_activity = now
                    yield None
        finally:
            try:
                await pubsub.unsubscribe(notify_ch)
                await pubsub.aclose()
            except Exception:
                pass


class RunEventQueueProxy:
    """Wraps a local `asyncio.Queue` and mirrors every published event to RedisRunEventBus."""

    def __init__(self, run_id: str, bus: Optional[RedisRunEventBus] = None):
        self.run_id = run_id
        self._queue: asyncio.Queue = asyncio.Queue()
        self._bus = bus
        self._pending_tasks: set[asyncio.Task] = set()
        self._sentinel_pushed: bool = False

    def _schedule_publish(self, item: Any) -> None:
        if self._bus is None or not self._bus.is_configured:
            return
        try:
            loop = asyncio.get_running_loop()
            t = loop.create_task(self._bus.publish_event(self.run_id, item))
            self._pending_tasks.add(t)
            t.add_done_callback(self._pending_tasks.discard)
        except RuntimeError:
            pass

    async def put(self, item: Any) -> None:
        await self._queue.put(item)
        if self._bus is not None and self._bus.is_configured:
            await self._bus.publish_event(self.run_id, item)

    def put_nowait(self, item: Any) -> None:
        self._queue.put_nowait(item)
        self._schedule_publish(item)

    async def get(self) -> Any:
        return await self._queue.get()

    def get_nowait(self) -> Any:
        return self._queue.get_nowait()

    def empty(self) -> bool:
        return self._queue.empty()

    def qsize(self) -> int:
        return self._queue.qsize()


# Shared process-wide bus instance
run_event_bus = RedisRunEventBus()
