from __future__ import annotations

import asyncio
import inspect
import sys
import time
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

SRC = Path(__file__).resolve().parents[1] / "src"


@dataclass
class _TestPtcConfig:
    timeout: float = 2.0
    max_output_chars: int = 20000
    max_result_bytes: int = 256 * 1024
    max_memory_mb: int = 128
    max_sessions: int = 8
    idle_ttl: float = 1800.0
    max_host_calls: int = 200
    max_side_effect_calls: int = 8
    max_callback_invocations: int = 1000


if "entari_plugin_llm" not in sys.modules:
    package = types.ModuleType("entari_plugin_llm")
    package.__path__ = [str(SRC / "entari_plugin_llm")]
    sys.modules["entari_plugin_llm"] = package
if "entari_plugin_llm.sessions" not in sys.modules:
    sessions = types.ModuleType("entari_plugin_llm.sessions")
    sessions.SessionInfo = object
    sys.modules["entari_plugin_llm.sessions"] = sessions
if "entari_plugin_llm.config" not in sys.modules:
    config = types.ModuleType("entari_plugin_llm.config")
    config.PTCConfig = _TestPtcConfig
    config._conf = SimpleNamespace(tools={}, ptc=_TestPtcConfig())
    sys.modules["entari_plugin_llm.config"] = config
elif not hasattr(sys.modules["entari_plugin_llm.config"], "PTCConfig"):
    sys.modules["entari_plugin_llm.config"].PTCConfig = _TestPtcConfig
if "entari_plugin_llm.log" not in sys.modules:
    log = types.ModuleType("entari_plugin_llm.log")
    log.logger = MagicMock()
    sys.modules["entari_plugin_llm.log"] = log

from arclet.letoderea import Contexts

from entari_plugin_llm.ptc.session_runtime import (
    PTCRuntime,
    PTCSessionRecord,
    get_ptc_runtime,
    set_ptc_runtime,
)


@dataclass
class FakeSessionInfo:
    user_id: int | str
    session_id: str


class FakeSandboxState:
    def __init__(self) -> None:
        self.created: list[FakeSandbox] = []
        self.closed: list[int] = []
        self.runs: list[tuple[int, int, str]] = []
        self.handler: Any = None
        self.active = 0
        self.peak = 0

    def factory(self, config: Any, bridge: Any, get_guard: Any) -> FakeSandbox:
        sandbox = FakeSandbox(self, config, bridge, get_guard)
        self.created.append(sandbox)
        return sandbox


class FakeSandbox:
    def __init__(self, state: FakeSandboxState, config: Any, bridge: Any, get_guard: Any) -> None:
        self.state = state
        self.config = config
        self.bridge = bridge
        self.get_guard = get_guard
        self.id = len(state.created)
        self.closed = False
        self.history: list[str] = []
        self.vars: dict[str, Any] = {}

    async def simple_run(self, code: str) -> tuple[str, bool]:
        self.history.append(code)
        return f"{self.id}:{len(self.history)}:{code}", False

    async def run(self, guard: Any, code: str) -> tuple[str, bool]:
        self.state.runs.append((self.id, guard.epoch, code))
        self.state.active += 1
        self.state.peak = max(self.state.peak, self.state.active)
        try:
            if self.state.handler is not None:
                result = self.state.handler(self, guard, code)
                if inspect.isawaitable(result):
                    result = await result
                if isinstance(result, tuple):
                    return result
                return str(result), False
            return await self.simple_run(code)
        finally:
            self.state.active -= 1

    async def close(self) -> None:
        self.closed = True
        self.state.closed.append(self.id)


def _context() -> Contexts:
    ctx = Contexts()
    ctx["marker"] = "ctx"
    return ctx


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.02)


class PtcRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.state = FakeSandboxState()
        self.runtime: PTCRuntime | None = None

    async def asyncTearDown(self) -> None:
        if self.runtime is not None:
            await self.runtime.close()

    def make_runtime(self, **overrides: Any) -> tuple[PTCRuntime, _TestPtcConfig]:
        config = _TestPtcConfig(**overrides)
        self.runtime = PTCRuntime(config, object(), sandbox_factory=self.state.factory)
        return self.runtime, config

    async def test_same_session_persists_and_users_are_isolated(self) -> None:
        runtime, _ = self.make_runtime()
        a = FakeSessionInfo("u1", "s1")
        b = FakeSessionInfo("u2", "s2")
        ctx = _context()
        executors = {"echo": object()}

        first = await runtime.execute("x=1", session=None, llm_session=a, context=ctx, executors=executors)
        second = await runtime.execute("print(x)", session=None, llm_session=a, context=ctx, executors=executors)
        other = await runtime.execute("x=2", session=None, llm_session=b, context=ctx, executors=executors)

        self.assertEqual(first, "0:1:x=1")
        self.assertEqual(second, "0:2:print(x)")
        self.assertEqual(other, "1:1:x=2")
        self.assertEqual(len(self.state.created), 2)
        guard = self.state.created[0].get_guard()
        self.assertIsNone(guard)  # guard cleared after execute
        self.assertEqual(self.state.runs[0][1], 1)
        self.assertEqual(self.state.runs[1][1], 2)
        self.assertEqual(self.state.runs[2][1], 1)

        ephemeral1 = await runtime.execute("x=9", session=None, llm_session=None, context=ctx, executors=executors)
        ephemeral2 = await runtime.execute("x=8", session=None, llm_session=None, context=ctx, executors=executors)
        self.assertEqual(ephemeral1, "2:1:x=9")
        self.assertEqual(ephemeral2, "3:1:x=8")
        self.assertTrue(self.state.created[2].closed)
        self.assertTrue(self.state.created[3].closed)
        self.assertEqual(set(runtime._records.keys()), {("u1", "s1"), ("u2", "s2")})

        guard_values: list[Any] = []

        async def inspect_guard(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            guard_values.append(guard)
            return await sandbox.simple_run(code)

        self.state.handler = inspect_guard
        await runtime.execute("check", session="session-obj", llm_session=a, context=ctx, executors=executors)
        guard = guard_values[0]
        self.assertEqual(guard.session, "session-obj")
        self.assertEqual(guard.llm_session, a)
        self.assertEqual(guard.context, ctx)
        self.assertEqual(guard.executors, executors)

    async def test_lock_serializes_and_wait_counts_toward_timeout(self) -> None:
        runtime, _ = self.make_runtime(timeout=0.2)
        info = FakeSessionInfo("u1", "s1")
        ctx = _context()
        executors: dict[str, Any] = {}
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocking(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            if code == "block":
                started.set()
                await release.wait()
                return "blocked-done", False
            await asyncio.sleep(0.02)
            return await sandbox.simple_run(code)

        self.state.handler = blocking
        first_task = asyncio.create_task(
            runtime.execute("block", session=None, llm_session=info, context=ctx, executors=executors)
        )
        await started.wait()

        began = time.monotonic()
        busy = await runtime.execute("second", session=None, llm_session=info, context=ctx, executors=executors)
        elapsed = time.monotonic() - began
        self.assertIn("PTC 会话繁忙", busy)
        self.assertGreaterEqual(elapsed, 0.1)
        self.assertLess(elapsed, 1.0)
        self.assertEqual(len(self.state.created), 1)

        release.set()
        self.assertEqual(await first_task, "blocked-done")

        first = await runtime.execute("a", session=None, llm_session=info, context=ctx, executors=executors)
        second = await runtime.execute("b", session=None, llm_session=info, context=ctx, executors=executors)
        self.assertTrue(first.endswith(":a"))
        self.assertTrue(second.endswith(":b"))
        self.assertEqual(self.state.peak, 1)

    async def test_reentrant_execute_rejected(self) -> None:
        runtime, _ = self.make_runtime()
        info = FakeSessionInfo("u1", "s1")
        ctx = _context()
        nested_results: list[str] = []

        async def reenter(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            nested = await runtime.execute(
                "nested",
                session=guard.session,
                llm_session=guard.llm_session,
                context=guard.context,
                executors=guard.executors,
            )
            nested_results.append(nested)
            return "outer", False

        self.state.handler = reenter
        result = await runtime.execute("outer", session=None, llm_session=info, context=ctx, executors={})
        self.assertEqual(result, "outer")
        self.assertEqual(nested_results, ["禁止嵌套 PTC 执行"])
        self.assertEqual(len(self.state.created), 1)

    async def test_reset_clears_and_busy_reset_does_not_interrupt_running_feed(self) -> None:
        runtime, _ = self.make_runtime(timeout=0.2)
        info = FakeSessionInfo("u1", "s1")
        ctx = _context()
        key = ("u1", "s1")

        lost_once = True

        async def state_lost_handler(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            nonlocal lost_once
            if lost_once:
                lost_once = False
                return "first failed", True
            return await sandbox.simple_run(code)

        self.state.handler = state_lost_handler
        await runtime.execute("x=1", session=None, llm_session=info, context=ctx, executors={})
        self.assertTrue(runtime._records[key].state_reset_pending)
        old_sandbox = self.state.created[0]
        reset_text = await runtime.reset(llm_session=info)
        self.assertIn("已重置", reset_text)
        self.assertTrue(old_sandbox.closed)
        runtime._records[key].state_reset_pending = False
        self.assertNotIn(key, runtime._pending_notices)
        fresh = await runtime.execute("y=2", session=None, llm_session=info, context=ctx, executors={})
        self.assertNotIn("状态已重置", fresh)
        self.assertEqual(len(self.state.created), 2)
        self.assertTrue(any(sandbox_id == 1 for sandbox_id, _, _ in self.state.runs))

        # Busy reset waits but must not interrupt the running execute.
        started = asyncio.Event()
        release = asyncio.Event()
        block_sandbox: list[FakeSandbox] = []

        async def blocking(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            block_sandbox.append(sandbox)
            if code == "block":
                started.set()
                await release.wait()
                return "finished", False
            return await sandbox.simple_run(code)

        self.state.handler = blocking
        execute_task = asyncio.create_task(
            runtime.execute("block", session=None, llm_session=info, context=ctx, executors={})
        )
        await started.wait()
        busy = await runtime.reset(llm_session=info)
        self.assertIn("繁忙", busy)
        self.assertFalse(execute_task.done())
        self.assertFalse(block_sandbox[0].closed)
        release.set()
        self.assertEqual(await execute_task, "finished")
        self.assertFalse(block_sandbox[0].closed)
        again = await runtime.reset(llm_session=info)
        self.assertIn("已重置", again)
        self.assertTrue(block_sandbox[0].closed)

    async def test_timeout_state_lost_sets_next_turn_notice_and_discards_sandbox(self) -> None:
        runtime, _ = self.make_runtime()
        info = FakeSessionInfo("u1", "s1")
        ctx = _context()
        calls = 0

        async def handler(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return "Execution timed out.", True
            return await sandbox.simple_run(code)

        self.state.handler = handler
        first = await runtime.execute("x=1", session=None, llm_session=info, context=ctx, executors={})
        self.assertIn("timed out", first)
        self.assertTrue(self.state.created[0].closed)
        self.assertIsNone(runtime._records[("u1", "s1")].sandbox)
        self.assertTrue(runtime._records[("u1", "s1")].state_reset_pending)

        second = await runtime.execute("x", session=None, llm_session=info, context=ctx, executors={})
        self.assertTrue(second.startswith("PTC 沙箱状态已重置"))
        self.assertIn("1:1:x", second)
        self.assertFalse(runtime._records[("u1", "s1")].state_reset_pending)

        third = await runtime.execute("y", session=None, llm_session=info, context=ctx, executors={})
        self.assertNotIn("状态已重置", third)
        self.assertEqual(len(self.state.created), 2)

    async def test_lru_evicts_idle_only_and_notice_only_to_evicted_user(self) -> None:
        runtime, _ = self.make_runtime(max_sessions=2)
        a = FakeSessionInfo("u1", "a")
        b = FakeSessionInfo("u2", "b")
        c = FakeSessionInfo("u3", "c")
        ctx = _context()
        await runtime.execute("a1", session=None, llm_session=a, context=ctx, executors={})
        await asyncio.sleep(0.01)

        started = asyncio.Event()
        release = asyncio.Event()

        async def blocking_b(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            if code == "block":
                started.set()
                await release.wait()
                return "b-done", False
            return await sandbox.simple_run(code)

        self.state.handler = blocking_b
        b_task = asyncio.create_task(
            runtime.execute("block", session=None, llm_session=b, context=ctx, executors={})
        )
        await started.wait()
        await asyncio.sleep(0.01)

        c_result = await runtime.execute("c1", session=None, llm_session=c, context=ctx, executors={})
        await asyncio.sleep(0)
        self.assertTrue(c_result.startswith("2:1:c1"))
        self.assertTrue(self.state.created[0].closed)
        self.assertFalse(self.state.created[1].closed)
        self.assertIn(("u1", "a"), runtime._pending_notices)
        self.assertNotIn(("u2", "b"), runtime._pending_notices)

        release.set()
        self.assertEqual(await b_task, "b-done")
        self.assertFalse(self.state.created[1].closed)

        a_result = await runtime.execute("a2", session=None, llm_session=a, context=ctx, executors={})
        self.assertTrue(a_result.startswith("PTC 会话因数量上限被回收，之前的变量已清空"))
        self.assertIn("3:1:a2", a_result)
        a_again = await runtime.execute("a3", session=None, llm_session=a, context=ctx, executors={})
        self.assertNotIn("回收", a_again)
        b_result = await runtime.execute("b2", session=None, llm_session=b, context=ctx, executors={})
        self.assertNotIn("回收", b_result)
        self.assertTrue(b_result.startswith("1:1:b2"))

    async def test_capacity_full_with_busy_sessions_rejects_without_eviction(self) -> None:
        runtime, _ = self.make_runtime(max_sessions=1)
        a = FakeSessionInfo("u1", "a")
        b = FakeSessionInfo("u2", "b")
        ctx = _context()
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocking(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            if code == "block":
                started.set()
                await release.wait()
                return "a-done", False
            return await sandbox.simple_run(code)

        self.state.handler = blocking
        a_task = asyncio.create_task(
            runtime.execute("block", session=None, llm_session=a, context=ctx, executors={})
        )
        await started.wait()
        result = await runtime.execute("b1", session=None, llm_session=b, context=ctx, executors={})
        self.assertIn("繁忙", result)
        self.assertEqual(len(self.state.created), 1)
        self.assertFalse(self.state.created[0].closed)
        self.assertNotIn(("u1", "a"), runtime._pending_notices)
        self.assertNotIn(("u2", "b"), runtime._records)
        release.set()
        self.assertEqual(await a_task, "a-done")

        b_result = await runtime.execute("b2", session=None, llm_session=b, context=ctx, executors={})
        self.assertTrue(b_result.startswith("1:1:b2"))
        await asyncio.sleep(0)
        self.assertTrue(self.state.created[0].closed)
        self.assertIn(("u1", "a"), runtime._pending_notices)

    async def test_ttl_eviction_notice_close_and_background_cleanup(self) -> None:
        runtime, config = self.make_runtime(idle_ttl=0.05)
        info = FakeSessionInfo("u1", "s1")
        key = ("u1", "s1")
        ctx = _context()
        await runtime.execute("x", session=None, llm_session=info, context=ctx, executors={})
        runtime._records[key].last_used = time.monotonic() - 1.0
        evicted = runtime.evict_idle()
        self.assertEqual(evicted, [key])
        await asyncio.sleep(0)
        self.assertTrue(self.state.created[0].closed)
        self.assertIn(key, runtime._pending_notices)
        result = await runtime.execute("y", session=None, llm_session=info, context=ctx, executors={})
        self.assertIn("空闲", result)
        self.assertNotIn(key, runtime._pending_notices)

        busy = FakeSessionInfo("u2", "s2")
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocking(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            if code == "block":
                started.set()
                await release.wait()
                return "done", False
            return await sandbox.simple_run(code)

        self.state.handler = blocking
        task = asyncio.create_task(runtime.execute("block", session=None, llm_session=busy, context=ctx, executors={}))
        await started.wait()
        runtime._records[("u2", "s2")].last_used = time.monotonic() - 1.0
        self.assertEqual(runtime.evict_idle(), [])
        release.set()
        self.assertEqual(await task, "done")

        bg_info = FakeSessionInfo("u3", "s3")
        bg_key = ("u3", "s3")
        await runtime.execute("bg", session=None, llm_session=bg_info, context=ctx, executors={})
        runtime._records[bg_key].last_used = time.monotonic() - 1.0
        await runtime.start()
        await runtime.start()
        await _wait_until(lambda: bg_key not in runtime._records, timeout=2.5)
        self.assertIn(bg_key, runtime._pending_notices)
        await runtime.close()
        self.runtime = None
        self.assertEqual(runtime._records.keys(), [])
        self.assertEqual(runtime._pending_notices, {})
        self.assertTrue(self.state.created[-1].closed)

        runtime2, _ = self.make_runtime(idle_ttl=0.05)
        self.state.handler = None
        await runtime2.execute("x", session=None, llm_session=bg_info, context=ctx, executors={})
        await runtime2.close()
        self.runtime = None
        self.assertTrue(self.state.created[-1].closed)
        self.assertEqual(runtime2._records.keys(), [])
        self.assertEqual(runtime2._pending_notices, {})

    async def test_guard_finally_cleans_pending_host_tasks(self) -> None:
        runtime, _ = self.make_runtime()
        info = FakeSessionInfo("u1", "s1")
        ctx = _context()
        spawned: list[asyncio.Task[Any]] = []
        guards: list[Any] = []

        async def leak_task(sandbox: FakeSandbox, guard: Any, code: str) -> tuple[str, bool]:
            guards.append(guard)
            task = asyncio.create_task(asyncio.sleep(30))
            guard.host_tasks.add(task)
            await asyncio.sleep(0)
            spawned.append(task)
            if code == "fail":
                raise RuntimeError("boom")
            return "ok", False

        self.state.handler = leak_task
        self.assertEqual(
            await runtime.execute("ok", session=None, llm_session=info, context=ctx, executors={}),
            "ok",
        )
        self.assertTrue(spawned[0].done())
        self.assertTrue(spawned[0].cancelled())
        self.assertFalse(guards[0].active)
        self.assertTrue(guards[0].cancel_token.cancelled)
        self.assertEqual(guards[0].host_tasks, set())
        record = runtime._records[("u1", "s1")]
        self.assertIsNone(record.guard)
        self.assertIsNone(record.holder)
        self.assertFalse(record.lock.locked())

        failed = await runtime.execute("fail", session=None, llm_session=info, context=ctx, executors={})
        self.assertIn("boom", failed)
        self.assertTrue(spawned[1].done())
        self.assertTrue(spawned[1].cancelled())
        self.assertIsNone(record.guard)
        self.assertIsNone(record.holder)
        self.assertFalse(record.lock.locked())
        self.assertEqual(await runtime.execute("after", session=None, llm_session=info, context=ctx, executors={}), "ok")

    async def test_get_set_runtime_and_reset_missing(self) -> None:
        previous = get_ptc_runtime()
        runtime, _ = self.make_runtime()
        set_ptc_runtime(runtime)
        self.assertIs(get_ptc_runtime(), runtime)
        set_ptc_runtime(None)
        self.assertIsNone(get_ptc_runtime())
        set_ptc_runtime(previous)
        info = FakeSessionInfo("u1", "missing")
        self.assertIn("已重置", await runtime.reset(llm_session=info))
        self.assertIsInstance(PTCSessionRecord(key=("u1", "x"), sandbox=None), PTCSessionRecord)


if __name__ == "__main__":
    unittest.main()
