from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from arclet.entari import Session
from arclet.letoderea import Contexts
from tarina.lru import LRU

from ..config import PTCConfig
from ..event import ToolExecutors
from ..log import logger
from ..sessions import SessionInfo
from .sandbox import ExecutionGuard, PTCBridge, SandboxSession, load_eryx

SessionKey: TypeAlias = tuple[int | str | None, str]


class _FallbackCancelToken:
    def __init__(self) -> None:
        self._cancelled = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True


def _new_cancel_token() -> Any:
    try:
        return load_eryx().CancelToken()
    except Exception:
        return _FallbackCancelToken()


class _CapacityError(RuntimeError):
    pass


@dataclass
class PTCSessionRecord:
    key: SessionKey
    sandbox: SandboxSession | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    holder: asyncio.Task[Any] | None = None
    guard: ExecutionGuard | None = None
    last_used: float = 0.0
    epoch: int = 0
    state_reset_pending: bool = False


def _record_key(llm_session: SessionInfo | None) -> SessionKey | None:
    if llm_session is None:
        return None
    return llm_session.user_id, llm_session.session_id


def _with_notices(notices: list[str], text: str) -> str:
    if not notices:
        return text
    prefix = "\n".join(notices)
    if text:
        return f"{prefix}\n{text}"
    return prefix


class PTCRuntime:
    def __init__(
        self,
        config: PTCConfig,
        bridge: PTCBridge,
        *,
        sandbox_factory: Callable[..., SandboxSession] = SandboxSession,
    ) -> None:
        self.config = config
        self.bridge = bridge
        self._sandbox_factory = sandbox_factory
        self._records: LRU[SessionKey, PTCSessionRecord] = LRU(max(1, int(config.max_sessions)))
        self._pending_notices: dict[SessionKey, list[str]] = {}
        self._cleanup_task: asyncio.Task[Any] | None = None
        self._background_closes: set[asyncio.Task[Any]] = set()

    def _add_notice(self, key: SessionKey, message: str) -> None:
        self._pending_notices.setdefault(key, []).append(message)

    async def _close_sandbox(self, sandbox: SandboxSession | None) -> None:
        if sandbox is None:
            return
        try:
            await sandbox.close()
        except Exception:
            logger.exception("Failed to close PTC sandbox")

    def _schedule_close(self, sandbox: SandboxSession | None) -> None:
        if sandbox is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("PTC sandbox evicted without a running event loop to close it")
            return
        task = loop.create_task(self._close_sandbox(sandbox))
        self._background_closes.add(task)
        task.add_done_callback(self._background_closes.discard)

    def _rebuild_records(self, items: Iterable[tuple[SessionKey, PTCSessionRecord]]) -> None:
        # tarina.lru.LRU 的 pop/clear 不会同步内部 __size，手动删除后继续插入会误淘汰
        max_size = max(1, int(self.config.max_sessions))
        records: LRU[SessionKey, PTCSessionRecord] = LRU(max_size)
        for key, record in reversed(list(items)):
            records[key] = record
        self._records = records

    def _evict_record(self, record: PTCSessionRecord, message: str) -> None:
        self._rebuild_records((key, value) for key, value in self._records.items() if key != record.key)
        self._add_notice(record.key, message)
        self._schedule_close(record.sandbox)

    def _touch_record(self, record: PTCSessionRecord) -> None:
        if self._records.has_key(record.key):
            self._records[record.key] = record

    def _get_or_create_record(self, key: SessionKey) -> PTCSessionRecord:
        record = self._records.get(key, None)
        if record is not None:
            return record
        limit = max(1, int(self.config.max_sessions))
        while len(self._records) >= limit:
            oldest = next(
                (
                    candidate
                    for _, candidate in reversed(self._records.items())
                    if candidate.holder is None and not candidate.lock.locked()
                ),
                None,
            )
            if oldest is None:
                raise _CapacityError("PTC 会话繁忙：会话数量已达上限且没有可回收的空闲会话")
            self._evict_record(oldest, "PTC 会话因数量上限被回收，之前的变量已清空")
        record = PTCSessionRecord(key=key, last_used=time.monotonic())
        self._records[key] = record
        return record

    def _begin_notices(self, key: SessionKey | None, record: PTCSessionRecord) -> list[str]:
        if key is None:
            return []
        notices = self._pending_notices.pop(key, [])
        if record.state_reset_pending:
            notices.append("PTC 沙箱状态已重置，之前的变量已丢失")
            record.state_reset_pending = False
        return notices

    def _deadline(self, timeout: float) -> tuple[float, float]:
        loop = asyncio.get_running_loop()
        now = loop.time()
        timeout = max(0.0, float(timeout))
        return now + timeout + 2.0, now

    async def _cleanup_host_tasks(self, guard: ExecutionGuard, current_task: asyncio.Task[Any] | None) -> None:
        pending = [task for task in tuple(guard.host_tasks) if not task.done() and task is not current_task]
        for task in pending:
            task.cancel()
        if pending:
            try:
                await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=1.0)
            except (TimeoutError, asyncio.CancelledError):
                pass
            except Exception:
                logger.exception("Failed while waiting for PTC host tasks to cancel")
        guard.host_tasks.clear()

    async def execute(
        self,
        code: str,
        *,
        session: Session | None,
        llm_session: SessionInfo | None,
        context: Contexts,
        executors: ToolExecutors,
    ) -> str:
        loop = asyncio.get_running_loop()
        current_task = asyncio.current_task()
        deadline, started_at = self._deadline(self.config.timeout)
        timeout = max(0.0, float(self.config.timeout))
        key = _record_key(llm_session)
        notices: list[str] = []
        acquired = False
        guard: ExecutionGuard | None = None
        ephemeral_key = (None, "") if key is None else None

        record: PTCSessionRecord
        if key is not None:
            try:
                record = self._get_or_create_record(key)
            except _CapacityError as error:
                return str(error)
            if record.holder is current_task:
                return "禁止嵌套 PTC 执行"
        else:
            record = PTCSessionRecord(key=ephemeral_key or (None, ""), last_used=time.monotonic())
            record.holder = current_task

        wait_timeout = max(0.0, min(timeout, deadline - started_at))
        try:
            try:
                await asyncio.wait_for(record.lock.acquire(), timeout=wait_timeout)
                acquired = True
            except TimeoutError:
                return "PTC 会话繁忙：等待锁超时"

            record.holder = current_task
            record.last_used = time.monotonic()
            self._touch_record(record)

            if record.sandbox is None:
                try:
                    record.sandbox = self._sandbox_factory(self.config, self.bridge, lambda: record.guard)
                except Exception as error:
                    logger.exception("Failed to create PTC sandbox")
                    return _with_notices(notices, f"PTC 沙箱初始化失败：{type(error).__name__}: {error}")

            record.epoch += 1
            guard = ExecutionGuard(
                epoch=record.epoch,
                deadline=deadline,
                cancel_token=_new_cancel_token(),
                context=context,
                session=session,
                llm_session=llm_session,
                executors=executors,
            )
            if hasattr(guard, "host_loop"):
                guard.host_loop = loop
            if hasattr(guard, "max_host_calls"):
                guard.max_host_calls = self.config.max_host_calls
            if hasattr(guard, "max_side_effect_calls"):
                guard.max_side_effect_calls = self.config.max_side_effect_calls
            notices = self._begin_notices(key, record)
            record.guard = guard

            try:
                text, state_lost = await record.sandbox.run(guard, code)
            except asyncio.CancelledError:
                if guard.aborted or guard.cancel_token.cancelled:
                    text, state_lost = "PTC 执行已中止", True
                else:
                    raise
            except Exception as error:
                logger.exception("Unexpected PTC session runtime error")
                text, state_lost = f"PTC 执行失败：{type(error).__name__}: {error}", False

            if state_lost:
                old_sandbox = record.sandbox
                record.sandbox = None
                record.state_reset_pending = True
                await self._close_sandbox(old_sandbox)

            return _with_notices(notices, str(text))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.exception("Unexpected PTC runtime error")
            return _with_notices(notices, f"PTC 执行失败：{type(error).__name__}: {error}")
        finally:
            if guard is not None:
                guard.active = False
                try:
                    guard.cancel_token.cancel()
                except Exception:
                    pass
                await self._cleanup_host_tasks(guard, current_task)
            if record is not None:
                record.guard = None
                record.holder = None
                record.last_used = time.monotonic()
                self._touch_record(record)
                if ephemeral_key is not None and record.sandbox is not None:
                    sandbox, record.sandbox = record.sandbox, None
                    await self._close_sandbox(sandbox)
                if acquired and record.lock.locked():
                    record.lock.release()

    async def reset(self, *, llm_session: SessionInfo | None) -> str:
        key = _record_key(llm_session)
        if key is None:
            return "PTC 会话已重置，之前的变量已清空"
        record = self._records.get(key)
        if record is None:
            self._pending_notices.pop(key, None)
            return "PTC 会话已重置，之前的变量已清空"
        current_task = asyncio.current_task()
        if record.holder is current_task:
            return "禁止嵌套 PTC 执行"
        deadline, started_at = self._deadline(self.config.timeout)
        timeout = max(0.0, float(self.config.timeout))
        wait_timeout = max(0.0, min(timeout, deadline - started_at))
        try:
            await asyncio.wait_for(record.lock.acquire(), timeout=wait_timeout)
        except TimeoutError:
            return "PTC 会话繁忙：重置等待锁超时"
        try:
            record.holder = current_task
            sandbox, record.sandbox = record.sandbox, None
            record.guard = None
            record.state_reset_pending = False
            self._pending_notices.pop(key, None)
            record.last_used = time.monotonic()
            self._touch_record(record)
            await self._close_sandbox(sandbox)
            return "PTC 会话已重置，之前的变量已清空"
        finally:
            record.holder = None
            record.last_used = time.monotonic()
            self._touch_record(record)
            if record.lock.locked():
                record.lock.release()

    def evict_idle(self, now: float | None = None) -> list[SessionKey]:
        ttl = float(self.config.idle_ttl)
        if ttl <= 0:
            return []
        current = time.monotonic() if now is None else now
        evicted: list[SessionKey] = []
        remaining: list[tuple[SessionKey, PTCSessionRecord]] = []
        for key, record in self._records.items():
            if record.holder is not None or record.lock.locked() or current - record.last_used < ttl:
                remaining.append((key, record))
                continue
            self._add_notice(key, "PTC 会话因空闲超时被回收，之前的变量已清空")
            self._schedule_close(record.sandbox)
            evicted.append(key)
        if evicted:
            self._rebuild_records(remaining)
        return evicted

    async def start(self) -> None:
        if float(self.config.idle_ttl) <= 0:
            return
        if self._cleanup_task is not None and not self._cleanup_task.done():
            return
        interval = max(1.0, min(float(self.config.idle_ttl) / 2.0, 60.0))
        self._cleanup_task = asyncio.create_task(self._cleanup_loop(interval))

    async def _cleanup_loop(self, interval: float) -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                self.evict_idle()
            except Exception:
                logger.exception("PTC idle cleanup failed")

    async def close(self) -> None:
        task, self._cleanup_task = self._cleanup_task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        closing = list(self._background_closes)
        self._background_closes.clear()
        if closing:
            await asyncio.gather(*closing, return_exceptions=True)
        records = list(self._records.values())
        self._rebuild_records([])
        self._pending_notices.clear()
        for record in records:
            record.guard = None
            record.holder = None
            await self._close_sandbox(record.sandbox)
            record.sandbox = None


_ptc_runtime: PTCRuntime | None = None


def get_ptc_runtime() -> PTCRuntime | None:
    return _ptc_runtime


def set_ptc_runtime(runtime: PTCRuntime | None) -> None:
    global _ptc_runtime
    _ptc_runtime = runtime
