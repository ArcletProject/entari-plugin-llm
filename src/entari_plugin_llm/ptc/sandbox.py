from __future__ import annotations

import asyncio
import json
import sys
import traceback
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from dataclasses import dataclass, field
from importlib.util import find_spec
from threading import Lock
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

from arclet.entari import Session
from arclet.letoderea import Contexts

from ..config import PTCConfig
from ..event import ToolExecutors
from ..event.base import JSON_TYPE
from ..log import logger
from ..sessions import SessionInfo
from .prelude import PRELUDE_SOURCE, RESTORE_SOURCE


class EryxUnavailableError(RuntimeError):
    pass


def ptc_runtime_available() -> bool:
    return sys.version_info >= (3, 12) and find_spec("eryx") is not None


def ptc_unavailable_error() -> EryxUnavailableError:
    if sys.version_info < (3, 12):
        return EryxUnavailableError("Python 3.12 or higher is required for PTC runtime.")
    if find_spec("eryx") is None:
        return EryxUnavailableError(
            "The 'eryx' package is required for PTC runtime. "
            "Please install it via 'pip install entari-plugin-llm[ptc]'."
        )
    return EryxUnavailableError("PTC runtime is unavailable due to unknown reasons.")


if TYPE_CHECKING:
    import eryx

    def load_eryx():
        return eryx
else:
    _ERYX_MOD: ModuleType | None = None


    def load_eryx() -> ModuleType:
        global _ERYX_MOD
        if _ERYX_MOD is not None:
            return _ERYX_MOD
        if sys.version_info < (3, 12):
            raise ptc_unavailable_error()
        try:
            import eryx
        except ImportError as error:
            raise ptc_unavailable_error() from error
        _ERYX_MOD = eryx
        return eryx


class ExecutionAborted(RuntimeError):
    """Raised when a host-side PTC budget terminates the current execution."""


@dataclass
class ExecutionGuard:
    epoch: int
    deadline: float
    cancel_token: eryx.CancelToken
    context: Contexts
    session: Session | None
    llm_session: SessionInfo | None
    executors: ToolExecutors
    host_calls: int = 0
    side_effect_calls: int = 0
    active: bool = True
    aborted: bool = False
    host_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    max_host_calls: int = 200
    max_side_effect_calls: int = 8
    host_loop: asyncio.AbstractEventLoop | None = field(default=None, repr=False)

    def check_active(self) -> None:
        if not self.active:
            raise RuntimeError("PTC execution is no longer active")
        if self.cancel_token.cancelled:
            self.abort()
            raise asyncio.CancelledError
        loop = self.host_loop
        now = loop.time() if loop is not None else asyncio.get_running_loop().time()
        if now >= self.deadline:
            self.abort()
            raise asyncio.CancelledError

    def consume_host_call(self) -> None:
        self.check_active()
        if self.host_calls >= self.max_host_calls:
            self.abort()
            raise ExecutionAborted(f"PTC host-call budget exceeded ({self.max_host_calls})")
        self.host_calls += 1

    def consume_side_effect(self) -> None:
        self.check_active()
        if self.side_effect_calls >= self.max_side_effect_calls:
            self.abort()
            raise ExecutionAborted(f"PTC side-effect budget exceeded ({self.max_side_effect_calls})")
        self.side_effect_calls += 1

    def abort(self) -> None:
        self.aborted = True
        self.active = False
        self.cancel_token.cancel()
        loop = self.host_loop
        if loop is None or loop.is_closed():
            return

        def cancel_tasks() -> None:
            for task in tuple(self.host_tasks):
                if not task.done():
                    task.cancel()

        try:
            if asyncio.get_running_loop() is loop:
                cancel_tasks()
            else:
                loop.call_soon_threadsafe(cancel_tasks)
        except RuntimeError:
            loop.call_soon_threadsafe(cancel_tasks)


class PtcBridge(Protocol):
    async def handle_tool_call(
        self, guard: ExecutionGuard, name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> JSON_TYPE: ...

    async def handle_session_call(
        self, guard: ExecutionGuard, name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> JSON_TYPE: ...

    async def handle_help(self, guard: ExecutionGuard, target: str | None) -> str: ...

    async def handle_dir(self, guard: ExecutionGuard, target: str) -> list[str]: ...


class _OutputBuffer:
    def __init__(self, limit: int) -> None:
        self.limit = max(0, limit)
        self._parts: list[str] = []
        self._length = 0
        self._truncated = False
        self._lock = Lock()

    def reset(self) -> None:
        with self._lock:
            self._parts.clear()
            self._length = 0
            self._truncated = False

    def write(self, data: bytes | str) -> None:
        text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else str(data)
        with self._lock:
            remaining = self.limit - self._length
            if remaining > 0:
                kept = text[:remaining]
                self._parts.append(kept)
                self._length += len(kept)
            if len(text) > max(remaining, 0):
                self._truncated = True

    def getvalue(self) -> str:
        with self._lock:
            value = "".join(self._parts)
            truncated = self._truncated
        if truncated:
            marker = "\n[Output truncated due to length]"
            if self.limit == 0:
                return marker
            return value[: max(0, self.limit - len(marker))] + marker[: self.limit]
        return value

    @property
    def empty(self) -> bool:
        with self._lock:
            return not self._parts and not self._truncated


class SandboxSession:
    def __init__(self, config: PTCConfig, bridge: PtcBridge, get_guard: Callable[[], ExecutionGuard | None]) -> None:
        self.config = config
        self.bridge = bridge
        self.get_guard = get_guard
        self.host_loop = asyncio.get_running_loop()
        self._eryx_session: eryx.Session | None = None
        self._output = _OutputBuffer(config.max_output_chars)
        self._run_lock = asyncio.Lock()

    def _on_stdout(self, data: bytes) -> None:
        self._output.write(data)

    def _on_stderr(self, data: bytes) -> None:
        self._output.write(data)

    def _current_guard(self) -> ExecutionGuard:
        guard = self.get_guard()
        if guard is None:
            raise RuntimeError("No active PTC execution")
        guard.check_active()
        return guard

    async def _invoke_bridge(
        self,
        method: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        enforce_result_limit: bool = True,
    ) -> Any:
        guard = self._current_guard()
        guard.consume_host_call()

        async def run_on_host() -> Any:
            task = asyncio.current_task()
            if task is not None:
                guard.host_tasks.add(task)
            try:
                guard.check_active()
                result = await method(guard, *args)
                guard.check_active()
                if enforce_result_limit:
                    try:
                        serialized = json.dumps(
                            result,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                    except (TypeError, ValueError) as error:
                        raise RuntimeError("PTC bridge returned a non-JSON-compatible result") from error
                    if len(serialized.encode("utf-8")) > self.config.max_result_bytes:
                        raise RuntimeError(
                            f"PTC bridge result exceeds max_result_bytes ({self.config.max_result_bytes}); "
                            "reduce the result or request fewer fields"
                        )
                return result
            finally:
                if task is not None:
                    guard.host_tasks.discard(task)

        if asyncio.get_running_loop() is self.host_loop:
            return await run_on_host()

        future: Future[Any] = asyncio.run_coroutine_threadsafe(run_on_host(), self.host_loop)
        try:
            remaining = guard.deadline - self.host_loop.time()
            if remaining <= 0:
                guard.abort()
                future.cancel()
                raise asyncio.CancelledError
            return await asyncio.wait_for(asyncio.wrap_future(future), timeout=remaining)
        except TimeoutError:
            future.cancel()
            guard.abort()
            raise asyncio.CancelledError from None
        except asyncio.CancelledError:
            future.cancel()
            raise

    def _create_session(self, eryx: ModuleType) -> Any:
        callback_registry = eryx.CallbackRegistry()

        @callback_registry.callback(name="ptc_tool_call", description="Call an allowed PTC tool")
        async def handle_tool_call(name: str, args: list[Any], kwargs: dict[str, Any]) -> JSON_TYPE:
            return await self._invoke_bridge(self.bridge.handle_tool_call, name, args, kwargs)

        @callback_registry.callback(name="ptc_session_call", description="Call an allowed session API")
        async def handle_session_call(name: str, args: list[Any], kwargs: dict[str, Any]) -> JSON_TYPE:
            return await self._invoke_bridge(self.bridge.handle_session_call, name, args, kwargs)

        @callback_registry.callback(name="ptc_help", description="Describe allowed PTC tools or session APIs")
        async def handle_help(target: str | None) -> str:
            return await self._invoke_bridge(self.bridge.handle_help, target, enforce_result_limit=False)

        @callback_registry.callback(name="ptc_dir", description="List allowed PTC tools or session APIs")
        async def handle_dir(target: str) -> list[str]:
            return await self._invoke_bridge(self.bridge.handle_dir, target, enforce_result_limit=False)

        limits = eryx.ResourceLimits(
            execution_timeout_ms=max(1, int(self.config.timeout * 1000)),
            callback_timeout_ms=max(1, int(self.config.timeout * 1000)),
            max_memory_bytes=self.config.max_memory_mb * 1024 * 1024,
            max_callback_invocations=self.config.max_callback_invocations,
        )
        return eryx.Session(
            resource_limits=limits,
            callbacks=callback_registry,
            on_stderr=self._on_stderr,
            on_stdout=self._on_stdout,
        )

    async def run(self, guard: ExecutionGuard, code: str) -> tuple[str, bool]:
        try:
            guard.check_active()
            eryx = load_eryx()
        except EryxUnavailableError as error:
            logger.error(str(error))
            return self._format_error(str(error), state_lost=True), True
        guard.host_loop = self.host_loop
        guard.max_host_calls = self.config.max_host_calls
        guard.max_side_effect_calls = self.config.max_side_effect_calls
        lock_timeout = guard.deadline - self.host_loop.time()
        if lock_timeout <= 0:
            guard.abort()
            return "Execution timed out before it could start.", True

        try:
            await asyncio.wait_for(self._run_lock.acquire(), timeout=lock_timeout)
        except TimeoutError:
            guard.abort()
            return "Execution timed out while waiting for the sandbox.", True

        self._output.limit = max(0, self.config.max_output_chars)
        self._output.reset()
        phase = "prelude" if self._eryx_session is None else "restore"
        try:
            async def execute() -> tuple[str, bool]:
                if self._eryx_session is None:
                    session = self._eryx_session = self._create_session(eryx)
                    await session.execute_async(PRELUDE_SOURCE, cancel=guard.cancel_token)
                else:
                    session = self._eryx_session
                await session.execute_async(RESTORE_SOURCE, cancel=guard.cancel_token)
                nonlocal phase
                phase = "user"
                result = await session.execute_async(code, cancel=guard.cancel_token)
                if self._output.empty:
                    self._output.write(result.stdout_text)
                    self._output.write(result.stderr_text)
                return self._output.getvalue(), bool(result.state_was_reset)

            remaining = guard.deadline - self.host_loop.time()
            if remaining <= 0:
                raise TimeoutError
            return await asyncio.wait_for(execute(), timeout=remaining)
        except asyncio.CancelledError:
            guard.abort()
            raise
        except TimeoutError:
            guard.abort()
            await self._discard_session()
            return self._format_error("Execution timed out.", state_lost=True), True
        except (eryx.TimeoutError, eryx.CancelledError, eryx.ResourceLimitError) as error:
            guard.abort()
            await self._discard_session()
            return self._format_error(f"Execution error: {error}", state_lost=True), True
        except (eryx.PythonExceptionError, eryx.ExecutionError) as error:
            detail = "".join(traceback.format_exception_only(type(error), error)).strip()
            if phase != "user":
                guard.abort()
                await self._discard_session()
                return self._format_error(detail, state_lost=True), True
            return self._format_error(detail, state_lost=False), False
        except eryx.InitializationError as error:
            guard.abort()
            logger.error(f"Eryx initialization error: {error}")
            await self._discard_session()
            return self._format_error(f"PTC initialization failed: {error}", state_lost=True), True
        except Exception as error:
            guard.abort()
            logger.exception("Unexpected PTC sandbox error")
            await self._discard_session()
            return self._format_error(f"Unexpected PTC error: {error}", state_lost=True), True
        finally:
            self._output.reset()
            self._run_lock.release()

    def _format_error(self, message: str, *, state_lost: bool) -> str:
        if state_lost:
            message = f"{message}\n[PTC state was reset; variables were lost]"
        output = self._output.getvalue()
        if output:
            message = f"{output}\n{message}"
        limit = max(0, self.config.max_output_chars)
        if len(message) <= limit:
            return message
        marker = "\n[Output truncated due to length]"
        if limit <= len(marker):
            return marker[:limit]
        return message[: limit - len(marker)] + marker

    async def _discard_session(self) -> None:
        session, self._eryx_session = self._eryx_session, None
        if session is None:
            return
        try:
            session.clear_state()
        except Exception:
            logger.exception("Failed to reset discarded Eryx session")

    async def close(self) -> None:
        async with self._run_lock:
            await self._discard_session()
