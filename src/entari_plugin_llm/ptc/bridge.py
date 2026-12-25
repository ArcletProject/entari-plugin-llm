import inspect
import json
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from datetime import time as datetime_time
from enum import Enum
from pathlib import Path
from typing import Any

from agno.exceptions import AgentRunException
from arclet.entari import MessageChain
from arclet.entari.config import EntariConfig
from arclet.entari.session import ITERATOR_METHODS, Session
from arclet.letoderea import ExceptionEvent, on, post
from arclet.letoderea.exceptions import ExitState, InnerHandlerException, _ExitException
from satori.element import Element
from satori.model import ChannelType, ModelBase

from ..config import PTCConfig
from ..event.base import JSON_TYPE, JSON_VALUE, LLMToolEvent
from ..manager import LLMSessionManager
from .naming import build_tool_signature, safe_name
from .sandbox import ExecutionAborted, ExecutionGuard

FORBID_METHODS = frozenset(
    {"__init__", "prompt", "stop", "_resolve", "friend_delete", "message_update", "message_edit", "user_channel_create"}
)
READONLY_GETTERS = frozenset({"type", "content", "elements", "quote", "user", "channel", "guild", "member"})
_GETTERS = {
    "type": "() -> str",
    "content": "() -> str",
    "elements": "() -> MessageChain",
    "quote": "() -> Quote",
    "user": "() -> User",
    "channel": "() -> Channel",
    "guild": "() -> Guild",
    "member": "() -> Member",
}
READONLY_METHODS = frozenset(
    {
        "message_get",
        "channel_get",
        "channel_list",
        "guild_member_get",
        "guild_member_list",
        "guild_role_list",
        "guild_list",
        "friend_list",
    }
)
SESSION_SEND_ENABLE_METHODS = frozenset(
    {"send", "send_message", "message_create", "update_message", "reaction_create", "edit_message"}
)
ALLOW_ADMIN_SESSION_API_METHODS = frozenset(
    {
        "message_delete",
        "channel_create",
        "channel_update",
        "channel_delete",
        "guild_member_kick",
        "guild_member_mute",
        "guild_member_role_set",
        "guild_member_role_unset",
        "guild_role_create",
        "guild_role_update",
        "guild_role_delete",
        "reaction_delete",
        "reaction_clear",
    }
)
EFFECT_METHODS = SESSION_SEND_ENABLE_METHODS | ALLOW_ADMIN_SESSION_API_METHODS | {"execute", "send_private_message"}
funcs = inspect.getmembers(Session, predicate=lambda x: inspect.isfunction(x) or inspect.ismethod(x))
apis = [(name, func) for name, func in funcs if name not in FORBID_METHODS]


def _normalize_json_value(value: Any) -> JSON_VALUE:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return _normalize_json_value(value.value)
    if isinstance(value, (datetime, date, datetime_time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, ModelBase):
        return _normalize_json_value(value.dump())
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(mode="json")
        except TypeError:
            dumped = model_dump()
        return _normalize_json_value(dumped)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _normalize_json_value(getattr(value, item.name))
            for item in fields(value)
            if not item.name.startswith("_")
        }
    if isinstance(value, Mapping):
        return {str(key): _normalize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_normalize_json_value(item) for item in value]
    return str(value)


class PTCBridgeImpl:
    def __init__(self, config: PTCConfig) -> None:
        self.config = config
        self._session_api_allows = {a[0] for a in apis}
        if not config.session_send_enabled:
            self._session_api_allows -= SESSION_SEND_ENABLE_METHODS
        if not config.session_private_message_enabled:
            self._session_api_allows -= {"send_private_message"}
        if not config.allow_admin_session_apis:
            self._session_api_allows -= ALLOW_ADMIN_SESSION_API_METHODS
        if not config.allow_command_execute:
            self._session_api_allows -= {"execute"}

    async def handle_tool_call(
        self, guard: ExecutionGuard, name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> JSON_TYPE:
        executors = guard.executors
        for executor in executors.values():
            if (
                "programmatic" in executor.allowed_callers
                and not executor.ptc_control
                and safe_name(executor.function.name) == name
            ):
                signature = build_tool_signature(executor.function)
                tool_args = signature.bind(tuple(args), kwargs)
                tool_event = LLMToolEvent(
                    session=guard.session,
                    llm_session=guard.llm_session,
                    target=executor.function,
                    args=tool_args,
                    executors=executors,
                )
                task = post(tool_event, inherit_ctx=guard.context, validate=True)

                exc = None

                @on(ExceptionEvent, once=True)
                async def handle_exception(event: ExceptionEvent):
                    nonlocal exc

                    if event.origin is tool_event:
                        exc = event.exception

                result = await task

                if result:
                    ok, data = self._serialize_result(result.value)
                elif exc:
                    ok, data = self._serialize_result(exc)
                else:
                    ok, data = False, "Tool execution returned no result"
                if not ok:
                    raise RuntimeError(data)
                result_bytes = len(json.dumps(data, ensure_ascii=False).encode("utf-8"))
                if self.config.max_result_bytes is not None and result_bytes > self.config.max_result_bytes:
                    raise RuntimeError(
                        f"Tool {executor.function.name} returned result exceeding max_result_bytes "
                        f"({result_bytes} > {self.config.max_result_bytes})"
                    )
                return data

        if any(
            not executor.ptc_control and safe_name(executor.function.name) == name for executor in executors.values()
        ):
            raise RuntimeError(f"Tool {name} is not authorized for programmatic calls")
        raise RuntimeError(f"Tool {name} not found")

    def _serialize_result(self, result: Any) -> tuple[bool, JSON_VALUE]:
        if isinstance(result, (str, int, float, bool, type(None))):
            return True, result
        if isinstance(result, ExitState):
            data = "已结束对话" if result is ExitState.stop else "Tool requested to stop the agent run"
            return True, data
        if isinstance(result, _ExitException):
            if result.args[1]:
                return False, f"Tool requested to stop the agent run with message: {result.args[1]}"
            return True, result.args[0] if result.args else None
        if isinstance(result, Exception):
            if isinstance(result, AgentRunException):
                return False, f"AgentRunException: {result}"
            if isinstance(result, InnerHandlerException):
                e = result.args[0]
                if isinstance(e, AgentRunException):
                    return False, f"AgentRunException: {e}"
                result = e
            return False, f"Exception: {result}"
        if isinstance(result, list):
            return True, [self._serialize_result(item)[1] for item in result]
        if isinstance(result, dict):
            return True, {key: self._serialize_result(value)[1] for key, value in result.items()}
        return True, str(result)

    async def handle_session_call(
        self, guard: ExecutionGuard, name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> JSON_TYPE:
        if not guard.session:
            raise RuntimeError("No session available for this execution")
        if name in READONLY_GETTERS:
            if args or kwargs:
                raise ValueError(f"Session API {name} is a read-only getter and does not accept arguments")
            result = getattr(guard.session, name, None)
        elif name not in self._session_api_allows:
            raise RuntimeError(f"Session API {name} is not allowed in the current configuration")
        else:
            method = getattr(guard.session, name, None)
            if not method:
                raise ValueError(f"Session API {name} not found")
            try:
                if name in EFFECT_METHODS and name != "send_private_message":
                    guard.consume_side_effect()
                if method in ITERATOR_METHODS:
                    page = method(*args, **kwargs)
                    data = await page.func(page.next_page)
                    result = data.dump()
                elif name in ("send", "send_message"):
                    message: str | Iterable[str | Element] = args[0] if args else kwargs["message"]
                    at_sender: bool = args[1] if len(args) > 1 else kwargs.get("at_sender", False)
                    reply_to: bool = args[2] if len(args) > 2 else kwargs.get("reply_to", False)
                    msg: MessageChain
                    if isinstance(message, str):
                        msg = (
                            MessageChain(message)
                            if EntariConfig._inited and not EntariConfig.instance.basic.str_as_message
                            else MessageChain.of(message)
                        )
                    else:
                        msg = MessageChain(message)
                    result = await LLMSessionManager.deliver_response(
                        guard.session,
                        guard.llm_session,
                        msg,
                        source="ptc",
                        ctx=guard.context,
                        at_sender=at_sender,
                        reply_to=reply_to,
                    )
                elif name == "send_private_message":
                    message: str | Iterable[str | Element] = args[0] if args else kwargs["message"]
                    user_id: str | None = args[1] if len(args) > 1 else kwargs.get("user_id", None)
                    at_sender: bool = args[2] if len(args) > 2 else kwargs.get("at_sender", False)
                    reply_to: bool = args[3] if len(args) > 3 else kwargs.get("reply_to", False)
                    msg: MessageChain
                    if isinstance(message, str):
                        msg = (
                            MessageChain(message)
                            if EntariConfig._inited and not EntariConfig.instance.basic.str_as_message
                            else MessageChain.of(message)
                        )
                    else:
                        msg = MessageChain(message)
                    session_user = guard.session.event.user
                    is_requester = user_id is None or (
                        session_user is not None and user_id == session_user.id
                    )
                    if not is_requester and not self.config.allow_arbitrary_private_messages:
                        raise RuntimeError("Private messages are not allowed")

                    guard.consume_side_effect()
                    channel = guard.session.event.channel
                    is_direct = channel is not None and channel.type == ChannelType.DIRECT
                    if is_requester and is_direct:
                        result = await LLMSessionManager.deliver_response(
                            guard.session,
                            guard.llm_session,
                            msg,
                            source="ptc",
                            ctx=guard.context,
                            at_sender=at_sender,
                            reply_to=reply_to,
                        )
                    else:
                        result = await method(*args, **kwargs)
                else:
                    result = await method(*args, **kwargs)
            except ExecutionAborted:
                raise
            except Exception as e:
                raise RuntimeError(f"Error calling Session API {name}: {e!r}") from e
        return _normalize_json_value(result)

    async def handle_help(self, guard: ExecutionGuard, target: str | None) -> str:
        executors = guard.executors
        if target is None or target == "tools":
            return "\n".join(
                [
                    f"tools.{safe_name(executor.function.name)}: {executor.function.description}"
                    for executor in executors.values()
                    if "programmatic" in executor.allowed_callers and not executor.ptc_control
                ]
            )
        if target == "session":
            methods = [(name, func.__doc__) for name, func in funcs if name in self._session_api_allows]
            properties = [(name, _GETTERS[name]) for name in READONLY_GETTERS]
            return "Session API:\n" + "\n".join(
                [f"session.{name}: {repr(doc) or 'No documentation available.'}" for name, doc in properties + methods]
            )
        if target.startswith("tools."):
            bound_name = target[len("tools.") :]
            for executor in executors.values():
                if (
                    "programmatic" in executor.allowed_callers
                    and not executor.ptc_control
                    and safe_name(executor.function.name) == bound_name
                ):
                    signature = build_tool_signature(executor.function)
                    return signature.help_text()
            return f"Tool {bound_name} not found"
        if target.startswith("session."):
            api_name = target[len("session.") :]
            if api_name in READONLY_GETTERS:
                getter_type = _GETTERS.get(api_name, "Unknown type")
                return f"Session API {api_name}: Read-only getter of type {getter_type}"
            if api_name not in self._session_api_allows:
                return f"Session API {api_name} is not allowed in the current configuration"
            method = getattr(guard.session, api_name, None)
            if not method:
                return f"Session API {api_name} not found"
            doc = inspect.getdoc(method) or "No documentation available."
            return f"Session API {api_name}:\n{doc}"
        return f"Unknown target {target}, try adding 'tools.' or 'session.' prefix."

    async def handle_dir(self, guard: ExecutionGuard, target: str) -> list[str]:
        executors = guard.executors
        if target == "tools":
            return sorted(
                [
                    safe_name(executor.function.name)
                    for executor in executors.values()
                    if "programmatic" in executor.allowed_callers and not executor.ptc_control
                ]
            )
        if target == "session":
            return sorted(list(self._session_api_allows) + list(READONLY_GETTERS))
        return []
