from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from agno.run import RunContext
from agno.tools import Function
from agno.tools.function import FunctionExecutionResult
from arclet.entari import MessageChain, MessageCreatedEvent, Session
from arclet.entari.const import ITEM_ACCOUNT, ITEM_SESSION
from arclet.letoderea import Contexts, Param, Provider, ProviderFactory, Result, define, provide
from arclet.letoderea.provider import get_providers
from tarina import generic_isinstance

from ..sessions import SessionInfo


@dataclass
class LLMCollectVariableEvent:
    session: Session
    llm_session: SessionInfo
    user_message: MessageChain
    instructions: list[str] = field(default_factory=list)

    def check_result(self, value) -> Result[dict[str, Any]] | None:
        if isinstance(value, dict):
            return Result(value)
        return None


collect_vars = define(LLMCollectVariableEvent, name="llm/collect_vars")
collect_vars.providers.extend(
    [
        provide(SessionInfo, call="$llm_session"),
        provide(MessageChain, call="$user_message"),
    ]
)
collect_vars.providers.extend(get_providers(MessageCreatedEvent))


@collect_vars.gather
async def vars_gather(event: LLMCollectVariableEvent, context: Contexts):
    context[ITEM_ACCOUNT] = event.session.account
    context[ITEM_SESSION] = event.session
    context["$llm_session"] = event.llm_session
    context["$user_message"] = event.user_message


JSON_VALUE: TypeAlias = dict | list | str | int | float | bool | None
JSON_TYPE: TypeAlias = dict[str, "JSON_TYPE"] | list["JSON_TYPE"] | JSON_VALUE


@dataclass
class LLMResponseEvent:
    """LLM 回复发送前事件，可用于替换或拦截回复内容。"""

    session: Session
    llm_session: SessionInfo | None
    message: MessageChain
    source: Literal["ptc", "llm"] = "llm"

    def check_result(self, value) -> Result[MessageChain | bool] | None:
        if isinstance(value, (MessageChain, bool)):
            return Result(value)
        return None


response_pub = define(LLMResponseEvent, name="llm/response")
response_pub.providers.extend(
    [
        provide(SessionInfo, call="$llm_session"),
        provide(MessageChain, call="$response_message"),
    ]
)
response_pub.providers.extend(get_providers(MessageCreatedEvent))


@response_pub.gather
async def response_gather(event: LLMResponseEvent, context: Contexts):
    context[ITEM_ACCOUNT] = event.session.account
    context[ITEM_SESSION] = event.session
    context["$llm_session"] = event.llm_session
    context["$response_message"] = event.message
    context["$response_source"] = event.source


@dataclass(kw_only=True)
class ToolExecutor:
    function: Function
    allowed_callers: frozenset[str] = frozenset({"direct"})
    ptc_control: bool = False
    plugin_id: str | None = None
    toolkit: str | None = None
    call_guard: Callable[[], Awaitable[None]] | None = None
    agno_execute: Callable[[RunContext, dict[str, Any]], Awaitable[FunctionExecutionResult]] | None = None


ToolExecutors: TypeAlias = dict[str, ToolExecutor]


class ToolArgProviderFactory(ProviderFactory):
    class _ToolArgProvider(Provider[Any]):
        priority = 40

        def __init__(self, name: str, anno: Any):
            super().__init__()
            self.name = name
            self.anno = anno

        async def __call__(self, context: Contexts):
            if "$tool_args" not in context:
                return
            args = context["$tool_args"]
            if self.name not in args:
                return
            value = args[self.name]
            if generic_isinstance(value, self.anno):
                return value

    def validate(self, param: Param):
        if param.providers:
            return
        return self._ToolArgProvider(param.name, param.annotation)


@dataclass
class LLMToolEvent:
    target: Function
    args: dict[str, Any]
    session: Session | None
    llm_session: SessionInfo | None
    executors: ToolExecutors | None = None
    providers = [
        provide(SessionInfo, call="$llm_session"),
        provide(Function, call="$tool_target"),
        provide(ToolExecutors, call="$tool_executors"),
        *get_providers(MessageCreatedEvent),
        ToolArgProviderFactory(),
    ]

    async def gather(self, context: Contexts):
        context["$tool_target"] = self.target
        context["$tool_args"] = self.args
        if self.session:
            context[ITEM_ACCOUNT] = self.session.account
            context[ITEM_SESSION] = self.session
        if self.llm_session:
            context["$llm_session"] = self.llm_session
        if self.executors is not None:
            context["$tool_executors"] = self.executors

    def check_result(self, value: Any) -> Result[JSON_TYPE] | None:
        if isinstance(value, (str, int, float, bool, type(None), list, dict)):
            return Result(value)  # type: ignore


tools_pub = define(LLMToolEvent, name="tools_pub")
