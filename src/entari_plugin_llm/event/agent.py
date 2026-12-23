from dataclasses import dataclass
from typing import Any, Generic, Literal, Self, TypeVar

from agno.run.agent import RUN_EVENT_TYPE_REGISTRY, RunEvent, RunOutput, RunOutputEvent
from arclet.entari import Session
from arclet.entari.const import ITEM_ACCOUNT, ITEM_SESSION
from arclet.letoderea import Contexts, Result, define, post, provide, publish, waterfall
from satori.parser import snake_case

from ..config import ScopedModel
from ..log import logger
from ..sessions import SessionInfo

AgentEventMode = Literal["publish", "waterfall", "post"]

# 只存 "post" 和 "waterfall" 的事件，其他的都是 "publish"
AGENT_EVENT_MODES_SPECIFIC = {
    RunEvent.output_model_response_completed: "waterfall",
    RunEvent.reasoning_step: "waterfall",
    RunEvent.pre_hook_started: "post",
    RunEvent.tool_call_error: "post",
}


TEA = TypeVar("TEA", bound=RunOutputEvent | RunOutput)


@dataclass(kw_only=True)
class AgentEvent(Generic[TEA]):
    type: RunEvent
    raw: TEA
    session: Session | None = None
    llm_session: SessionInfo | None = None
    model_config: ScopedModel | None = None
    content: Any = None  # 仅 OutputModelResponseCompleted 使用

    providers = [provide(SessionInfo, call="$llm_session")]

    async def gather(self, context: Contexts):
        context["$agent_event"] = self.raw
        if self.session:
            context[ITEM_ACCOUNT] = self.session.account
            context[ITEM_SESSION] = self.session
        context["$llm_session"] = self.llm_session

    def check_result(self, value: TEA | Self | bool | None) -> Result[TEA | Self | bool] | None:
        if value is None:
            return
        return Result(value)


for event_type, event_cls in RUN_EVENT_TYPE_REGISTRY.items():
    if event_type == "CustomEvent":
        continue
    validator = lambda event, _et=event_type, _cls=event_cls: event.type == _et and isinstance(event.raw, _cls)
    pub = define(AgentEvent, name=f"llm/agent/{snake_case(event_type)}", validator=validator)
    pub.providers.append(provide(event_cls, call="$agent_event"))
    globals()[event_type] = pub


def interpret_waterfall_value(current: AgentEvent, value: Result | None) -> AgentEvent:
    if value is None:
        return current
    res = value.value
    if res is None:
        return current
    elif isinstance(res, AgentEvent):
        return res
    elif isinstance(res, RunOutputEvent):
        return AgentEvent(
            type=RunEvent(res.event),
            raw=res,
            session=current.session,
            llm_session=current.llm_session,
            model_config=current.model_config,
            content=getattr(res, "content", None),
        )
    else:
        logger.warning(f"waterfall returned unexpected value: {res!r}. Ignoring and continuing with current event.")
        return current


def interpret_post_value(value: Result | None) -> bool:
    if value is None:
        return True
    res = value.value
    if res is None:
        return True
    elif isinstance(res, bool):
        return res
    else:
        logger.warning(f"post returned unexpected value: {res!r}. Treating as True.")
        return True


async def dispatch_agent_event(event: AgentEvent) -> AgentEvent | bool:
    if event.type in AGENT_EVENT_MODES_SPECIFIC:
        mode = AGENT_EVENT_MODES_SPECIFIC[event.type]
        if mode == "post":
            return interpret_post_value(await post(event))
        async for res in waterfall(event):
            event = interpret_waterfall_value(event, res)
        return event
    else:
        publish(event)
        return event
