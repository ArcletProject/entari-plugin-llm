from dataclasses import dataclass
from typing import Literal, Any, TypeVar, Generic, Self

from agno.run.agent import RunOutputEvent, RunOutput, RunEvent
from agno.run.agent import (
    RunStartedEvent,
    RunContentEvent,
    RunContentCompletedEvent,
    IntermediateRunContentEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunCancelledEvent,
    RunPausedEvent,
    RunContinuedEvent,
    PreHookStartedEvent,
    PreHookCompletedEvent,
    PostHookStartedEvent,
    PostHookCompletedEvent,
    ToolCallStartedEvent,
    ToolCallCompletedEvent,
    ToolCallErrorEvent,
    ReasoningStartedEvent,
    ReasoningStepEvent,
    ReasoningContentDeltaEvent,
    ReasoningCompletedEvent,
    MemoryUpdateStartedEvent,
    MemoryUpdateCompletedEvent,
    SessionSummaryStartedEvent,
    SessionSummaryCompletedEvent,
    ParserModelResponseStartedEvent,
    ParserModelResponseCompletedEvent,
    OutputModelResponseStartedEvent,
    OutputModelResponseCompletedEvent,
    ModelRequestStartedEvent,
    ModelRequestCompletedEvent,
    CompressionStartedEvent,
    CompressionCompletedEvent,
    CompactionStartedEvent,
    CompactionCompletedEvent,
    FollowupsStartedEvent,
    FollowupsCompletedEvent,
)
from arclet.entari import Session
from arclet.letoderea import Publisher, Result

from ..config import ScopedModel
from ..sessions import SessionInfo

AgentEventMode = Literal["publish", "waterfall", "post"]
AGENT_EVENT_MODES_SPECIFIC: dict[str, AgentEventMode]


TEA = TypeVar("TEA", bound=RunOutputEvent | RunOutput)


@dataclass(kw_only=True)
class AgentEvent(Generic[TEA]):
    type: RunEvent
    raw: TEA
    session: Session | None = ...
    llm_session: SessionInfo | None = ...
    model_config: ScopedModel | None = ...
    content: Any = ...

    def check_result(self, value: TEA | Self | bool | None) -> Result[TEA | Self | bool] | None: ...

RunStarted: Publisher[AgentEvent[RunStartedEvent]]
RunContent: Publisher[AgentEvent[RunContentEvent]]
RunContentCompleted: Publisher[AgentEvent[RunContentCompletedEvent]]
IntermediateRunContent: Publisher[AgentEvent[IntermediateRunContentEvent]]
RunCompleted: Publisher[AgentEvent[RunCompletedEvent]]
RunError: Publisher[AgentEvent[RunErrorEvent]]
RunCancelled: Publisher[AgentEvent[RunCancelledEvent]]
RunPaused: Publisher[AgentEvent[RunPausedEvent]]
RunContinued: Publisher[AgentEvent[RunContinuedEvent]]
PreHookStarted: Publisher[AgentEvent[PreHookStartedEvent]]
PreHookCompleted: Publisher[AgentEvent[PreHookCompletedEvent]]
PostHookStarted: Publisher[AgentEvent[PostHookStartedEvent]]
PostHookCompleted: Publisher[AgentEvent[PostHookCompletedEvent]]
ToolCallStarted: Publisher[AgentEvent[ToolCallStartedEvent]]
ToolCallCompleted: Publisher[AgentEvent[ToolCallCompletedEvent]]
ToolCallError: Publisher[AgentEvent[ToolCallErrorEvent]]
ReasoningStarted: Publisher[AgentEvent[ReasoningStartedEvent]]
ReasoningStep: Publisher[AgentEvent[ReasoningStepEvent]]
ReasoningContentDelta: Publisher[AgentEvent[ReasoningContentDeltaEvent]]
ReasoningCompleted: Publisher[AgentEvent[ReasoningCompletedEvent]]
MemoryUpdateStarted: Publisher[AgentEvent[MemoryUpdateStartedEvent]]
MemoryUpdateCompleted: Publisher[AgentEvent[MemoryUpdateCompletedEvent]]
SessionSummaryStarted: Publisher[AgentEvent[SessionSummaryStartedEvent]]
SessionSummaryCompleted: Publisher[AgentEvent[SessionSummaryCompletedEvent]]
ParserModelResponseStarted: Publisher[AgentEvent[ParserModelResponseStartedEvent]]
ParserModelResponseCompleted: Publisher[AgentEvent[ParserModelResponseCompletedEvent]]
OutputModelResponseStarted: Publisher[AgentEvent[OutputModelResponseStartedEvent]]
OutputModelResponseCompleted: Publisher[AgentEvent[OutputModelResponseCompletedEvent]]
ModelRequestStarted: Publisher[AgentEvent[ModelRequestStartedEvent]]
ModelRequestCompleted: Publisher[AgentEvent[ModelRequestCompletedEvent]]
CompressionStarted: Publisher[AgentEvent[CompressionStartedEvent]]
CompressionCompleted: Publisher[AgentEvent[CompressionCompletedEvent]]
CompactionStarted: Publisher[AgentEvent[CompactionStartedEvent]]
CompactionCompleted: Publisher[AgentEvent[CompactionCompletedEvent]]
FollowupsStarted: Publisher[AgentEvent[FollowupsStartedEvent]]
FollowupsCompleted: Publisher[AgentEvent[FollowupsCompletedEvent]]


def interpret_waterfall_value(current: AgentEvent, value: Any) -> AgentEvent: ...
def interpret_post_value(value: Any) -> bool: ...
async def dispatch_agent_event(event: AgentEvent) -> AgentEvent | bool: ...


__all__ = [
    "AgentEvent",
    "RunStarted",
    "RunContent",
    "RunContentCompleted",
    "IntermediateRunContent",
    "RunCompleted",
    "RunError",
    "RunCancelled",
    "RunPaused",
    "RunContinued",
    "PreHookStarted",
    "PreHookCompleted",
    "PostHookStarted",
    "PostHookCompleted",
    "ToolCallStarted",
    "ToolCallCompleted",
    "ToolCallError",
    "ReasoningStarted",
    "ReasoningStep",
    "ReasoningContentDelta",
    "ReasoningCompleted",
    "MemoryUpdateStarted",
    "MemoryUpdateCompleted",
    "SessionSummaryStarted",
    "SessionSummaryCompleted",
    "ParserModelResponseStarted",
    "ParserModelResponseCompleted",
    "OutputModelResponseStarted",
    "OutputModelResponseCompleted",
    "ModelRequestStarted",
    "ModelRequestCompleted",
    "CompressionStarted",
    "CompressionCompleted",
    "CompactionStarted",
    "CompactionCompleted",
    "FollowupsStarted",
    "FollowupsCompleted",
    "interpret_waterfall_value",
    "interpret_post_value",
    "dispatch_agent_event",
]