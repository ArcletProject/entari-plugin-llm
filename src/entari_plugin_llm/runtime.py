"""Execute Entari tools for paused Agno runs."""

from __future__ import annotations

import json
from typing import Any

from agno.exceptions import AgentRunException
from agno.run.agent import RunOutput
from agno.run.requirement import RunRequirement
from arclet.entari import Session
from arclet.letoderea import Contexts, ExceptionEvent, post, on
from arclet.letoderea.exceptions import InnerHandlerException, ExitState, _ExitException

from .event import LLMToolEvent, ToolExecutors
from .event.base import JSON_VALUE
from .sessions import SessionInfo


async def run_llm_tools(
    response: RunOutput,
    executors: ToolExecutors,
    llm_session: SessionInfo | None = None,
    session: Session | None = None,
    ctx: Contexts | None = None,
) -> bool:
    """Execute paused Entari tools and return whether the Agent should continue."""
    stops: list[object] = []
    requirements: list[RunRequirement] = [
        requirement for requirement in response.active_requirements if requirement.needs_external_execution
    ]
    public_executors = {name: item for name, item in executors.items() if not item.ptc_control}

    for requirement in requirements:
        execution = requirement.tool_execution
        if not execution:
            requirement.set_external_execution_result("No tool execution found")
            continue

        tool_name = execution.tool_name
        if not tool_name or tool_name not in executors:
            requirement.set_external_execution_result(f"Tool {tool_name} not found")
            continue
        executor = executors[tool_name]
        tool_args = execution.tool_args or {}
        tool_event = LLMToolEvent(
            session=session,
            llm_session=llm_session,
            target=executor.function,
            args=tool_args,
            executors=public_executors,
        )
        task = post(tool_event, inherit_ctx=ctx, validate=True)

        exc = None

        @on(ExceptionEvent, once=True)
        async def handle_exception(event: ExceptionEvent):
            nonlocal exc

            if event.origin is tool_event:
                exc = event.exception

        result = await task
        if result:
            requirement.set_external_execution_result(_serialize_result(result.value))
        elif exc:
            requirement.set_external_execution_result(
                json.dumps({"ok": False, "error": repr(exc)}, ensure_ascii=False)
            )
        else:
            requirement.set_external_execution_result(
                json.dumps({"ok": False, "error": "Tool execution returned no result"}, ensure_ascii=False)
            )

        if executor.function.stop_after_tool_call:
            stops.append(requirement)

        handle_exception.dispose()

    # await asyncio.gather(*(execute_one(requirement) for requirement in requirements))
    return not stops


def normalize_result(result: Any) -> tuple[bool, JSON_VALUE]:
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
        return True, [normalize_result(item)[1] for item in result]
    if isinstance(result, dict):
        return True, {key: normalize_result(value)[1] for key, value in result.items()}
    return True, str(result)


def _serialize_result(result: Any) -> str:
    ok, normalized_result = normalize_result(result)
    if ok:
        return json.dumps({"ok": True, "data": normalized_result}, ensure_ascii=False)
    return json.dumps({"ok": False, "error": normalized_result}, ensure_ascii=False)
