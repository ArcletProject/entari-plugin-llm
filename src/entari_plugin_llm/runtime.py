"""Execute Entari tools for paused Agno runs."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from agno.exceptions import AgentRunException
from agno.run.agent import RunOutput
from agno.run.requirement import RunRequirement
from arclet.entari import Session
from arclet.letoderea.context import Contexts, generate_contexts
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

    async def execute_one(requirement: RunRequirement) -> None:
        execution = requirement.tool_execution
        if not execution:
            requirement.set_external_execution_result("No tool execution found")
            return

        tool_name = execution.tool_name
        if not tool_name or tool_name not in executors:
            requirement.set_external_execution_result(f"Tool {tool_name} not found")
            return

        tool_args = execution.tool_args or {}
        event = LLMToolEvent(
            session=session,
            llm_session=llm_session,
            target=tool_name,
            args=tool_args,
            executors=public_executors,
        )
        req_ctx = await generate_contexts(event, inherit_ctx=ctx)
        try:
            result = await executors[tool_name].execute(req_ctx, tool_args)
            requirement.set_external_execution_result(_serialize_result(result))
        except Exception as error:
            requirement.set_external_execution_result(
                json.dumps({"ok": False, "error": repr(error)}, ensure_ascii=False)
            )

        if executors[tool_name].function.stop_after_tool_call:
            stops.append(requirement)

    await asyncio.gather(*(execute_one(requirement) for requirement in requirements))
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
