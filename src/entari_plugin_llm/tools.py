"""Bridge Entari LLMToolEvent subscribers to Agno-compatible callables.

Agno expects plain async functions. Entari tools are event subscribers that fire
through the `tools_pub` publisher with provider-injected dependencies. This module
wraps each registered tool so Agno can invoke it, while the Entari event machinery
handles DI and lifecycle.
"""

import asyncio
import importlib
import inspect
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Any, overload

from agno.exceptions import AgentRunException
from agno.run import RunContext
from agno.tools import Function, Toolkit
from agno.tools.function import FunctionCall, FunctionExecutionResult, _warn_hidden_media
from agno.utils.json_schema import get_json_schema
from agno.utils.schema import (
    AGNO_INJECTED_PARAMS,
    FRAMEWORK_INJECTED_PARAMS,
    is_bare_media_typed,
    is_schema_excluded,
)
from arclet.entari import plugin
from arclet.entari.plugin.model import Plugin, current_plugin
from arclet.letoderea import STOP, Propagator, Subscriber
from arclet.letoderea.scope import RegisterWrapper
from arclet.letoderea.subscriber import CompileParam
from docstring_parser import DocstringParam, parse
from tarina import Empty

from .config import AllowedCallersRule, _conf, parse_allowed_callers
from .event.base import JSON_TYPE, LLMToolEvent, ToolArgProviderFactory, ToolExecutor, ToolExecutors, tools_pub
from .log import logger


@dataclass(frozen=True)
class RegisteredTool:
    subscriber: Subscriber[JSON_TYPE]
    function: Function
    plugin_id: str
    owner: Plugin | None


available_functions: dict[str, RegisteredTool] = {}
agno_tool_types: dict[str, type[Toolkit]] = {}
_configured_tool_plugins: set[str] = set()
PTC_CONTROL_TOOL_NAMES = frozenset({"ptc_execute", "ptc_reset"})
PTC_CONTROL_TOOL_MODULE = "entari_plugin_llm.builtins.tools.ptc"


def _is_ptc_control_tool(registered: RegisteredTool) -> bool:
    target_module = getattr(registered.subscriber.callable_target, "__module__", None)
    return target_module == PTC_CONTROL_TOOL_MODULE and registered.function.name in PTC_CONTROL_TOOL_NAMES


def ptc_runtime_available() -> bool:
    from .ptc.sandbox import ptc_runtime_available as is_available

    return is_available()


def call_guard(path: str, call_limit: int | None) -> Callable[[], None] | None:
    if call_limit is None:
        return None
    count = 0
    lock = Lock()

    def guard():
        nonlocal count
        with lock:
            if count >= call_limit:
                raise AgentRunException(f"Tool {path} reached its call limit ({call_limit}); use the existing results")
            count += 1

    return guard


def call_guard_async(path: str, call_limit: int | None) -> Callable[[], Awaitable[None]] | None:
    if call_limit is None:
        return None
    count = 0
    lock = asyncio.Lock()

    async def guard():
        nonlocal count
        async with lock:
            if count >= call_limit:
                raise AgentRunException(f"Tool {path} reached its call limit ({call_limit}); use the existing results")
            count += 1

    return guard


def prepare_agno_functions(functions: Iterable[Function], path: str, call_limit: int | None) -> None:
    guard = call_guard(path, call_limit)
    guard1 = call_guard_async(path, call_limit)

    def before_call(fc):
        if guard is not None:
            guard()
        logger.debug(f"Calling tool: {fc.function.name} with args: {fc.arguments or {}}")

    async def before_call_async(fc):
        if guard1 is not None:
            await guard1()
        logger.debug(f"Calling tool: {fc.function.name} with args: {fc.arguments or {}}")

    def wrap(previous):
        if previous is None:
            return before_call
        parameters = inspect.signature(previous).parameters

        def arguments(agent, team, run_context, fc):
            values = {"agent": agent, "team": team, "run_context": run_context, "fc": fc}
            return {key: value for key, value in values.items() if key in parameters}

        if inspect.iscoroutinefunction(previous):

            async def async_hook(agent=None, team=None, run_context=None, fc=None):
                await before_call_async(fc)
                return await previous(**arguments(agent, team, run_context, fc))

            return async_hook

        def sync_hook(agent=None, team=None, run_context=None, fc=None):
            before_call(fc)
            return previous(**arguments(agent, team, run_context, fc))

        return sync_hook

    for function in functions:
        function.pre_hook = wrap(function.pre_hook)


PREFER_PTC_INSTRUCTION = (
    "When a task involves multiple steps, large intermediate results, data processing, or chaining tool calls, "
    "prefer ptc_execute to orchestrate the calls in code; simple single-step tool calls can still be made directly."
)


def _mentions_programmatic(value: Any) -> bool:
    if value == "programmatic":
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(isinstance(item, str) and item == "programmatic" for item in value)
    if isinstance(value, dict):
        return any(_mentions_programmatic(item) for item in value.values())
    return False


def _resolve_entari_callers(
    path: str,
    config: dict[str, Any],
    candidates: list[RegisteredTool],
    *,
    programmatic_tools: set[str],
) -> dict[str, frozenset[str]]:
    rule = (
        parse_allowed_callers(config["$allowed_callers"], path)
        if "$allowed_callers" in config
        else AllowedCallersRule()
    )
    available = {registered.function.name for registered in candidates}
    if rule.per_tool:
        unknown = set(rule.per_tool or {}) - available
        if unknown:
            raise ValueError(f"{path}: unknown $allowed_callers tool name(s): {', '.join(sorted(unknown))}")

    resolved: dict[str, frozenset[str]] = {}
    for registered in candidates:
        name = registered.function.name
        callers = set(rule.callers_for(name))
        if name in programmatic_tools:
            callers.add("programmatic")
        if "programmatic" in callers and registered.function.stop_after_tool_call:
            raise ValueError(f"{path}: stop_after_tool_call tool {name!r} cannot be authorized for programmatic calls")
        resolved[name] = frozenset(callers)
    return resolved


def _validate_programmatic_tools(
    programmatic_tools: set[str],
    entari_candidates: list[RegisteredTool],
    agno_names: set[str],
    excluded: set[str],
    controls: dict[str, RegisteredTool],
) -> None:
    for name in sorted(programmatic_tools):
        if not isinstance(name, str) or not name:
            raise ValueError("ptc.programmatic_tools: tool names must be non-empty strings")
        if name in PTC_CONTROL_TOOL_NAMES or name in controls:
            raise ValueError(f"ptc.programmatic_tools: tool {name!r} is reserved for PTC control tools")
        if name in excluded:
            raise ValueError(f"ptc.programmatic_tools: tool {name!r} is excluded")
        matches = [registered for registered in entari_candidates if registered.function.name == name]
        if matches:
            if any(registered.function.stop_after_tool_call for registered in matches):
                raise ValueError(f"ptc.programmatic_tools: stop_after_tool_call tool {name!r} cannot be programmatic")
            continue
        if name in agno_names:
            continue
        raise ValueError(f"ptc.programmatic_tools: unknown tool {name!r}")


def _resolve_agno_callers(
    path: str,
    config: dict[str, Any],
    functions: list[Function],
    *,
    programmatic_tools: set[str],
    ptc_active: bool,
) -> dict[str, frozenset[str]]:
    if not ptc_active:
        return {function.name: frozenset({"direct"}) for function in functions}

    rule = (
        parse_allowed_callers(config["$allowed_callers"], path)
        if "$allowed_callers" in config
        else AllowedCallersRule()
    )
    available = {function.name for function in functions}
    unknown = set(rule.per_tool or {}) - available
    if unknown:
        raise ValueError(f"{path}: unknown $allowed_callers tool name(s): {', '.join(sorted(unknown))}")

    resolved: dict[str, frozenset[str]] = {}
    for function in functions:
        callers = set(rule.callers_for(function.name))
        if function.name in programmatic_tools:
            callers.add("programmatic")
        if "programmatic" in callers and (
            function.stop_after_tool_call
            or function.requires_confirmation
            or function.requires_user_input
            or function.external_execution
            or function.approval_type
        ):
            raise ValueError(f"{path}: pause/stop tool {function.name!r} cannot be authorized for programmatic calls")
        resolved[function.name] = frozenset(callers)
    return resolved


def _ensure_agno_function_schema(function: Function) -> None:
    if (
        function.entrypoint is not None
        and not function.skip_entrypoint_processing
        and function.parameters == {"type": "object", "properties": {}, "required": []}
    ):
        function.process_entrypoint()


def _merge_ptc_instructions(
    executors: ToolExecutors,
    tools: list[Toolkit | Function],
    hidden: Iterable[RegisteredTool | Function],
    *,
    prefer_programmatic: bool = False,
) -> None:
    execute = executors.get("ptc_execute")
    if execute is None:
        return

    original = execute.function.instructions
    seen = {original} if original else set()
    additions: list[str] = []
    if prefer_programmatic and PREFER_PTC_INSTRUCTION not in seen:
        seen.add(PREFER_PTC_INSTRUCTION)
        additions.append(PREFER_PTC_INSTRUCTION)
    for item in hidden:
        function = item.function if isinstance(item, RegisteredTool) else item
        instruction = function.instructions
        if function.add_instructions and instruction and instruction not in seen:
            seen.add(instruction)
            additions.append(instruction)
    if not additions:
        return

    function = execute.function.model_copy()
    function.instructions = "\n\n".join(([original] if original else []) + additions)
    function.add_instructions = True
    execute.function = function
    for index, tool in enumerate(tools):
        if isinstance(tool, Function) and tool.name == "ptc_execute":
            tools[index] = function
            break


@lru_cache(4096)
def is_async_callable(callback: Any) -> bool:
    return inspect.iscoroutinefunction(callback) or inspect.isasyncgenfunction(callback)


def _make_agno_executor(function: Function):

    async def execute(context: RunContext, arguments: dict[str, Any]) -> FunctionExecutionResult:
        _prepared = function.model_copy()
        _prepared._run_context = context
        call = FunctionCall(function=_prepared, arguments=arguments)
        hooks = (function.pre_hook, function.post_hook, *(function.tool_hooks or []))
        use_async = is_async_callable(function.entrypoint) or any(
            is_async_callable(hook) for hook in hooks if hook is not None
        )
        if use_async:
            return await call.aexecute()
        return await asyncio.to_thread(call.execute)

    return execute


def load_tools(configured_tools: dict[str, dict[str, Any]]) -> None:
    tool_types: dict[str, type[Toolkit]] = {}
    for path in configured_tools:
        if path.startswith("$"):
            continue
        if not path.startswith("agno."):
            options = {key: value for key, value in configured_tools[path].items() if not key.startswith("$")}
            if result := plugin.load_plugin(path, options):
                _configured_tool_plugins.add(result.plugin.id)
            continue

        module_path, _, class_name = path.rpartition(".")
        try:
            tool_type = getattr(importlib.import_module(module_path), class_name, None)
        except ImportError as e:
            logger.warning(f"Agno tool {path} is unavailable: {e}")
            continue

        if not isinstance(tool_type, type) or not issubclass(tool_type, Toolkit):
            raise TypeError(f"{path} is not an Agno Toolkit")

        tool_types[path] = tool_type
        logger.debug(f"Registered tool: {path}")

    agno_tool_types.clear()
    agno_tool_types.update(tool_types)


def process_jsonschema(name: str, params: list[CompileParam], param_docs: list[DocstringParam]):
    # parameters = {"type": "object", "properties": {}, "required": []}
    type_hints = {param.name: param.annotation for param in params}
    if "agent" in type_hints:
        del type_hints["agent"]
    if "team" in type_hints:
        del type_hints["team"]
    if "run_context" in type_hints:
        del type_hints["run_context"]
    if "images" in type_hints:
        del type_hints["images"]
    if "videos" in type_hints:
        del type_hints["videos"]
    if "audios" in type_hints:
        del type_hints["audios"]
    if "files" in type_hints:
        del type_hints["files"]

    # Filter out return type and only process parameters
    excluded_params = ["return", "self", *FRAMEWORK_INJECTED_PARAMS]
    excluded_params.extend(param.name for param in params if param.name in AGNO_INJECTED_PARAMS)

    # Also exclude parameters whose types are framework-injected,
    # even if the parameter name differs (e.g. my_agent: Agent). See issue #6344.
    try:
        for param_name, hint in list(type_hints.items()):
            if is_schema_excluded(hint):
                del type_hints[param_name]
                excluded_params.append(param_name)
                if is_bare_media_typed(hint):
                    _warn_hidden_media(name, param_name)
    except Exception:
        pass

    param_type_hints = {param.name: type_hints.get(param.name) for param in params if param.name not in excluded_params}

    # Parse docstring for parameters
    param_descriptions = {}
    param_descriptions_clean = {}

    for param in param_docs:
        param_name = param.arg_name
        param_type = param.type_name

        if param_type:
            param_descriptions[param_name] = f"({param_type}) {param.description or ''}"
        else:
            param_descriptions[param_name] = param.description or ""
        param_descriptions_clean[param_name] = param.description or ""

    parameters = get_json_schema(type_hints=param_type_hints, param_descriptions=param_descriptions)
    parameters["required"] = [
        param.name for param in params if param.default is Empty and param.name not in excluded_params
    ]
    parameters["required"] = [name for name in parameters["required"] if name in parameters["properties"]]
    parameters["additionalProperties"] = False
    return parameters


class _ToolPropagator(Propagator):
    def __init__(self, tool_config: dict):
        self.tool_config = {k: v for k, v in tool_config.items() if not k.startswith("$")}
        self.tool_name: str = self.tool_config.get("name") or ""

    def validate(self, subscriber: Subscriber) -> bool:
        doc = inspect.cleandoc(subscriber.__doc__ or "")

        parsed = parse(doc)
        lines = []
        if parsed.short_description:
            lines.append(parsed.short_description)
        if parsed.long_description:
            lines.extend(parsed.long_description.split("\n"))

        entry_docs = "\n".join(lines)
        parameters = process_jsonschema(
            subscriber.__name__,
            [
                p
                for p in subscriber.params
                if not p.providers
                or (len(p.providers) == 1 and isinstance(p.providers[0], ToolArgProviderFactory._ToolArgProvider))
            ],
            parsed.params,
        )

        tool_config = {
            "name": self.tool_config.get("name", subscriber.__name__),
            "description": self.tool_config.get("description", entry_docs),
            "instructions": self.tool_config.get("instructions"),
            "add_instructions": self.tool_config.get("add_instructions", True),
            "entrypoint": None,
            "cache_results": self.tool_config.get("cache_results", False),
            "cache_dir": self.tool_config.get("cache_dir"),
            "cache_ttl": self.tool_config.get("cache_ttl", 3600),
            "parameters": parameters,
            **{
                k: v
                for k, v in self.tool_config.items()
                if k
                not in [
                    "name",
                    "description",
                    "instructions",
                    "add_instructions",
                    "cache_results",
                    "cache_dir",
                    "cache_ttl",
                    "parameters",
                ]
                and v is not None
            },
        }
        self.tool_name = self.tool_config.get("name", subscriber.__name__)

        # Automatically set show_result=True if stop_after_tool_call=True (unless explicitly set to False)
        if self.tool_config.get("stop_after_tool_call"):
            if "show_result" not in self.tool_config or self.tool_config.get("show_result") is None:
                tool_config["show_result"] = True

        function = Function(**tool_config)  # type: ignore
        plg = current_plugin.get(None)
        plugin_id = plg.id if plg else subscriber.callable_target.__module__

        # Check for tool naming conflicts
        for registered in available_functions.values():
            if registered.function.name != function.name:
                continue
            if registered.owner is not None and not registered.owner.available:
                continue
            if (
                plg is not None
                and registered.owner is not None
                and registered.owner is not plg
                and registered.plugin_id == plugin_id
                and not plg.is_available
                and registered.owner.is_available
            ):
                continue
            raise ValueError(
                f"Tool name {function.name!r} is already registered by {registered.plugin_id}; "
                f"cannot register {plugin_id}"
            )

        def dispose_tool(sub: Subscriber):
            available_functions.pop(sub.id, None)

        subscriber._attach_disposes(dispose_tool)
        available_functions[subscriber.id] = RegisteredTool(subscriber, function, plugin_id, plg)  # type: ignore
        logger.debug(f"Registered tool: {function.name}")
        return True

    async def guard_tool_route(self, event: LLMToolEvent):
        if event.target.name != self.tool_name:
            return STOP
        logger.debug(f"Calling tool: {self.tool_name} with args: {event.args or {}}")
        executor = event.executors.get(self.tool_name) if event.executors is not None else None
        if executor is not None and executor.call_guard is not None:
            await executor.call_guard()

    def compose(self):
        yield self.guard_tool_route, True, 5


@overload
def register(func: Callable[..., Awaitable[Any]]) -> Subscriber[Awaitable[JSON_TYPE]]: ...


@overload
def register(
    *,
    name: str | None = None,
    description: str | None = None,
    instructions: str | None = None,
    add_instructions: bool = True,
    show_result: bool | None = None,
    stop_after_tool_call: bool | None = None,
    pre_hook: Callable | None = None,
    post_hook: Callable | None = None,
    tool_hooks: list[Callable] | None = None,
    cache_results: bool = False,
    cache_dir: str | None = None,
    cache_ttl: int = 3600,
) -> RegisterWrapper[JSON_TYPE, None]: ...


def register(*args, **kwargs):
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    kwargs["external_execution"] = True

    plg = plugin.get_plugin(1, optional=True)
    if plg:
        wpr = plg.dispatch(LLMToolEvent).handle()
    else:
        wpr = plugin.listen(LLMToolEvent)
    wpr.propagate(_ToolPropagator(kwargs))
    if len(args) == 1:
        return wpr(args[0])
    return wpr


@tools_pub.check
def _register_tool(_, sub: Subscriber):
    if sub.id not in available_functions and sub.__name__ != "_":
        sub.propagate(_ToolPropagator({"external_execution": True}))
    return True


def get_agno_tools(exclude: set[str] | None = None) -> tuple[list[Toolkit | Function], ToolExecutors]:
    excluded = exclude or set()
    tools: list[Toolkit | Function] = []
    agno_toolkits: list[tuple[str, dict[str, Any], Toolkit, list[Function]]] = []
    tool_owners: dict[str, str] = {}
    agno_names: set[str] = set()
    for path, toolkit_type in agno_tool_types.items():
        config = _conf.tools[path]
        options = {key: value for key, value in config.items() if not key.startswith("$")}

        try:
            toolkit = toolkit_type(**options)
        except ImportError as e:
            logger.warning(f"Agno tool {path} is unavailable: {e}")
            continue
        for name in excluded:
            toolkit.functions.pop(name, None)
            toolkit.async_functions.pop(name, None)
        functions = {id(fn): fn for fn in (*toolkit.functions.values(), *toolkit.async_functions.values())}.values()
        for function in functions:
            if function.name in excluded:
                continue
            _ensure_agno_function_schema(function)
            if function.name in PTC_CONTROL_TOOL_NAMES:
                raise ValueError(f"Tool name {function.name!r} is reserved for PTC control tools")
            if function.name in tool_owners:
                raise ValueError(
                    f"Tool name {function.name!r} conflicts between {tool_owners[function.name]} and {path}"
                )
            tool_owners[function.name] = path
            agno_names.add(function.name)

        prepare_agno_functions(functions, path, config.get("$call_limit"))
        agno_toolkits.append((path, config, toolkit, list(functions)))

    guards = {}
    plugin_configs: dict[str, tuple[str, dict[str, Any]]] = {}
    for path, config in _conf.tools.items():
        if not path.startswith(("$", "agno.")):
            plg = plugin.find_plugin(path)
            plugin_id = plg.id if plg else path
            guards[plugin_id] = (path, config.get("$call_limit"))
            plugin_configs[plugin_id] = (path, config)

    executors: ToolExecutors = {}
    candidates_by_plugin: dict[str, list[RegisteredTool]] = {}
    controls: dict[str, RegisteredTool] = {}
    entari_tools: list[RegisteredTool] = []
    call_guards = {plugin_id: call_guard_async(path, call_limit) for plugin_id, (path, call_limit) in guards.items()}
    for registered in available_functions.values():
        if registered.owner is not None and not registered.owner.is_available:
            continue
        # A removed tool configuration must not unload a plugin used elsewhere.
        if registered.plugin_id in _configured_tool_plugins and registered.plugin_id not in guards:
            continue

        name = registered.function.name
        if name in excluded:
            continue
        if name in tool_owners:
            raise ValueError(f"Tool name {name!r} conflicts between {tool_owners[name]} and {registered.plugin_id}")

        tool_owners[name] = registered.plugin_id
        entari_tools.append(registered)
        if name in PTC_CONTROL_TOOL_NAMES:
            if not _is_ptc_control_tool(registered):
                raise ValueError(f"Tool name {name!r} is reserved for PTC control tools")
            controls[name] = registered
            continue
        candidates_by_plugin.setdefault(registered.plugin_id, []).append(registered)
    code_enabled = bool(_conf.ptc.code_execution_enabled)
    programmatic_tools = set(_conf.ptc.programmatic_tools or set())
    prefer_programmatic = bool(_conf.ptc.prefer_programmatic_calling)
    ptc_active = code_enabled and ptc_runtime_available() and PTC_CONTROL_TOOL_NAMES.issubset(controls)
    requested_programmatic = (
        bool(programmatic_tools)
        or prefer_programmatic
        or any(
            isinstance(config, dict) and _mentions_programmatic(config.get("$allowed_callers"))
            for config in _conf.tools.values()
        )
    )
    all_entari_candidates = [item for items in candidates_by_plugin.values() for item in items]
    if code_enabled:
        _validate_programmatic_tools(programmatic_tools, all_entari_candidates, agno_names, excluded, controls)
    if not ptc_active:
        if requested_programmatic:
            logger.warning(
                "Ignoring programmatic tool caller permissions: PTC runtime or control tools are unavailable"
            )
        callers_by_name: dict[str, frozenset[str]] = {}
    else:
        callers_by_name = {}
        for plugin_id, (path, config) in plugin_configs.items():
            callers_by_name.update(
                _resolve_entari_callers(
                    path,
                    config,
                    candidates_by_plugin.get(plugin_id, []),
                    programmatic_tools=programmatic_tools,
                )
            )

    agno_executors: ToolExecutors = {}
    hidden_agno: list[Function] = []
    for path, config, toolkit, functions in agno_toolkits:
        callers_by_agno_name = _resolve_agno_callers(
            path,
            config,
            functions,
            programmatic_tools=programmatic_tools,
            ptc_active=ptc_active,
        )
        for function in functions:
            callers = callers_by_agno_name[function.name]
            if "programmatic" in callers:
                agno_executors[function.name] = ToolExecutor(
                    function=function,
                    toolkit=path,
                    allowed_callers=callers,
                    agno_execute=_make_agno_executor(function),
                )
            if callers == frozenset({"programmatic"}):
                hidden_agno.append(function)
                toolkit.functions.pop(function.name, None)
                toolkit.async_functions.pop(function.name, None)
        if toolkit.functions or toolkit.async_functions:
            tools.append(toolkit)

    hidden: list[RegisteredTool] = []
    for registered in entari_tools:
        name = registered.function.name
        fn = registered.function.model_copy()
        is_control = name in PTC_CONTROL_TOOL_NAMES
        callers = (
            frozenset({"direct"}) if is_control or not ptc_active else callers_by_name.get(name, frozenset({"direct"}))
        )
        executors[name] = ToolExecutor(
            function=fn,
            plugin_id=registered.plugin_id,
            toolkit=None,
            allowed_callers=callers,
            ptc_control=is_control,
            call_guard=call_guards.get(registered.plugin_id),
        )
        if is_control or "direct" in callers:
            tools.append(fn)
        if "programmatic" in callers and "direct" not in callers and not is_control:
            hidden.append(registered)

    executors.update(agno_executors)
    if ptc_active:
        _merge_ptc_instructions(
            executors,
            tools,
            [*hidden, *hidden_agno],
            prefer_programmatic=prefer_programmatic,
        )
    return tools, executors
