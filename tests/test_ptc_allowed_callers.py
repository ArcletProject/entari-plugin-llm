from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agno.exceptions import AgentRunException
from agno.tools import Function
from arclet.letoderea import Contexts

SRC = Path(__file__).resolve().parents[1] / "src"
CONFIG_PATH = SRC / "entari_plugin_llm" / "config.py"


def _load_config_module():
    package_name = "_ptc_config_module_test"
    if package_name in sys.modules:
        return sys.modules[f"{package_name}.config"]
    package = types.ModuleType(package_name)
    package.__path__ = [str(SRC / "entari_plugin_llm")]
    sys.modules[package_name] = package
    with patch("arclet.entari.plugin_config", lambda cls: cls()):
        spec = importlib.util.spec_from_file_location(f"{package_name}.config", CONFIG_PATH)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{package_name}.config"] = module
        spec.loader.exec_module(module)
    return module


REAL_CONFIG = _load_config_module()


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
    config.PTCConfig = REAL_CONFIG.PTCConfig
    config.ALLOWED_CALLERS = REAL_CONFIG.ALLOWED_CALLERS
    config.AllowedCallersRule = REAL_CONFIG.AllowedCallersRule
    config.parse_allowed_callers = REAL_CONFIG.parse_allowed_callers
    config._conf = SimpleNamespace(
        tools={},
        ptc=SimpleNamespace(
            code_execution_enabled=False,
            programmatic_tools=set(),
            prefer_programmatic_calling=False,
        ),
    )
    sys.modules["entari_plugin_llm.config"] = config
if "entari_plugin_llm.log" not in sys.modules:
    log = types.ModuleType("entari_plugin_llm.log")
    log.logger = MagicMock()
    sys.modules["entari_plugin_llm.log"] = log

from entari_plugin_llm import tools as tools_module
from entari_plugin_llm.event.base import LLMToolEvent, ToolExecutor
from entari_plugin_llm.ptc import bridge as bridge_module
from entari_plugin_llm.ptc.sandbox import ExecutionGuard

PTC_PLUGIN = "entari_plugin_llm.builtins.tools.ptc"
_UNSET = object()


def _function(name: str, instructions: str | None = None, stop_after_tool_call: bool = False) -> Function:
    function = Function(
        name=name,
        description=f"{name} description",
        instructions=instructions,
        add_instructions=True,
        parameters={"type": "object", "properties": {}, "required": []},
    )
    function.stop_after_tool_call = stop_after_tool_call
    return function


def _registered(
    name: str,
    plugin_id: str,
    instructions: str | None = None,
    stop_after_tool_call: bool = False,
    ptc_control: bool = False,
) -> tools_module.RegisteredTool:
    def target() -> None:
        pass

    target.__name__ = name
    if ptc_control:
        target.__module__ = PTC_PLUGIN
    subscriber = SimpleNamespace(callable_target=target, propagate=lambda *a, **kw: None)
    return tools_module.RegisteredTool(subscriber, _function(name, instructions, stop_after_tool_call), plugin_id, None)


class AllowedCallersConfigTests(unittest.TestCase):
    def test_allowed_callers_list_and_mapping_parse_and_validate(self):
        parse = REAL_CONFIG.parse_allowed_callers
        rule = parse(["direct", "programmatic"], "plugin.example")
        self.assertEqual(rule.callers_for("any"), frozenset({"direct", "programmatic"}))

        rule = parse({"first": ["programmatic"], "second": ["direct"]}, "plugin.example")
        self.assertEqual(rule.callers_for("first"), frozenset({"programmatic"}))
        self.assertEqual(rule.callers_for("second"), frozenset({"direct"}))
        self.assertEqual(rule.callers_for("unlisted"), frozenset({"direct"}))

        for invalid in ("direct", [], ["unknown"], {}, {"": ["direct"]}, {"first": []}, {"first": "direct"}, 123):
            with self.assertRaises(ValueError) as ctx:
                parse(invalid, "plugin.example")
            self.assertIn("plugin.example", str(ctx.exception))

    def test_reload_tools_keeps_allowed_callers_and_controls_ptc_autoload(self):
        cfg_mod = REAL_CONFIG
        config = cfg_mod.Config(
            tools={"::generic": {"$allowed_callers": ["direct", "programmatic"], "$call_limit": 2}},
            ptc=cfg_mod.PTCConfig(code_execution_enabled=True),
        )
        generic = config.tools["entari_plugin_llm.builtins.tools.generic"]
        self.assertEqual(generic["$allowed_callers"], ["direct", "programmatic"])
        self.assertEqual(generic["$call_limit"], 2)
        self.assertIn("entari_plugin_llm.builtins.tools.ptc", config.tools)

        config = cfg_mod.Config(tools={}, ptc=cfg_mod.PTCConfig(code_execution_enabled=False))
        self.assertNotIn("entari_plugin_llm.builtins.tools.ptc", config.tools)

        with self.assertRaises(ValueError):
            cfg_mod.Config(tools={"::ptc": {}}, ptc=cfg_mod.PTCConfig(code_execution_enabled=False))
        with self.assertRaises(ValueError):
            cfg_mod.Config(tools={"~::ptc": {}}, ptc=cfg_mod.PTCConfig(code_execution_enabled=True))


class PtcCallerAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self._patches = [
            patch.multiple(
                tools_module,
                _conf=SimpleNamespace(
                    tools={},
                    ptc=SimpleNamespace(
                        code_execution_enabled=True,
                        programmatic_tools=set(),
                        prefer_programmatic_calling=False,
                    ),
                ),
                available_functions={},
                agno_tool_types={},
                _configured_tool_plugins=set(),
            ),
            patch.object(tools_module.plugin, "find_plugin", return_value=None),
            patch.object(tools_module.logger, "warning"),
            patch.object(tools_module, "ptc_runtime_available", return_value=True),
        ]
        for item in self._patches:
            item.start()

    def tearDown(self):
        for item in reversed(self._patches):
            item.stop()

    def configure(
        self,
        allowed=_UNSET,
        *,
        code_execution_enabled: bool = True,
        programmatic_tools=(),
        prefer: bool = False,
        tools=None,
        extra_tools=None,
    ):
        config: dict[str, object] = {"plugin.example": {}}
        if allowed is not _UNSET:
            config["plugin.example"]["$allowed_callers"] = allowed  # type: ignore[index]
        ptc = SimpleNamespace(
            code_execution_enabled=code_execution_enabled,
            programmatic_tools=set(programmatic_tools),
            prefer_programmatic_calling=prefer,
        )
        tools_module._conf = SimpleNamespace(tools=config, ptc=ptc)
        tools_module.available_functions.clear()
        tools_module.agno_tool_types.clear()
        tools_module._configured_tool_plugins = set()
        tools_module.available_functions["first"] = _registered("first", "plugin.example", "Shared instructions")
        tools_module.available_functions["second"] = _registered("second", "plugin.example", "Second instructions")
        for extra in extra_tools or []:
            tools_module.available_functions[extra.function.name] = extra
        controls = ["ptc_execute", "ptc_reset"] if tools is None else tools
        for name in controls:
            tools_module.available_functions[name] = _registered(name, PTC_PLUGIN, ptc_control=True)
        return config, ptc

    def _make_guard(self, executors):
        return ExecutionGuard(
            epoch=1,
            deadline=time.monotonic() + 10,
            cancel_token=SimpleNamespace(cancel=lambda: None),
            context=Contexts(),
            session=None,
            llm_session=None,
            executors=executors,
            max_host_calls=10,
            max_side_effect_calls=10,
        )

    def test_dual_allowed_visible_and_in_ptc_sharing_call_limit(self):
        config, _ = self.configure(["direct", "programmatic"])
        config["plugin.example"]["$call_limit"] = 1  # type: ignore[index]
        model_tools, executors = tools_module.get_agno_tools()
        names = [tool.name for tool in model_tools]
        self.assertEqual(names, ["first", "second", "ptc_execute", "ptc_reset"])
        self.assertEqual(executors["first"].allowed_callers, frozenset({"direct", "programmatic"}))
        self.assertEqual(executors["second"].allowed_callers, frozenset({"direct", "programmatic"}))

        event = LLMToolEvent(
            target=executors["first"].function,
            args={},
            session=None,
            llm_session=None,
            executors=executors,
        )
        route = tools_module._ToolPropagator({"name": "first"}).guard_tool_route

        async def call_twice():
            await route(event)
            await route(event)

        with self.assertRaises(AgentRunException):
            asyncio.run(call_twice())

        _, fresh_executors = tools_module.get_agno_tools()
        fresh_event = LLMToolEvent(
            target=fresh_executors["first"].function,
            args={},
            session=None,
            llm_session=None,
            executors=fresh_executors,
        )
        asyncio.run(route(fresh_event))

    def test_programmatic_only_hidden_and_only_in_ptc(self):
        self.configure({"first": ["programmatic"]})
        model_tools, executors = tools_module.get_agno_tools()
        self.assertEqual([tool.name for tool in model_tools], ["second", "ptc_execute", "ptc_reset"])
        self.assertEqual(executors["first"].allowed_callers, frozenset({"programmatic"}))
        self.assertEqual(executors["second"].allowed_callers, frozenset({"direct"}))

        bridge = bridge_module.PTCBridgeImpl(SimpleNamespace(max_result_bytes=1024 * 1024))
        guard = self._make_guard(executors)
        self.assertEqual(asyncio.run(bridge.handle_dir(guard, "tools")), ["first"])
        self.assertIn("first", asyncio.run(bridge.handle_help(guard, "tools")))
        with self.assertRaisesRegex(RuntimeError, "programmatic"):
            asyncio.run(bridge.handle_tool_call(guard, "second", [], {}))
        self.assertIsInstance(executors["first"], ToolExecutor)

    def test_programmatic_tools_union_adds_permission_preserves_direct(self):
        self.configure(["direct"], programmatic_tools=["first"])
        model_tools, executors = tools_module.get_agno_tools()
        self.assertEqual([tool.name for tool in model_tools], ["first", "second", "ptc_execute", "ptc_reset"])
        self.assertEqual(executors["first"].allowed_callers, frozenset({"direct", "programmatic"}))
        self.assertEqual(executors["second"].allowed_callers, frozenset({"direct"}))

    def test_programmatic_tools_unknown_or_stop_or_excluded_raises(self):
        self.configure(programmatic_tools=["missing"])
        with self.assertRaisesRegex(ValueError, "missing"):
            tools_module.get_agno_tools()

        stopper = _registered("stopper", "plugin.example", stop_after_tool_call=True)
        self.configure(programmatic_tools=["stopper"], extra_tools=[stopper])
        with self.assertRaisesRegex(ValueError, "stopper"):
            tools_module.get_agno_tools()

        self.configure({"stopper": ["programmatic"]}, extra_tools=[stopper])
        with self.assertRaisesRegex(ValueError, "stopper"):
            tools_module.get_agno_tools()

        self.configure(programmatic_tools=["first"])
        with self.assertRaisesRegex(ValueError, "first"):
            tools_module.get_agno_tools(exclude={"first"})

    def test_mapping_unknown_and_invalid_raises(self):
        self.configure({"missing": ["programmatic"]})
        with self.assertRaisesRegex(ValueError, "missing"):
            tools_module.get_agno_tools()

        for invalid in ([], ["nope"], {}, {"first": []}):
            self.configure(invalid)
            with self.assertRaises(ValueError):
                tools_module.get_agno_tools()

        self.configure(["direct"], tools=[])
        with self.assertRaisesRegex(ValueError, "missing"):
            tools_module._conf.ptc.programmatic_tools = {"missing"}
            tools_module.get_agno_tools()

    def test_disabled_or_unavailable_falls_back_visible_with_warning(self):
        for kwargs, runtime_available in (
            ({"code_execution_enabled": False}, True),
            ({"code_execution_enabled": True}, False),
        ):
            tools_module.logger.warning.reset_mock()
            self.configure({"first": ["programmatic"]}, **kwargs)
            with patch.object(tools_module, "ptc_runtime_available", return_value=runtime_available):
                model_tools, executors = tools_module.get_agno_tools()
            names = {tool.name for tool in model_tools}
            self.assertTrue({"first", "second", "ptc_execute", "ptc_reset"} <= names)
            self.assertEqual(executors["first"].allowed_callers, frozenset({"direct"}))
            self.assertEqual(tools_module.logger.warning.call_count, 1)

        tools_module.logger.warning.reset_mock()
        self.configure({"first": ["programmatic"]}, tools=[])
        model_tools, executors = tools_module.get_agno_tools()
        self.assertIn("first", {tool.name for tool in model_tools})
        self.assertEqual(executors["first"].allowed_callers, frozenset({"direct"}))
        self.assertEqual(tools_module.logger.warning.call_count, 1)

    def test_prefer_programmatic_calling_only_changes_execute_instructions(self):
        _, _ = self.configure(prefer=False)
        normal_tools, normal_executors = tools_module.get_agno_tools()
        normal_execute = normal_executors["ptc_execute"].function.instructions or ""
        self.assertNotIn("prefer ptc_execute", normal_execute)

        self.configure(prefer=True)
        preferred_tools, preferred_executors = tools_module.get_agno_tools()
        preferred_execute = preferred_executors["ptc_execute"].function.instructions or ""
        self.assertIn("prefer ptc_execute", preferred_execute)
        self.assertEqual(
            [tool.name for tool in preferred_tools],
            [tool.name for tool in normal_tools],
        )

    def test_dual_tool_keeps_own_instructions_hidden_only_merged(self):
        self.configure({"first": ["programmatic"], "second": ["direct", "programmatic"]})
        execute_original = tools_module.available_functions["ptc_execute"].function
        execute_original.instructions = "PTC instructions"

        model_tools, _ = tools_module.get_agno_tools()
        execute = next(tool for tool in model_tools if tool.name == "ptc_execute")
        self.assertEqual(execute.instructions, "PTC instructions\n\nShared instructions")
        self.assertNotIn("Second instructions", execute.instructions or "")
        self.assertEqual(execute_original.instructions, "PTC instructions")

    def test_bridge_rejects_direct_only_and_honors_programmatic(self):
        self.configure({"first": ["programmatic"], "second": ["direct"]})
        _, executors = tools_module.get_agno_tools()
        bridge = bridge_module.PTCBridgeImpl(SimpleNamespace(max_result_bytes=1024 * 1024))
        guard = self._make_guard(executors)
        self.assertEqual(asyncio.run(bridge.handle_dir(guard, "tools")), ["first"])
        self.assertIn("first", asyncio.run(bridge.handle_help(guard, "tools.first")))
        with self.assertRaisesRegex(RuntimeError, "programmatic"):
            asyncio.run(bridge.handle_tool_call(guard, "second", [], {}))
        self.assertNotIn("second", asyncio.run(bridge.handle_dir(guard, "tools")))


class SessionResultNormalizationTests(unittest.TestCase):
    def test_session_send_result_is_normalized_for_sandbox_json(self):
        import json
        from dataclasses import dataclass
        from datetime import datetime, timezone

        @dataclass(slots=True)
        class Receipt:
            id: str
            created_at: datetime
            nested: dict

        class FakeSession:
            async def send(self, message):
                return [Receipt("m1", datetime(2026, 1, 1, tzinfo=timezone.utc), {"user": {"id": "u1"}})]

        bridge = bridge_module.PTCBridgeImpl(SimpleNamespace(max_result_bytes=1024 * 1024))
        guard = SimpleNamespace(session=FakeSession())
        result = asyncio.run(bridge.handle_session_call(guard, "send", ["hi"], {}))

        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertEqual(
            json.loads(encoded),
            [{"id": "m1", "created_at": "2026-01-01T00:00:00+00:00", "nested": {"user": {"id": "u1"}}}],
        )


if __name__ == "__main__":
    unittest.main()
