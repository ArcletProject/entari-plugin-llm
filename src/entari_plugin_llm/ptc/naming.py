import keyword
import re
from dataclasses import dataclass
from typing import Any

from agno.tools import Function


@dataclass(frozen=True)
class ParamSpec:
    wire_name: str
    bound_name: str
    required: bool
    type_text: str
    default_repr: str | None


@dataclass(frozen=True)
class ToolSignature:
    original_name: str
    bound_name: str
    description: str
    params: tuple[ParamSpec, ...]
    fallback_schema: dict[str, Any] | None = None

    def bind(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        bound_args: dict[str, Any] = {}
        for param, arg in zip(self.params, args):
            bound_args[param.bound_name] = arg
        for param in self.params[len(args) :]:
            if param.bound_name in kwargs:
                bound_args[param.bound_name] = kwargs[param.bound_name]
            elif not param.required and param.default_repr is not None:
                bound_args[param.bound_name] = eval(param.default_repr)  # type: ignore
            else:
                if param.required:
                    raise TypeError(f"Missing required argument: {param.wire_name}")
        return bound_args

    def help_text(self) -> str:
        # 要含原始 schema
        lines = [f"Help on tool {self.original_name}:"]
        if self.description:
            lines.append(f"  {self.description}")
        if self.fallback_schema:
            lines.append(f"  Original schema: {self.fallback_schema}")
        for param in self.params:
            line = f"  {param.wire_name}"
            if not param.required:
                line += f" (optional, default={param.default_repr})"
            line += f": {param.type_text}"
            lines.append(line)
        return "\n".join(lines)


def safe_name(name: str, reserved: frozenset[str] = frozenset({"help", "dir"})) -> str:
    if name in reserved:
        return name + "_"
    if keyword.iskeyword(name):
        return name + "_"
    if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name):
        return re.sub(r"[^a-zA-Z0-9_]", "_", name)
    return name


def build_tool_signature(function: Function, used_names: set[str] | None = None) -> ToolSignature:
    used_names = used_names or set()
    params: list[ParamSpec] = []
    schema = function.parameters
    fallback_schema = schema

    if schema.get("type") != "object" or "properties" not in schema:
        schema = {"type": "object", "properties": {}, "required": []}

    # pyrefly: ignore[bad-assignment]
    properties: dict = schema.get("properties", {})
    # pyrefly: ignore[bad-assignment]
    required: list = schema.get("required", [])

    def _handle_type(prop: dict[str, Any]) -> str:
        if "anyOf" in prop:
            return " | ".join(_handle_type(p) for p in prop["anyOf"])
        elif "oneOf" in prop:
            return " | ".join(_handle_type(p) for p in prop["oneOf"])
        elif "nullable" in prop and prop["nullable"]:
            return _handle_type({**prop, "nullable": False}) + " | None"
        elif "$ref" in prop:
            return prop["$ref"]
        elif "items" in prop:
            items = prop["items"]
            if isinstance(items, dict):
                return f"list[{_handle_type(items)}]"
            else:
                return f"list[{items}]"
        elif "properties" in prop:
            return f"dict[str, {prop['properties'].get('type', 'any')}]"
        elif "additionalProperties" in prop:
            return f"dict[str, {prop['additionalProperties'].get('type', 'any')}]"
        elif "patternProperties" in prop:
            return f"dict[str, {prop['patternProperties'].get('type', 'any')}]"
        else:
            return prop.get("type", "any")

    for wire_name, prop in properties.items():
        bound_name = safe_name(wire_name, reserved=frozenset(used_names))
        used_names.add(bound_name)
        required_flag = wire_name in required
        type_text = _handle_type(prop)
        default_repr = repr(prop.get("default")) if "default" in prop else None
        params.append(ParamSpec(wire_name, bound_name, required_flag, type_text, default_repr))

    return ToolSignature(
        original_name=function.name,
        bound_name=safe_name(function.name, reserved=frozenset(used_names)),
        description=function.description or "",
        params=tuple(params),
        fallback_schema=fallback_schema,
    )


if __name__ == "__main__":

    def example_tool(arg1: float, arg2: str = "default"):
        """This is an example tool."""
        pass

    func = Function.from_callable(example_tool)
    signature = build_tool_signature(func)
    print(signature)
    print(signature.help_text())
    print(signature.bind((42,), {"arg2": "hello"}))
