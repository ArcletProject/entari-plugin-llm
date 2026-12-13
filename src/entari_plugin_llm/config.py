from dataclasses import replace
from typing import Any, Literal

from arclet.entari import BasicConfModel, Session, plugin_config
from arclet.entari.config import model_field

from ._jsondata import get_default_model, get_user_model
from .access import model_access_context
from .exception import ModelNotFoundError


class SkillConfig(BasicConfModel):
    name: str
    """技能名称，或包含 SKILL.md 的目录路径"""
    mode: Literal["auto", "always"] = "auto"
    """auto: 由模型按需加载；always: 直接注入系统提示，适合输出格式约束"""


SkillRef = str | SkillConfig


def _coerce_skill_refs(value: list[SkillRef] | None) -> list[SkillRef] | None:
    if value is None:
        return None

    result: list[SkillRef] = []
    for item in value:
        if isinstance(item, SkillConfig):
            skill = item
        elif isinstance(item, str):
            result.append(item)
            continue
        elif isinstance(item, dict):
            skill = SkillConfig(**item)
        else:
            raise TypeError("skills entries must be a name, path, or {name, mode} object")

        if skill.mode not in {"auto", "always"}:
            raise ValueError(f"Skill {skill.name!r} has invalid mode {skill.mode!r}")
        result.append(skill)
    return result


class ScopedModel(BasicConfModel):
    """配置模型及其各自设置"""

    name: str
    """模型名称（或 `provider/model` 形式的旧版 LiteLLM 写法）"""
    alias: str | None = None
    """模型的别名"""
    provider: str | None = None
    """模型提供方，如 openai、anthropic、google、deepseek、dashscope、bedrock 等。
    未设置时根据 base_url 与模型名自动推断"""
    vision: bool | None = None
    """该模型是否支持图片输入。未设置时根据提供方与模型名推断"""
    api_key: str | None = None
    """用于使用 OpenAI API 进行身份验证的 API 密钥。如果未设置，则回退到全局 api_key"""
    base_url: str = "https://api.openai.com/v1"
    """OpenAI API 的接口地址。如果未设置，则回退到全局 base_url"""
    prompt: str = ""
    """该模型使用的提示词。如果未设置，则回退到全局 prompt"""
    skills: list[SkillRef] | None = None
    """该模型启用的技能。None 表示继承全局配置，空列表表示显式关闭"""
    extra: dict[str, Any] = model_field(default_factory=dict)
    """传递给 LLM API 调用的额外参数"""
    authority: int = 1
    """查看和使用该模型所需的最低权限等级（1–5）。"""

    def __post_init__(self):
        if type(self.authority) is not int or not 1 <= self.authority <= 5:
            raise ValueError("model authority must be an integer between 1 and 5")
        self.skills = _coerce_skill_refs(self.skills)


class Chance(BasicConfModel):
    """概率配置"""

    value: float
    """概率值，范围为 0 到 1"""
    platform: str
    """适用的平台，如 "qq"、"wechat"、"discord" 等。"""
    channel: list[str]
    """适用的频道列表。['*'] 表示所有频道。"""


class MemoryConfig(BasicConfModel):
    """长期记忆配置"""

    enabled: bool = False
    """是否启用 Agno 长期记忆。群聊按频道共享，私聊按用户隔离"""
    mode: Literal["auto", "agentic"] = "auto"
    """auto: 每轮结束后由模型自动抽取；agentic: 由模型通过工具主动增删改"""
    model: str | None = None
    """抽取记忆使用的模型别名。未设置时复用当前对话模型"""
    max_memories: int = 50
    """最多注入多少条记忆，按最近更新排序。0 表示不限制"""


class Config(BasicConfModel, extra="allow"):
    api_key: str | None = None
    """用于使用 OpenAI API 进行身份验证的全局 API 密钥。用作没有特定键的模型的后备"""
    base_url: str = "https://api.openai.com/v1"
    """OpenAI API 的全局接口地址。用作没有特定接口地址的模型的后备"""
    prompt: str = ""
    """全局提示词。用作没有特定提示词的模型的后备"""
    skills: list[SkillRef] = model_field(default_factory=list)
    """全局启用的技能。模型未单独配置 skills 时继承此列表"""
    models: list[ScopedModel] = model_field(default_factory=list)
    """配置模型及其各自设置的列表"""
    group_authority: dict[str, int] = model_field(default_factory=dict)
    """permission 角色组 ID（如 group:vip）对应的模型访问等级，取值 1–5。"""
    tools: dict[str, dict[str, Any]] = model_field(default_factory=dict)
    """工具"""
    history_limit: int | None = None
    """限制每个用户的历史会话数量。如果未设置，则没有限制"""
    group_context_limit: int = 10
    """群聊中最多携带多少条最近消息作为上下文。群聊按频道共享会话，0 表示关闭"""
    max_tool_calls_from_history: int | None = None
    """限制历史上下文中的工具调用数量。如果未设置，则没有限制"""
    chance_of_full_chat: float | list[Chance] = 0.5
    """在群聊中，触发完整对话的概率。0 表示关闭，1 表示总是触发完整对话"""
    memory: MemoryConfig = model_field(default_factory=MemoryConfig)
    """长期记忆配置"""
    session_ttl_days: float | None = 30.0
    """会话空闲多少天后自动删除。None 或 0 表示不清理"""
    strip_history_media: bool = True
    """是否在带历史记录运行前移除历史消息中的图片，避免过期链接导致请求失败"""
    silent_reply: bool = True
    """是否允许机器人在未被明确叫到时调用 no_reply 工具结束本轮"""

    def _reload_tools(self):
        loaded_tools: dict[str, dict[str, Any]] = {}

        if self.silent_reply and not any(key.lstrip("~?") == "::no_reply" for key in self.tools):
            self.tools["::no_reply"] = {}

        for key, value in self.tools.items():
            if key.startswith("$"):
                loaded_tools[key] = value
                continue

            tool_config = dict(value)
            new_key = key

            if key.startswith("~"):
                new_key = key[1:]
                if "$disable" not in tool_config or isinstance(tool_config["$disable"], bool):
                    tool_config["$disable"] = True
            elif key.startswith("?"):
                new_key = key[1:]
                tool_config["$optional"] = True

            if new_key.startswith("::agno."):
                new_key = new_key[2:]
            elif new_key.startswith("::"):
                new_key = new_key.replace("::", "entari_plugin_llm.builtins.tools.")
            if tool_config.get("$disable"):
                continue

            call_limit = tool_config.get("$call_limit")
            if call_limit is not None and (type(call_limit) is not int or call_limit < 0):
                raise ValueError(f"{new_key}: $call_limit must be a positive integer")

            loaded_tools[new_key] = tool_config

        self.tools = loaded_tools

    def __post_init__(self):
        for role_id, authority in self.group_authority.items():
            if type(authority) is not int or not 1 <= authority <= 5:
                raise ValueError(f"group_authority[{role_id!r}] must be an integer between 1 and 5")
        if self.group_context_limit < 0:
            raise ValueError("group_context_limit must be a non-negative integer")
        if self.memory.max_memories < 0:
            raise ValueError("memory.max_memories must be a non-negative integer")
        if self.session_ttl_days is not None and self.session_ttl_days < 0:
            raise ValueError("session_ttl_days must be a non-negative number")
        self.skills = _coerce_skill_refs(self.skills) or []
        self._reload_tools()

    def get_chance_of(self, session: Session):
        if isinstance(self.chance_of_full_chat, (float, int)):
            return self.chance_of_full_chat
        if not session.event.channel:
            return 0.0
        chance = next((c for c in self.chance_of_full_chat if c.platform == session.account.platform), None)
        if not chance:
            return 0.0
        if "*" in chance.channel or session.event.channel.id in chance.channel:
            return chance.value
        return 0.0


_conf = plugin_config(Config)


def available_models() -> list[ScopedModel]:
    access = model_access_context.get()
    return [m for m in _conf.models if m.authority <= access.authority or m.name in access.grants]


def global_model() -> str | None:
    public = [m for m in _conf.models if m.authority == 1]
    if not public:
        return None
    saved = get_default_model()
    return next((m.name for m in public if saved and saved in (m.name, m.alias)), public[0].name)


def current_model() -> str | None:
    user_id = model_access_context.get().user_id
    if user_id is not None:
        preferred = get_user_model(user_id)
        if preferred and any(m.name == preferred for m in available_models()):
            return preferred
    return global_model()


def get_model_config(model_name: str | None = None) -> ScopedModel:
    if not _conf.models:
        raise ModelNotFoundError("No models configured.")

    name = model_name if model_name is not None else current_model()
    model = next((m for m in available_models() if name and name in (m.name, m.alias)), None)
    if model is None:
        raise ModelNotFoundError("模型不可用或权限不足，请使用 llm switch -l 查看可用模型。")

    return replace(
        model,
        api_key=model.api_key or _conf.api_key,
        base_url=_conf.base_url if model.base_url == "https://api.openai.com/v1" else model.base_url,
        prompt=model.prompt or _conf.prompt,
    )


def get_model_list() -> set[str]:
    return {name for model in available_models() for name in (model.name, model.alias) if name}
