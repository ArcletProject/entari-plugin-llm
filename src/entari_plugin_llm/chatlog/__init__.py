from arclet.entari import metadata
from arclet.entari.plugin import PluginRole


metadata(
    name="消息记录插件",
    role=PluginRole.LIBRARY,
    description="记录和管理消息的插件，专用于为 LLM 工具箱提供查询历史消息的功能。",
    version="0.1.0",
)
