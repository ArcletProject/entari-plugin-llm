import random
from collections import deque

from agno.exceptions import ModelProviderError
from arclet.entari import MessageChain, MessageCreatedEvent, Reply, metadata
from arclet.entari.config import config_model_keys, config_model_validate
from arclet.entari.event.api import SendResponse
from arclet.entari.event.config import ConfigReload
from arclet.letoderea import BLOCK, on
from arclet.letoderea.context import Contexts
from entari_plugin_user import UserSession  # entari: plugin

from entari_plugin_llm.chatlog.format import format_quote_blockquote

from ..config import Config, _conf
from ..exception import ModelNotFoundError
from ..manager import LLMSessionManager
from ..tools import load_tools
from .check import check_config

RECORD = deque(maxlen=16)

metadata(
    name="LLM 对话功能",
    author=[
        {"name": "RF-Tar-Railt", "email": "rf_tar_railt@qq.com"},
        {"name": "KomoriDev", "email": "mute231010@gmail.com"},
    ],
    version="0.1.0",
    description="LLM 工具箱插件的对话功能模块",
)


@on(SendResponse)
async def _record(event: SendResponse):
    if event.result and event.session:
        RECORD.append(event.session.event.sn)


@on(MessageCreatedEvent, priority=1000, label="AI-对话")
async def run_conversation(
    session: UserSession,
    ctx: Contexts,
    reply: Reply | None = None,
    is_reply_me: bool = False,
    is_notice_me: bool = False,
):
    """利用 LLM 进行对话"""
    if session.internal.event.sn in RECORD:
        return BLOCK
    if is_reply_me or is_notice_me:
        pass
    elif random.random() < _conf.get_chance_of(session.session):
        pass
    else:
        return BLOCK
    content = session.session.elements
    try:
        answer = await LLMSessionManager.chat(
            content,
            session=session,
            ctx=ctx,
            addressed=is_reply_me or is_notice_me,
            quote_text=await format_quote_blockquote(session.session, reply) if reply else None,
        )
        await LLMSessionManager.send_answer(session, answer, ctx)
    except (ModelNotFoundError, ModelProviderError) as e:
        await session.send(MessageChain(str(e)))
    return BLOCK


@on(ConfigReload)
async def reload_config(event: ConfigReload):
    if event.scope != "plugin":
        return
    if event.key not in ("entari_plugin_llm", "llm"):
        return

    new_conf = config_model_validate(Config, event.value)
    load_tools(new_conf.tools)
    for key in config_model_keys(new_conf):
        setattr(_conf, key, getattr(new_conf, key))

    await check_config()
    return True
