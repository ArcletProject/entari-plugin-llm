from __future__ import annotations

from dataclasses import asdict
from typing import Any, Literal

from agno.models.message import Message
from arclet.entari import Image, MessageChain, Session
from arclet.letoderea import Contexts, waterfall
from entari_plugin_user import UserSession  # entari: plugin
from satori.parser import unescape

from .capabilities import supports_vision
from .config import _conf, get_model_config
from .event import LLMCollectVariableEvent, LLMResponseEvent
from .locks import owner_lock_key, session_locks
from .log import logger
from .service import llm
from .sessions import SessionInfo, resolve_session_owner


class LLMSessionManager:
    @classmethod
    async def create_new_session(cls, user_id: int | str, model: str | None = None) -> SessionInfo:
        async with session_locks.acquire(owner_lock_key(user_id)):
            selected_model = model or get_model_config().name
            return await llm.session_store.create(user_id, selected_model)

    @classmethod
    async def switch(cls, user_id: int | str, session_id: str) -> bool:
        async with session_locks.acquire(owner_lock_key(user_id)):
            return await llm.session_store.activate(user_id, session_id)

    @classmethod
    async def delete(cls, user_id: int | str, session_id: str) -> bool:
        async with session_locks.acquire(owner_lock_key(user_id)):
            return await llm.session_store.delete(user_id, session_id)

    @classmethod
    async def get_current_session_info(cls, user_id: int | str) -> dict[str, Any] | None:
        async with session_locks.acquire(owner_lock_key(user_id)):
            session = await llm.session_store.current(user_id)
            return asdict(session) if session is not None else None

    @classmethod
    async def select_model(cls, user_id: int | str, model: str) -> bool:
        async with session_locks.acquire(owner_lock_key(user_id)):
            return await llm.session_store.set_model(user_id, model)

    @classmethod
    async def list_sessions(cls, user_id: int | str) -> list[SessionInfo]:
        async with session_locks.acquire(owner_lock_key(user_id)):
            return await llm.session_store.list(user_id)

    @classmethod
    async def cleanup_expired(cls) -> int:
        ttl = _conf.session_ttl_days
        if not ttl or ttl <= 0:
            return 0
        return await llm.session_store.delete_expired(ttl)

    @classmethod
    async def chat(
        cls,
        user_prompt: MessageChain,
        *,
        session: UserSession,
        ctx: Contexts,
        model: str | None = None,
        new: bool = False,
        addressed: bool = True,
        quote_text: str | None = None,
    ) -> str | None:
        owner = resolve_session_owner(session)
        async with session_locks.acquire(owner_lock_key(owner)):
            return await cls._chat_locked(
                user_prompt,
                session=session,
                ctx=ctx,
                model=model,
                new=new,
                owner=owner,
                addressed=addressed,
                quote_text=quote_text,
            )

    @classmethod
    async def _chat_locked(
        cls,
        user_prompt: MessageChain,
        *,
        session: UserSession,
        ctx: Contexts,
        model: str | None,
        new: bool,
        owner: int | str,
        addressed: bool,
        quote_text: str | None = None,
    ) -> str | None:
        llm_session = None if new else await llm.session_store.current(owner)
        if llm_session is None:
            selected_model = model or get_model_config(None, session.channel.id).name
            llm_session = await llm.session_store.create(owner, selected_model)

        selected_model = llm_session.model or model or get_model_config(None, session.channel.id).name
        text = unescape(str(user_prompt))
        event = session.session.event
        sender_name = (
            (event.member.nick if event.member else None)
            or session.user_name
            or ((event.user.nick or event.user.name) if event.user else None)
        )
        author = f'<author id="{session.platform_id}" name="{sender_name or session.user_id}"/>'
        text = f"{author} {text}"
        if quote_text:
            text = f"{quote_text}\n\n{text}"
        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "text", "text": text})
        if user_prompt.has(Image) and supports_vision(get_model_config(selected_model)):
            for image in list(user_prompt.select(Image)):
                content.append({"type": "image_url", "image_url": {"url": image.src}})
        logger.debug("LLM content: {}", content)
        user_message = Message(
            role="user",
            content=content,
            name=f"{session.user_name}({session.user_id})",
        )

        collect_event = LLMCollectVariableEvent(session.internal, llm_session, user_prompt)
        variables: dict[str, Any] = {}
        async for result in waterfall(collect_event, inherit_ctx=ctx):
            variables.update(result.value)

        response = await llm._generate_for_session(
            [user_message],
            variables,
            llm_session=llm_session,
            model=selected_model,
            session=session.internal,
            ctx=ctx,
            extra_instructions=list(collect_event.instructions),
            allow_silent=not addressed,
        )
        if response.stopped:
            return None if not addressed else "[END_OF_RESPONSE]"
        final_answer = response.content or ""
        if not final_answer:
            return None if not addressed else "对话失败，请稍后再试"
        return str(final_answer)

    @classmethod
    async def deliver_response(
        cls,
        session: Session,
        llm_session: SessionInfo | None,
        message: MessageChain,
        *,
        source: Literal["ptc", "llm"] = "llm",
        ctx: Contexts | None = None,
        at_sender: bool = False,
        reply_to: bool = False,
    ) -> list | None:
        """发送 LLM 回复，允许插件通过 LLMResponseEvent 替换或拦截。"""
        if not message or str(message) == "[END_OF_RESPONSE]":
            return
        async for result in waterfall(LLMResponseEvent(session, llm_session, message, source=source), inherit_ctx=ctx):
            value = result.value
            if value is False:
                return
            if isinstance(value, MessageChain):
                message = value
        return await session.send(message, at_sender=at_sender, reply_to=reply_to)

    @classmethod
    async def send_answer(
        cls, session: UserSession, answer: str | None, ctx: Contexts, at_sender: bool = False, reply_to: bool = False
    ) -> None:
        """发送 LLM 回复，允许插件通过 LLMResponseEvent 替换或拦截。"""
        if not answer or answer == "[END_OF_RESPONSE]":
            return

        owner = resolve_session_owner(session)
        info = await llm.session_store.current(owner)
        try:
            message = MessageChain.of(answer)
        except Exception:
            message = MessageChain(answer)

        await cls.deliver_response(
            session.internal, info, message, source="llm", ctx=ctx, at_sender=at_sender, reply_to=reply_to
        )
