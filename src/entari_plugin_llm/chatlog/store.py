from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, and_
from entari_plugin_database import AsyncSession

from .model import Message
from .normalize import utc_now_naive


@dataclass(frozen=True)
class Scope:
    self_id: str
    platform: str
    adapter: str
    channel_id: str | None


@dataclass(frozen=True)
class IncomingMessage:
    scope: Scope
    user_id: str
    message_id: str
    time: datetime  # UTC naive
    sender_name: str
    plain_text: str
    elements: list[dict[str, Any]]
    reply: dict[str, Any] | None
    is_self: bool = False
    is_notice_me: bool = False
    is_reply_me: bool = False

# `store.py` 按 §6.1–§6.4 实现：`limit` 与 `before`/`after` 在函数内部 clamp；`recent_messages` 在 `minutes>0` 时只查窗口（`time >= utc_now_naive() - timedelta(minutes=minutes)`），查询结果按 `time DESC, id DESC` 取 limit 后反转；`messages_around` 用 `(time, id)` keyset；`mark_recalled` 取 scope 内 7 天最新一行（`time DESC, id DESC LIMIT 1`），若给 `user_id` 则加入过滤。`insert_message` 直接 `add/flush/commit` 并返回 `id`。
async def insert_message(db: AsyncSession, record: IncomingMessage) -> int:   # add → flush → commit → 返回 id
    async with db.begin():
        message = Message(
            time=record.time,
            self_id=record.scope.self_id,
            platform=record.scope.platform,
            adapter=record.scope.adapter,
            channel_id=record.scope.channel_id,
            user_id=record.user_id,
            message_id=record.message_id,
            sender_name=record.sender_name,
            plain_text=record.plain_text,
            elements=record.elements,
            reply=record.reply,
            is_self=record.is_self,
            is_notice_me=record.is_notice_me,
            is_reply_me=record.is_reply_me,
        )
        db.add(message)
        await db.flush()
        return message.id


async def find_platform_message(db, scope: Scope, platform_message_id: str, *, days: int = 7) -> Message | None:
    """查找 scope 内指定 platform_message_id 的消息，默认只查最近 days 天"""
    cutoff_time = utc_now_naive() - timedelta(days=days)
    stmt = select(Message).where(
        and_(
            Message.self_id == scope.self_id,
            Message.platform == scope.platform,
            Message.adapter == scope.adapter,
            Message.channel_id == scope.channel_id,
            Message.message_id == platform_message_id,
            Message.time >= cutoff_time,
        )
    ).order_by(Message.time.desc(), Message.id.desc()).limit(1)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def find_by_id(db, scope: Scope, db_id: int) -> Message | None:         # 包括 recalled 行
    """查找 scope 内指定 id 的消息"""
    stmt = select(Message).where(
        and_(
            Message.self_id == scope.self_id,
            Message.platform == scope.platform,
            Message.adapter == scope.adapter,
            Message.channel_id == scope.channel_id,
            Message.id == db_id,
        )
    ).limit(1)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def resolve_quote_id(db, scope: Scope, platform_message_id: str) -> int | None:
    """查找 scope 内指定 platform_message_id 的消息的 id，若不存在或被撤回则返回 None"""
    stmt = select(Message.id).where(
        and_(
            Message.self_id == scope.self_id,
            Message.platform == scope.platform,
            Message.adapter == scope.adapter,
            Message.channel_id == scope.channel_id,
            Message.message_id == platform_message_id,
            Message.recalled == False,  # noqa: E712
        )
    ).limit(1)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def recent_messages(db, scope: Scope, *, limit: int = 20, minutes: int = 0, exclude_id: int | None = None) -> list[Message]:
    """查找 scope 内最近的消息，按时间正序返回"""
    limit = max(1, min(limit, 30))
    cutoff_time = utc_now_naive() - timedelta(minutes=minutes) if minutes > 0 else None

    stmt = select(Message).where(
        and_(
            Message.self_id == scope.self_id,
            Message.platform == scope.platform,
            Message.adapter == scope.adapter,
            Message.channel_id == scope.channel_id,
            Message.recalled == False,  # noqa: E712
            *( [Message.time >= cutoff_time] if cutoff_time else [] ),
            *( [Message.id != exclude_id] if exclude_id is not None else [] ),
        )
    ).order_by(Message.time.desc(), Message.id.desc()).limit(limit)

    result = await db.execute(stmt)
    messages = result.scalars().all()
    return list(reversed(messages))  # 按时间正序返回


async def messages_around(db, scope: Scope, db_id: int, *, before: int = 10, after: int = 10) -> list[Message] | None:
    """查找 scope 内指定 id 的消息及其邻居，按时间正序返回"""
    before = max(0, min(before, 20))
    after = max(0, min(after, 20))

    anchor = await find_by_id(db, scope, db_id)
    if anchor is None:
        return None

    older_stmt = select(Message).where(
        and_(
            Message.self_id == scope.self_id,
            Message.platform == scope.platform,
            Message.adapter == scope.adapter,
            Message.channel_id == scope.channel_id,
            Message.recalled == False,  # noqa: E712
            (Message.time < anchor.time) | ((Message.time == anchor.time) & (Message.id < anchor.id)),
        )
    ).order_by(Message.time.desc(), Message.id.desc()).limit(before)

    newer_stmt = select(Message).where(
        and_(
            Message.self_id == scope.self_id,
            Message.platform == scope.platform,
            Message.adapter == scope.adapter,
            Message.channel_id == scope.channel_id,
            Message.recalled == False,  # noqa: E712
            (Message.time > anchor.time) | ((Message.time == anchor.time) & (Message.id > anchor.id)),
        )
    ).order_by(Message.time.asc(), Message.id.asc()).limit(after)

    older_result = await db.execute(older_stmt)
    newer_result = await db.execute(newer_stmt)

    older_messages = list(reversed(older_result.scalars().all()))
    newer_messages = newer_result.scalars().all()

    return older_messages + [anchor] + newer_messages


async def mark_recalled(db, scope: Scope, platform_message_id: str, *, user_id: str | None = None) -> bool:
    """标记 scope 内指定 platform_message_id 的消息为 recalled=True，默认只查最近 7 天；若给 user_id 则加入过滤"""
    utc_now = utc_now_naive()
    utc_limit = utc_now - timedelta(days=7)
    stmt = select(Message).where(
        and_(
            Message.self_id == scope.self_id,
            Message.platform == scope.platform,
            Message.adapter == scope.adapter,
            Message.channel_id == scope.channel_id,
            Message.message_id == platform_message_id,
            Message.time >= utc_limit,
            *( [Message.user_id == user_id] if user_id is not None else [] ),
        )
    ).order_by(Message.time.desc(), Message.id.desc()).limit(1)

    result = await db.execute(stmt)
    message = result.scalar_one_or_none()
    if message is None:
        return False

    message.recalled = True
    await db.commit()
    return True
