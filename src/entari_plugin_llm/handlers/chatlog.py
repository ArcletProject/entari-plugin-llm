"""
- `record_message`：`if not _conf.chatlog_enabled: return`；`if event.user.id == event.account.self_id: return`（bot 消息只从 `SendResponse` 写）；字段映射按规格 §5.2（`time = to_utc_naive(event.timestamp)` 缺失则 `utc_now_naive()`；`sender_name` 经 `clean_name` 的回退链 `member.nick → user.nick → user.name`）；`plain_text = normalize_elements(event.content)`，`elements = dump_elements(event.content)`；`reply` 由 `build_reply_snapshot(reply, db_id)`，其中 `db_id = await resolve_quote_id(db, scope, reply.quote.id)`；整个函数体 `try/except Exception` 后 `logger.warning`。
- `record_sent`：规格 §5.3；`result` 为空时 debug 日志并返回；每个 `obj` 一行；`channel_id` 取 `event.session.channel.id` 或 `event.channel`。
- `record_recalled`：规格 §5.5；调用 `mark_recalled`，`user_id` 取 `event.user.id`（如有）。
- 所有监听器都用 `get_session(expire_on_commit=False)`。

 - `build_reply_snapshot(reply: Reply, db_id: int | None) -> dict | None`：`quote.id` 为空返回 `None`；快照字段同规格 §4.1（`quote_id, db_id, message_id, time, user_id, sender_name, is_self, plain_text, elements`），正文取 `reply.origin`（无则 `reply.quote.children` 去掉 `Quote`/`Author`）。
  - `record_message(event: MessageCreatedEvent, reply: Reply | None = None, is_notice_me: bool = False, is_reply_me: bool = False)`，`@on(MessageCreatedEvent, priority=2, label="消息记录")`。
  - `record_sent(event: SendResponse)`，`@on(SendResponse, label="记录自身消息")`。
  - `record_recalled(event: MessageDeletedEvent)`，`@on(MessageDeletedEvent, label="记录撤回")`。

"""
from arclet.entari import Reply, plugin, MessageCreatedEvent
from arclet.entari.event.base import MessageDeletedEvent
from arclet.entari.event.api import SendResponse

from entari_plugin_database import SqlalchemyService, get_session

from entari_plugin_llm.chatlog.normalize import to_utc_naive, clean_name, normalize_elements, dump_elements, \
    utc_now_naive
from entari_plugin_llm.chatlog.store import IncomingMessage, Scope, insert_message, resolve_quote_id, mark_recalled
from entari_plugin_llm.chatlog.model import Message

from ..config import _conf
from ..log import logger


def build_reply_snapshot(reply: Reply, account_id: str, db_id: int | None) -> dict | None:
    if not reply.quote.id:
        return None
    origin = reply.origin
    msg = origin.message or reply.quote.children
    sender_name = (
        (origin.member.nick if origin.member else None)
        or ((origin.user.nick or origin.user.name) if origin.user else None)
    )
    snapshot = {
        "quote_id": reply.quote.id,
        "db_id": db_id,
        "message_id": origin.id,
        "time": to_utc_naive(origin.created_at) if origin.created_at else None,
        "user_id": origin.user.id if origin and origin.user else None,
        "sender_name": clean_name(sender_name) if sender_name else None,
        "is_self": origin.user.id == account_id if origin and origin.user else False,
        "plain_text": normalize_elements(elem.raw() for elem in msg),
        "elements": dump_elements(elem.raw() for elem in msg),
    }
    return snapshot


@plugin.listen(MessageCreatedEvent, label="记录消息", priority=2)
async def record_message(event: MessageCreatedEvent, _: SqlalchemyService, reply: Reply | None = None, is_notice_me: bool = False, is_reply_me: bool = False):
    if not _conf.chatlog_enabled:
        return
    if event.user.id == event.account.self_id:
        return

    async with get_session(expire_on_commit=False) as db:
        try:
            scope = Scope(
                self_id=event.account.self_id,
                platform=event.account.platform,
                adapter=event.account.adapter,
                channel_id=event.channel.id,
            )
            db_id = await resolve_quote_id(db, scope, reply.quote.id) if reply and reply.quote.id else None
            content = [elem.raw() for elem in event.content]
            sender_name = (
                (event.member.nick if event.member else None)
                or ((event.user.nick or event.user.name) if event.user else None)
            )
            record = IncomingMessage(
                time=to_utc_naive(event.timestamp) if event.timestamp else utc_now_naive(),
                scope=scope,
                user_id=event.user.id,
                message_id=event.message.id,
                sender_name=clean_name(sender_name),
                plain_text=normalize_elements(content),
                elements=dump_elements(content),
                reply=build_reply_snapshot(reply, event.account.self_id, db_id) if reply else None,
                is_self=False,
                is_notice_me=is_notice_me,
                is_reply_me=is_reply_me,
            )
            await insert_message(db, record)
        except Exception as e:
            logger.exception(f"Failed to record message {event.sn}: {e!r}", exc_info=e)


@plugin.listen(SendResponse, label="记录自身消息")
async def record_sent(event: SendResponse, _: SqlalchemyService):
    if not _conf.chatlog_enabled:
        return
    if not event.result:
        return
    async with get_session(expire_on_commit=False) as db:
        for obj in event.result:
            try:
                scope = Scope(
                    self_id=event.account.self_id,
                    platform=event.account.platform,
                    adapter=event.account.adapter,
                    channel_id=event.channel,
                )
                content = [elem.raw() for elem in obj.message]
                record = IncomingMessage(
                    time=utc_now_naive(),
                    scope=scope,
                    user_id=event.account.self_id,
                    message_id=obj.id,
                    sender_name=clean_name(event.account.self_info.user.name or event.account.self_info.user.id),
                    plain_text=normalize_elements(content),
                    elements=dump_elements(content),
                    reply=None,
                    is_self=True,
                    is_notice_me=False,
                    is_reply_me=False,
                )
                await insert_message(db, record)
            except Exception as e:
                logger.exception(f"Failed to record sent message {obj.id}: {e!r}", exc_info=e)


@plugin.listen(MessageDeletedEvent, label="记录撤回")
async def record_recalled(event: MessageDeletedEvent, _: SqlalchemyService):
    if not _conf.chatlog_enabled:
        return
    async with get_session(expire_on_commit=False) as db:
        try:
            scope = Scope(
                self_id=event.account.self_id,
                platform=event.account.platform,
                adapter=event.account.adapter,
                channel_id=event.channel.id,
            )
            await mark_recalled(db, scope, event.message.id, user_id=event.user.id if event.user else None)
        except Exception as e:
            logger.exception(f"Failed to record recalled message {event.message.id}: {e!r}", exc_info=e)
