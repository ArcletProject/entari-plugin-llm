from arclet.entari import MessageCreatedEvent, Reply, plugin, Session
from arclet.entari.event.api import SendResponse
from arclet.entari.event.base import MessageDeletedEvent
from entari_plugin_database import SqlalchemyService, get_session

from entari_plugin_llm.chatlog.normalize import (
    clean_name,
    dump_elements,
    normalize_elements,
    to_utc_naive,
    utc_now_naive,
)
from entari_plugin_llm.chatlog.store import (
    IncomingMessage,
    Message,
    Scope,
    find_by_id,
    insert_message,
    mark_recalled,
    resolve_quote_id,
)

from ..config import _conf
from ..log import logger


def build_reply_snapshot(reply: Reply, account_id: str, db_id: int | None, reply_record: Message | None) -> dict | None:
    if not reply.quote.id:
        return None
    origin = reply.origin
    msg = origin.message or reply.quote.children
    sender_name = (
        (origin.member.nick if origin.member else None)
        or ((origin.user.nick or origin.user.name) if origin.user else None)
        or (reply_record.sender_name if reply_record else None)
    )
    time = (
        to_utc_naive(origin.created_at)
        if origin and origin.created_at
        else (reply_record.time if reply_record else None)
    )
    user_id = str(origin.user.id) if origin and origin.user else (reply_record.user_id if reply_record else None)
    snapshot = {
        "quote_id": reply.quote.id,
        "db_id": db_id,
        "message_id": origin.id,
        "time": time.strftime("%Y-%m-%d %H:%M:%S.%f") if time else None,
        "user_id": user_id,
        "sender_name": clean_name(sender_name) if sender_name else None,
        "is_self": user_id == account_id if user_id else False,
        "plain_text": normalize_elements(elem.raw() for elem in msg),
        "elements": dump_elements(elem.raw() for elem in msg),
    }
    return snapshot


@plugin.listen(MessageCreatedEvent, label="记录消息", priority=2)
async def record_message(
    event: MessageCreatedEvent,
    session: Session,
    _: SqlalchemyService,
    reply: Reply | None = None,
    is_notice_me: bool = False,
    is_reply_me: bool = False,
):
    if not _conf.chatlog_enabled:
        return
    if event.user.id == event.account.self_id:
        return
    if _conf.get_chance_of(session) <= 1e-6:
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
            reply_record = None
            if db_id is not None and reply and reply.quote.id:
                reply_record = await find_by_id(db, scope, db_id)
            content = [elem.raw() for elem in event.content]
            sender_name = (event.member.nick if event.member else None) or (
                (event.user.nick or event.user.name) if event.user else None
            )
            msg_idx = ""
            referrer = event.message.referrer or event.referrer
            if referrer and "msg_scene" in referrer:
                ext = {k: v for k, _, v in (i.partition("=") for i in referrer["msg_scene"]["ext"])}
                msg_idx = ext.get("msg_idx", "")
            record = IncomingMessage(
                time=to_utc_naive(event.timestamp) if event.timestamp else utc_now_naive(),
                scope=scope,
                user_id=event.user.id,
                message_id=event.message.id,
                message_referrer=msg_idx,
                sender_name=clean_name(sender_name),
                plain_text=normalize_elements(content),
                elements=dump_elements(content),
                reply=build_reply_snapshot(reply, event.account.self_id, db_id, reply_record) if reply else None,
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
                    message_referrer=(obj.referrer or {}).get("ref_idx", ""),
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
async def record_recalled(event: MessageDeletedEvent, session: Session, _: SqlalchemyService):
    if not _conf.chatlog_enabled:
        return
    if _conf.get_chance_of(session) <= 1e-6:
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
