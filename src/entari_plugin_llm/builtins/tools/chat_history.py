import html

from arclet.entari import Session

from entari_plugin_database import SqlalchemyService
from entari_plugin_llm import register_tool
from entari_plugin_llm.chatlog.format import format_history_chain
from entari_plugin_llm.config import _conf
from entari_plugin_llm.chatlog.store import Scope, find_platform_message, messages_around, recent_messages
from entari_plugin_llm.log import logger


def scope_from_session(session: Session) -> Scope:
    return Scope(
        self_id=session.account.self_id,
        platform=session.account.platform,
        adapter=session.account.adapter,
        channel_id=session.channel.id
    )


@register_tool
async def chat_history(session: Session, db: SqlalchemyService, message_id: int | None = None, minutes: int = 0, limit: int = 20, before: int = 10, after: int = 10, quote: bool = False) -> str:
    """
    查询当前频道的聊天记录。

    - 用户问“刚才/之前聊了什么”“谁说过……”“这条引用的是什么”时用；
    - 普通对话不需要每轮调用；当前消息正文已经在输入里；
    - 旁观场景判断是否需要语境时，如果 `chat_history` 可用，可以调用一次（如 `chat_history(limit=20)`；需要限定时间范围时再加 `minutes`）；不要为了判断而无条件调用，也不要每轮重复调用；
    - `minutes` 是窗口模式：窗口里没有消息就返回空，这时改用 `limit` 版本；
    - live 输入里的引用是 Markdown blockquote，不带 DB id；想知道“当前这条引用的原消息/前后文”时，用 `chat_history(quote=True)`，工具会从 `session` 解析当前消息并查它的引用目标；
    - 工具返回的历史里，每条消息是 `<message id="123" ...>`；已知某个 DB id 时用 `message_id=123` 取它和前后文；
    - 不知道 id 时，先用 `minutes`/`limit` 取最近记录，再围绕感兴趣的行取前后文；
    - 不要为了“补全上下文”无条件调用；只在确实需要历史或判断旁观时调用，并受 `$call_limit` 限制；
    - 工具只返回消息结构，不下载或解析图片、文件、链接和转发的内容。需要读这些内容时，直接基于当前消息或引用的内容处理，不要期待从历史行里取到正文。

    Args:
        session (Session): 当前会话对象。
        db (SqlalchemyService): 数据库服务对象。
        message_id (int, optional): 数据库消息 id（历史行里的 #123）。给出时返回该消息前后的记录，anchor 正文完整返回。
        minutes (int, optional): 只查最近 N 分钟内的消息；0 表示不限时间。limit 始终是返回条数上限。
        limit (int, optional): 返回条数上限，1-30，默认 20。
        before (int, optional): 给出 message_id 时，向该消息之前取的条数，0-20，默认 10。
        after (int, optional): 给出 message_id 时，向该消息之后取的条数，0-20，默认 10。
        quote (bool, optional): 只在没有 message_id 时生效；为 true 时查询当前消息引用的那条消息及其前后文。
            当前消息还没入库时返回 `<error>当前消息还没有记录。</error>`；
            当前消息没有引用时返回 `<error>当前消息没有引用。</error>`；
            有引用但目标未入库时返回 `<error>引用目标未记录。</error>`。

    Returns:
        字符化的消息链，形如 `<messages count="...">...</messages>`；
        没有记录时返回 `<messages count="0"/>`；
        失败时返回 `<error>...</error>`。
    """
    if not _conf.chatlog_enabled:
        return "<error>历史记录功能未启用。</error>"
    if not session.event.message:
        return "<error>当前消息不存在。</error>"
    scope = scope_from_session(session)
    try:
        async with db.get_session(expire_on_commit=False) as sess:
            current = await find_platform_message(
                sess, scope, session.event.message.id
            )
            if message_id is not None:
                rows = await messages_around(
                    sess, scope, message_id, before=before, after=after
                )
                if rows is None:
                    return f'<error>没有找到 #{message_id} 这条消息。</error>'
                return format_history_chain(rows, full_ids=frozenset({message_id}))
            if quote:
                if current is None:
                    return "<error>当前消息还没有记录。</error>"
                reply = current.reply or {}
                if not reply:
                    return "<error>当前消息没有引用。</error>"
                target_id = reply.get("db_id")
                if not target_id:
                    return "<error>引用目标未记录。</error>"
                rows = await messages_around(
                    sess, scope, target_id, before=before, after=after
                )
                if rows is None:
                    return f'<error>没有找到 #{target_id} 这条消息。</error>'
                return format_history_chain(rows, full_ids=frozenset({target_id}))
            rows = await recent_messages(
                sess,
                scope,
                limit=limit,
                minutes=minutes,
                exclude_id=current.id if current else None,
            )
            return format_history_chain(rows)

    except Exception as e:
        logger.exception("chat_history query failed")
        return f'<error>查询聊天记录失败：{html.escape(str(e), quote=False)}</error>'
