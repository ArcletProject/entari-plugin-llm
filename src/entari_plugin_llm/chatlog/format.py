import html
from datetime import UTC, datetime

from arclet.entari import Reply, Session
from entari_plugin_database import get_session
from satori.element import Author, select
from satori.parser import Element

from .model import Message
from .normalize import clean_name, elements_to_chain, normalize_elements
from .store import find_by_id, resolve_quote_id, scope_from_session


def render_local(dt: datetime) -> str:
    return dt.replace(tzinfo=UTC).astimezone().strftime("%Y-%m-%dT%H:%M:%S")


def render_message(row: Message, *, full: bool) -> str:
    msg = Element("message", {"id": str(row.id), "time": render_local(row.time)})
    if row.is_self:
        msg.attrs["is-self"] = True
    if row.is_notice_me:
        msg.attrs["notice-me"] = True
    if row.is_reply_me:
        msg.attrs["reply-me"] = True
    msg.children.append(Element("author", {"id": row.user_id, "name": clean_name(row.sender_name)}))
    if row.recalled:
        msg.attrs["recalled"] = True
        return msg.dumps(strip=False)
    if row.reply:
        msg.children.append(Element("quote", {"ref": f'"#{row.reply["db_id"]}"'}))
    if len(row.elements) > 200:
        msg.attrs["truncated"] = True
    inner = "".join(c.dumps(False) for c in msg.children)
    content = elements_to_chain(row.elements, text_limit=8000 if full else 400)
    if not content or len(content) > 8000:
        content = html.escape(row.plain_text[:8000]) + ("…" if len(row.plain_text) > 8000 else "")
    attrs = msg.attributes()
    return f"<message{attrs}>{inner}{content}</message>"


def format_history_chain(
    rows: list[Message],
    *,
    full_ids: frozenset[int] = frozenset(),
    max_chars: int = 12000,
) -> str:
    messages = f'<messages count="{len(rows)}"'
    total_chars = 0
    truncated = False
    message_strs = []
    for row in rows:
        full = row.id in full_ids
        msg_str = render_message(row, full=full)
        if total_chars + len(msg_str) > max_chars:
            truncated = True
            break
        message_strs.append(msg_str)
        total_chars += len(msg_str)
    if truncated:
        messages += ' truncated="true"'
    messages += ">\n" + "\n".join(message_strs) + "\n</messages>"
    return messages


async def format_quote_blockquote(session: Session, reply: Reply | None) -> str | None:
    if not reply or not reply.quote.id:
        return None
    author_id = "未知"
    author_name = "未知"
    async with get_session() as db:
        db_id = await resolve_quote_id(db, scope_from_session(session), reply.quote.id)
        if db_id is not None:
            row = await find_by_id(db, scope_from_session(session), db_id)
            if row:
                author_id = row.user_id
                author_name = clean_name(row.sender_name) or row.user_id
    if reply.origin:
        origin = reply.origin
        author_name = (
            (origin.member.nick if origin.member else None)
            or ((origin.user.nick or origin.user.name) if origin.user else None)
            or author_name
        )
        author_id = str(origin.user.id) if origin.user else author_id
        if authors := select(origin.message, Author):
            author_id = authors[0].id
            author_name = authors[0].name or authors[0].id
        content = normalize_elements(elem.raw() for elem in origin.message)
    else:
        if authors := select(reply.quote.children, Author):
            author_id = authors[0].id
            author_name = authors[0].name or authors[0].id
        content = normalize_elements(elem.raw() for elem in reply.quote.children)
    content = content.replace("\n", "\n> ")
    if len(content) > 2000:
        content = content[:2000] + "…"
    return f"> {author_name}({author_id}): {content}"
