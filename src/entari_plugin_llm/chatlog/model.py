from datetime import datetime
from typing import Any

from entari_plugin_database import Base, Mapped, mapped_column
from sqlalchemy import JSON, Index, String, Text, text


class Message(Base):
    __tablename__ = "llm_message_record"
    __table_args__ = (
        Index(
            "ix_messages_channel_sent",
            "self_id",
            "platform",
            "adapter",
            "channel_id",
            text("time DESC"),
        ),
        Index(
            "ix_messages_channel_message",
            "self_id",
            "platform",
            "adapter",
            "channel_id",
            "message_id",
        ),
        {"extend_existing": True},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    time: Mapped[datetime]
    self_id: Mapped[str] = mapped_column(String(64), default="")
    platform: Mapped[str] = mapped_column(String(32))
    adapter: Mapped[str] = mapped_column(String(32))
    channel_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_id: Mapped[str] = mapped_column(String(128), default="")
    message_id: Mapped[str] = mapped_column(String(255), default="")
    message_referrer: Mapped[str] = mapped_column(String(255), default="")
    sender_name: Mapped[str] = mapped_column(Text, default="")
    plain_text: Mapped[str] = mapped_column(Text, default="")
    elements: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    reply: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    is_self: Mapped[bool] = mapped_column(default=False)
    is_notice_me: Mapped[bool] = mapped_column(default=False)
    is_reply_me: Mapped[bool] = mapped_column(default=False)
    recalled: Mapped[bool] = mapped_column(default=False)
    recalled_at: Mapped[datetime | None] = mapped_column(nullable=True)
