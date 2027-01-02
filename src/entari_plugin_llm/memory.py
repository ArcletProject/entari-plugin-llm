"""Long-term memory helpers built on Agno's MemoryManager."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agno.db.sqlite import AsyncSqliteDb
from agno.memory.manager import MemoryManager
from agno.models.message import Message

from .config import MemoryConfig, get_model_config
from .model_factory import create_model

MEMORY_CONTEXT_PREFIX = (
    "You have access to user info and preferences from previous interactions "
    "that you can use to personalize your response:\n\n"
    "<memories_from_previous_interactions>"
)
MEMORY_CONTEXT_SUFFIX = (
    "</memories_from_previous_interactions>\n\n"
    "Note: this information is from previous interactions and may be updated in this conversation. "
    "You should always prefer information from this conversation over the past memories."
)
AGENTIC_MEMORY_INSTRUCTIONS = """<updating_user_memories>
- You have access to the `update_user_memory` tool that you can use to add new memories, update existing memories, \
delete memories, or clear all memories.
- If the user's message includes information that should be captured as a memory, use the `update_user_memory` tool \
to update your memory database.
- Memories should include details that could personalize ongoing interactions with the user.
- Use this tool to add new memories or update existing memories that you identify in the conversation.
- Use this tool if the user asks to update their memory, delete a memory, or clear all memories.
- If you use the `update_user_memory` tool, remember to pass on the response to the user.
</updating_user_memories>"""


class LimitedMemoryManager(MemoryManager):
    """MemoryManager that only injects the most recently updated memories.

    Agno has no limit when adding memories to the context. On busy group
    sessions that grows without bound, so trim it here while still keeping every
    memory in the database.
    """

    max_memories: int = 50

    def __init__(self, *args: Any, max_memories: int = 50, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_memories = max_memories

    @staticmethod
    def _sort_key(memory: Any) -> tuple[float, str]:
        updated_at = getattr(memory, "updated_at", None)
        if not isinstance(updated_at, (int, float)):
            created_at = getattr(memory, "created_at", None)
            updated_at = created_at if isinstance(created_at, (int, float)) else 0
        return updated_at, str(getattr(memory, "memory_id", None) or "")

    def _trim(self, memories: list[Any] | None) -> list[Any]:
        ordered = sorted(memories or [], key=self._sort_key)
        if self.max_memories <= 0 or len(ordered) <= self.max_memories:
            return ordered
        return ordered[-self.max_memories :]

    @staticmethod
    def _filter_messages(messages: list[Message] | None) -> list[Message] | None:
        if messages is None:
            return None
        return [message for message in messages if getattr(message, "add_to_agent_memory", True) is not False]

    def create_user_memories(
        self,
        message: str | None = None,
        messages: list[Message] | None = None,
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
        run_metrics: Any = None,
    ) -> str:
        if not message:
            original_messages = messages
            messages = self._filter_messages(messages)
            if original_messages and not messages:
                return ""
        return super().create_user_memories(
            message=message,
            messages=messages,
            agent_id=agent_id,
            team_id=team_id,
            user_id=user_id,
            run_metrics=run_metrics,
        )

    async def acreate_user_memories(
        self,
        message: str | None = None,
        messages: list[Message] | None = None,
        agent_id: str | None = None,
        team_id: str | None = None,
        user_id: str | None = None,
        run_metrics: Any = None,
    ) -> str:
        if not message:
            original_messages = messages
            messages = self._filter_messages(messages)
            if original_messages and not messages:
                return ""
        return await super().acreate_user_memories(
            message=message,
            messages=messages,
            agent_id=agent_id,
            team_id=team_id,
            user_id=user_id,
            run_metrics=run_metrics,
        )

    def get_user_memories(self, user_id: str | None = None) -> list[Any]:
        return self._trim(super().get_user_memories(user_id=user_id))

    async def aget_user_memories(self, user_id: str | None = None) -> list[Any]:
        return self._trim(await super().aget_user_memories(user_id=user_id))


def format_memory_context(memories: Sequence[Any] | None) -> str:
    """Render memories for the per-turn ephemeral context message."""

    if not memories:
        return ""
    entries: list[str] = []
    for memory in memories:
        content = getattr(memory, "memory", None)
        if content is None:
            content = str(memory)
        content = str(content).strip()
        if content:
            entries.append(f"- {content}")
    if not entries:
        return ""
    return f"{MEMORY_CONTEXT_PREFIX}\n" + "\n".join(entries) + f"\n{MEMORY_CONTEXT_SUFFIX}"


async def load_memory_context(memory_manager: MemoryManager | None, user_id: str | None) -> str:
    """Read and format a user's memories without touching the system prompt."""

    if memory_manager is None:
        return ""
    memories = await memory_manager.aget_user_memories(user_id=user_id)
    return format_memory_context(memories)


def build_memory_manager(db: AsyncSqliteDb | None, config: MemoryConfig) -> LimitedMemoryManager | None:
    if not config.enabled:
        return None

    model = create_model(get_model_config(config.model)) if config.model else None
    return LimitedMemoryManager(model=model, db=db, max_memories=config.max_memories)
