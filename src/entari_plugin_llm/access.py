from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from arclet.cithun.async_.service import expand_roles
from entari_plugin_permission import AUTHORITY, Permission, system  # entari: plugin
from entari_plugin_user import UserSession  # entari: plugin


@dataclass(frozen=True, slots=True)
class ModelAccess:
    user_id: int | None = None
    authority: int = 1
    grants: frozenset[str] = frozenset()


# Nested tool calls inherit the sender's access, never the shared session owner's.
model_access_context = ContextVar("model_access", default=ModelAccess())


def model_permission(name: str) -> str:
    return f"llm.model.{name}"


async def register_model_permissions() -> None:
    from .config import _conf

    for model in _conf.models:
        await system.define(model_permission(model.name))


@asynccontextmanager
async def model_access(session: UserSession) -> AsyncIterator[None]:
    from .config import _conf

    user = await system.get_or_create_user(f"user:{session.user_id}", session.user_name)
    level = system.get_user_track_level(user, AUTHORITY)
    # The permission plugin populates the track lazily on the first permission check.
    authority = AUTHORITY.levels.index(level) + 1 if level is not None else session.user.authority
    if _conf.group_authority:
        for role_id in expand_roles(user.role_ids, system.roles):
            authority = max(authority, _conf.group_authority.get(role_id, 0))

    grants = set()
    for model in _conf.models:
        if model.authority <= authority:
            continue
        resource = model_permission(model.name)
        if await system.has_permission(user, resource, Permission.AVAILABLE, context=session):
            grants.add(model.name)

    token = model_access_context.set(ModelAccess(session.user_id, authority, frozenset(grants)))
    try:
        yield
    finally:
        model_access_context.reset(token)
