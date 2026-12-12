from dataclasses import asdict, dataclass, field
from typing import Any

from ._jsondata import load_json, save_json

_STATE_FILE = "state.json"


@dataclass(slots=True)
class SessionPointer:
    session_id: str
    created_at: int


@dataclass(slots=True)
class LLMState:
    default_model: str | None = None
    current_sessions: dict[str, SessionPointer] = field(default_factory=dict)
    session_models: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LLMState":
        value = data.get("default_model")
        default_model = value if isinstance(value, str) and value else None

        current_sessions: dict[str, SessionPointer] = {}
        raw_sessions = data.get("current_sessions")
        if isinstance(raw_sessions, dict):
            for user_id, raw_pointer in raw_sessions.items():
                if not isinstance(user_id, str) or not isinstance(raw_pointer, dict):
                    continue
                session_id = raw_pointer.get("session_id")
                created_at = raw_pointer.get("created_at")
                if isinstance(session_id, str) and isinstance(created_at, int):
                    current_sessions[user_id] = SessionPointer(session_id, created_at)

        session_models: dict[str, str] = {}
        raw_models = data.get("session_models")
        if isinstance(raw_models, dict):
            session_models = {
                session_id: model
                for session_id, model in raw_models.items()
                if isinstance(session_id, str) and isinstance(model, str) and model
            }

        return cls(
            default_model=default_model,
            current_sessions=current_sessions,
            session_models=session_models,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_states() -> dict[str, Any]:
    data = load_json(_STATE_FILE)
    # Older files held one state directly, before per-channel settings.
    if any(key in data for key in ("default_model", "current_sessions", "session_models")):
        return {"$default": LLMState.from_dict(data).to_dict()}
    return data


def _state_for(data: dict[str, Any], channel: str = "$default") -> LLMState:
    result = data.get(channel)
    if not isinstance(result, dict):
        result = data.get("$default")
    return LLMState.from_dict(result if isinstance(result, dict) else {})


def _save_state(data: dict[str, Any], state: LLMState, channel: str = "$default") -> None:
    data[channel] = state.to_dict()
    save_json(_STATE_FILE, data)


def get_default_model(channel: str = "$default") -> str | None:
    return _state_for(_load_states(), channel).default_model


def set_default_model(model_name: str | None, channel: str = "$default") -> None:
    data = _load_states()
    state = _state_for(data, channel)
    state.default_model = model_name or None
    _save_state(data, state, channel)


def get_current_session(user_id: int | str) -> SessionPointer | None:
    return _state_for(_load_states()).current_sessions.get(str(user_id))


def set_current_session(user_id: int | str, session_id: str, created_at: int) -> None:
    data = _load_states()
    state = _state_for(data)
    state.current_sessions[str(user_id)] = SessionPointer(session_id, created_at)
    _save_state(data, state)


def clear_current_session(user_id: int | str) -> None:
    data = _load_states()
    state = _state_for(data)
    if state.current_sessions.pop(str(user_id), None) is not None:
        _save_state(data, state)


def get_session_model(session_id: str) -> str | None:
    return _state_for(_load_states()).session_models.get(session_id)


def set_session_model(session_id: str, model: str) -> None:
    data = _load_states()
    state = _state_for(data)
    state.session_models[session_id] = model
    _save_state(data, state)


def clear_session_model(session_id: str) -> None:
    data = _load_states()
    state = _state_for(data)
    if state.session_models.pop(session_id, None) is not None:
        _save_state(data, state)
