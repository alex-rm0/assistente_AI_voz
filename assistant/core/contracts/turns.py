"""One completed synchronous turn at the Echo OS boundary."""
from dataclasses import dataclass, field
from typing import Any, Mapping

from assistant.core.contracts._base import Contract, require


@dataclass(frozen=True)
class TurnProgress(Contract):
    CONTRACT = "TurnProgress"

    message_id: str
    event: str
    contract_version: str | None = None


@dataclass(frozen=True)
class TurnResult(Contract):
    CONTRACT = "TurnResult"
    VERSION = "1.2"
    _ALLOW_EMPTY = frozenset({"text"})

    message_id: str
    text: str
    response_language: str
    selected_path: str
    contract_version: str | None = None
    ui_events: tuple[Mapping[str, Any], ...] = field(default=(), hash=False)
    telemetry: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def _check(self):
        require(self.response_language in {"en-GB", "pt-PT"}, "response_language: unsupported language")
